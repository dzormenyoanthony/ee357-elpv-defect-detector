"""Quantitative summary of the Grad-CAM maps from notebook 04 (where do the heatmaps put their mass?).

    python scripts/gradcam_analysis.py [--model convnext_tiny]

Reads results/gradcam/<model>/{selected_cells.csv, cams.npz, fp_cells.csv, cams_fp.npz} and the ELPV images.
Per map: share of CAM mass in the outer border band (BORDER px on each side; a uniform map gives the area share),
and the CAM-weighted mean pixel intensity relative to the cell's mean intensity (< 1 = the map favours darker
pixels, e.g. cracks, inactive areas, grain boundaries / dislocation clusters). Writes
results/tables/gradcam_<model>_mass.csv (one row per map) and gradcam_<model>_mass_summary.csv.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from elpv import config, data  # noqa: E402

BORDER = 30   # px of a 300 px cell (10% per side -> 36% of the area)


def map_stats(img: np.ndarray, cam: np.ndarray) -> dict:
    cam = cam.astype(np.float64)
    w = cam / cam.sum() if cam.sum() > 0 else np.full_like(cam, 1 / cam.size)
    inner = np.zeros_like(cam, dtype=bool)
    inner[BORDER:-BORDER, BORDER:-BORDER] = True
    img = img.astype(np.float64)
    return {"border_mass": float(w[~inner].sum()),
            "rel_intensity": float((w * img).sum() / img.mean())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="convnext_tiny")
    args = ap.parse_args()
    gdir = config.RESULTS_DIR / "gradcam" / args.model
    labels = data.load_labels()
    images = data.load_images(labels)

    frames = []
    for csv, npz in (("selected_cells.csv", "cams.npz"), ("fp_cells.csv", "cams_fp.npz")):
        sel = pd.read_csv(gdir / csv)
        z = np.load(gdir / npz, allow_pickle=True)
        assert (z["cell_id"] == sel["cell_id"].to_numpy()).all(), f"{npz} rows do not match {csv}"
        rows = [{**r, **map_stats(images[int(r["idx"])], z["cam"][i])}
                for i, r in enumerate(sel[["cell_id", "idx", "type", "level", "binary_score", "category"]]
                                      .to_dict("records"))]
        frames.append(pd.DataFrame(rows))
    d = pd.concat(frames, ignore_index=True)
    d["group"] = d["category"].str.replace(r"_(mono|poly)$", "_all", regex=True)
    uniform = 1 - (1 - 2 * BORDER / images.shape[1]) ** 2
    out = config.TABLES_DIR
    d.drop(columns=["idx"]).round(4).to_csv(out / f"gradcam_{args.model}_mass.csv", index=False)
    s = (d.groupby(["group", "type"])
         .agg(n=("cell_id", "size"), border_mass_mean=("border_mass", "mean"),
              border_mass_median=("border_mass", "median"),
              share_border_dominant=("border_mass", lambda x: (x > 0.5).mean()),
              rel_intensity_mean=("rel_intensity", "mean"))
         .round(3).reset_index())
    s.insert(2, "uniform_border_share", round(uniform, 3))
    s.to_csv(out / f"gradcam_{args.model}_mass_summary.csv", index=False)
    print(s.to_string(index=False))


if __name__ == "__main__":
    main()
