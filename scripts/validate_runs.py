"""Integrity check for cloud-run outputs before analysis.

    python scripts/validate_runs.py [--runs-dir results/runs]

For every run folder: required files present; config matches folder name; not a dry run;
val/test predictions match the committed split CSV (or grouped-CV fold) cell-for-cell, labels match ELPV;
metrics.json is reproduced exactly by recomputing from predictions.csv (ROC/PR-AUC: see RANK_KEYS); T3 fitted
cut-points are re-derived from the run's own val predictions (proving no test data was used).
Exit code 1 on failure; WARN runs are valid.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from elpv import config, metrics  # noqa: E402

REQUIRED = ("config.json", "history.csv", "metrics.json", "predictions.csv")
SPLIT_FILES = {"locked": config.SPLIT_CSV, "grouped": config.GROUPED_SPLIT_CSV, "gcv": config.GCV_CSV}
# ROC/PR-AUC depend on score ranks. Runs made before predictions were written at 9 significant digits
# (train.py) stored scores at 6 decimals, which ties saturated scores that were distinct in memory.
# Such a run is a WARN (valid) when every threshold and level metric matches exactly, the rank-metric gap
# is at most RANK_TOL and the CSV scores contain ties; analyze_results.py reports the CSV-recomputed values.
RANK_KEYS = {"roc_auc", "pr_auc"}
RANK_TOL = 0.05


def diff_paths(a, b, path=""):
    """(path, stored, recomputed) for every leaf that differs between two metric dicts."""
    if isinstance(a, dict) and isinstance(b, dict):
        return [x for k in sorted(set(a) | set(b)) for x in diff_paths(a.get(k), b.get(k), f"{path}.{k}")]
    return [] if a == b else [(path, a, b)]


def check_run(d: Path, splits: dict) -> tuple:
    """(errors, warnings) for one run folder."""
    warns = []
    errs = [f"missing {f}" for f in REQUIRED if not (d / f).exists()]
    if errs:
        return errs, warns
    cfg = json.loads((d / "config.json").read_text())
    r = json.loads((d / "metrics.json").read_text())
    if cfg.get("protocol", "v1") == "v1":
        name = f"{cfg['model_name']}_{cfg['task']}_{cfg['split_name']}_seed{cfg['seed']}"
    else:
        split_tag = cfg["split_name"] + (f"-f{cfg['fold']}" if cfg.get("fold") is not None else "")
        name = f"{cfg['model_name']}-{cfg['img_size']}_{cfg['task']}_{split_tag}_seed{cfg['seed']}_{cfg['protocol']}"
    if name != d.name:
        errs.append(f"config run name {name} != folder")
    if r["config"] != cfg:
        errs.append("metrics.json config differs from config.json")
    if cfg.get("max_samples"):
        errs.append("DRY RUN (max_samples set)")
    s = splits[cfg["split_name"]]
    if cfg["split_name"] == "gcv":
        s = s.assign(split=np.where(s["fold"] == cfg["fold"], "test", "train"))
    expected = {k: int(v) for k, v in s["split"].value_counts().items()}
    if r["n_cells"] != expected:
        errs.append(f"n_cells {r['n_cells']} != {expected}")

    p = pd.read_csv(d / "predictions.csv")
    for part in [x for x in ("val", "test") if x in expected]:
        got = np.sort(p.loc[p["split"] == part, "cell_id"].to_numpy())
        exp = np.sort(s.loc[s["split"] == part, "cell_id"].to_numpy())
        if not np.array_equal(got, exp):
            errs.append(f"{part} cell_ids do not match {cfg['split_name']} split CSV")
    m = p.merge(s[["cell_id", "level", "binary", "type"]], on="cell_id", suffixes=("", "_ref"))
    for col in ("level", "binary", "type"):
        if not (m[col] == m[f"{col}_ref"]).all():
            errs.append(f"label column {col} differs from ELPV")
    if p["binary_score"].isna().any() or not p["binary_score"].between(0, 1).all():
        errs.append("binary_score NaN or outside [0,1]")

    for part in ("val", "test"):
        rec = json.loads(json.dumps(metrics.evaluate(p[p["split"] == part], cfg["task"])))
        diffs = diff_paths(r[part], rec)
        if not diffs:
            continue
        rank_only = all(path.rsplit(".", 1)[-1] in RANK_KEYS for path, _, _ in diffs)
        worst = max(abs(a - b) for _, a, b in diffs) if rank_only else None
        if rank_only and worst <= RANK_TOL and p["binary_score"].duplicated().any():
            warns.append(f"{part}: {len(diffs)} ROC/PR-AUC values differ by <= {worst:.4f} (tied 6-dp scores); "
                         "threshold/level metrics exact")
        else:
            errs.append(f"{part} metrics not reproducible from predictions.csv: {diffs[:3]}")

    cut = r.get("t3_cutpoints")
    if cut:
        if not (p["level_pred_fit"] == metrics.apply_cutpoints(p["prob_pred"], cut["cutpoints"])).all():
            errs.append("level_pred_fit inconsistent with stored cut-points")
        if cut["source"] == "fitted_on_val":
            v = p[p["split"] == "val"]
            if metrics.fit_cutpoints(v["level"], v["prob_pred"])[0] != cut["cutpoints"]:
                errs.append("T3 cut-points not reproducible from val predictions")
        elif cut["source"] == "given" and cut["cutpoints"] != [float(c) for c in cfg["cutpoints"]]:
            errs.append("given cut-points differ from config")

    h = pd.read_csv(d / "history.csv")
    n1, n2 = (h["stage"] == 1).sum(), (h["stage"] == 2).sum()
    if cfg.get("fixed_epochs"):
        if not (n1 == cfg["stage1_epochs"] and n2 == cfg["stage2_epochs"]):
            errs.append(f"fixed-epoch history has {n1}+{n2} epochs, expected "
                        f"{cfg['stage1_epochs']}+{cfg['stage2_epochs']}")
    elif not (n1 == cfg["stage1_epochs"] and n2 >= 1):
        errs.append("history stage/epoch counts unexpected")
    return errs, warns


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-dir", type=Path, default=config.RUNS_DIR)
    args = ap.parse_args()
    splits = {k: pd.read_csv(v) for k, v in SPLIT_FILES.items()}
    dirs = sorted(d for d in args.runs_dir.iterdir() if d.is_dir())
    bad = n_warn = 0
    for d in dirs:
        errs, warns = check_run(d, splits)
        r = json.loads((d / "metrics.json").read_text()) if (d / "metrics.json").exists() else {}
        info = (f"device={r.get('device')} best=stage{r.get('best_stage')}/ep{r.get('best_epoch')} "
                f"{r.get('seconds_total')}s") if r else ""
        print(f"{'FAIL' if errs else 'WARN' if warns else 'OK  '} {d.name:32s} {info}")
        for e in errs + warns:
            print(f"     - {e}")
        bad += bool(errs)
        n_warn += bool(warns) and not errs
    print(f"\n{len(dirs) - bad}/{len(dirs)} runs valid ({n_warn} with warnings)")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
