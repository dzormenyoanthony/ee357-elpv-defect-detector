"""Our results expressed in the metrics of Deitsch et al. (2019), for a context-only literature table.

    python scripts/literature_table.py

Deitsch et al. report binary accuracy and an F1 averaged over the two classes (functional, defective), with the
CNN's regression output thresholded at 50 % (Solar Energy 185, 455-468; arXiv:1807.02894, Sec. 3.2, 4.2, 4.10).
This script recomputes, from predictions.csv, test accuracy and two-class macro-F1 at threshold 0.5 for every
v2 300 px run (locked split: mean ± std over seeds; grouped CV: pooled out-of-fold), plus the published values
quoted verbatim from the paper. Writes results/tables/literature_comparison.{csv,md}.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd  # noqa: E402
from sklearn.metrics import accuracy_score, f1_score  # noqa: E402

from elpv import config  # noqa: E402

# Deitsch et al. 2019, abstract and Sec. 4.10 (values as printed, %); split: stratified 75/25 by cell, 656 test cells
PUBLISHED = [
    {"source": "Deitsch et al. 2019", "model": "VGG-19 CNN (regression, threshold 50 %)", "split": "75/25 cell-level",
     "accuracy": 88.42, "macro_f1": 88.39},
    {"source": "Deitsch et al. 2019", "model": "KAZE/VGG + linear SVM", "split": "75/25 cell-level",
     "accuracy": 82.44, "macro_f1": 82.52},
]


def scores(p: pd.DataFrame) -> dict:
    pred = (p["binary_score"] >= config.BINARY_THRESHOLD).astype(int)
    return {"accuracy": 100 * accuracy_score(p["binary"], pred),
            "macro_f1": 100 * f1_score(p["binary"], pred, average="macro")}


def main():
    rows = []
    for f in sorted(config.RUNS_DIR.glob("*_v2/config.json")):
        c = json.loads(f.read_text())
        if c["img_size"] != 300:
            continue
        p = pd.read_csv(f.parent / "predictions.csv")
        rows.append({"model": c["model_name"], "task": c["task"], "split": c["split_name"], "seed": c["seed"],
                     "fold": c.get("fold"), "pred": p[p["split"] == "test"]})
    runs = pd.DataFrame(rows)
    out = []
    for (model, task, split), g in runs.groupby(["model", "task", "split"]):
        if split == "gcv":
            s = scores(pd.concat(g["pred"].tolist()))
            out.append({"source": "this work", "model": f"{model} {task.upper()}", "split": "6-fold grouped CV (OOF)",
                        "n_runs": len(g), "accuracy": round(s["accuracy"], 2), "macro_f1": round(s["macro_f1"], 2)})
        else:
            s = pd.DataFrame([scores(p) for p in g["pred"]])
            out.append({"source": "this work", "model": f"{model} {task.upper()}", "split": "70/15/15 cell-level",
                        "n_runs": len(g), "accuracy": round(s["accuracy"].mean(), 2),
                        "accuracy_std": round(s["accuracy"].std(ddof=1), 2), "macro_f1": round(s["macro_f1"].mean(), 2),
                        "macro_f1_std": round(s["macro_f1"].std(ddof=1), 2)})
    tab = pd.concat([pd.DataFrame(PUBLISHED), pd.DataFrame(out)], ignore_index=True)
    tab.to_csv(config.TABLES_DIR / "literature_comparison.csv", index=False)

    def cell(r, k):
        sd = r.get(f"{k}_std")
        return f"{r[k]:.2f}" + (f" ± {sd:.2f}" if pd.notna(sd) else "")

    lines = ["| Source | Model | Split | Accuracy (%) | Macro-F1, 2 classes (%) |", "|---|---|---|---:|---:|"]
    lines += [f"| {r['source']} | {r['model']} | {r['split']} | {cell(r, 'accuracy')} | {cell(r, 'macro_f1')} |"
              for _, r in tab.iterrows()]
    md = "\n".join(lines) + "\n"
    (config.TABLES_DIR / "literature_comparison.md").write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
