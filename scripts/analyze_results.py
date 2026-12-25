"""Aggregate cloud-run outputs into tables (mean ± std over seeds).

    python scripts/analyze_results.py [--runs-dir results/runs] [--out-dir results/tables]

Reads every <runs-dir>/<run>/metrics.json and writes:
  runs_all.csv         one row per run (val + test, overall/mono/poly)
  summary_test.csv     test metrics, mean and std over seeds per (model, task, split)
  summary_test.md      the same as a readable Markdown table (mean ± std)
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd  # noqa: E402

from elpv import config  # noqa: E402

BINARY_KEYS = ("accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc")
LEVEL_KEYS = ("macro_f1", "balanced_accuracy", "qwk", "mae_prob")
PARTS = ("overall", "mono", "poly")


def flatten(r: dict) -> dict:
    c = r["config"]
    row = {"run": r["run"], "model": c["model_name"], "task": c["task"], "split": c["split_name"],
           "seed": c["seed"], "best_stage": r["best_stage"], "best_epoch": r["best_epoch"],
           "dry_run": bool(c.get("max_samples")), "device": r.get("device"),
           "seconds_total": r.get("seconds_total")}
    for split in ("val", "test"):
        for part in PARTS:
            m = r[split].get(part, {})
            for k in BINARY_KEYS:
                row[f"{split}_{part}_{k}"] = m.get("binary", {}).get(k)
            for k in LEVEL_KEYS:
                row[f"{split}_{part}_{k}"] = m.get("levels", {}).get(k)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-dir", type=Path, default=config.RUNS_DIR)
    ap.add_argument("--out-dir", type=Path, default=config.TABLES_DIR)
    args = ap.parse_args()

    files = sorted(args.runs_dir.glob("*/metrics.json"))
    if not files:
        sys.exit(f"no metrics.json under {args.runs_dir}")
    runs = pd.DataFrame([flatten(json.loads(f.read_text())) for f in files])
    if runs["dry_run"].any():
        print(f"WARNING: {runs['dry_run'].sum()} dry-run (max_samples) runs found; never report these numbers.")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    runs.to_csv(args.out_dir / "runs_all.csv", index=False)

    test_cols = [c for c in runs.columns if c.startswith("test_") and runs[c].notna().any()]
    g = runs.groupby(["model", "task", "split"])
    summary = g[test_cols].agg(["mean", "std"]).round(4)
    summary.insert(0, ("n_seeds", ""), g.size())
    summary.to_csv(args.out_dir / "summary_test.csv")

    show = [f"test_{p}_{k}" for p in PARTS for k in ("f1", "roc_auc", "qwk") if f"test_{p}_{k}" in test_cols]
    lines = ["| model | task | split | seeds | " + " | ".join(c.removeprefix("test_") for c in show) + " |",
             "|" + "---|" * (4 + len(show))]
    for key, grp in g:
        cells = []
        for c in show:
            v = grp[c].dropna()
            cells.append("n/a" if v.empty else f"{v.mean():.3f} ± {v.std(ddof=1):.3f}" if len(v) > 1
                         else f"{v.mean():.3f}")
        lines.append(f"| {' | '.join(map(str, key))} | {len(grp)} | " + " | ".join(cells) + " |")
    md = "\n".join(lines) + "\n"
    (args.out_dir / "summary_test.md").write_text(md, encoding="utf-8")
    print(md)
    print(f"{len(runs)} runs -> {args.out_dir}")


if __name__ == "__main__":
    main()
