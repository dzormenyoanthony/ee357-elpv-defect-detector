"""Aggregate cloud-run outputs into tables.

    python scripts/analyze_results.py [--runs-dir results/runs] [--out-dir results/tables]

Reads every <runs-dir>/<run>/metrics.json (config, timing) and recomputes val/test metrics from
predictions.csv, then writes:
  runs_all.csv        one row per run (val + test, overall/mono/poly; v1 and v2; CV folds included)
  summary_test.csv    locked/grouped splits: test metrics, mean and std over seeds per
                      (protocol, model, img_size, task, split)
  summary_test.md     the same as a readable Markdown table (mean ± std)
  summary_val.csv/.md the same on VALIDATION metrics: the only basis for choosing an architecture
  summary_gcv.csv     grouped CV: metrics on POOLED out-of-fold predictions (all cells), plus per-fold mean/std
  summary_gcv.md      readable version
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd  # noqa: E402

from elpv import config, metrics  # noqa: E402

BINARY_KEYS = ("accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc")
LEVEL_KEYS = ("macro_f1", "balanced_accuracy", "qwk", "mae_prob")
PARTS = ("overall", "mono", "poly")
KEYS = ["protocol", "model", "img_size", "task", "split"]


def flatten_eval(ev: dict, prefix: str) -> dict:
    row = {}
    for part in PARTS:
        m = ev.get(part, {})
        for k in BINARY_KEYS:
            row[f"{prefix}_{part}_{k}"] = m.get("binary", {}).get(k)
        for k in LEVEL_KEYS:
            row[f"{prefix}_{part}_{k}"] = m.get("levels", {}).get(k)
            row[f"{prefix}_{part}_fit_{k}"] = m.get("levels_fitted", {}).get(k)
    return row


def flatten(r: dict, preds: pd.DataFrame) -> dict:
    """One runs_all row. val/test metrics are recomputed from predictions.csv (the committed record), which
    equals metrics.json except ROC/PR-AUC of runs with tied 6-dp scores (see validate_runs.RANK_KEYS)."""
    c = r["config"]
    row = {"run": r["run"], "protocol": c.get("protocol", "v1"), "model": c["model_name"],
           "img_size": c["img_size"], "task": c["task"], "split": c["split_name"], "seed": c["seed"],
           "fold": c.get("fold"), "best_stage": r["best_stage"], "best_epoch": r["best_epoch"],
           "dry_run": bool(c.get("max_samples")), "device": r.get("device"), "seconds_total": r.get("seconds_total"),
           "t3_cutpoints": (r.get("t3_cutpoints") or {}).get("cutpoints")}
    for part in ("val", "test"):
        row.update(flatten_eval(metrics.evaluate(preds[preds["split"] == part], c["task"]), part))
    return row


def fmt(v):
    v = v.dropna()
    if v.empty:
        return "n/a"
    return f"{v.mean():.3f} ± {v.std(ddof=1):.3f}" if len(v) > 1 else f"{v.mean():.3f}"


def md_table(df, group_keys, cols, count_label):
    head = group_keys + [count_label] + [c.removeprefix("test_").removeprefix("val_") for c in cols]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for key, grp in df.groupby(group_keys, dropna=False):
        cells = [fmt(grp[c]) if c in grp else "n/a" for c in cols]
        lines.append("| " + " | ".join(map(str, key)) + f" | {len(grp)} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-dir", type=Path, default=config.RUNS_DIR)
    ap.add_argument("--out-dir", type=Path, default=config.TABLES_DIR)
    args = ap.parse_args()

    files = sorted(args.runs_dir.glob("*/metrics.json"))
    if not files:
        sys.exit(f"no metrics.json under {args.runs_dir}")
    runs = pd.DataFrame([flatten(json.loads(f.read_text()), pd.read_csv(f.parent / "predictions.csv"))
                         for f in files])
    if runs["dry_run"].any():
        print(f"WARNING: {runs['dry_run'].sum()} dry-run (max_samples) runs found; never report these numbers.")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    runs.to_csv(args.out_dir / "runs_all.csv", index=False)

    # --- locked / grouped: mean ± std over seeds
    seeded = runs[runs["split"] != "gcv"]
    test_cols = [c for c in seeded.columns if c.startswith("test_") and seeded[c].notna().any()]
    g = seeded.groupby(KEYS)
    summary = g[test_cols].agg(["mean", "std"]).round(4)
    summary.insert(0, ("n_seeds", ""), g.size())
    summary.to_csv(args.out_dir / "summary_test.csv")
    show = [f"test_{p}_{k}" for p in PARTS for k in ("f1", "roc_auc", "qwk", "fit_qwk") if f"test_{p}_{k}" in test_cols]
    md = md_table(seeded, KEYS, show, "seeds")
    (args.out_dir / "summary_test.md").write_text(md, encoding="utf-8")
    print(md)

    # --- validation metrics (model selection uses these, never test)
    val_cols = [c for c in seeded.columns if c.startswith("val_") and seeded[c].notna().any()]
    vsum = g[val_cols].agg(["mean", "std"]).round(4)
    vsum.insert(0, ("n_seeds", ""), g.size())
    vsum.to_csv(args.out_dir / "summary_val.csv")
    vshow = [f"val_{p}_{k}" for p in PARTS for k in ("f1", "roc_auc", "pr_auc", "fit_qwk")
             if f"val_{p}_{k}" in val_cols]
    vmd = md_table(seeded, KEYS, vshow, "seeds")
    (args.out_dir / "summary_val.md").write_text(vmd, encoding="utf-8")

    # --- grouped CV: pooled out-of-fold predictions
    cv = runs[runs["split"] == "gcv"]
    if len(cv):
        rows = []
        for key, grp in cv.groupby(KEYS):
            task = key[3]
            preds = pd.concat([pd.read_csv(args.runs_dir / r / "predictions.csv") for r in grp["run"]])
            preds = preds[preds["split"] == "test"]
            row = dict(zip(KEYS, key), n_folds=len(grp), n_oof_cells=len(preds),
                       folds=",".join(str(int(f)) for f in sorted(grp["fold"])))
            row.update(flatten_eval(metrics.evaluate(preds, task), "oof"))
            for c in ("test_overall_f1", "test_overall_roc_auc"):
                row[f"fold_mean_{c.removeprefix('test_')}"] = round(grp[c].mean(), 4)
                row[f"fold_std_{c.removeprefix('test_')}"] = round(grp[c].std(ddof=1), 4) if len(grp) > 1 else None
            rows.append(row)
        gcv = pd.DataFrame(rows).dropna(axis=1, how="all")
        gcv.to_csv(args.out_dir / "summary_gcv.csv", index=False)
        cols = [c for c in [f"oof_{p}_{k}" for p in PARTS for k in ("f1", "roc_auc", "pr_auc", "fit_qwk")]
                if c in gcv]
        lines = ["| " + " | ".join(KEYS + ["folds", "OOF cells"] + cols) + " |",
                 "|" + "---|" * (len(KEYS) + 2 + len(cols))]
        for _, r in gcv.iterrows():
            lines.append("| " + " | ".join(str(r[k]) for k in KEYS) + f" | {r['n_folds']} | {r['n_oof_cells']} | "
                         + " | ".join("n/a" if pd.isna(r[c]) else f"{r[c]:.3f}" for c in cols) + " |")
        md = "\n".join(lines) + "\n"
        (args.out_dir / "summary_gcv.md").write_text(md, encoding="utf-8")
        print(md)
    print(f"{len(runs)} runs -> {args.out_dir}")


if __name__ == "__main__":
    main()
