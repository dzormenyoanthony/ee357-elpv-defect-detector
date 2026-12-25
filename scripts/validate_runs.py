"""Integrity check for cloud-run outputs before analysis.

    python scripts/validate_runs.py [--runs-dir results/runs]

For every run folder: required files present; config matches folder name; not a dry run;
val/test predictions match the committed split CSV cell-for-cell (and labels match ELPV);
metrics.json is reproduced exactly by recomputing from predictions.csv. Exit code 1 on any failure.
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
SPLIT_FILES = {"locked": config.SPLIT_CSV, "grouped": config.GROUPED_SPLIT_CSV}


def check_run(d: Path, splits: dict) -> list:
    errs = [f"missing {f}" for f in REQUIRED if not (d / f).exists()]
    if errs:
        return errs
    cfg = json.loads((d / "config.json").read_text())
    r = json.loads((d / "metrics.json").read_text())
    name = f"{cfg['model_name']}_{cfg['task']}_{cfg['split_name']}_seed{cfg['seed']}"
    if name != d.name:
        errs.append(f"config run name {name} != folder")
    if r["config"] != cfg:
        errs.append("metrics.json config differs from config.json")
    if cfg.get("max_samples"):
        errs.append("DRY RUN (max_samples set)")
    s = splits[cfg["split_name"]]
    expected = {k: int(v) for k, v in s["split"].value_counts().items()}
    if r["n_cells"] != expected:
        errs.append(f"n_cells {r['n_cells']} != {expected}")

    p = pd.read_csv(d / "predictions.csv")
    for part in ("val", "test"):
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
        rec = metrics.evaluate(p[p["split"] == part], cfg["task"])
        if json.loads(json.dumps(rec)) != r[part]:
            errs.append(f"{part} metrics not reproducible from predictions.csv")

    h = pd.read_csv(d / "history.csv")
    if not ((h["stage"] == 1).sum() == cfg["stage1_epochs"] and (h["stage"] == 2).sum() >= 1):
        errs.append("history stage/epoch counts unexpected")
    return errs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-dir", type=Path, default=config.RUNS_DIR)
    args = ap.parse_args()
    splits = {k: pd.read_csv(v) for k, v in SPLIT_FILES.items()}
    dirs = sorted(d for d in args.runs_dir.iterdir() if d.is_dir())
    bad = 0
    for d in dirs:
        errs = check_run(d, splits)
        r = json.loads((d / "metrics.json").read_text()) if (d / "metrics.json").exists() else {}
        info = (f"device={r.get('device')} best=stage{r.get('best_stage')}/ep{r.get('best_epoch')} "
                f"{r.get('seconds_total')}s") if r else ""
        print(f"{'OK  ' if not errs else 'FAIL'} {d.name:32s} {info}")
        for e in errs:
            print(f"     - {e}")
        bad += bool(errs)
    print(f"\n{len(dirs) - bad}/{len(dirs)} runs valid")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
