"""Generate the self-contained Kaggle/Colab notebooks from src/elpv and data/splits.

    python scripts/build_notebooks.py

Each notebook inlines the exact src/elpv modules it needs (written to disk with %%writefile) and the
committed splits (one character per cell, verified by SHA-256 and sizes), so it needs neither the
GitHub repo nor an uploaded Kaggle dataset. Never edit the .ipynb files by hand; rebuild them.

  02_baseline_resnet18.ipynb           protocol v1 (Phase 3 record; explicit v1 settings)
  03a_resnet18_v2.ipynb                protocol v2 + 224 vs 300 px ablation
  03b_efficientnet_b0_v2.ipynb         protocol v2
  03c_convnext_tiny_v2.ipynb           protocol v2
  04_gradcam.ipynb                     Grad-CAM (+ all-FP mono/poly panels) + Adebayo randomisation check
"""
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402

from elpv import config  # noqa: E402

SPLIT_CODES = {"train": "0", "val": "1", "test": "2"}
V2_MODELS = [("03a", "resnet18", True), ("03b", "efficientnet_b0", False), ("03c", "convnext_tiny", False)]


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)}


def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": text.strip("\n").splitlines(keepends=True)}


def encoded_splits(include_gcv: bool):
    out = {}
    for name, path in (("locked", config.SPLIT_CSV), ("grouped", config.GROUPED_SPLIT_CSV)):
        s = pd.read_csv(path)
        assert (s["cell_id"].to_numpy() == range(1, len(s) + 1)).all()
        enc = "".join(SPLIT_CODES[v] for v in s["split"])
        out[name] = {"codes": enc, "sha256": hashlib.sha256(enc.encode()).hexdigest(),
                     "sizes": s["split"].value_counts().reindex(["train", "val", "test"]).to_dict()}
    if include_gcv:
        s = pd.read_csv(config.GCV_CSV)
        assert (s["cell_id"].to_numpy() == range(1, len(s) + 1)).all()
        enc = "".join(str(f) for f in s["fold"])
        out["gcv"] = {"codes": enc, "sha256": hashlib.sha256(enc.encode()).hexdigest(),
                      "sizes": {str(k): int(v) for k, v in s["fold"].value_counts().sort_index().items()}}
    return out


def common_cells(pkg_files, include_gcv: bool, extra_pip: str = ""):
    """Environment, ELPV fetch, inlined package, data + split loading."""
    splits = encoded_splits(include_gcv)
    pip = f"""
for mod, pkg in {{"timm": "timm"{extra_pip}}}.items():
    if importlib.util.find_spec(mod) is None:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", pkg], check=True)"""
    cells = [
        md("## 2 · Environment"),
        code(f"""
import sys, subprocess, importlib.util
from pathlib import Path
IN_KAGGLE = Path("/kaggle/working").exists()
IN_COLAB = "google.colab" in sys.modules
WORK = Path("/kaggle/working") if IN_KAGGLE else Path(os.environ.get("ELPV_WORK", "/content" if IN_COLAB else ".")).resolve()
os.chdir(WORK){pip}
import torch, timm
print("work dir:", WORK, "| torch", torch.__version__, "| timm", timm.__version__)
print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "NONE (CPU). On Kaggle enable a GPU accelerator!")
"""),
        md("## 3 · Fetch ELPV (pinned commit)"),
        code(f"""
ELPV_URL = "{config.ELPV_REPO_URL}"
ELPV_COMMIT = "{config.ELPV_COMMIT}"
ELPV_DIR = Path(os.environ.get("ELPV_DIR", WORK / "elpv-dataset"))
if not (ELPV_DIR / "src/elpv_dataset/data/labels.csv").exists():
    subprocess.run(["git", "clone", "--quiet", ELPV_URL, str(ELPV_DIR)], check=True)
subprocess.run(["git", "-C", str(ELPV_DIR), "checkout", "--quiet", ELPV_COMMIT], check=True)
os.environ["ELPV_DIR"] = str(ELPV_DIR)
print("ELPV at", ELPV_DIR, "commit", ELPV_COMMIT[:7])
"""),
        md("## 4 · Project code (`src/elpv`, inlined verbatim)"),
        code('Path("elpv_pkg/elpv").mkdir(parents=True, exist_ok=True)'),
    ]
    for f in pkg_files:
        src = (ROOT / "src" / "elpv" / f).read_text(encoding="utf-8")
        cells.append(code(f"%%writefile elpv_pkg/elpv/{f}\n{src}"))
    mods = [f[:-3] for f in pkg_files if f != "__init__.py"]
    cells += [
        md("## 5 · Load data and committed splits"),
        code(f"""
import hashlib, importlib, json
sys.path.insert(0, str(Path("elpv_pkg").resolve()))
import {", ".join("elpv." + m for m in mods)}
for m in ({", ".join("elpv." + m for m in mods)},):
    importlib.reload(m)
from elpv import data, train

df = data.load_labels()
images = data.load_images(df)
assert (df["cell_id"].to_numpy() == range(1, len(df) + 1)).all() and images.shape == (2624, 300, 300)

SPLITS = {json.dumps(splits)}
CODES = {{"0": "train", "1": "val", "2": "test"}}

def _codes(name):
    s = SPLITS[name]
    assert hashlib.sha256(s["codes"].encode()).hexdigest() == s["sha256"], "split string corrupted"
    return s["codes"]

def split_frame(name, fold=None):
    \"\"\"locked/grouped: train/val/test from the committed CSV. gcv: fold k = test, other folds = train.\"\"\"
    if name == "gcv":
        f = [int(c) for c in _codes("gcv")]
        out = df.assign(split=["test" if x == fold else "train" for x in f])
        assert (out["split"] == "test").sum() == SPLITS["gcv"]["sizes"][str(fold)], "fold size mismatch"
        return out
    out = df.assign(split=[CODES[c] for c in _codes(name)])
    assert out["split"].value_counts().to_dict() == SPLITS[name]["sizes"], "split sizes mismatch"
    return out

for name in SPLITS:
    if name != "gcv":
        print(name, split_frame(name)["split"].value_counts().to_dict())
if "gcv" in SPLITS:
    print("gcv fold sizes", SPLITS["gcv"]["sizes"])
"""),
    ]
    return cells


def zip_cells(zip_name, roots, back_md):
    return [
        md("## Zip results for download"),
        code(f"""
import zipfile
zip_path = WORK / "{zip_name}"
with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
    for root in {roots!r}:
        for f in sorted((WORK / root).rglob("*")):
            if f.is_file() and "checkpoints" not in f.parts:
                z.write(f, f.relative_to(WORK))
with zipfile.ZipFile(zip_path) as z:
    names = z.namelist()
print(zip_path, f"{{zip_path.stat().st_size / 1e6:.2f}} MB,", len(names), "files")
print("\\n".join(sorted({{"/".join(n.split("/")[:2]) for n in names}})))
"""),
        md(back_md),
    ]


def nb(cells):
    for i, c in enumerate(cells):
        c["id"] = f"cell-{i:02d}"
    return {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python",
                                                        "name": "python3"},
                                         "language_info": {"name": "python"}, "accelerator": "GPU"},
            "nbformat": 4, "nbformat_minor": 5}


KAGGLE_HOWTO = ("**Kaggle:** Settings → Accelerator **GPU T4** (or P100), **Internet ON**. "
                "Then *Save Version → Save & Run All (Commit)*.")


# ----------------------------------------------------------------------------------------------- 02 (v1)
def baseline_v1_notebook():
    model_name, zip_name = "resnet18", "elpv_resnet18_runs.zip"
    cells = [md(f"""
# 02 · ResNet18 baseline (protocol v1): EL solar-cell defect detection (ELPV)
**EE 357 · Group 31 · KNUST.** Phase 3 record. Self-contained: fetches ELPV, loads the committed splits, trains, zips results.

| Split | Tasks | Seeds |
|---|---|---|
| `locked`: random stratified 70/15/15 | T1 binary, T2 4-class, T3 ordinal/regression | 42, 43, 44 |
| `grouped`: whole inferred modules per split | T1 binary only | 42, 43, 44 |

Protocol v1: 224 px, best epoch chosen on val F1 (T1) or QWK (T2/T3), patience 6, ≤ 25 Stage-2 epochs.

{KAGGLE_HOWTO}
**Output:** `/kaggle/working/{zip_name}`. Extract it into the repo's `results/` folder → `results/runs/<run_name>/`.

*Generated by `scripts/build_notebooks.py`. Do not edit by hand.*
"""),
        md("## 1 · Settings"),
        code(f"""
import os
MODEL_NAME = "{model_name}"
SEEDS = [42, 43, 44]
RUNS = ([(task, "locked", s) for task in ("t1", "t2", "t3") for s in SEEDS]
        + [("t1", "grouped", s) for s in SEEDS])
TRAIN_KW = dict(protocol="v1", img_size=224, batch_size=64, stage1_epochs=5, stage2_epochs=25, patience=6,
                selection="metric", fit_cutpoints=False, lr_stage1=1e-3, lr_stage2=1e-4, weight_decay=1e-4,
                num_workers=2)
SAVE_CHECKPOINTS = False

DRY_RUN = os.environ.get("ELPV_DRY_RUN") == "1"   # CPU smoke test; never use dry-run numbers
if DRY_RUN:
    RUNS = [("t1", "locked", 42), ("t2", "locked", 42), ("t3", "locked", 42), ("t1", "grouped", 42)]
    TRAIN_KW.update(stage1_epochs=1, stage2_epochs=2, batch_size=16, num_workers=0, max_samples=48)
print(len(RUNS), "runs; dry run:", DRY_RUN)
"""),
    ]
    cells += common_cells(["__init__.py", "config.py", "data.py", "metrics.py", "train.py"], include_gcv=False)
    cells += [
        md("## 6 · Train all runs\nFinished runs are skipped on re-run (resume-safe)."),
        code("""
import traceback
OUT = WORK / "runs"
failures = []
for task, split, seed in RUNS:
    cfg = train.TrainConfig(model_name=MODEL_NAME, task=task, split_name=split, seed=seed,
                            save_checkpoint=SAVE_CHECKPOINTS, **TRAIN_KW)
    if (OUT / cfg.run_name / "metrics.json").exists():
        print("skip (done):", cfg.run_name)
        continue
    try:
        r = train.run_experiment(cfg, images, split_frame(split), OUT)
        b = r["test"]["overall"]["binary"]
        print(f"DONE {cfg.run_name}: best stage {r['best_stage']} ep {r['best_epoch']} | "
              f"test F1 {b['f1']} AUC {b['roc_auc']} | {r['seconds_total']} s")
    except Exception:
        traceback.print_exc()
        failures.append(cfg.run_name)
print("failures:", failures or "none")
"""),
    ]
    cells += zip_cells(zip_name, ["runs"], f"""
## What to bring back
1. Download **`{zip_name}`** (Kaggle: *Output* tab of the saved version).
2. Extract it **into the repo's `results/` folder** (the zip starts with `runs/`). PowerShell:
   `Expand-Archive {zip_name} -DestinationPath results -Force`
3. Locally: `python -I scripts/validate_runs.py` then `python -I scripts/analyze_results.py`.
""")
    return nb(cells)


# ----------------------------------------------------------------------------------------------- 03 (v2)
def v2_notebook(prefix, model_name, ablation):
    zip_name = f"elpv_{model_name}_v2_runs.zip"
    n_locked = 9 + (3 if ablation else 0)
    abl_row = "| `locked`, **224 px ablation** | T1 | 42, 43, 44 | 3 |\n" if ablation else ""
    cells = [md(f"""
# {prefix} · {model_name} (protocol v2): EL solar-cell defect detection (ELPV)
**EE 357 · Group 31 · KNUST · Phase 4.** Self-contained: fetches ELPV, loads the committed splits, trains, zips results.
Each architecture has its own notebook, so teammates can run them in parallel on separate Kaggle accounts.

| Evaluation | Tasks | Seeds | Runs |
|---|---|---|---|
| `locked`: random stratified 70/15/15, 300 px | T1, T2, T3 | 42, 43, 44 | 9 |
{abl_row}| `gcv`: 6-fold grouped CV over 36 leakage groups, 300 px | T1, T3 | 42 | 12 |

**Protocol v2.** Native 300 px input. Best epoch and early stopping on **val loss** (patience 8, ≤ 30 Stage-2 epochs).
T3 level cut-points are fitted on val (raw and fitted both reported).
Grouped CV has no val set, so each fold trains a **fixed** number of Stage-2 epochs and uses fixed T3 cut-points.
Both come from this notebook's own locked runs (median over seeds), computed in section 7.

{KAGGLE_HOWTO}
**Output:** `/kaggle/working/{zip_name}`. Extract it into the repo's `results/` folder.

*Generated by `scripts/build_notebooks.py`. Do not edit by hand.*
"""),
        md("## 1 · Settings"),
        code(f"""
import os
MODEL_NAME = "{model_name}"
SEEDS = [42, 43, 44]
LOCKED_RUNS = [(task, s, 300) for task in ("t1", "t2", "t3") for s in SEEDS]
LOCKED_RUNS += {"[('t1', s, 224) for s in SEEDS]  # resolution ablation" if ablation else "[]"}
GCV_TASKS, GCV_FOLDS, GCV_SEED = ("t1", "t3"), list(range(6)), 42
TRAIN_KW = dict(protocol="v2", batch_size=32, stage1_epochs=5, stage2_epochs=30, patience=8, selection="val_loss",
                lr_stage1=1e-3, lr_stage2=1e-4, weight_decay=1e-4, num_workers=2)
SAVE_CHECKPOINTS = False   # Grad-CAM (notebook 04) retrains its own model with a checkpoint

DRY_RUN = os.environ.get("ELPV_DRY_RUN") == "1"   # CPU smoke test; never use dry-run numbers
if DRY_RUN:
    LOCKED_RUNS = [("t1", 42, 300), ("t2", 42, 300), ("t3", 42, 300)] + {"[('t1', 42, 224)]" if ablation else "[]"}
    GCV_FOLDS = [0, 1]
    TRAIN_KW.update(stage1_epochs=1, stage2_epochs=2, patience=1, batch_size=16, num_workers=0, max_samples=48)
print(len(LOCKED_RUNS), "locked runs +", len(GCV_TASKS) * len(GCV_FOLDS), "grouped-CV runs; dry run:", DRY_RUN)
"""),
    ]
    cells += common_cells(["__init__.py", "config.py", "data.py", "metrics.py", "train.py"], include_gcv=True)
    cells += [
        md("## 6 · Locked-split runs (T1, T2, T3 × 3 seeds)\nFinished runs are skipped on re-run (resume-safe)."),
        code("""
import traceback
OUT = WORK / "runs"
failures = []

def run(cfg, frame):
    if (OUT / cfg.run_name / "metrics.json").exists():
        print("skip (done):", cfg.run_name)
        return json.loads((OUT / cfg.run_name / "metrics.json").read_text())
    try:
        r = train.run_experiment(cfg, images, frame, OUT)
        b = r["test"]["overall"]["binary"]
        print(f"DONE {cfg.run_name}: best stage {r['best_stage']} ep {r['best_epoch']} | "
              f"test F1 {b['f1']} AUC {b['roc_auc']} | {r['seconds_total']} s")
        return r
    except Exception:
        traceback.print_exc()
        failures.append(cfg.run_name)

locked = split_frame("locked")
for task, seed, img in LOCKED_RUNS:
    run(train.TrainConfig(model_name=MODEL_NAME, task=task, split_name="locked", seed=seed, img_size=img,
                          save_checkpoint=SAVE_CHECKPOINTS, **TRAIN_KW), locked)
print("failures:", failures or "none")
"""),
        md("## 7 · Grouped-CV settings from the locked 300 px runs (no test data used)\n"
           "Fixed Stage-2 epochs = median best Stage-2 epoch over seeds (0 if the best epoch was in Stage 1). "
           "T3 cut-points = element-wise median of the val-fitted cut-points."),
        code("""
import numpy as np
GCV_SETTINGS = {}
for task in GCV_TASKS:
    rs = []
    for t, seed, img in LOCKED_RUNS:
        if t == task and img == 300:
            name = train.TrainConfig(model_name=MODEL_NAME, task=task, split_name="locked", seed=seed, img_size=300,
                                     **TRAIN_KW).run_name
            rs.append(json.loads((OUT / name / "metrics.json").read_text()))
    assert rs, f"no locked {task} runs to derive grouped-CV settings"
    s2 = [r["best_epoch"] if r["best_stage"] == 2 else 0 for r in rs]
    st = {"stage2_epochs": int(np.median(s2)), "from_best_stage2_epochs": s2}
    if task == "t3":
        cps = np.array([r["t3_cutpoints"]["cutpoints"] for r in rs])
        st["cutpoints"] = np.sort(np.median(cps, axis=0)).round(6).tolist()
        st["from_cutpoints"] = cps.tolist()
    GCV_SETTINGS[task] = st
(OUT / f"{MODEL_NAME}_gcv_settings_v2.json").write_text(json.dumps(GCV_SETTINGS, indent=2))
print(json.dumps(GCV_SETTINGS, indent=2))
"""),
        md("## 8 · Grouped 6-fold CV (T1, T3; seed 42; fixed epochs; out-of-fold predictions for all cells)"),
        code("""
for task in GCV_TASKS:
    st = GCV_SETTINGS[task]
    kw = {**TRAIN_KW, "stage2_epochs": st["stage2_epochs"]}
    for fold in GCV_FOLDS:
        run(train.TrainConfig(model_name=MODEL_NAME, task=task, split_name="gcv", fold=fold, seed=GCV_SEED,
                              img_size=300, fixed_epochs=True, fit_cutpoints=False, cutpoints=st.get("cutpoints"),
                              save_checkpoint=False, **kw), split_frame("gcv", fold))
print("failures:", failures or "none")
"""),
        md("## 9 · Quick summary\nLocked: test mean ± std over seeds. Grouped CV: metrics on the pooled out-of-fold predictions.\n"
           "The authoritative analysis runs locally (`validate_runs.py`, `analyze_results.py`)."),
        code("""
import pandas as pd
from elpv import metrics as M
rows, oof = [], {}
for p in sorted(OUT.glob("*/metrics.json")):
    r = json.loads(p.read_text()); c = r["config"]
    if c["model_name"] != MODEL_NAME or c.get("protocol") != "v2":
        continue
    if c["split_name"] == "gcv":
        pr = pd.read_csv(p.parent / "predictions.csv")
        oof.setdefault(c["task"], []).append(pr[pr["split"] == "test"])
        continue
    row = {"task": c["task"], "img": c["img_size"], "seed": c["seed"]}
    for part in ("overall", "mono", "poly"):
        row[f"f1_{part}"] = r["test"][part]["binary"]["f1"]
        row[f"auc_{part}"] = r["test"][part]["binary"]["roc_auc"]
        for key in ("levels", "levels_fitted"):
            if key in r["test"][part]:
                row[f"qwk{'_fit' if key.endswith('fitted') else ''}_{part}"] = r["test"][part][key]["qwk"]
    rows.append(row)
if rows:
    print(pd.DataFrame(rows).drop(columns="seed").groupby(["task", "img"]).agg(["mean", "std"]).round(4).T.to_string())
for task, frames in oof.items():
    pooled = pd.concat(frames)
    ev = M.evaluate(pooled, task)
    print(f"\\ngrouped CV {task}: {len(frames)} folds, {len(pooled)} OOF cells")
    for part, m in ev.items():
        extra = f" QWK(fitted) {m['levels_fitted']['qwk']}" if "levels_fitted" in m else ""
        print(f"  {part:7s} F1 {m['binary']['f1']}  AUC {m['binary']['roc_auc']}{extra}")
"""),
    ]
    cells += zip_cells(zip_name, ["runs"], f"""
## What to bring back
1. Download **`{zip_name}`** (Kaggle: *Output* tab of the saved version).
2. Extract it **into the repo's `results/` folder** (the zip starts with `runs/`). PowerShell:
   `Expand-Archive {zip_name} -DestinationPath results -Force`
   You should get {n_locked} locked + 12 grouped-CV run folders named `{model_name}-<px>_<task>_<split>_seed<k>_v2`,
   plus `results/runs/{model_name}_gcv_settings_v2.json`.
3. Tell the project lead / run locally: `python -I scripts/validate_runs.py` then `python -I scripts/analyze_results.py`.
""")
    return nb(cells)


# ----------------------------------------------------------------------------------------------- 04 Grad-CAM
def gradcam_notebook():
    zip_name = "elpv_gradcam_<model>.zip"
    cells = [md(f"""
# 04 · Grad-CAM explanations + randomisation sanity check (ELPV)
**EE 357 · Group 31 · KNUST · Phase 4.**
1. Retrains the chosen model (locked split, seed 42, protocol v2, 300 px) and keeps its checkpoint.
2. Computes Grad-CAM on test cells: most confident **true positives**, highest-scoring **false positives** and
   lowest-scoring **false negatives**, each for mono and poly; plus dedicated panels showing **every mono and every
   poly false positive** (up to `N_FP_MAX` each), with the FP count printed on the figure.
3. Runs the **cascading model-parameter randomisation** check (Adebayo et al., *Sanity Checks for Saliency Maps*,
   NeurIPS 2018). Layers are re-initialised top-down; faithful maps should decorrelate (Spearman ρ → 0).

`MODEL_NAME` / `TASK` in section 1 are preset to the architecture chosen on **validation** results (ConvNeXt-Tiny, T1).

{KAGGLE_HOWTO}
**Output:** `/kaggle/working/{zip_name}`. Extract it into the repo's `results/` folder → `results/gradcam/<model>/`.

*Generated by `scripts/build_notebooks.py`. Do not edit by hand.*
"""),
        md("## 1 · Settings"),
        code("""
import os
MODEL_NAME = "convnext_tiny"   # chosen on validation T1 (reports/phase4_architectures_v2.md)
TASK = "t1"               # single-output task: t1 (binary logit) or t3 (ordinal regression output)
SEED, IMG_SIZE, N_PER = 42, 300, 6
N_FP_MAX = 24             # dedicated FP panels: every mono / poly false positive, up to this many per type
N_SANITY = 12             # cells used for the randomisation check
TRAIN_KW = dict(protocol="v2", batch_size=32, stage1_epochs=5, stage2_epochs=30, patience=8, selection="val_loss",
                lr_stage1=1e-3, lr_stage2=1e-4, weight_decay=1e-4, num_workers=2)

DRY_RUN = os.environ.get("ELPV_DRY_RUN") == "1"   # CPU smoke test; never use dry-run outputs
if DRY_RUN:
    TRAIN_KW.update(stage1_epochs=1, stage2_epochs=1, patience=1, batch_size=16, num_workers=0, max_samples=96)
    N_PER, N_SANITY, N_FP_MAX = 2, 4, 6
assert TASK in ("t1", "t3"), "Grad-CAM here targets a single model output (T1 or T3)"
print(MODEL_NAME, TASK, "dry run:", DRY_RUN)
"""),
    ]
    cells += common_cells(["__init__.py", "config.py", "data.py", "metrics.py", "train.py", "plots.py", "explain.py"],
                          include_gcv=False, extra_pip=', "pytorch_grad_cam": "grad-cam"')
    cells += [
        md("## 6 · Train (or reuse) the model with a checkpoint"),
        code("""
from elpv import explain, plots
GC_DIR = WORK / "gradcam" / MODEL_NAME
cfg = train.TrainConfig(model_name=MODEL_NAME, task=TASK, split_name="locked", seed=SEED, img_size=IMG_SIZE,
                        save_checkpoint=True, **TRAIN_KW)
run_dir = GC_DIR / "run" / cfg.run_name
ckpt = run_dir / "checkpoints" / "best.pt"
if not ckpt.exists():
    r = train.run_experiment(cfg, images, split_frame("locked"), GC_DIR / "run")
else:
    r = json.loads((run_dir / "metrics.json").read_text())
b = r["test"]["overall"]["binary"]
print(cfg.run_name, "| test F1", b["f1"], "AUC", b["roc_auc"])
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = train.build_model(MODEL_NAME, TASK, pretrained=False)
model.load_state_dict(torch.load(ckpt, map_location="cpu"))
model.eval()
"""),
        md("""
## 6b · Export the checkpoint for the live demo
Copies `best.pt` to the top of the output folder (`/kaggle/working/<model>_<task>_seed<k>.pt`) so it can be downloaded
from the *Output* tab. Place it in the repo as `models/convnext_tiny_t1_seed42.pt` (gitignored).
"""),
        code("""
import shutil
demo_ckpt = WORK / f"{MODEL_NAME}_{TASK}_seed{SEED}.pt"
shutil.copy2(ckpt, demo_ckpt)
print(demo_ckpt, f"{demo_ckpt.stat().st_size / 1e6:.1f} MB")
"""),
        md("## 7 · Select TP / FP / FN cells (test set) and compute Grad-CAM"),
        code("""
import numpy as np, pandas as pd
pred = pd.read_csv(run_dir / "predictions.csv")
test = pred[pred["split"] == "test"].merge(df[["cell_id"]].reset_index().rename(columns={"index": "idx"}), on="cell_id")
sel = explain.select_cells(test, n_per=N_PER)
print(sel.groupby(["category", "type"]).size().unstack(fill_value=0))
x = explain.input_batch(images, sel, TASK, IMG_SIZE)
cams = explain.gradcam(model, MODEL_NAME, x, device)
sel["cam_row"] = np.arange(len(sel))
GC_DIR.mkdir(parents=True, exist_ok=True)
sel.drop(columns=["cam_row"]).to_csv(GC_DIR / "selected_cells.csv", index=False)
np.savez_compressed(GC_DIR / "cams.npz", cell_id=sel["cell_id"].to_numpy(), category=sel["category"].to_numpy(),
                    cam=cams.astype(np.float16))
print("cams", cams.shape)
"""),
        md("## 8 · Figures: TP / FP / FN grids (mono vs poly)"),
        code("""
plots.apply_style()
FIG = GC_DIR / "figures"
names = {"TP": "true positives (most confident)", "FP": "false positives (highest score)",
         "FN": "false negatives (lowest score)"}
for cat in ("TP", "FP", "FN"):
    fig = explain.plot_category_grid(images, sel, cams, cat,
                                     f"Grad-CAM, {MODEL_NAME} {TASK.upper()}: {names[cat]}, test set")
    print(plots.save(fig, f"gradcam_{MODEL_NAME}_{cat}", FIG))
"""),
        md("""
## 8b · Dedicated false-positive panels: every mono and every poly FP
Under grouped CV, mono false alarms are the weak spot (Phase 4 reports), so all false positives of each type are
shown, not just the top `N_PER`. On the locked test split these counts are small; the count is printed on each
figure and saved to `fp_counts.csv`, and must be quoted as a limitation.
"""),
        code("""
fp_parts = [explain.false_positives(test, t, max_n=N_FP_MAX) for t in ("mono", "poly")]
fp_counts = pd.DataFrame([c for _, c in fp_parts])
fp_counts.to_csv(GC_DIR / "fp_counts.csv", index=False)
print(fp_counts.to_string(index=False))
fp_sel = pd.concat([rows for rows, _ in fp_parts], ignore_index=True)
fp_sel["cam_row"] = np.arange(len(fp_sel))
fp_cams = (explain.gradcam(model, MODEL_NAME, explain.input_batch(images, fp_sel, TASK, IMG_SIZE), device)
           if len(fp_sel) else np.zeros((0, IMG_SIZE, IMG_SIZE)))
fp_sel.drop(columns=["cam_row"]).to_csv(GC_DIR / "fp_cells.csv", index=False)
np.savez_compressed(GC_DIR / "cams_fp.npz", cell_id=fp_sel["cell_id"].to_numpy(),
                    category=fp_sel["category"].to_numpy(), cam=fp_cams.astype(np.float16))
for (rows, counts), t in zip(fp_parts, ("mono", "poly")):
    rows = rows.merge(fp_sel[["cell_id", "cam_row"]], on="cell_id")
    fig = explain.plot_fp_panel(images, rows, fp_cams, counts,
                                f"Grad-CAM, {MODEL_NAME} {TASK.upper()}: all {t} false positives, test set")
    print(plots.save(fig, f"gradcam_{MODEL_NAME}_FP_{t}_all", FIG))
"""),
        md("## 9 · Sanity check: cascading model-parameter randomisation (Adebayo et al., 2018)"),
        code("""
san_cells = (sel.sort_values(["rank", "category", "type"]).head(N_SANITY)).reset_index(drop=True)
xs = explain.input_batch(images, san_cells, TASK, IMG_SIZE)
summary, maps = explain.cascading_randomization(model, MODEL_NAME, xs, device, seed=SEED)
summary.to_csv(GC_DIR / "sanity_cascading_randomization.csv", index=False)
(GC_DIR / "sanity_cascading_randomization.json").write_text(json.dumps({
    "model": MODEL_NAME, "task": TASK, "cells": san_cells["cell_id"].tolist(),
    "summary": summary.to_dict(orient="records")}, indent=2))
print(summary.round(3).to_string(index=False))
fig = explain.plot_sanity(images, san_cells, maps, summary,
                          f"Grad-CAM sanity check, {MODEL_NAME} {TASK.upper()}: maps under cumulative re-initialisation")
print(plots.save(fig, f"gradcam_{MODEL_NAME}_sanity", FIG))
"""),
    ]
    cells += [
        md("## Zip results for download"),
        code("""
import zipfile
zip_path = WORK / f"elpv_gradcam_{MODEL_NAME}.zip"
with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
    for f in sorted(GC_DIR.rglob("*")):
        if f.is_file() and "checkpoints" not in f.parts:
            z.write(f, f.relative_to(WORK))          # stored as gradcam/<model>/...
print(zip_path, f"{zip_path.stat().st_size / 1e6:.2f} MB")
"""),
        md("""
## What to bring back
1. Download **`elpv_gradcam_<model>.zip`** (Kaggle: *Output* tab of the saved version).
2. Extract it **into the repo's `results/` folder** → `results/gradcam/<model>/`, containing `figures/`, `cams.npz`,
   `selected_cells.csv`, `fp_cells.csv`, `fp_counts.csv`, `cams_fp.npz`,
   `sanity_cascading_randomization.{csv,json}` and `run/<run_name>/` (metrics, predictions).
   PowerShell: `Expand-Archive elpv_gradcam_<model>.zip -DestinationPath results -Force`
"""),
    ]
    return nb(cells)


def write(name, notebook):
    path = ROOT / "notebooks" / name
    path.write_text(json.dumps(notebook, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print("wrote", path.relative_to(ROOT), f"({len(notebook['cells'])} cells)")


def main():
    (ROOT / "notebooks").mkdir(exist_ok=True)
    write("02_baseline_resnet18.ipynb", baseline_v1_notebook())
    for prefix, model_name, ablation in V2_MODELS:
        write(f"{prefix}_{model_name}_v2.ipynb", v2_notebook(prefix, model_name, ablation))
    write("04_gradcam.ipynb", gradcam_notebook())


if __name__ == "__main__":
    main()
