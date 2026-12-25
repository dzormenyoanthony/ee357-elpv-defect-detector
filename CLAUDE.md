# CLAUDE.md: EE 357 Group 31 (KNUST, Kumasi)

**Project:** Automated defect detection in solar PV cells from electroluminescence (EL) images.
**Team:** 11 members. Everything must be modular, reproducible and runnable by any teammate.

## Hard rules

1. **No fabricated numbers, citations or dataset stats.** Every number in a report, slide or README
   must trace to a file under `results/` produced by committed code, or to a quoted source.
2. **Terminology:** ELPV `prob` values are **defect-confidence levels** (0, 1/3, 2/3, 1), i.e. annotator
   confidence that a defect exists. Never call them "severity".
3. **Test set is touched once per final model.** Model selection and tuning use `val` only.
4. **Gated phases.** Stop at each phase gate, summarise, and wait for the project lead's sign-off.
5. **GPU work runs in the cloud** (Kaggle primary, Colab compatible). Local = EDA, splits, metric
   analysis, figures, docs. CPU torch is installed locally **only** for notebook smoke tests (`requirements-dev.txt`).
6. Downloaded data is untrusted: it lives only in `data/raw/` (gitignored); run scripts with `python -I`.

## Locked decisions (Phase 1 sign-off, 2026-12-25)

| # | Decision |
|---|---|
| D1 | Dataset: **ELPV only** for Phases 2–5 (pinned commit in `src/elpv/config.py`). BenchmarkELimages is an optional stretch after Phase 4 and is **never merged into ELPV training**. |
| D2 | Tasks: **T1 binary** (defective iff prob ≥ 0.5) = headline. **T2 4-class** (softmax CE) vs **T3 ordinal/regression** (sigmoid + MSE, thresholded back to 4 levels) = comparison. |
| D3 | **Two committed splits (updated at Phase 2 gate, 2026-12-25).** (a) `elpv_split_seed42.csv`: random cell-level 70/15/15 stratified by level × type, seed 42, used for **T1, T2, T3** (literature comparability). (b) `elpv_split_grouped_seed42.csv`: whole leakage groups (inferred modules) per split, used for **T1 only** (honest unseen-module estimate). Always label results with the split used. |
| D4 | Robustness: **3 training seeds (42, 43, 44)**, report mean ± std. 5-fold CV only for the single winning model, if wanted. |
| D5 | Platform: **Kaggle primary**; notebooks are self-contained and also run on Colab. |
| D6 | Version control: git, shared GitHub repo (remote created by the project lead). |
| D7 | **Protocol v2 (Phase 3 gate, 2026-12-25)** for all Phase 4 runs; see the next section. v1 results stay committed as the Phase 3 record and are never overwritten. |
| D8 | **Grouped evaluation (v2)** = **6-fold grouped CV** over the 36 leakage groups (`elpv_gcv6_seed42.csv`), **T1 + T3 only, seed 42 only**, pooled out-of-fold predictions for all 2,624 cells. It supersedes D3(b) for Phase 4 reporting. The locked split keeps **3 seeds (42, 43, 44) for T1, T2, T3**. |
| D9 | **Architectures (Phase 4):** ResNet18 (v2 re-run + 224 vs 300 px T1 ablation), EfficientNet-B0, ConvNeXt-Tiny; ResNet50 optional. **One self-contained notebook per architecture.** |
| D10 | **Grad-CAM:** the model chosen on **validation**, retrained (locked split, seed 42, v2) with a checkpoint; TP / FP / FN grids for mono vs poly; Adebayo et al. (2018) cascading weight-randomisation sanity check. |

Evidence for D3(b): `reports/phase2_eda.md` (44 pseudo-modules, 36 leakage groups, module 29↔38 repeat).
Evidence for D7/D8: `reports/phase3_baseline.md` (T3 rounding collapse, T2 seed-43 early stop, 4-group grouped val).

## Training protocols

| | v1 (Phase 3 record) | v2 (Phase 4, locked) |
|---|---|---|
| Input | 224 px (downsampled) | **300 px native** (plus one ResNet18 T1 224 px ablation) |
| Batch | 64 | 32 (all architectures) |
| Best epoch + early stopping | val F1 (T1) / val QWK (T2, T3) | **val loss**, all tasks |
| Patience / max Stage-2 epochs | 6 / 25 | **8 / 30** |
| T3 levels | rint(prob × 3) | raw rint **and** 3 cut-points **fitted on val** (max QWK); both reported |
| Grouped evaluation | single grouped split, 3 seeds | 6-fold grouped CV, seed 42; fixed Stage-2 epochs = median best epoch of that architecture's locked runs; T3 cut-points = median of its locked val-fitted cut-points |

Common to both: ImageNet-pretrained timm models; Stage 1 = frozen backbone (incl. BatchNorm statistics), 5 epochs,
lr 1e-3; Stage 2 = full fine-tune, lr 1e-4, AdamW (wd 1e-4), cosine schedule; class-weighted losses; flips + mild
affine + brightness/contrast augmentation; T1 threshold fixed at 0.5.

## Metrics (every one overall, then mono and poly separately)

- T1: accuracy, precision, recall, F1 (defective = positive), ROC-AUC, PR-AUC, confusion matrix, ROC/PR curves.
- T2/T3: macro-F1, balanced accuracy, quadratic-weighted Cohen's κ, MAE on prob, 4×4 confusion matrix.
- Best epoch (on val): v2 → val loss (all tasks). v1 → F1 at 0.5 (T1), QWK (T2/T3).
- T1 threshold is fixed at 0.5 (never tuned on test). T2/T3 also report T1-style binary metrics via a derived defect score.
- T3 level metrics are reported twice: `levels` (raw rint) and `levels_fitted` (val-fitted cut-points).
- Architecture choice for Grad-CAM / the headline: **validation** T1 metrics (mean over seeds), never test.

## Architecture

```
src/elpv/        shared package (imported by scripts and notebooks)
  config.py      paths, seeds, thresholds, pinned dataset commit: change constants HERE only
  data.py        load_labels/load_images, type_runs, pseudo-modules, split builders
  dedup.py       pHash + structure-residual near-identical detection, leakage groups
  plots.py       figure style, fixed colours, save() -> 300-dpi PNG + PDF
  metrics.py     T1 binary + T2/T3 level metrics, T3 cut-point fitting, overall/mono/poly (numpy/sklearn only)
  train.py       torch/timm training: two-stage fine-tuning, protocols v1/v2, fixed-epoch CV runs (cloud only)
  explain.py     Grad-CAM target layers, TP/FP/FN selection, Adebayo cascading randomisation, CAM figures
scripts/         fetch_data.py, make_splits.py, run_eda.py, build_notebooks.py,
                 validate_runs.py, analyze_results.py, error_analysis.py, gradcam_analysis.py,
                 literature_table.py
notebooks/       GPU notebooks for Kaggle/Colab, GENERATED by scripts/build_notebooks.py (inlines src/elpv + splits).
                 Never edit the .ipynb by hand: edit src/ or the builder, then rebuild.
data/splits/     committed split CSVs (source of truth for every run)
results/runs/<run_name>/   config.json, metrics.json, predictions.csv, history.csv (from cloud runs)
results/gradcam/<model>/   Grad-CAM figures, cams.npz, selected cells, sanity check (from notebook 04)
results/figures, results/tables        generated only by scripts; never hand-edited
reports/         technical report, slides outline, task split, phase write-ups
```

## Conventions

- Python ≥ 3.10, 4-space indent, ≤ 110-char lines, module docstrings on every script stating how to run it.
- Scripts are thin; reusable logic goes in `src/elpv/`. Scripts add `src/` to `sys.path` themselves.
- Figures: `plots.apply_style()` + `plots.save(fig, "figNN_name", FIGURES_DIR)`. Colours are fixed:
  mono = blue `#2a78d6`, poly = orange `#eb6834`; levels use the single-hue blue ramp. Never swap these.
- Cloud-run output contract (per run dir): `metrics.json` (all metrics, overall + mono + poly),
  `predictions.csv` (`cell_id, split, type, level, binary, score[, score_level_k]`), `history.csv`, `config.json`.
- Run names: v1 `<model>_<task>_<split>_seed<k>` (e.g. `resnet18_t1_locked_seed42`);
  v2 `<model>-<px>_<task>_<split>[-f<fold>]_seed<k>_v2` (e.g. `convnext_tiny-300_t3_gcv-f2_seed42_v2`).
- Every downloaded run batch: `validate_runs.py` must pass before `analyze_results.py` / `error_analysis.py`.
  WARN = valid (only ROC/PR-AUC differ, from tied 6-dp scores in pre-`%.9g` runs). Tables always use metrics
  recomputed from `predictions.csv`, never the stored `metrics.json` values.
- Update `PROGRESS.md` after every milestone.

## Commands

```bash
python -m venv .venv && .venv/Scripts/python -m pip install -r requirements.txt   # Windows; bin/ on Linux/mac
.venv/Scripts/python -I scripts/fetch_data.py
.venv/Scripts/python -I scripts/make_splits.py
.venv/Scripts/python -I scripts/run_eda.py
.venv/Scripts/python -I scripts/build_notebooks.py          # regenerate notebooks after any src/ change
.venv/Scripts/python -I scripts/validate_runs.py            # after extracting a Kaggle zip into results/
.venv/Scripts/python -I scripts/analyze_results.py
.venv/Scripts/python -I scripts/error_analysis.py --protocol v2 --model convnext_tiny --img-size 300
.venv/Scripts/python -I scripts/gradcam_analysis.py --model convnext_tiny   # after extracting notebook 04's zip
.venv/Scripts/python -I scripts/literature_table.py      # our runs in Deitsch et al. (2019) metrics
```
