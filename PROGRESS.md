# PROGRESS

Legend: [x] done · [ ] to do · [~] in progress / awaiting decision

## Phase 1: Framing (approved 2026-12-25)
- [x] Inspect workspace, verify ELPV/BenchmarkELimages facts from source READMEs
- [x] Lock decisions D1–D6 (see CLAUDE.md)

## Phase 2: Data pipeline and EDA (approved 2026-12-25)
- [x] `git init`, folder structure, `.gitignore`, `requirements.txt`, `CLAUDE.md`, `PROGRESS.md`, `data/README.md`
- [x] ELPV cloned at pinned commit `9fbc5da` (2,624 images verified)
- [x] `src/elpv` package: config, data loading, label tasks, splits, dedup, plotting
- [x] Locked split `data/splits/elpv_split_seed42.csv` (1836/394/394, stratified level × type, seed 42)
- [x] EDA: counts, class balance, mono/poly breakdown, image-quality checks, sample grid (fig01–fig03)
- [x] Sequential-filename block check → 44 pseudo-modules, alignment test (fig04–fig05)
- [x] Near-duplicate check: pHash + structure-residual confirmation, calibrated on cross-group pairs (fig06–fig08)
- [x] Leakage groups (36) and candidate grouped split `elpv_split_grouped_seed42.csv`
- [x] Write-up: `reports/phase2_eda.md`
- [x] Gate decision: keep both splits; grouped split for T1 only (D3 updated)
- [x] Initial commit

## Phase 3: Baseline (Kaggle notebook) (at gate, 2026-12-25; results in)
- [x] `src/elpv/metrics.py` (T1 + T2/T3, overall/mono/poly) and `src/elpv/train.py` (two-stage timm fine-tuning)
- [x] `scripts/build_notebooks.py` → `notebooks/02_baseline_resnet18.ipynb` (inlines src + splits, SHA-256 checked)
- [x] 12 runs configured: locked × {T1,T2,T3} × seeds {42,43,44} + grouped × T1 × 3 seeds
- [x] Local CPU dry run passed (4 runs, 48 cells, fresh ELPV clone; reproducible); nbformat valid
- [x] `scripts/analyze_results.py` tested on dry-run outputs
- [x] Phase 3 code committed before the Kaggle run
- [x] Kaggle run complete (Tesla T4, 12 runs, 1268 GPU-s); outputs extracted into `results/runs/`
- [x] `scripts/validate_runs.py`: 12/12 runs valid (splits match, metrics reproducible)
- [x] `analyze_results.py` → `results/tables/{runs_all,summary_test}.csv`, `summary_test.md`
- [x] Write-up: `reports/phase3_baseline.md`
- [~] **Gate decision:** Phase 4 plan (protocol v2, grouped CV, architectures, Grad-CAM)

## Phase 4: Comparison models and explainability
- [ ] EfficientNet-B0, ConvNeXt-Tiny (+ ResNet50 if time)
- [ ] Mono vs poly error analysis, confusion matrices, ROC/PR curves
- [ ] Grad-CAM on TP / FP / FN (mono and poly)
- [ ] (Optional stretch) BenchmarkELimages segmentation study, kept separate

## Phase 5: Packaging
- [ ] Reproducible README, final figures
- [ ] IEEE-style technical report draft, slide outline, 11-member task split
