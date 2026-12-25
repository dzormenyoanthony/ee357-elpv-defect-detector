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

## Phase 3: Baseline (Kaggle notebook)
- [ ] `notebooks/02_baseline_resnet18.ipynb`: self-contained, T1/T2/T3, 3 seeds, output contract
- [ ] `src/elpv/metrics.py` + `scripts/analyze_results.py`
- [ ] Drop outputs into `results/runs/`, analyse locally

## Phase 4: Comparison models and explainability
- [ ] EfficientNet-B0, ConvNeXt-Tiny (+ ResNet50 if time)
- [ ] Mono vs poly error analysis, confusion matrices, ROC/PR curves
- [ ] Grad-CAM on TP / FP / FN (mono and poly)
- [ ] (Optional stretch) BenchmarkELimages segmentation study, kept separate

## Phase 5: Packaging
- [ ] Reproducible README, final figures
- [ ] IEEE-style technical report draft, slide outline, 11-member task split
