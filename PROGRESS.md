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

## Phase 3: Baseline (Kaggle notebook) (approved 2026-12-25)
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
- [x] Gate decision: Phase 4 plan approved (D7–D10)

## Phase 4: Comparison models and explainability (complete)
- [x] Gate decisions D7–D10 locked in CLAUDE.md (protocol v2, 6-fold grouped CV T1+T3 seed 42, 3 architectures, Grad-CAM plan)
- [x] Part E error analysis on v1 predictions (`scripts/error_analysis.py`, `reports/phase4_error_analysis_v1.md`)
- [x] `data/splits/elpv_gcv6_seed42.csv`: 6 folds × 6 leakage groups (360–590 cells per fold)
- [x] Protocol v2 in `train.py` (val-loss selection, patience 8, ≤ 30 epochs, 300 px, T3 val-fitted cut-points, fixed-epoch CV)
- [x] `explain.py` (Grad-CAM, TP/FP/FN selection, Adebayo cascading randomisation, figures)
- [x] Notebooks: 03a ResNet18 v2 (+224 px ablation), 03b EfficientNet-B0, 03c ConvNeXt-Tiny, 04 Grad-CAM; 02 rebuilt (v1 settings explicit)
- [x] `validate_runs.py` / `analyze_results.py` extended for v2 + grouped CV (OOF pooling, cut-point re-derivation)
- [x] Local CPU dry runs: 02 (v1 regression, identical numbers), 03a, 03b, 03c, 04 all pass; validator + analysis + error analysis tested on v2/CV outputs
- [x] Phase 4 code, notebooks and v1 error analysis committed before the Kaggle runs
- [x] 03a ResNet18 v2 run on Kaggle (24 runs, T4, 3,730 s); 36/36 runs validate; tables, error analysis,
      `reports/phase4_resnet18_v2.md` (added `summary_val` table and level-confusion CSV + split-labelled titles)
- [x] 03b EfficientNet-B0 v2 (21 runs, T4, 3,647 s): 21/21 valid (8 WARN: ROC/PR-AUC ties from 6-dp scores);
      `reports/phase4_efficientnet_b0_v2.md`. Below ResNet18 on every val T1 metric; T3 fails under the shared recipe
- [x] Validator WARN path for rank-metric ties; analysis recomputes metrics from predictions.csv; train.py writes
      `%.9g`; notebooks rebuilt
- [x] 03c ConvNeXt-Tiny v2 (21 runs, T4, 6,470 s); 78/78 runs valid; all tables + error analyses regenerated;
      `reports/phase4_architectures_v2.md` (3-way comparison)
- [x] Architecture chosen on validation (T1 300 px locked): **ConvNeXt-Tiny** (val AUC 0.938 ± 0.004, best on every seed)
- [x] Notebook 04 preset to `convnext_tiny` / `t1`, with dedicated all-FP mono and poly panels (+ `fp_counts.csv`);
      CPU dry run passes
- [x] 04 Grad-CAM run on Kaggle (T4, 294 s); retrained run reproduces the committed seed-42 run exactly (test AUC 0.9366)
- [x] Grad-CAM analysis: Adebayo check passed; errors border-dominated (FP/FN 56–71% border mass vs TP 28–35%,
      uniform 36%); poly FPs mostly not on grain boundaries (`scripts/gradcam_analysis.py`, `reports/phase4_gradcam.md`)
- [x] Phase 4 Grad-CAM outputs committed
- [ ] (Optional) ResNet50; BenchmarkELimages stretch kept separate

## Phase 5: Packaging (approved; final commit done)
- [x] Deitsch et al. 2019 checked against the arXiv full text (CNN 88.42 %, SVM 82.44 % accuracy; 75/25 cell-level
      stratified split, seed not stated; CNN = VGG-19 regression thresholded at 50 %)
- [x] `scripts/literature_table.py` → `results/tables/literature_comparison.{csv,md}` (our runs in their metrics)
- [x] `README.md` rewritten (setup, full reproduction, Kaggle re-runs); `data/README.md` split list updated
- [x] Drafts: `reports/technical_report.md`, `reports/slides_outline.md`, `reports/task_split.md`
- [x] Project lead reviewed drafts; roster filled in `task_split.md` (roles may be rearranged by the group)
- [ ] Reference owner verifies refs [4]–[10]; reproducibility owner runs the fresh-clone test
- [x] Final Phase 5 commit
- [x] GitHub: public repo https://github.com/dzormenyoanthony/ee357-elpv-defect-detector, `main` pushed
      (2026-12-25). Classmates' student IDs were stripped from all history before the first push (names kept);
      the local pre-rewrite backup was deleted. `data/raw/` and `models/*.pt` stay gitignored.
- [x] Licence: code under MIT (`LICENSE`); ELPV images, sample cells, weights and data-derived files stay
      CC BY-NC-SA 4.0 (`DATA_LICENSE.md`)

## Live demo (Streamlit)
- [x] `app/app.py`: sample test cells + upload, Grad-CAM overlay (exact `explain.py` layer), threshold slider,
      checkpoint verification against the committed seed-42 predictions; separate `app/requirements.txt`
- [x] Checkpoint `models/convnext_tiny_t1_seed42.pt` verified locally: identical seed-42 test metrics
      (ROC-AUC 0.9366, F1 0.8046; max |score diff| 0.002 on 394 cells, 0 decision flips)
- [x] UI polish for presentation (one-screen layout at 1080p, score-vs-threshold bar, outcome badges, legend)
- [x] Release v1.0 with the checkpoint (111,341,663 bytes, SHA-256 `f4297df5…7c96`); the app auto-downloads it
      if missing and keeps it only if the hash matches; six sample cells bundled in `app/samples/`
- [x] Deployed on Streamlit Community Cloud: https://ee357-elpv-defect-detector.streamlit.app/
      (repo `main`, `app/app.py`, Python ≥ 3.12, CPU-only PyTorch wheels); set as the repo homepage
- [ ] Group: rehearse with the live app (open it a few minutes early; a sleeping app takes about a minute to wake)
