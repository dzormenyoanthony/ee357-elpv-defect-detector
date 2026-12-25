# Phase 3: ResNet18 baseline results (protocol v1)

**Source.** 12 Kaggle runs (Tesla T4, 1268 GPU-seconds total) in `results/runs/`. All 12 pass
`scripts/validate_runs.py`: the cell IDs match the committed splits, and the metrics recompute exactly from `predictions.csv`.

**Aggregation.** `scripts/analyze_results.py` produces `results/tables/runs_all.csv`, `summary_test.csv` and `summary_test.md`.
All values are **test set, mean ± std over seeds 42/43/44**.

**Protocol v1.** ImageNet ResNet18 (timm) at 224 px. Stage 1: frozen backbone, 5 epochs. Stage 2: fine-tune up to 25 epochs with patience 6.
The best epoch is chosen on val by F1 (T1) or quadratic-weighted κ (T2/T3). T1 uses a fixed 0.5 threshold.

## T1-style binary metrics (defective = p ≥ 0.5)

| Task / split | Part | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|---|---|
| T1 locked | overall | 0.793 ± 0.030 | 0.659 ± 0.064 | 0.726 ± 0.035 | 0.689 ± 0.026 | 0.855 ± 0.023 | 0.790 ± 0.033 |
| | mono | 0.814 ± 0.006 | 0.777 ± 0.032 | 0.655 ± 0.055 | 0.709 ± 0.020 | 0.869 ± 0.017 | 0.833 ± 0.013 |
| | poly | 0.778 ± 0.047 | 0.598 ± 0.079 | 0.784 ± 0.022 | 0.676 ± 0.042 | 0.852 ± 0.026 | 0.766 ± 0.049 |
| T2 locked | overall | 0.761 ± 0.059 | 0.607 ± 0.083 | 0.677 ± 0.112 | 0.640 ± 0.096 | 0.821 ± 0.072 | 0.744 ± 0.101 |
| | mono | 0.760 ± 0.077 | 0.639 ± 0.099 | 0.708 ± 0.122 | 0.672 ± 0.108 | 0.835 ± 0.069 | 0.783 ± 0.099 |
| | poly | 0.763 ± 0.047 | 0.581 ± 0.071 | 0.652 ± 0.106 | 0.614 ± 0.087 | 0.812 ± 0.079 | 0.711 ± 0.111 |
| T3 locked | overall | 0.820 ± 0.007 | 0.730 ± 0.023 | 0.680 ± 0.034 | 0.704 ± 0.013 | 0.882 ± 0.003 | 0.821 ± 0.005 |
| | mono | 0.834 ± 0.019 | 0.861 ± 0.014 | 0.625 ± 0.071 | 0.723 ± 0.046 | 0.889 ± 0.008 | 0.852 ± 0.013 |
| | poly | 0.810 ± 0.020 | 0.659 ± 0.039 | 0.725 ± 0.017 | 0.690 ± 0.027 | 0.883 ± 0.004 | 0.807 ± 0.010 |
| T1 grouped | overall | 0.671 ± 0.133 | 0.533 ± 0.168 | 0.766 ± 0.075 | 0.615 ± 0.098 | 0.791 ± 0.087 | 0.719 ± 0.114 |
| | mono | 0.714 ± 0.167 | 0.758 ± 0.264 | 0.675 ± 0.087 | 0.687 ± 0.099 | 0.803 ± 0.045 | 0.845 ± 0.030 |
| | poly | 0.644 ± 0.228 | 0.470 ± 0.176 | 0.863 ± 0.128 | 0.586 ± 0.131 | 0.836 ± 0.076 | 0.640 ± 0.151 |

## Defect-confidence level metrics (T2, T3; locked split)

| Task | Part | QWK | Macro-F1 | MAE (prob) |
|---|---|---|---|---|
| T2 | overall | 0.446 ± 0.167 | 0.419 ± 0.078 | 0.351 ± 0.067 |
| | mono / poly | 0.527 ± 0.138 / 0.399 ± 0.176 | 0.450 ± 0.080 / 0.368 ± 0.113 | 0.342 / 0.358 |
| T3 | overall | 0.500 ± 0.013 | 0.234 ± 0.010 | 0.287 ± 0.001 |
| | mono / poly | 0.526 ± 0.031 / 0.484 ± 0.024 | 0.224 ± 0.020 / 0.241 ± 0.006 | 0.283 / 0.290 |

Test confusion matrices summed over the 3 seeds (rows = true level 0, 1/3, 2/3, 1; per-level recall in brackets):
- **T2:** recall 0.445 / 0.508 / 0.354 / 0.639. Errors are spread across all levels.
- **T3:** recall 0.038 / 0.811 / 0.146 / 0.414. **T3 collapses toward the middle levels**: 572 of 678 true p = 0 cells are predicted as p = 1/3.

## Findings

1. **T3 is the best and most stable *binary ranker*, not the best level classifier.**
   - Binary: T3 AUC 0.882 ± 0.003 vs T1 0.855 ± 0.023, and F1 0.704 ± 0.013 vs 0.689 ± 0.026. With 3 seeds the F1 difference is within noise.
   - Levels: T3's macro-F1 (0.234) is far below T2's (0.419). Its fixed level cut-points (rounding prob × 3) sit in the wrong places for a level-weighted MSE regressor.
2. **Choosing the best epoch on thresholded metrics (F1/κ) is fragile.**
   - In 2 of 12 runs the best epoch came from Stage 1: t1_grouped_seed43 and t2_locked_seed43.
   - In t2_locked_seed43, early stopping ended training while val loss and val AUC were still improving (val AUC 0.866 at the last epoch). This one seed explains most of T2's variance (test QWK 0.254 vs 0.526 and 0.559).
3. **Grouped split: val is not a usable selection set.**
   - It contains only 4 leakage groups (1 mono, 3 poly). Val AUC was 0.57–0.67 while test AUC was 0.71–0.88.
   - The locked vs grouped gap (AUC 0.855 vs 0.791) points toward module leakage, but the grouped estimate is too noisy (± 0.087) to quantify it.
4. **Mono vs poly: no consistent gap in ranking ability yet.**
   - Locked T1 AUC is 0.869 (mono) vs 0.852 (poly); T3 is 0.889 vs 0.883.
   - Poly has lower precision (T1: 0.598 vs 0.777), so more false alarms. This fits the grain-boundary hypothesis but is not yet conclusive, and Grad-CAM should test it.
5. **Undertraining signs.** Several best epochs fall late in Stage 2 (t2_seed44 at its final epoch 25; T3 at 14–23), and GPU cost is low (≈106 s per run on average).

These v1 numbers are the committed record. Phase 4 proposes protocol v2 fixes, and v1 vs v2 will be reported transparently.
