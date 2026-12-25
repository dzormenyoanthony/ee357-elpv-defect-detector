# Phase 4 · EfficientNet-B0 under protocol v2 (notebook 03b) vs ResNet18

**Source.** 21 Kaggle runs on a Tesla T4, 3,647 GPU-seconds in total:
- 9 locked-split runs: T1, T2 and T3 at 300 px, seeds 42/43/44.
- 12 grouped-CV runs: T1 and T3, folds 0–5, seed 42.

Settings are in `results/runs/efficientnet_b0_gcv_settings_v2.json`. ResNet18 numbers come from `reports/phase4_resnet18_v2.md`.

**Tables and figures.**
- `results/tables/summary_{val,test,gcv}.*`
- `v2_efficientnet_b0_300_*.csv`
- `results/figures/v2_efficientnet_b0_300_*`

## 0. Validation: 21/21 valid, 8 with a warning (precision of the stored scores)

- **What the warning is.** In 8 runs, ROC-AUC / PR-AUC recomputed from `predictions.csv` differ slightly from `metrics.json`. Every threshold and level metric reproduces exactly.
- **Cause.**
  - EfficientNet-B0 outputs are heavily saturated. In T3 seed 42, 43% of scores are ≤ 1e-4 and 38% are ≥ 0.9999. ResNet18 T3 seed 42 has none ≤ 1e-4 and 0.4% ≥ 0.9999.
  - `train.py` wrote scores with `%.6f`, which ties many scores that were distinct in memory.
  - Seven runs differ by ≤ 0.0007. T3 seed 42 differs by up to 0.035 (val) and 0.021 (test) PR-AUC.
- **Handling.**
  - `validate_runs.py` now reports such runs as WARN instead of FAIL. This requires all of: rank metrics are the only mismatch, the gap is ≤ 0.05, and the CSV contains ties. Anything else is still a FAIL.
  - `analyze_results.py` now recomputes every val/test metric from `predictions.csv`, so every table number reproduces from committed files. All ResNet18 rows were unchanged.
- **Fix for later runs.** `train.py` now writes scores with `%.9g`, which preserves every float32 score's rank exactly. All notebooks were rebuilt; only that output line changed. If 03c was started from the older notebook, its runs go through the same WARN path.

## 1. Locked split: validation (the selection basis) and test, mean ± std over 3 seeds

| T1 binary, 300 px | ResNet18 val | EfficientNet-B0 val | ResNet18 test | EfficientNet-B0 test |
|---|---|---|---|---|
| F1 | **0.760 ± 0.021** | 0.737 ± 0.009 | **0.744 ± 0.037** | 0.717 ± 0.017 |
| ROC-AUC | **0.913 ± 0.003** | 0.901 ± 0.008 | **0.899 ± 0.008** | 0.883 ± 0.014 |
| PR-AUC | **0.875 ± 0.004** | 0.856 ± 0.009 | **0.854 ± 0.016** | 0.824 ± 0.017 |
| ROC-AUC mono / poly | 0.932 / 0.906 | 0.922 / 0.890 | 0.906 / 0.899 | 0.887 / 0.879 |
| precision / recall | n/a | n/a | 0.793 / 0.702 | 0.739 / 0.699 |

| T2 and T3 (test) | ResNet18 | EfficientNet-B0 |
|---|---|---|
| T2 QWK | **0.657 ± 0.017** | 0.542 ± 0.046 |
| T2 macro-F1 | **0.508 ± 0.009** | 0.491 ± 0.036 |
| T2 ROC-AUC (derived binary) | **0.896 ± 0.005** | 0.858 ± 0.018 |
| T3 ROC-AUC | **0.907 ± 0.005** | 0.730 ± 0.075 |
| T3 QWK raw / fitted | **0.567 / 0.686** | 0.364 / 0.378 |

- **On validation, ResNet18 beats EfficientNet-B0 on every T1 metric.** The test set agrees: T1 AUC 0.899 vs 0.883, F1 0.744 vs 0.717.
  - EfficientNet's AUC gap holds on every seed: val 0.894 / 0.898 / 0.910 vs ResNet18's 0.913 ± 0.003 mean.
  - The only metric where EfficientNet is not behind is test mono F1 (0.722 vs 0.714).
- **EfficientNet-B0 makes more false alarms.** T1 locked FP over 3 seeds is 93 vs 68, with similar FN (112 vs 111).
  - The poly share of FPs is 58.1%, close to the 61.1% poly share of negatives, so there is no poly excess here either.
- **EfficientNet T3 did not train properly under the shared recipe.**
  - Seeds 43 and 44 chose their best val-loss epoch in Stage 1 (frozen backbone): epochs 5 and 3.
  - Seed 42 reached only val AUC 0.835.
  - Predictions pile up at 0 and 1. On the locked split, 113 of 678 true p = 0 cells are predicted as p = 1 (raw).
  - Within the 9 locked runs, the problem is specific to T3: T1 and T2 fine-tuned normally (best epochs 5–21 in Stage 2).

### Why EfficientNet-B0 underperforms (diagnosis from `history.csv`; not tuned)

- **Stage 1 (frozen backbone) is weak.** Val AUC after 5 epochs is ≈ 0.69 for T1, against ≈ 0.85 for ResNet18.
- **Losses start very high.** T1 starting train loss is 2.35 vs 0.94 for ResNet18, which points to very confident, partly wrong logits.
- **Stage 2 val loss is noisy.** For T1 seed 42 it falls from 1.68 to 0.83 but jumps back up to 1.34 at epoch 4 and to 1.04 at epoch 12. ResNet18's val loss declines smoothly.
- **Likely cause (inference, not tested):** the recipe was carried over unchanged from ResNet18 (lr 1e-3 / 1e-4, BatchNorm frozen in Stage 1) and does not suit EfficientNet's large, unnormalised pooled features and its SiLU/squeeze-excite blocks. Retuning it on val would be a protocol change, so it was not done.

## 2. Six-fold grouped CV (seed 42, pooled OOF over 2,624 cells)

| | ResNet18 T1 | EfficientNet-B0 T1 | ResNet18 T3 | EfficientNet-B0 T3 |
|---|---|---|---|---|
| F1 | **0.657** | 0.622 | **0.654** | 0.465 |
| ROC-AUC | **0.845** | 0.805 | **0.846** | 0.689 |
| PR-AUC | **0.791** | 0.733 | **0.799** | 0.577 |
| ROC-AUC mono / poly | 0.766 / **0.885** | **0.789** / 0.814 | 0.788 / 0.882 | 0.717 / 0.716 |
| fold ROC-AUC mean ± std | 0.830 ± 0.117 | 0.789 ± 0.111 | 0.832 ± 0.115 | 0.698 ± 0.079 |

- **T1:** EfficientNet-B0 is equal or worse on every fold. Fold AUCs are 0.727 / 0.966 / 0.752 / 0.841 / 0.805 / 0.642, against ResNet18's 0.728 / 0.979 / 0.820 / 0.893 / 0.898 / 0.664.
  - Its one relative strength is mono under grouped CV (OOF AUC 0.789 vs 0.766). It is weaker on poly (0.814 vs 0.885), so its mono–poly gap is small but both are lower.
- **T3 grouped CV for EfficientNet-B0 is not a fine-tuned result.**
  - The protocol's fixed Stage-2 epoch count is the median best epoch of the locked runs: median(11, 0, 0) = 0.
  - So all 6 folds trained the head only, with the backbone frozen.
  - The run followed D8 exactly. It should be reported as "EfficientNet-B0 T3: fine-tuning never beat the frozen backbone on val", not as a grouped-CV estimate of a fine-tuned model.

## 3. Implications

- **Grad-CAM / headline choice:** ResNet18 beats EfficientNet-B0 on every validation T1 metric. The final choice waits for ConvNeXt-Tiny (03c), as agreed.
- **Reporting:** keep EfficientNet-B0 in the comparison as "same recipe across architectures". State the T3 failure and the Stage-1 grouped-CV caveat explicitly. Do not tune it on test.
- **Optional, needs sign-off:** an EfficientNet-specific Stage-2 learning rate chosen on val (e.g. 3e-4 / 1e-3). This would cost about 1 GPU-hour and break the "one recipe" comparison, so I recommend not doing it unless ConvNeXt shows the same problem.
