# Phase 4 · Architecture comparison under protocol v2 (ResNet18, EfficientNet-B0, ConvNeXt-Tiny)

**Source.** 66 v2 Kaggle runs on a Tesla T4:
- ResNet18: 24 runs, 3,252 s.
- EfficientNet-B0: 21 runs, 3,647 s.
- ConvNeXt-Tiny: 21 runs, 6,470 s.

**Validation.** `scripts/validate_runs.py` passes 78/78 runs (66 v2 + 12 v1). 8 EfficientNet-B0 runs carry a WARN: their ROC/PR-AUC differ slightly because the 6-decimal scores tie (see `phase4_efficientnet_b0_v2.md` §0). ConvNeXt was run from the 6-decimal notebook, but its scores are not saturated, so every one of its metrics reproduces exactly.

**Tables and figures.** `results/tables/summary_{val,test,gcv}.*` and `results/figures|tables/v2_<model>_300_*`. All values are 300 px, mean ± std over seeds 42/43/44 unless marked.

**Per-architecture detail.** `phase4_resnet18_v2.md` and `phase4_efficientnet_b0_v2.md`.

## 1. Head-to-head summary

| | ResNet18 | EfficientNet-B0 | ConvNeXt-Tiny |
|---|---|---|---|
| **T1 val F1** (selection) | 0.760 ± 0.021 | 0.737 ± 0.009 | **0.795 ± 0.028** |
| **T1 val ROC-AUC** (selection) | 0.913 ± 0.003 | 0.901 ± 0.008 | **0.938 ± 0.004** |
| **T1 val PR-AUC** (selection) | 0.875 ± 0.004 | 0.856 ± 0.009 | **0.914 ± 0.007** |
| T1 test F1 | 0.744 ± 0.037 | 0.717 ± 0.017 | **0.810 ± 0.008** |
| T1 test ROC-AUC | 0.899 ± 0.008 | 0.883 ± 0.014 | **0.939 ± 0.009** |
| T1 test precision / recall | **0.793** / 0.702 | 0.739 / 0.699 | 0.766 / **0.860** |
| T1 test ROC-AUC mono / poly | 0.906 / 0.899 | 0.887 / 0.879 | **0.955 / 0.928** |
| T1 test F1 mono / poly | 0.714 / 0.767 | 0.722 / 0.713 | **0.849 / 0.780** |
| T2 test QWK | **0.657 ± 0.017** | 0.542 ± 0.046 | 0.655 ± 0.094 |
| T2 test macro-F1 | **0.508 ± 0.009** | 0.491 ± 0.036 | 0.499 ± 0.080 |
| T3 test ROC-AUC | 0.907 ± 0.005 | 0.730 ± 0.075 | **0.937 ± 0.003** |
| T3 test QWK raw / fitted | 0.567 / 0.686 | 0.364 / 0.378 | **0.756 / 0.789** |
| T3 test macro-F1 raw / fitted | 0.288 / 0.409 | 0.319 / 0.308 | **0.499 / 0.517** |
| Grouped CV T1 OOF F1 / ROC-AUC | 0.657 / 0.845 | 0.622 / 0.805 | **0.758 / 0.904** |
| Grouped CV T1 OOF ROC-AUC mono / poly | 0.766 / 0.885 | 0.789 / 0.814 | **0.862 / 0.932** |
| Grouped CV T3 OOF ROC-AUC / QWK (fitted) | 0.846 / 0.618 | 0.689 / 0.307 † | **0.917 / 0.740** |
| Grouped CV fold ROC-AUC (T1), mean ± std | 0.830 ± 0.117 | 0.789 ± 0.111 | **0.886 ± 0.088** |
| GPU seconds per T1 locked run | **185** | 302 | 326 |

† EfficientNet-B0 grouped-CV T3 used 0 Stage-2 epochs, because the median best epoch of its locked runs was 0. The backbone was never fine-tuned.

## 2. Decision: ConvNeXt-Tiny for Grad-CAM (D10)

- **Rule.** T1, 300 px, locked split, validation metrics (`summary_val.md`); the test set was not consulted for the choice.
- **ConvNeXt-Tiny wins all three selection metrics,** and it wins them on every seed:
  - **val ROC-AUC:** 0.934 / 0.939 / 0.942, against ResNet18's 0.914 / 0.915 / 0.910.
  - **val PR-AUC:** 0.906 / 0.916 / 0.920, against 0.871 / 0.879 / 0.875.
  - **val F1:** 0.777 / 0.779 / 0.827, against 0.738 / 0.764 / 0.779.
- **The margin is well outside the seed noise:** +0.025 val AUC, against a seed standard deviation of 0.003–0.004.
- **Notebook 04 settings:** `MODEL_NAME = "convnext_tiny"`, `TASK = "t1"`. The notebook is preset to these values.

## 3. Findings

1. **ConvNeXt-Tiny is the best model on test as well.** T1 AUC is 0.939 vs 0.899 and F1 is 0.810 vs 0.744. Most of the F1 gain comes from recall: false negatives over 3 seeds drop from 111 to 52, while false positives rise from 68 to 98.
2. **ConvNeXt-Tiny generalises best to unseen modules.**
   - Grouped-CV T1 OOF AUC is 0.904, against 0.845 for ResNet18. The drop from locked to grouped CV is 0.035 AUC, against 0.054 for ResNet18 and 0.078 for EfficientNet-B0.
   - It is better than ResNet18 on 5 of 6 T1 folds; fold 2 is the exception (0.807 vs 0.820). It is better on all 6 T3 folds.
3. **Mono stays the weak spot on unseen modules for every architecture.**
   - ConvNeXt grouped-CV AUC: mono 0.862 vs poly 0.932.
   - ConvNeXt grouped-CV false-alarm rate on p = 0 cells: mono 18.4% vs poly 8.6%.
   - On the locked split the two types are close (p = 0 FP rate 10.2% vs 9.4%). The mono-specific weakness only shows up on modules the model has never seen.
4. **No architecture has a poly false-alarm excess on the locked split.** The poly share of T1 false positives is 61.8% / 58.1% / 62.2% (ResNet18 / EfficientNet-B0 / ConvNeXt). The poly share of negatives is 61.1%. The v1 excess (77.6%) was a v1 artefact.
5. **T2 vs T3.**
   - **With ConvNeXt, T3 matches or beats T2 on every level metric:** QWK 0.756 vs 0.655; macro-F1 is tied raw (0.499 vs 0.499) and higher fitted (0.517); balanced accuracy 0.588 vs 0.540. ConvNeXt's raw T3 levels do not collapse onto p = 1/3: 329 of 678 true p = 0 cells are predicted as 0.
   - **T2 is unstable for ConvNeXt.** Seeds 43 and 44 picked their best epoch in Stage 1 (frozen backbone), and test QWK varies by ± 0.094.
   - **For ResNet18, T2 remains the better level model.** The answer to "T2 or T3?" therefore depends on the architecture. The robust conclusion: T3's ranking (binary AUC) is never worse than T1's, while its level calibration varies with the backbone.
   - **p = 2/3 is still the hardest level for every model.** For ConvNeXt T1, the locked error rate on p = 2/3 cells is 48% (mono) and 67% (poly).
6. **EfficientNet-B0 is last on almost every metric** under the shared recipe, and its T3 failed (see its own report).

## 4. Caveats

- **Grouped CV uses one seed and 6 folds** with large fold-to-fold spread (T1 fold AUC for ConvNeXt ranges from 0.78 to 0.99). Locked-split differences use 3 seeds.
- **One recipe for all architectures.** It was not tuned per architecture, so the ranking is "under protocol v2", not "best achievable".
- **ConvNeXt costs about 1.8× ResNet18's GPU time per run.** This is irrelevant for inference on single cells, but worth stating.
- **Notebook 04 retrains ConvNeXt (locked split, seed 42) to get a checkpoint.** Because of GPU non-determinism, its metrics may differ slightly from `convnext_tiny-300_t1_locked_seed42_v2` (test AUC 0.937); the notebook prints them for comparison.
