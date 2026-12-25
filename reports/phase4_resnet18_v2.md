# Phase 4 · ResNet18 under protocol v2 (notebook 03a)

**Source.** 24 Kaggle runs (Tesla T4, 3,730 GPU-seconds in total):
- 12 locked-split runs: T1, T2, T3 at 300 px plus T1 at 224 px, seeds 42/43/44.
- 12 grouped-CV runs: T1 and T3, folds 0–5, seed 42.

All 24 runs, and the 12 v1 runs, pass `scripts/validate_runs.py` (36/36). The grouped-CV settings in
`results/runs/resnet18_gcv_settings_v2.json` equal the medians of the locked runs:
- T1: 14 Stage-2 epochs.
- T3: 15 Stage-2 epochs, cut-points (0.40, 0.63, 0.795).

**Tables.**
- `results/tables/summary_test.{csv,md}` and `summary_val.{csv,md}`: locked split, mean ± std over seeds.
- `summary_gcv.{csv,md}`: pooled out-of-fold (OOF) predictions over all 2,624 cells.
- `v2_resnet18_{300,224}_*.csv`: error analysis.

**Figures.** `results/figures/v2_resnet18_{300,224}_*`.

Test numbers are reported here for the record. Choosing an architecture uses `summary_val` only (CLAUDE.md rule 3).

## 1. v1 → v2 on the locked split (test, mean ± std over 3 seeds)

| Task | Metric | v1 (224 px) | v2 (224 px) | v2 (300 px) |
|---|---|---|---|---|
| T1 | F1 | 0.689 ± 0.026 | 0.730 ± 0.019 | 0.744 ± 0.037 |
| T1 | ROC-AUC | 0.855 ± 0.023 | 0.890 ± 0.006 | 0.899 ± 0.008 |
| T2 | F1 (binary) | 0.640 ± 0.096 | n/a | 0.748 ± 0.013 |
| T2 | QWK | 0.446 ± 0.167 | n/a | 0.657 ± 0.017 |
| T2 | macro-F1 | 0.419 ± 0.078 | n/a | 0.508 ± 0.009 |
| T3 | F1 (binary) | 0.704 ± 0.013 | n/a | 0.760 ± 0.011 |
| T3 | ROC-AUC | 0.882 ± 0.003 | n/a | 0.907 ± 0.005 |
| T3 | QWK raw | 0.500 ± 0.013 | n/a | 0.567 ± 0.027 |
| T3 | QWK fitted | n/a | n/a | 0.686 ± 0.036 |

- **v2 is better on every task and much more stable across seeds.** T2's QWK standard deviation fell from 0.167 to 0.017; the v1 seed-43 early stop does not recur.
- **The recipe accounts for most of the T1 gain, not the resolution.** At a fixed 224 px, v1 → v2 already moves F1 from 0.689 to 0.730 and AUC from 0.855 to 0.890. Going on to 300 px adds +0.014 F1 and +0.009 AUC.
- **The v1 → v2 comparison is confounded by design.** Selection rule, batch size, patience and epoch cap all changed together. Section 2 isolates resolution only.
- **Two runs hit the epoch cap.** 224 px seed 42 and T2 seed 43 had their best epoch at Stage-2 epoch 29 of 30. In both, val loss was flat over the last five epochs as the cosine learning rate reached about 0, so the cap did not cut off progress.

## 2. Ablation: 224 vs 300 px (T1, locked, paired by seed)

| | seed 42 | seed 43 | seed 44 | mean Δ (300 − 224) |
|---|---:|---:|---:|---:|
| val F1 | +0.009 | −0.013 | +0.038 | +0.011 |
| val ROC-AUC | +0.005 | −0.006 | −0.003 | −0.002 |
| test F1 | +0.013 | +0.042 | −0.014 | +0.014 |
| test ROC-AUC | +0.009 | +0.011 | +0.007 | +0.009 |
| test poly F1 | +0.027 | +0.040 | +0.001 | +0.023 |

- **On validation, the two resolutions cannot be told apart.**
- **On test, 300 px ranks slightly better on every seed** (+0.007 to +0.011 AUC).
- **With only 3 seeds, this is a small, consistent test-set edge, not a demonstrated effect.**
- **The clearest difference is on poly false alarms** (section 3). For the report: "native resolution helps modestly, mainly on poly cells".

## 3. Error analysis: what changed relative to v1

| T1, locked, test | v1 224 | v2 224 | v2 300 |
|---|---:|---:|---:|
| FP (3 seeds) | 143 | 75 | 68 |
| poly share of FP (poly share of negatives = 61.1%) | 77.6% | 72.0% | **61.8%** |
| FP rate on p = 0: mono / poly | 9.5% / 23.2% | 6.1% / 10.6% | **8.3% / 8.0%** |
| FN (3 seeds) | 102 | 115 | 111 |
| error on p = 2/3: mono / poly | 81.5% / 71.4% | 88.9% / 66.7% | 85.2% / 81.0% |

- **The poly false-alarm excess from v1 is gone at v2 300 px.** Poly cells now make up a share of false positives equal to their share of negatives.
  - This changes the Grad-CAM question. "Does poly grain structure trigger FPs?" becomes "Are the remaining FPs explained by the same evidence in mono and poly?"
  - The remaining false-alarm rates rest on about 88 mono and 138 poly p = 0 cells per seed.
- **v2 makes fewer false alarms but misses slightly more.** At the fixed 0.5 threshold, FP fell from 143 to 68 while FN rose from 102 to 111. Precision went from 0.659 to 0.793; recall from 0.726 to 0.702.
- **p = 2/3 cells remain mostly missed (≈ 81–85%).** This is the labelling-uncertainty effect described in the v1 report and is unchanged.
- **Errors are still clustered by module.** Spearman ρ between a module's defect rate and its error rate is 0.44 for T1 (v1: 0.36).

## 4. T3: raw rounding vs val-fitted cut-points (locked, test)

| | QWK | macro-F1 | balanced acc. | p = 2/3 cells predicted as 2/3 (3 seeds) |
|---|---:|---:|---:|---:|
| raw `rint(3p)` | 0.567 ± 0.027 | 0.288 ± 0.031 | 0.439 ± 0.010 | 16 / 48 |
| fitted (val, max QWK) | 0.686 ± 0.036 | 0.409 ± 0.018 | 0.395 ± 0.019 | 4 / 48 |

- **Fitting the cut-points removes the v1 collapse onto p = 1/3.** 496 of 678 true p = 0 cells are now predicted as 0; under raw rounding only 47 were.
- **It does so by giving up the p = 2/3 band.** Fitted bands per seed: (0.39, 0.70, 0.795), (0.40, 0.60, 0.81), (0.46, 0.63, 0.76).
- **Balanced accuracy actually falls (0.439 → 0.395)**, so QWK and macro-F1 overstate the improvement for the rare levels.
- **On level metrics, T2 is the better level model**: QWK 0.657 and macro-F1 0.508, with balanced accuracy 0.580.
- **On binary ranking, T3 is the best of the three**: AUC 0.907 vs T1 0.899 vs T2 0.896.

## 5. Locked split vs 6-fold grouped CV (seed 42)

| | T1 locked, seed 42 | T1 grouped CV (OOF) | T3 locked, seed 42 | T3 grouped CV (OOF) |
|---|---:|---:|---:|---:|
| F1 | 0.765 | 0.657 | 0.767 | 0.653 |
| ROC-AUC | 0.904 | 0.845 | 0.901 | 0.846 |
| ROC-AUC mono / poly | 0.907 / 0.902 | 0.766 / 0.885 | 0.892 / 0.911 | 0.787 / 0.882 |
| fold ROC-AUC (mean ± std, range) | n/a | 0.830 ± 0.117 (0.66 to 0.98) | n/a | 0.832 ± 0.115 (0.65 to 0.98) |
| T3 QWK (fitted cut-points) | n/a | n/a | 0.644 | 0.618 |

- **On modules it has never seen, the model loses about 0.06 AUC and 0.11 F1.**
  - The locked-split numbers are optimistic because near-identical cells and same-module cells cross the train/test boundary (Phase 2 finding).
  - The grouped-CV number is the honest estimate to headline next to the locked one.
- **The grouped-CV loss falls almost entirely on mono cells.** Mono AUC drops from 0.907 to 0.766, while poly stays at about 0.885.
  - Mono false-alarm rate on p = 0 rises to 25.0%, against 15.7% for poly.
  - The mono OOF ROC curve levels off at a true-positive rate of about 0.6–0.65 between false-positive rates of 0.1 and 0.5. Beyond the easy ~60%, mono defects score no higher than mono negatives.
  - Fold 0 has mono AUC 0.49, which is chance level.
  - Inference (not yet tested): mono has only 18 pseudo-modules in 13 leakage groups, against 26 in 23 for poly. Holding out whole modules may remove mono appearance variation that the locked split lets the model memorise.
- **Fold-to-fold variation is large.** With 6 groups per fold, which modules land in a fold matters as much as the method. Fold 5 has the most p = 2/3 cells (10.6%) and the lowest AUC (0.66).
- **T1 and T3 are indistinguishable under grouped CV** (AUC 0.845 vs 0.846).

## 6. Implications for the remaining Phase 4 work

- **Resolution:** keep 300 px as the v2 default. Note that the gain is small and mostly in poly false alarms.
- **Architecture choice:** after 03b and 03c, compare the `summary_val.md` rows for T1, 300 px, locked. ResNet18's reference values are val F1 0.760 ± 0.021 and val ROC-AUC 0.913 ± 0.003.
- **Grad-CAM (notebook 04):** keep the planned mono vs poly TP/FP/FN grids. Add attention to mono false positives, which are now the weak spot under grouped CV. The grids use the locked split, so they will show few such cells; this is a limitation to state, not a reason to change D10.
