# Phase 4 · Part E: error analysis of the v1 ResNet18 baseline

**Source.** Test predictions of the 12 validated v1 runs (`results/runs/resnet18_*`).
**Code.** `scripts/error_analysis.py --protocol v1 --model resnet18 --img-size 224`.
**Outputs.** `results/figures/v1_resnet18_224_*` and `results/tables/v1_resnet18_224_*.csv`.
Counts are summed over the 3 seeds; rates are mean ± std over seeds. Binary decisions use p̂ ≥ 0.5.

## 1. False negatives concentrate on the uncertain p = 2/3 cells

| Task (locked) | FN (3 seeds) | FN with true p = 2/3 | p = 2/3 share of defective test cells |
|---|---:|---:|---:|
| T1 | 102 | 37 (36.3%) | 12.9% |
| T2 | 120 | 31 (25.8%) | 12.9% |
| T3 | 119 | 41 (34.5%) | 12.9% |

Error rate on p = 2/3 cells (they are defective under the p ≥ 0.5 rule):

| Task | mono | poly |
|---|---|---|
| T1 | 81.5% ± 6.4 | 71.4% ± 14.3 |
| T3 | 88.9% ± 11.1 | 81.0% ± 8.2 |
| T2 | 55.6% ± 11.1 | 76.2% ± 8.2 |

There are only 9 mono and 7 poly such cells per seed.

So most p = 2/3 cells, where the annotators themselves were unsure, are called functional. This is a labelling-uncertainty effect more than a model failure, and the report should say so. It also argues for showing T1 metrics alongside the threshold-free AUC.
(`fig: v1_resnet18_224_error_by_level`)

## 2. False positives come disproportionately from poly cells

| Task (locked) | FP (3 seeds) | poly share of FP | poly share of true-negative cells |
|---|---:|---:|---:|
| T1 | 143 | 77.6% | 61.1% |
| T3 | 94 | 81.9% | 61.1% |
| T2 | 162 | 58.6% | 61.1% |

False-alarm rate on p = 0 cells:
- **T1:** poly 23.2% ± 8.4 vs mono 9.5% ± 2.9.
- **T3:** poly 15.7% ± 2.9 vs mono 5.7% ± 1.1.

This is consistent with the hypothesis that poly grain structure triggers false alarms. **Grad-CAM on poly false positives (notebook 04) is the direct test.**
Ranking ability is nonetheless similar: T1 ROC-AUC is 0.869 (mono) vs 0.852 (poly), so the gap is largely about calibration at the 0.5 threshold.
(`fig: v1_resnet18_224_confusion_binary`, `v1_resnet18_224_roc`, `v1_resnet18_224_pr`)

## 3. Missed clear defects (p = 1) are more common in mono

T1 false-negative rate on p = 1 cells is mono 25.5% ± 6.4 vs poly 15.8% ± 1.9 (T3: 27.7% vs 21.3%).

## 4. Errors cluster by module

Across the 44 pseudo-modules with locked-split test cells, a module's defect rate correlates with its error rate (Spearman ρ):

| Task | ρ |
|---|---:|
| T1 | 0.36 |
| T2 | 0.44 |
| T3 | 0.54 |

The single worst module reaches 73% wrong (T1). Errors are therefore not independent across cells, which is another reason to report the module-grouped CV estimate (protocol v2).
On the v1 grouped split, only 8 modules are in test, so the corresponding ρ (−0.26) is not interpretable.
(`fig: v1_resnet18_224_error_by_module`)

## 5. T3 level collapse (recap from Phase 3) and a preview of the v2 fix

- **Raw rint cut-points:** T3 predicts p = 1/3 for 572 of 678 true p = 0 test cells.
- **Val-fitted cut-points (seed 42 only, test untouched):** test QWK rises from 0.486 to 0.627 and macro-F1 from 0.225 to 0.380.
- **Caveat:** the fitted cut-points (0.31, 0.695, 0.705) almost remove the p = 2/3 band. Maximising QWK sacrifices that tiny class.

v2 reports raw and fitted results side by side for all seeds. The preview number above is illustrative and will not be quoted as a result.

(`fig: v1_resnet18_224_confusion_levels`)
