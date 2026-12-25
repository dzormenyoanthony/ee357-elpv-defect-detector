# Phase 2: Data pipeline and EDA (ELPV)

Every number below comes from `results/tables/eda_summary.json` and the CSVs beside it, produced by
`scripts/make_splits.py` and `scripts/run_eda.py` on ELPV commit `9fbc5da`.

## 1. Counts and class balance

| Defect-confidence level | mono | poly | total | % of all |
|---|---:|---:|---:|---:|
| p = 0 | 588 | 920 | 1508 | 57.47 |
| p = 1/3 | 117 | 178 | 295 | 11.24 |
| p = 2/3 | 56 | 50 | 106 | 4.04 |
| p = 1 | 313 | 402 | 715 | 27.25 |
| **total** | **1074** | **1550** | **2624** | |

- **T1 binary (p ≥ 0.5):** 821 defective / 1803 functional (31.29% defective).
  - mono: 369 / 705 (34.36% defective)
  - poly: 452 / 1098 (29.16% defective)
- **T2/T3:** the p = 2/3 class is tiny (106 cells; 56 mono, 50 poly). Expect it to dominate T2 errors, and use class weights.

Figures: `fig01_label_distribution`, `fig02_sample_grid`.

## 2. Image quality

- All 2,624 files are PIL mode `L`, 300×300, uint8. There are **0 exact duplicate files** (MD5 of pixel data).
- Mean intensity per image (mean ± std over images): mono 156.25 ± 25.02, poly 149.35 ± 29.42.
- **8 low-contrast cells** (std < 10): #1836, 1895–1897, 2328, 2330, 2335, 2336. All are poly with p = 1: dark, inactive cells, which is a genuine defect and not corruption. **They are kept.**
- 15 cells have > 1% pixels saturated at 255 (max 16.2%, #639). 0 cells are > 50% black. **No images removed.**

Figure: `fig03_intensity_stats`.

## 3. Sequential-filename block check: the files are stored module by module

- `labels.csv` is in strict filename order (`cell0001`…`cell2624`).
- The module type comes in **10 contiguous runs**: 60, 300, 180, 360, 714, 530, 72, 180, 48 and 180 cells. Seven of these are exact multiples of 60 (a 6×10 module).
- Cutting each run into 60-cell blocks, with the last block of a run absorbing the remainder, gives **exactly 44 pseudo-modules**. That matches the README's "44 different solar modules". Sizes: 40 × 60, plus one each of 72, 54, 50 and 48.
- **Alignment test** (cells 1–900, where every run is a multiple of 60): the ratio of between-block to within-block brightness variance for 60-cell blocks **peaks at offset 0 (23.35)**, against a median of 13.11 for the other 59 offsets (`fig05_block_alignment`).
- Across inferred boundaries, consecutive cells differ much more than within a block:
  - mean-brightness jump: 23.26 vs 7.57 (median)
  - pixel correlation: 0.579 vs 0.782 (median)
- Defect rate varies strongly by pseudo-module, from 0% to 93.3% (`fig04_module_blocks`). This is why module leakage matters: a model can partly learn a module's appearance.

**Caveat:** this is strong circumstantial evidence, not ground truth. Boundaries inside the 714-cell and 530-cell runs, where non-60 modules sit, are uncertain. Section 4 corrects for that.

## 4. Near-identical cell check

**Method:**
1. A 64-bit pHash proposes candidates (Hamming distance ≤ 8): 4,446 pairs.
2. A candidate is confirmed as **near-identical** if its *structure-residual* correlation is r ≥ 0.90. The residual is the image minus the mean cell of its type, at 100×100.

Raw pixel correlation was rejected: shared busbar layout makes unrelated mono cells correlate (an earlier run with r ≥ 0.95 flagged 1,772 pairs).

**Calibration:** random pairs from *different* leakage groups have residual r at the 99.99th percentile of 0.826. That is below the 0.90 threshold (`fig07_residual_r_calibration`).

**Results:**
- **1,079 near-identical pairs**, covering 835 cells.
- **86.9% of the pairs are within the same pseudo-module.** These are physically distinct neighbouring cells, typically poly wafers sliced next to each other from the same ingot, with matching grain patterns (`fig08`). They are not duplicated files: **17.3% of the pairs have different labels**.
- **Cross-module links** (≥ 3 pairs between two pseudo-modules) merge 44 pseudo-modules into **36 leakage groups**.
  - Most links join adjacent pseudo-modules (16–17, 20–22, 24–26, 33–35), which points to misplaced block boundaries.
  - One link is **non-adjacent: pseudo-modules 29 ↔ 38, 30 pairs at a constant offset of 542 cells** (std 0.9). This is consistent with the same module, or an ingot-sister module, appearing twice in the dataset.
- **Leakage under the LOCKED split:** 471 near-identical pairs straddle train/val/test. 100% of test cells share a leakage group with train cells.

## 5. Splits

| | train | val | test | defective % (train / val / test) | test cells sharing a group with train |
|---|---:|---:|---:|---|---:|
| **Locked** `elpv_split_seed42.csv` | 1836 | 394 | 394 | 31.26 / 31.22 / 31.47 | 100% |
| **Candidate** `elpv_split_grouped_seed42.csv` | 1832 | 300 | 492 | 30.51 / 33.67 / 32.72 | 0% (0 near-identical pairs cross splits) |

- The grouped split assigns whole leakage groups using a seeded search (20,000 trials, seed 42) for size and stratum balance.
- With only 36 groups, balance is imperfect: mono defective rate is 32.2% in train, 34.2% in val and 43.2% in test, and val has only 3 mono cells at p = 1/3. Full table: `results/tables/eda_split_balance.csv`.

## 6. Limitation statement (for the report)

> ELPV provides no module identifiers. We inferred 44 pseudo-modules from file order (cells are stored module by module) and merged them into 36 leakage groups using near-identical cell pairs. A random cell-level split places cells from the same module, including near-identical neighbouring cells, in both train and test. Results on such a split may therefore overestimate performance on unseen modules. The inferred grouping is a hypothesis and not ground truth.
