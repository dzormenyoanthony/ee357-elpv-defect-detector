# Data

## Source: ELPV dataset (the only dataset used in Phases 2–5)

- Repo: https://github.com/zae-bayern/elpv-dataset, pinned commit `9fbc5dab1232d19c65aa2d541eefd08b7683157d`
- 2,624 electroluminescence (EL) images of solar cells, 300×300 px, 8-bit grayscale (verified: all 2,624 are PIL mode `L`, 300×300).
- The README says the cells were "extracted from 44 different solar modules". No per-image module ID is provided.
- Labels (`src/elpv_dataset/data/labels.csv`): whitespace-separated, **no header**, columns `path prob type`.
  - `prob` is the annotators' defect probability and takes exactly 4 values: 0, 1/3, 2/3, 1.
    We call these **defect-confidence levels** (never "severity").
  - `type` is `mono` or `poly`.

### Fetch

```bash
python scripts/fetch_data.py      # clones into data/raw/elpv-dataset (gitignored) at the pinned commit
```

On Kaggle/Colab the notebooks clone the repo themselves and set `ELPV_DIR`.

### License and citation

Images are under CC BY-NC-SA 4.0 and code under Apache 2.0 (non-commercial academic use is fine for this course).
Cite (verbatim from the dataset README):

1. Buerhop-Lutz, C.; Deitsch, S.; Maier, A.; Gallwitz, F.; Berger, S.; Doll, B.; Hauch, J.; Camus, C. & Brabec, C. J. *A Benchmark for Visual Identification of Defective Solar Cells in Electroluminescence Imagery.* EU PVSEC, 2018. DOI: 10.4229/35thEUPVSEC20182018-5CV.3.15
2. Deitsch, S., Buerhop-Lutz, C., Sovetkin, E., Steland, A., Maier, A., Gallwitz, F., & Riess, C. (2021). *Segmentation of photovoltaic module cells in uncalibrated electroluminescence images.* Machine Vision and Applications, 32(4). DOI: 10.1007/s00138-021-01191-9
3. Deitsch, S.; Christlein, V.; Berger, S.; Buerhop-Lutz, C.; Maier, A.; Gallwitz, F. & Riess, C. *Automatic classification of defective photovoltaic module cells in electroluminescence images.* Solar Energy, 2019, 185, 455-468. DOI: 10.1016/j.solener.2019.02.067

## `splits/` (committed: every teammate and every notebook uses these exact files)

| File | What it is |
|---|---|
| `elpv_split_seed42.csv` | **LOCKED.** Random cell-level split, 70/15/15, stratified by level × type, seed 42 (1836 / 394 / 394). |
| `elpv_split_grouped_seed42.csv` | Whole *leakage groups* per split (1832 / 300 / 492). Used for the Phase 3 (v1) T1 grouped runs. |
| `elpv_gcv6_seed42.csv` | **Grouped 6-fold CV** (Phase 4, protocol v2): the 36 leakage groups in 6 folds of 6 groups (360–590 cells per fold); column `fold`. |
| `near_identical_candidates.csv` | pHash candidate pairs with structure-residual r and the near-identical verdict. |

Columns of the split CSVs: `cell_id, path, prob, level (0-3), binary (prob>=0.5), type, pseudo_module, leakage_group, split`
(the grouped-CV file has `fold` instead of `split`).

- `pseudo_module` is an **inferred** source module (cells appear stored module by module, 60 per module). It is a hypothesis, not ground truth.
- `leakage_group` merges pseudo-modules linked by ≥3 near-identical cell pairs.

See `reports/phase2_eda.md` for the evidence. Regenerate with `python scripts/make_splits.py`; the output is deterministic.
