# EL Solar-Cell Defect Detection (EE 357, Group 31, KNUST)

Deep-learning defect detection on **electroluminescence (EL)** images of solar cells (ELPV dataset). The project:

- compares binary, 4-class and ordinal/regression framings of the ELPV defect-confidence labels;
- breaks every result down by mono vs. polycrystalline cells;
- explains predictions with Grad-CAM.

Project rules and locked decisions: [`CLAUDE.md`](CLAUDE.md). Status: [`PROGRESS.md`](PROGRESS.md).

## Quickstart (local, CPU only)

```bash
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt     # Linux/mac: .venv/bin/python
.venv/Scripts/python -I scripts/fetch_data.py               # clone ELPV (~184 MB) into data/raw/
.venv/Scripts/python -I scripts/make_splits.py              # regenerate data/splits/*.csv (deterministic)
.venv/Scripts/python -I scripts/run_eda.py                  # tables -> results/tables, figures -> results/figures
```

## GPU training (Kaggle/Colab)

`notebooks/02_baseline_resnet18.ipynb` is fully self-contained. Upload it to Kaggle, turn on a GPU and Internet, and run all cells.
Then extract `elpv_resnet18_runs.zip` into `results/` (it already contains `runs/…`), and run:

```bash
.venv/Scripts/python -I scripts/analyze_results.py
```

Notebooks are generated with `python scripts/build_notebooks.py`; edit `src/elpv/`, not the `.ipynb`.
Optional local CPU smoke test: install `requirements-dev.txt`, then execute the notebook with `ELPV_DRY_RUN=1`.

## Layout

| Path | Contents |
|---|---|
| `src/elpv/` | Shared package: config, data loading/splits, near-duplicate detection, plotting |
| `scripts/` | Command-line entry points |
| `notebooks/` | Self-contained Kaggle/Colab notebooks |
| `data/` | `README.md` (source, license, citations), committed `splits/`, gitignored `raw/` |
| `results/` | `runs/` (cloud outputs), `figures/`, `tables/` |
| `reports/` | Phase write-ups, technical report, slides outline, task split |

## Dataset

ELPV (Buerhop-Lutz et al. 2018; Deitsch et al. 2019, 2021). Images are under CC BY-NC-SA 4.0. See [`data/README.md`](data/README.md).
