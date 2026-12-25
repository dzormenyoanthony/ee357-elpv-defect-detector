# EL Solar-Cell Defect Detection (EE 357, Group 31, KNUST)

Deep-learning defect detection on **electroluminescence (EL)** images of solar cells (ELPV dataset). The project:

- compares binary (T1), 4-class (T2) and ordinal/regression (T3) framings of the ELPV defect-confidence labels;
- compares three ImageNet-pretrained CNNs (ResNet18, EfficientNet-B0, ConvNeXt-Tiny) under one protocol;
- breaks every result down by mono vs. polycrystalline cells;
- reports both a random cell-level split and a module-grouped 6-fold CV, because ELPV cells from one module leak across random splits;
- explains the chosen model with Grad-CAM, plus a weight-randomisation sanity check.

**Headline (all numbers from `results/tables/`).**
- **Best model:** ConvNeXt-Tiny, chosen on validation.
- **T1 test, locked split:** F1 0.810 ± 0.008 and ROC-AUC 0.939 ± 0.009 over 3 seeds.
- **Module-grouped 6-fold CV (out-of-fold):** F1 0.758 and ROC-AUC 0.904.

Live demo: https://ee357-elpv-defect-detector.streamlit.app/. Full write-up: [`reports/technical_report.md`](reports/technical_report.md). Project rules and decisions: [`CLAUDE.md`](CLAUDE.md). Status: [`PROGRESS.md`](PROGRESS.md).

## 1. Setup (local, CPU only, about 5 minutes)

Requires Python ≥ 3.10 (the results were produced with 3.14.7) and git.

```bash
git clone <repo-url> && cd <repo>
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt     # Windows
# Linux/macOS: use .venv/bin/python everywhere below
.venv/Scripts/python -I scripts/fetch_data.py               # clones ELPV (~184 MB) at the pinned commit into data/raw/
```

`-I` (isolated mode) is deliberate: downloaded data is treated as untrusted and only ever lives in `data/raw/` (gitignored).

## 2. Reproduce every committed table and figure (CPU, no GPU needed)

The GPU outputs (per-run predictions and metrics) are committed under `results/runs/` and `results/gradcam/`. Everything downstream can be regenerated locally:

| Step | Command | Writes |
|---|---|---|
| Splits (deterministic) | `.venv/Scripts/python -I scripts/make_splits.py` | `data/splits/*.csv` (identical to the committed files) |
| EDA | `.venv/Scripts/python -I scripts/run_eda.py` | `results/tables/eda_*`, `results/figures/fig01–fig08` |
| Check the run outputs | `.venv/Scripts/python -I scripts/validate_runs.py` | console; must end with "78/78 runs valid" |
| Summary tables | `.venv/Scripts/python -I scripts/analyze_results.py` | `summary_val`, `summary_test`, `summary_gcv`, `runs_all` |
| Error analysis | `.venv/Scripts/python -I scripts/error_analysis.py --protocol v2 --model convnext_tiny --img-size 300` | `results/figures|tables/v2_convnext_tiny_300_*` |
| Grad-CAM summary | `.venv/Scripts/python -I scripts/gradcam_analysis.py --model convnext_tiny` | `results/tables/gradcam_convnext_tiny_mass*.csv` |
| Literature table | `.venv/Scripts/python -I scripts/literature_table.py` | `results/tables/literature_comparison.{csv,md}` |

The error analysis also accepts the other combinations used in the reports: `--model resnet18 --img-size 300`, `--model resnet18 --img-size 224`, `--model efficientnet_b0 --img-size 300`, and `--protocol v1 --model resnet18 --img-size 224`.

**Validator warnings.** `validate_runs.py` prints `WARN` for 8 EfficientNet-B0 runs. These are valid: only ROC/PR-AUC differ, because scores were stored at 6 decimals. Every table recomputes metrics from `predictions.csv`. See `reports/phase4_efficientnet_b0_v2.md` §0.

## 3. Re-running the GPU training (Kaggle primary, Colab compatible)

Every notebook is self-contained. It clones ELPV at the pinned commit, inlines the `src/elpv` code and the committed splits (verified by SHA-256), trains, and zips the outputs.

1. Upload the notebook to Kaggle. Under Settings, select **GPU T4 x1** (or P100) and turn **Internet on**.
2. Choose **Save Version → Save & Run All (Commit)**.
3. Download the zip from the version's **Output** tab and extract it into `results/`. On Windows: `Expand-Archive <zip> -DestinationPath results -Force`.
4. Run `validate_runs.py` and then the analysis steps in §2.

| Notebook | What it trains | Output zip → destination | T4 time used |
|---|---|---|---|
| `02_baseline_resnet18.ipynb` | protocol v1 baseline (Phase 3 record), 12 runs | `elpv_resnet18_runs.zip` → `results/runs/` | 1,268 s |
| `03a_resnet18_v2.ipynb` | v2: T1/T2/T3 × 3 seeds, T1 at 224 px × 3 seeds, 12 grouped-CV runs | `elpv_resnet18_v2_runs.zip` → `results/runs/` | 3,730 s |
| `03b_efficientnet_b0_v2.ipynb` | v2: 9 locked-split runs + 12 grouped-CV runs | `elpv_efficientnet_b0_v2_runs.zip` → `results/runs/` | 3,647 s |
| `03c_convnext_tiny_v2.ipynb` | v2: 9 locked-split runs + 12 grouped-CV runs | `elpv_convnext_tiny_v2_runs.zip` → `results/runs/` | 6,470 s |
| `04_gradcam.ipynb` | retrains ConvNeXt-Tiny T1 seed 42 with a checkpoint; Grad-CAM + sanity check | `elpv_gradcam_convnext_tiny.zip` → `results/gradcam/convnext_tiny/` | 294 s |

- If a session times out, re-run the same notebook: finished runs are skipped.
- **Never edit an `.ipynb` by hand.** Edit `src/elpv/` or `scripts/build_notebooks.py`, then regenerate with `.venv/Scripts/python -I scripts/build_notebooks.py`.
- **Optional local smoke test.** Install `requirements-dev.txt` (CPU torch) and execute a notebook with `ELPV_DRY_RUN=1`. It trains on a tiny subsample, and its numbers must never be reported.

## 4. Running the live demo (Streamlit, CPU)

`app/app.py` runs the selected ConvNeXt-Tiny model (T1, 300 px, seed 42) in the browser. It shows the prediction, the defect score, an adjustable threshold and a Grad-CAM overlay. It uses exactly the preprocessing and Grad-CAM code behind the reported results.

**Online:** https://ee357-elpv-defect-detector.streamlit.app/ (Streamlit Community Cloud; a sleeping app takes about a minute to wake).

**Locally:**

1. **Install** (Python 3.12–3.14, CPU; the file already points pip at the CPU-only PyTorch wheels):

   ```bash
   .venv/Scripts/python -m pip install -r app/requirements.txt
   ```

2. **Launch** from the repo root:

   ```bash
   .venv/Scripts/python -m streamlit run app/app.py
   ```

   The app opens at http://localhost:8501.

**Checkpoint.**
- On first start, if `models/convnext_tiny_t1_seed42.pt` is missing, the app downloads it (111 MB) from this repository's **v1.0 release**.
- The file is kept only if its size and SHA-256 match.
- The app then re-scores the six bundled test cells and shows **Checkpoint verified** when they match the committed seed-42 predictions, or a red warning when they don't.
- To provide the file manually, download `convnext_tiny_t1_seed42.pt` from the release and save it in `models/`.
- To retrieve the original checkpoint from the notebook 04 Kaggle output, take `gradcam/convnext_tiny/run/convnext_tiny-300_t1_locked_seed42_v2/checkpoints/best.pt`. The current notebook also copies it to the top-level file `convnext_tiny_t1_seed42.pt`.

**Sample cells.** The six demo cells ship in `app/samples/` (ELPV images, CC BY-NC-SA 4.0, attribution in `app/samples/README.md`), so the demo needs neither the dataset clone nor any manual download. Uploads accept PNG, JPG, BMP and TIFF.

**Deploying to Streamlit Community Cloud:**
- At https://share.streamlit.io choose **Create app → Deploy a public app from GitHub**.
- Settings: repository `dzormenyoanthony/ee357-elpv-defect-detector`, branch `main`, main file path `app/app.py`.
- Under **Advanced settings**, choose Python **3.12** or newer.
- Dependencies come from `app/requirements.txt`, which sits next to the entrypoint, and the theme from `.streamlit/config.toml`.

## 5. Layout

| Path | Contents |
|---|---|
| `src/elpv/` | Shared package: `config` (all constants), `data` (loading, splits), `dedup` (near-identical cells), `metrics`, `train` (two-stage timm fine-tuning), `explain` (Grad-CAM), `plots` |
| `scripts/` | Command-line entry points (each has a docstring saying how to run it) |
| `notebooks/` | Generated Kaggle/Colab notebooks |
| `app/` | Streamlit live demo (`app.py`, its own `requirements.txt`, six sample cells in `samples/`); theme in `.streamlit/config.toml` |
| `models/` | Demo checkpoint `convnext_tiny_t1_seed42.pt` (gitignored; auto-downloaded from release v1.0; see `models/README.md`) |
| `data/` | `README.md` (source, licence, citations), committed `splits/`, gitignored `raw/` |
| `results/runs/<run>/` | Per-run `config.json`, `metrics.json`, `predictions.csv`, `history.csv` |
| `results/gradcam/convnext_tiny/` | Grad-CAM figures, maps, selected cells, sanity check |
| `results/tables/`, `results/figures/` | Generated by scripts only; never hand-edited |
| `reports/` | Phase write-ups, `technical_report.md`, `slides_outline.md`, `task_split.md` |

## 6. Rules every teammate follows

- **No number without a source.** Every number in the report or slides must trace to a file in `results/` or to a quoted publication.
- **Use the right term for the labels.** ELPV `prob` values (0, 1/3, 2/3, 1) are **defect-confidence levels**, never "severity".
- **Choose models on validation only.** The test set is reported, never tuned on.
- **Always say which split a number comes from:** locked (cell-level) or grouped CV (module-level).

## 7. Dataset and licence

The dataset is ELPV (Buerhop-Lutz et al. 2018; Deitsch et al. 2019, 2021). Its images are licensed CC BY-NC-SA 4.0 (non-commercial use only). Citations are in [`data/README.md`](data/README.md).

- **Code** (`src/`, `scripts/`, `app/app.py`, `notebooks/`, configuration files): [MIT License](LICENSE).
- **ELPV-derived material** (the images including `app/samples/`, the trained weights in release v1.0, `data/splits/`, and per-cell predictions and Grad-CAM maps under `results/`): **CC BY-NC-SA 4.0**. Use is non-commercial only, with attribution and share-alike. See the scope note in [`LICENSE`](LICENSE).
