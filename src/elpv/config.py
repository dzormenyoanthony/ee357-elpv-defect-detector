"""Project-wide constants. Change values here, never hard-code them elsewhere."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

# ELPV dataset location. On Kaggle/Colab set ELPV_DIR to the cloned repo root.
ELPV_REPO_URL = "https://github.com/zae-bayern/elpv-dataset.git"
ELPV_COMMIT = "9fbc5dab1232d19c65aa2d541eefd08b7683157d"  # commit used for all reported results
ELPV_DIR = Path(os.environ.get("ELPV_DIR", ROOT / "data" / "raw" / "elpv-dataset"))
ELPV_DATA_DIR = ELPV_DIR / "src" / "elpv_dataset" / "data"  # holds labels.csv and images/

SPLITS_DIR = ROOT / "data" / "splits"
SPLIT_CSV = SPLITS_DIR / "elpv_split_seed42.csv"
GROUPED_SPLIT_CSV = SPLITS_DIR / "elpv_split_grouped_seed42.csv"
GCV_CSV = SPLITS_DIR / "elpv_gcv6_seed42.csv"  # 6-fold grouped CV over leakage groups (protocol v2)
GCV_FOLDS = 6

RESULTS_DIR = ROOT / "results"
RUNS_DIR = RESULTS_DIR / "runs"
FIGURES_DIR = RESULTS_DIR / "figures"
TABLES_DIR = RESULTS_DIR / "tables"

# Locked decisions (see CLAUDE.md)
SPLIT_SEED = 42
TRAIN_SEEDS = (42, 43, 44)
SPLIT_FRACS = (0.70, 0.15, 0.15)  # train, val, test
BINARY_THRESHOLD = 0.5            # T1: defective if prob >= 0.5
N_LEVELS = 4                      # T2/T3: defect-confidence levels {0, 1/3, 2/3, 1}
LEVEL_NAMES = ("0", "1/3", "2/3", "1")
TYPES = ("mono", "poly")

# Pseudo-module reconstruction (Phase 2 finding): cells appear stored module by module.
CELLS_PER_MODULE = 60
