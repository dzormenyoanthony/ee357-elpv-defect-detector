"""Shared figure style and save helper (300-dpi PNG + vector PDF)."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Fixed categorical order: mono = slot 1 (blue), poly = slot 2 (orange). Never swap.
TYPE_COLORS = {"mono": "#2a78d6", "poly": "#eb6834"}
SPLIT_COLORS = {"train": "#2a78d6", "val": "#eb6834", "test": "#1baf7a"}
# Sequential single-hue (blue, light -> dark) for the 4 defect-confidence levels.
LEVEL_COLORS = ("#b9d3f3", "#7aa9e6", "#2a78d6", "#1b4f8f")
INK, INK_2, GRID = "#0b0b0b", "#52514e", "#e4e3df"


def apply_style():
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 300, "savefig.bbox": "tight",
        "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold",
        "axes.edgecolor": INK_2, "axes.labelcolor": INK, "text.color": INK,
        "xtick.color": INK_2, "ytick.color": INK_2,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
        "legend.frameon": False,
    })


def save(fig, name: str, out_dir: Path):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"{name}.{ext}")
    plt.close(fig)
    return out_dir / f"{name}.png"
