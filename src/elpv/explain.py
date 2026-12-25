"""Grad-CAM explanations and the Adebayo et al. (2018) model-parameter randomisation sanity check.

Single-output models only (T1 binary logit or T3 regression output): the Grad-CAM target is that output.
Requires `pytorch-grad-cam` (pip install grad-cam). Runs in the cloud notebook; CPU is fine for a few cells.
"""
import copy

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.stats import spearmanr

from .train import CellDataset, task_targets

# Last convolutional stage per architecture family (timm module names).
TARGET_LAYERS = {"resnet": "layer4", "efficientnet": "conv_head", "convnext": "stages"}
# Cascading randomisation order, top (output) -> bottom (input).
CASCADE = {
    "resnet": ["fc", "layer4", "layer3", "layer2", "layer1", "conv1"],
    "efficientnet": ["classifier", "conv_head", "blocks.6", "blocks.5", "blocks.4", "blocks.3", "blocks.2",
                     "blocks.1", "blocks.0", "conv_stem"],
    "convnext": ["head", "stages.3", "stages.2", "stages.1", "stages.0", "stem"],
}


def family(model_name: str) -> str:
    for f in TARGET_LAYERS:
        if model_name.startswith(f):
            return f
    raise ValueError(f"no Grad-CAM target layer defined for {model_name}")


def target_layer(model: nn.Module, model_name: str) -> nn.Module:
    m = getattr(model, TARGET_LAYERS[family(model_name)])
    return m[-1] if isinstance(m, (nn.Sequential, nn.ModuleList)) else m


def select_cells(test_pred: pd.DataFrame, n_per: int = 6) -> pd.DataFrame:
    """Most confident TP, highest-scoring FP, lowest-scoring FN; n_per per (category, type)."""
    p = test_pred.assign(pred=(test_pred["binary_score"] >= 0.5).astype(int))
    rules = {"TP": (p["binary"] == 1) & (p["pred"] == 1), "FP": (p["binary"] == 0) & (p["pred"] == 1),
             "FN": (p["binary"] == 1) & (p["pred"] == 0)}
    out = []
    for cat, mask in rules.items():
        for t in ("mono", "poly"):
            g = p[mask & (p["type"] == t)].sort_values("binary_score", ascending=(cat == "FN"))
            out.append(g.head(n_per).assign(category=cat, rank=np.arange(min(n_per, len(g)))))
    return pd.concat(out, ignore_index=True)


def false_positives(test_pred: pd.DataFrame, cell_type: str, max_n: int = 24) -> tuple:
    """All test false positives of one cell type, highest score first (capped at max_n), plus counts.

    Returns (rows, counts) with counts = {type, negatives, false_positives, fp_rate, shown}.
    """
    p = test_pred[test_pred["type"] == cell_type]
    neg = p[p["binary"] == 0]
    fp = neg[neg["binary_score"] >= 0.5].sort_values("binary_score", ascending=False)
    rows = fp.head(max_n).assign(category=f"FP_{cell_type}", rank=lambda d: np.arange(len(d)))
    counts = {"type": cell_type, "negatives": len(neg), "false_positives": len(fp),
              "fp_rate": round(len(fp) / max(len(neg), 1), 4), "shown": len(rows)}
    return rows, counts


def input_batch(images: np.ndarray, rows: pd.DataFrame, task: str, img_size: int) -> torch.Tensor:
    """Eval-mode preprocessing (no augmentation) for the given rows; rows need column `idx` (image index)."""
    ds = CellDataset(images[rows["idx"].to_numpy()], task_targets(rows, task), train=False, img_size=img_size)
    return torch.stack([ds[i][0] for i in range(len(ds))])


def gradcam(model: nn.Module, model_name: str, x: torch.Tensor, device, batch: int = 16) -> np.ndarray:
    """(N, H, W) Grad-CAM maps in [0, 1] for the single model output."""
    from pytorch_grad_cam import GradCAM
    from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

    model = model.to(device).eval()
    maps = []
    with GradCAM(model=model, target_layers=[target_layer(model, model_name)]) as cam:
        for i in range(0, len(x), batch):
            xb = x[i:i + batch].to(device)
            maps.append(cam(input_tensor=xb, targets=[ClassifierOutputTarget(0)] * len(xb)))
    return np.concatenate(maps).astype(np.float32)


def _reinit(module: nn.Module, seed: int):
    torch.manual_seed(seed)
    for m in module.modules():
        if hasattr(m, "reset_parameters"):
            m.reset_parameters()          # conv/linear/norm layers (BatchNorm also resets running stats)
    for name, prm in module.named_parameters(recurse=True):
        if name.endswith("gamma"):        # ConvNeXt layer-scale parameters have no reset_parameters()
            nn.init.normal_(prm, 1e-6, 1e-7)


def _spearman(a: np.ndarray, b: np.ndarray, size: int = 30) -> float:
    """Spearman rank correlation of two maps after average-pooling to size x size."""
    def pool(m):
        h, w = m.shape
        m = m[: h - h % size, : w - w % size]
        return m.reshape(size, m.shape[0] // size, size, m.shape[1] // size).mean((1, 3)).ravel()
    r = spearmanr(pool(a), pool(b)).statistic
    return float(r) if np.isfinite(r) else 0.0


def cascading_randomization(model: nn.Module, model_name: str, x: torch.Tensor, device, seed: int = 0):
    """Adebayo et al. (2018): re-initialise layers top-down, cumulatively, and compare Grad-CAM maps
    with the trained model's maps. Maps that stay similar under randomisation are not model-faithful.

    Returns (summary DataFrame [stage, layers_randomised, spearman_mean, spearman_std], maps per stage).
    """
    base = gradcam(model, model_name, x, device)
    rows = [{"stage": 0, "randomised_through": "none (trained)", "spearman_mean": 1.0, "spearman_std": 0.0}]
    maps = {"none (trained)": base}
    m = copy.deepcopy(model)
    names = dict(m.named_modules())
    for k, layer in enumerate(CASCADE[family(model_name)], start=1):
        if layer not in names:
            continue
        _reinit(names[layer], seed + k)
        cur = gradcam(m, model_name, x, device)
        r = np.array([_spearman(base[i], cur[i]) for i in range(len(x))])
        rows.append({"stage": k, "randomised_through": layer, "spearman_mean": float(r.mean()),
                     "spearman_std": float(r.std(ddof=1)) if len(r) > 1 else 0.0})
        maps[layer] = cur
    return pd.DataFrame(rows), maps


def plot_category_grid(images, sel: pd.DataFrame, cams: np.ndarray, category: str, title: str):
    """Rows: mono image, mono Grad-CAM, poly image, poly Grad-CAM; one column per selected cell."""
    import matplotlib.pyplot as plt
    from .plots import TYPE_COLORS

    sub = sel[sel["category"] == category]
    n = max(1, int(sub.groupby("type").size().max())) if len(sub) else 1
    fig, axes = plt.subplots(4, n, figsize=(1.75 * n, 7.4), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for r, t in enumerate(("mono", "poly")):
        st = sub[sub["type"] == t]
        for c, (_, row) in enumerate(st.iterrows()):
            img = images[row["idx"]]
            cam = cams[row["cam_row"]]
            a0, a1 = axes[2 * r, c], axes[2 * r + 1, c]
            a0.imshow(img, cmap="gray", vmin=0, vmax=255)
            a0.set_title(f"#{row['cell_id']} p={row['prob']:.2f}\nscore {row['binary_score']:.2f}", fontsize=7,
                         color=TYPE_COLORS[t])
            a1.imshow(img, cmap="gray", vmin=0, vmax=255)
            a1.imshow(np.array(cam), cmap="inferno", alpha=0.45, vmin=0, vmax=1,
                      extent=(0, img.shape[1], img.shape[0], 0))
        if len(st) == 0:
            axes[2 * r, 0].text(0.5, 0.5, f"no {t} {category} cells", ha="center", va="center", fontsize=8,
                                transform=axes[2 * r, 0].transAxes)
        axes[2 * r, 0].text(-0.08, 0.5, t, rotation=90, ha="right", va="center", fontsize=10, weight="bold",
                            color=TYPE_COLORS[t], transform=axes[2 * r, 0].transAxes)
    fig.suptitle(title, weight="bold", fontsize=10)
    fig.tight_layout()
    return fig


def plot_fp_panel(images, rows: pd.DataFrame, cams: np.ndarray, counts: dict, title: str, per_row: int = 8):
    """Every (shown) false positive of one cell type: image above its Grad-CAM overlay, highest score first.
    The subtitle states how many FPs exist, so a small count is visible as a limitation on the figure itself."""
    import matplotlib.pyplot as plt
    from .plots import TYPE_COLORS

    t = counts["type"]
    n = max(len(rows), 1)
    n_cols = min(per_row, n)
    n_blocks = -(-n // n_cols)
    fig, axes = plt.subplots(2 * n_blocks, n_cols, figsize=(1.75 * n_cols, 3.7 * n_blocks + 0.6), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for i, (_, row) in enumerate(rows.iterrows()):
        b, c = divmod(i, n_cols)
        img = images[row["idx"]]
        a0, a1 = axes[2 * b, c], axes[2 * b + 1, c]
        a0.imshow(img, cmap="gray", vmin=0, vmax=255)
        a0.set_title(f"#{row['cell_id']} p={row['prob']:.2f}\nscore {row['binary_score']:.2f}", fontsize=7,
                     color=TYPE_COLORS[t])
        a1.imshow(img, cmap="gray", vmin=0, vmax=255)
        a1.imshow(np.array(cams[row["cam_row"]]), cmap="inferno", alpha=0.45, vmin=0, vmax=1,
                  extent=(0, img.shape[1], img.shape[0], 0))
    if rows.empty:
        axes[0, 0].text(0.5, 0.5, f"no {t} false positives", ha="center", va="center", fontsize=9,
                        transform=axes[0, 0].transAxes)
    sub = (f"{counts['false_positives']} {t} false positives among {counts['negatives']} negative (p < 0.5) {t} test cells "
           f"(FP rate {100 * counts['fp_rate']:.1f}%); showing {counts['shown']}, highest score first")
    fig.suptitle(f"{title}\n{sub}", weight="bold", fontsize=10)
    fig.tight_layout()
    return fig


def plot_sanity(images, cells: pd.DataFrame, maps: dict, summary: pd.DataFrame, title: str):
    """Left: example maps under cumulative randomisation; right: mean Spearman rho vs stage."""
    import matplotlib.pyplot as plt
    from .plots import INK_2, TYPE_COLORS

    stages = list(maps)
    n_ex = min(4, len(cells))
    fig = plt.figure(figsize=(1.6 * len(stages) + 4.2, 1.7 * n_ex + 0.8))
    gs = fig.add_gridspec(n_ex, len(stages) + 2, width_ratios=[1] * len(stages) + [0.25, 2.4])
    for i in range(n_ex):
        img = images[cells.iloc[i]["idx"]]
        for j, s in enumerate(stages):
            ax = fig.add_subplot(gs[i, j])
            ax.imshow(img, cmap="gray", vmin=0, vmax=255)
            ax.imshow(maps[s][i], cmap="inferno", alpha=0.5, vmin=0, vmax=1,
                      extent=(0, img.shape[1], img.shape[0], 0))
            ax.axis("off")
            if i == 0:
                ax.set_title(s if j == 0 else f"+ {s}", fontsize=7)
    ax = fig.add_subplot(gs[:, -1])
    ax.errorbar(summary["stage"], summary["spearman_mean"], yerr=summary["spearman_std"], color=TYPE_COLORS["mono"],
                marker="o", ms=4, lw=2, capsize=2)
    ax.axhline(0, color=INK_2, lw=0.8, ls=":")
    ax.set_xticks(summary["stage"], summary["randomised_through"], rotation=60, ha="right", fontsize=7)
    ax.set_ylabel("Spearman ρ vs trained map")
    ax.set_title("Cascading randomisation (top → bottom)", fontsize=9)
    fig.suptitle(title, weight="bold", fontsize=10)
    fig.tight_layout()
    return fig
