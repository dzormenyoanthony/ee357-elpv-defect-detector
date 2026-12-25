"""Error analysis on test predictions: confusion matrices, ROC/PR with seed bands,
errors by defect-confidence level, and errors per inferred module.

    python scripts/error_analysis.py [--protocol v1] [--model resnet18] [--img-size 224]

Uses results/runs/*/predictions.csv (test rows only; grouped-CV runs are pooled out-of-fold).
Writes results/figures/<tag>_*.{png,pdf} and results/tables/<tag>_*.csv, tag = <protocol>_<model>_<img>.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import precision_recall_curve, roc_curve  # noqa: E402

from elpv import config, plots  # noqa: E402
from elpv.plots import INK, INK_2, TYPE_COLORS  # noqa: E402

PART_COLORS = {"overall": INK, "mono": TYPE_COLORS["mono"], "poly": TYPE_COLORS["poly"]}
LEVELS = list(config.LEVEL_NAMES)
TASK_LABEL = {"t1": "T1 binary", "t2": "T2 4-class", "t3": "T3 ordinal"}
SPLIT_LABEL = {"locked": "locked", "grouped": "grouped", "gcv": "grouped CV (OOF)"}


def load_runs(runs_dir: Path, protocol: str, model: str, img_size: int) -> pd.DataFrame:
    """Concatenate test predictions of matching runs, tagged with task/split/seed/fold."""
    frames = []
    for f in sorted(runs_dir.glob("*/config.json")):
        c = json.loads(f.read_text())
        if (c.get("protocol", "v1") != protocol or c["model_name"] != model
                or c["img_size"] != img_size):
            continue
        p = pd.read_csv(f.parent / "predictions.csv")
        p = p[p["split"] == "test"].assign(task=c["task"], split_name=c["split_name"], seed=c["seed"],
                                           fold=c.get("fold"), run=f.parent.name)
        frames.append(p)
    if not frames:
        sys.exit(f"no runs for protocol={protocol} model={model} img={img_size}")
    return pd.concat(frames, ignore_index=True)


def groups_of(df):
    """(task, split) panels, each a list of per-seed prediction frames (CV folds pooled per seed)."""
    out = {}
    for (task, split), g in df.groupby(["task", "split_name"], sort=True):
        out[(task, split)] = [s for _, s in g.groupby("seed")]
    return out


def binary_confusions(G, tag):
    keys = list(G)
    rows = []
    fig, axes = plt.subplots(len(keys), 3, figsize=(7.2, 2.3 * len(keys)), squeeze=False)
    for r, k in enumerate(keys):
        pooled = pd.concat(G[k])
        for c, part in enumerate(("overall", "mono", "poly")):
            g = pooled if part == "overall" else pooled[pooled["type"] == part]
            y, yh = g["binary"].to_numpy(), (g["binary_score"] >= 0.5).astype(int).to_numpy()
            cm = np.array([[((y == a) & (yh == b)).sum() for b in (0, 1)] for a in (0, 1)])
            rows.append({"task": k[0], "split": k[1], "part": part, "tn": cm[0, 0], "fp": cm[0, 1],
                         "fn": cm[1, 0], "tp": cm[1, 1], "n_seeds": len(G[k])})
            ax = axes[r, c]
            norm = cm / cm.sum(1, keepdims=True)
            ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
            for a in range(2):
                for b in range(2):
                    ax.text(b, a, f"{cm[a, b]}\n{norm[a, b]:.0%}", ha="center", va="center", fontsize=8,
                            color="white" if norm[a, b] > 0.55 else INK)
            ax.set_xticks([0, 1], ["pred OK", "pred defect"], fontsize=7)
            ax.set_yticks([0, 1], ["true OK", "true defect"], fontsize=7)
            ax.grid(False)
            ax.set_title(f"{TASK_LABEL[k[0]]}, {SPLIT_LABEL[k[1]]}: {part}", fontsize=8)
    fig.suptitle("Binary decisions at p̂ ≥ 0.5 (test, counts summed over seeds)", weight="bold")
    fig.tight_layout()
    plots.save(fig, f"{tag}_confusion_binary", config.FIGURES_DIR)
    pd.DataFrame(rows).to_csv(config.TABLES_DIR / f"{tag}_confusion_binary.csv", index=False)


def level_confusions(G, tag):
    keys = [k for k in G if k[0] in ("t2", "t3")]
    if not keys:
        return
    cols = [(k, col) for k in keys for col in ("level_pred", "level_pred_fit")
            if col in pd.concat(G[k]).columns and pd.concat(G[k])[col].notna().any()]
    fig, axes = plt.subplots(1, len(cols), figsize=(3.3 * len(cols), 3.3), squeeze=False)
    rows = []
    for ax, (k, col) in zip(axes[0], cols):
        pooled = pd.concat(G[k])
        cm = pd.crosstab(pooled["level"], pooled[col].astype(int)).reindex(index=range(4), columns=range(4),
                                                                            fill_value=0).to_numpy()
        for a in range(4):
            rows.append({"task": k[0], "split": k[1], "levels": "fitted" if col.endswith("fit") else "raw",
                         "true_level": LEVELS[a], **{f"pred_{LEVELS[b]}": int(cm[a, b]) for b in range(4)}})
        norm = cm / cm.sum(1, keepdims=True)
        ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
        for a in range(4):
            for b in range(4):
                ax.text(b, a, f"{cm[a, b]}", ha="center", va="center", fontsize=8,
                        color="white" if norm[a, b] > 0.55 else INK)
        ax.set_xticks(range(4), LEVELS)
        ax.set_yticks(range(4), LEVELS)
        ax.set_xlabel("predicted level")
        ax.set_ylabel("true level")
        ax.grid(False)
        ax.set_title(f"{TASK_LABEL[k[0]]}, {SPLIT_LABEL[k[1]]}\n"
                     f"({'fitted cut-points' if col.endswith('fit') else 'raw'})", fontsize=9)
    fig.suptitle("Defect-confidence level confusion (test, summed over seeds; shading = row %)", weight="bold")
    fig.tight_layout()
    plots.save(fig, f"{tag}_confusion_levels", config.FIGURES_DIR)
    pd.DataFrame(rows).to_csv(config.TABLES_DIR / f"{tag}_confusion_levels.csv", index=False)


def curves(G, tag, kind):
    keys = list(G)
    grid = np.linspace(0, 1, 201)
    fig, axes = plt.subplots(1, len(keys), figsize=(3.2 * len(keys), 3.3), squeeze=False)
    for ax, k in zip(axes[0], keys):
        for part in ("overall", "mono", "poly"):
            ys = []
            for s in G[k]:
                g = s if part == "overall" else s[s["type"] == part]
                if kind == "roc":
                    fpr, tpr, _ = roc_curve(g["binary"], g["binary_score"])
                    ys.append(np.interp(grid, fpr, tpr))
                else:
                    prec, rec, _ = precision_recall_curve(g["binary"], g["binary_score"])
                    ys.append(np.interp(grid, rec[::-1], prec[::-1]))
            ys = np.array(ys)
            m = ys.mean(0)
            ax.plot(grid, m, color=PART_COLORS[part], lw=2 if part == "overall" else 1.5, label=part)
            if len(ys) > 1:
                ax.fill_between(grid, m - ys.std(0, ddof=1), m + ys.std(0, ddof=1), color=PART_COLORS[part],
                                alpha=0.15, lw=0)
        if kind == "roc":
            ax.plot([0, 1], [0, 1], color=INK_2, lw=0.8, ls=":")
            ax.set_xlabel("False positive rate")
            ax.set_ylabel("True positive rate")
        else:
            ax.set_xlabel("Recall")
            ax.set_ylabel("Precision")
            ax.set_ylim(0, 1.02)
        ax.set_title(f"{TASK_LABEL[k[0]]}, {SPLIT_LABEL[k[1]]}", fontsize=9)
    axes[0, 0].legend(fontsize=8, loc="lower right" if kind == "roc" else "lower left")
    name = "ROC" if kind == "roc" else "Precision-recall"
    fig.suptitle(f"{name} curves (test; line = mean, band = ±1 std over seeds)", weight="bold")
    fig.tight_layout()
    plots.save(fig, f"{tag}_{kind}", config.FIGURES_DIR)


def errors_by_level(G, tag):
    rows = []
    for k, seeds in G.items():
        for si, s in enumerate(seeds):
            s = s.assign(wrong=((s["binary_score"] >= 0.5).astype(int) != s["binary"]))
            for (t, lvl), g in s.groupby(["type", "level"]):
                rows.append({"task": k[0], "split": k[1], "seed_idx": si, "type": t, "level": lvl,
                             "n": len(g), "error_rate": g["wrong"].mean()})
    d = pd.DataFrame(rows)
    summ = d.groupby(["task", "split", "type", "level"]).agg(
        n_per_seed=("n", "mean"), error_mean=("error_rate", "mean"), error_std=("error_rate", "std")).reset_index()
    summ.to_csv(config.TABLES_DIR / f"{tag}_error_by_level.csv", index=False)

    keys = list(G)
    fig, axes = plt.subplots(1, len(keys), figsize=(3.2 * len(keys), 3.2), squeeze=False, sharey=True)
    x, w = np.arange(4), 0.38
    for ax, k in zip(axes[0], keys):
        sub = summ[(summ["task"] == k[0]) & (summ["split"] == k[1])]
        for j, t in enumerate(config.TYPES):
            st = sub[sub["type"] == t].set_index("level").reindex(range(4))
            m, sd = st["error_mean"].to_numpy() * 100, st["error_std"].fillna(0).to_numpy() * 100
            yerr = np.vstack([np.minimum(sd, m), np.minimum(sd, 100 - m)])  # clip band to [0, 100]
            ax.bar(x + (j - 0.5) * w, m, w * 0.94, color=TYPE_COLORS[t], label=t,
                   yerr=yerr, error_kw={"lw": 0.8, "ecolor": INK_2})
        ax.axvline(1.5, color=INK_2, lw=0.8, ls="--")
        ax.set_xticks(x, [f"p={n}" for n in LEVELS], fontsize=8)
        ax.set_title(f"{TASK_LABEL[k[0]]}, {SPLIT_LABEL[k[1]]}", fontsize=9)
    axes[0, 0].set_ylabel("% misclassified (binary, p̂ ≥ 0.5)")
    axes[0, 0].legend(fontsize=8, title="type", title_fontsize=8)
    fig.suptitle("Binary errors by true defect-confidence level (left of dashes: FP; right: FN)", weight="bold")
    fig.tight_layout()
    plots.save(fig, f"{tag}_error_by_level", config.FIGURES_DIR)
    return summ


def errors_by_module(G, tag):
    split = pd.read_csv(config.SPLIT_CSV)[["cell_id", "pseudo_module", "leakage_group"]]
    rows = []
    for k, seeds in G.items():
        pooled = pd.concat(seeds).merge(split, on="cell_id")
        pooled["wrong"] = (pooled["binary_score"] >= 0.5).astype(int) != pooled["binary"]
        agg = pooled.groupby("pseudo_module").agg(type=("type", "first"), n_cells=("cell_id", "nunique"),
                                                  defect_rate=("binary", "mean"), error_rate=("wrong", "mean"))
        rows.append(agg.reset_index().assign(task=k[0], split=k[1]))
    d = pd.concat(rows)
    d.to_csv(config.TABLES_DIR / f"{tag}_error_by_module.csv", index=False)

    keys = list(G)
    fig, axes = plt.subplots(len(keys), 1, figsize=(10, 1.9 * len(keys)), squeeze=False, sharex=True)
    for ax, k in zip(axes[:, 0], keys):
        sub = d[(d["task"] == k[0]) & (d["split"] == k[1])]
        ax.bar(sub["pseudo_module"], sub["error_rate"] * 100, 0.8, color=[TYPE_COLORS[t] for t in sub["type"]])
        rho = sub[["defect_rate", "error_rate"]].corr(method="spearman").iloc[0, 1]
        ax.set_ylabel("% wrong")
        ax.set_title(f"{TASK_LABEL[k[0]]}, {SPLIT_LABEL[k[1]]}: Spearman ρ(module defect rate, error rate) "
                     f"= {rho:.2f}", fontsize=9)
    axes[-1, 0].set_xlabel("Pseudo-module (file order; blue = mono, orange = poly; only modules with test cells)")
    fig.suptitle("Binary error rate per inferred module (test cells, pooled over seeds)", weight="bold")
    fig.tight_layout()
    plots.save(fig, f"{tag}_error_by_module", config.FIGURES_DIR)
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-dir", type=Path, default=config.RUNS_DIR)
    ap.add_argument("--protocol", default="v1")
    ap.add_argument("--model", default="resnet18")
    ap.add_argument("--img-size", type=int, default=224)
    args = ap.parse_args()
    plots.apply_style()
    tag = f"{args.protocol}_{args.model}_{args.img_size}"
    df = load_runs(args.runs_dir, args.protocol, args.model, args.img_size)
    G = groups_of(df)
    binary_confusions(G, tag)
    level_confusions(G, tag)
    curves(G, tag, "roc")
    curves(G, tag, "pr")
    lvl = errors_by_level(G, tag)
    mod = errors_by_module(G, tag)
    pd.set_option("display.width", 200)
    print(lvl.round(3).to_string(index=False))
    print(mod.groupby(["task", "split"]).apply(
        lambda g: pd.Series({"modules": len(g), "spearman_defect_vs_error":
                             round(g[["defect_rate", "error_rate"]].corr(method="spearman").iloc[0, 1], 3),
                             "max_error": round(g["error_rate"].max(), 3)}), include_groups=False))


if __name__ == "__main__":
    main()
