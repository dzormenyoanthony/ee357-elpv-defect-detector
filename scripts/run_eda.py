"""Phase 2 EDA: counts, image quality, near-duplicates, module-block check, splits.

    python scripts/make_splits.py   # first
    python scripts/run_eda.py

Outputs: results/tables/eda_summary.json, results/tables/eda_*.csv, results/figures/fig0*_*.{png,pdf}
"""
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import imagehash  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image  # noqa: E402

from elpv import config, data, dedup, plots  # noqa: E402
from elpv.plots import INK_2, TYPE_COLORS  # noqa: E402

LOW_CONTRAST_STD = 10.0      # heuristic flag: per-image intensity std below this
FIG, TAB = config.FIGURES_DIR, config.TABLES_DIR


def level_name(i):
    return config.LEVEL_NAMES[i]


def counts(df, S):
    S["n_images"] = len(df)
    S["type_counts"] = df["type"].value_counts().to_dict()
    ct = pd.crosstab(df["level"].map(level_name), df["type"], margins=True, margins_name="total")
    ct.index.name = "defect_confidence"
    ct.to_csv(TAB / "eda_counts_level_by_type.csv")
    S["level_by_type"] = ct.to_dict()
    S["level_pct_overall"] = (df["level"].map(level_name).value_counts(normalize=True)
                              .mul(100).round(2).to_dict())
    S["binary_by_type"] = pd.crosstab(df["type"], df["binary"]).rename(
        columns={0: "functional", 1: "defective"}).to_dict(orient="index")
    S["defective_rate_by_type"] = df.groupby("type")["binary"].mean().round(4).to_dict()
    S["defective_rate_overall"] = round(float(df["binary"].mean()), 4)

    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    x, w = np.arange(config.N_LEVELS), 0.38
    for k, t in enumerate(config.TYPES):
        v = [((df["type"] == t) & (df["level"] == i)).sum() for i in range(config.N_LEVELS)]
        bars = ax.bar(x + (k - 0.5) * w, v, w * 0.94, color=TYPE_COLORS[t], label=t)
        ax.bar_label(bars, padding=2, fontsize=8, color=INK_2)
    ax.axvline(1.5, color=INK_2, lw=0.8, ls="--")
    ax.text(1.55, ax.get_ylim()[1] * 0.55, "binary threshold\np ≥ 0.5 → defective", fontsize=8, color=INK_2)
    ax.set_xticks(x, [f"p = {n}" for n in config.LEVEL_NAMES])
    ax.set_xlabel("Defect-confidence level")
    ax.set_ylabel("Number of cells")
    ax.set_title(f"ELPV label distribution by module type (N = {len(df)})")
    ax.legend(title="Module type")
    plots.save(fig, "fig01_label_distribution", FIG)


def sample_grid(df, imgs):
    rng = np.random.default_rng(config.SPLIT_SEED)
    per = 4
    fig, axes = plt.subplots(config.N_LEVELS, 2 * per, figsize=(12, 6.4))
    for i in range(config.N_LEVELS):
        for k, t in enumerate(config.TYPES):
            pool = df.index[(df["level"] == i) & (df["type"] == t)]
            for j, idx in enumerate(rng.choice(pool, per, replace=False)):
                ax = axes[i, k * per + j]
                ax.imshow(imgs[idx], cmap="gray", vmin=0, vmax=255)
                ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
                for s in ax.spines.values():
                    s.set_visible(True); s.set_color(TYPE_COLORS[t]); s.set_linewidth(1.5)
                ax.set_title(f"#{df.at[idx, 'cell_id']}", fontsize=7, color=INK_2)
                if j == 0 and k == 0:
                    ax.set_ylabel(f"p = {config.LEVEL_NAMES[i]}", fontsize=10)
    fig.text(0.3, 1.0, "Monocrystalline", ha="center", fontsize=11, weight="bold",
             color=TYPE_COLORS["mono"])
    fig.text(0.72, 1.0, "Polycrystalline", ha="center", fontsize=11, weight="bold",
             color=TYPE_COLORS["poly"])
    fig.tight_layout()
    plots.save(fig, "fig02_sample_grid", FIG)


def quality(df, imgs, S):
    modes = {}
    for p in df["path"]:
        with Image.open(config.ELPV_DATA_DIR / p) as im:
            modes[(im.mode, im.size)] = modes.get((im.mode, im.size), 0) + 1
    f = imgs.reshape(len(imgs), -1)
    st = pd.DataFrame({"cell_id": df["cell_id"], "type": df["type"], "level": df["level"],
                       "mean": f.mean(1), "std": f.std(1), "min": f.min(1), "max": f.max(1),
                       "frac_0": (f == 0).mean(1), "frac_255": (f == 255).mean(1)})
    st.to_csv(TAB / "eda_image_stats.csv", index=False)
    md5 = [hashlib.md5(im.tobytes()).hexdigest() for im in imgs]
    dup_groups = pd.Series(md5).value_counts()
    S["quality"] = {
        "mode_size_counts": {f"{m} {s[0]}x{s[1]}": n for (m, s), n in modes.items()},
        "array_dtype": str(imgs.dtype),
        "exact_duplicate_images": int((dup_groups > 1).sum()),
        "low_contrast_std_lt_%g" % LOW_CONTRAST_STD: st.loc[st["std"] < LOW_CONTRAST_STD, "cell_id"].tolist(),
        "images_with_gt1pct_saturated_255": int((st["frac_255"] > 0.01).sum()),
        "images_with_gt50pct_black_0": int((st["frac_0"] > 0.5).sum()),
        "intensity_mean_by_type": st.groupby("type")["mean"].describe().round(2).to_dict(orient="index"),
        "intensity_std_by_type": st.groupby("type")["std"].describe().round(2).to_dict(orient="index"),
    }

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2))
    for ax, col, lab in zip(axes, ("mean", "std"), ("Per-image mean intensity", "Per-image intensity std")):
        bins = np.linspace(st[col].min(), st[col].max(), 41)
        for t in config.TYPES:
            ax.hist(st.loc[st["type"] == t, col], bins=bins, color=TYPE_COLORS[t], alpha=0.6,
                    label=t, edgecolor="white", linewidth=0.4)
        ax.set_xlabel(lab + " (0-255)")
        ax.set_ylabel("Number of cells")
    axes[0].legend(title="Module type")
    fig.suptitle("Image intensity statistics", weight="bold")
    fig.tight_layout()
    plots.save(fig, "fig03_intensity_stats", FIG)
    return st


def block_check(df, st, S):
    runs = data.type_runs(df)
    runs["n_cells_div_60"] = (runs["n_cells"] / config.CELLS_PER_MODULE).round(3)
    runs.to_csv(TAB / "eda_type_runs.csv", index=False)
    pm = data.assign_pseudo_modules(df)
    m = st["mean"].to_numpy()

    # Alignment test on cells 1..900 (all runs there are exact multiples of 60):
    # between-block / within-block variance of per-cell brightness for 60-cell blocks
    # starting at each offset. If cells are stored module by module, offset 0 should peak.
    span = 840  # 14 full blocks fit for every offset 0..59 inside 900 cells
    f_ratio = []
    for off in range(config.CELLS_PER_MODULE):
        x = m[off:off + span].reshape(-1, config.CELLS_PER_MODULE)
        between = x.mean(1).var(ddof=1) * config.CELLS_PER_MODULE
        within = x.var(1, ddof=1).mean()
        f_ratio.append(between / within)
    f_ratio = np.array(f_ratio)

    # Same-block vs boundary neighbours (pixel correlation of consecutive cells, 30x30 downsample)
    small = data.load_images(df).astype(np.float32).reshape(len(df), 30, 10, 30, 10).mean((2, 4))
    z = small.reshape(len(df), -1)
    z = (z - z.mean(1, keepdims=True)) / z.std(1, keepdims=True)
    corr_next = (z[:-1] * z[1:]).mean(1)
    boundary = pm.to_numpy()[1:] != pm.to_numpy()[:-1]
    dmean = np.abs(np.diff(m))

    per_mod = df.assign(pm=pm).groupby("pm").agg(type=("type", "first"), n=("binary", "size"),
                                                  defect_rate=("binary", "mean"))
    per_mod.to_csv(TAB / "eda_pseudo_module_stats.csv")
    S["block_check"] = {
        "labels_in_sequential_filename_order": bool((df["cell_id"].diff().dropna() == 1).all()),
        "type_runs": runs.to_dict(orient="records"),
        "n_pseudo_modules": int(pm.nunique()),
        "pseudo_module_sizes": pm.value_counts().value_counts().sort_index().to_dict(),
        "alignment_f_ratio_best_offset": int(f_ratio.argmax()),
        "alignment_f_ratio_at_offset0": round(float(f_ratio[0]), 2),
        "alignment_f_ratio_median_other_offsets": round(float(np.median(f_ratio[1:])), 2),
        "consecutive_corr_median_within": round(float(np.median(corr_next[~boundary])), 3),
        "consecutive_corr_median_boundary": round(float(np.median(corr_next[boundary])), 3),
        "consecutive_abs_mean_diff_median_within": round(float(np.median(dmean[~boundary])), 2),
        "consecutive_abs_mean_diff_median_boundary": round(float(np.median(dmean[boundary])), 2),
        "pseudo_module_defect_rate_min_max": [round(float(per_mod["defect_rate"].min()), 3),
                                              round(float(per_mod["defect_rate"].max()), 3)],
        "pseudo_modules_with_zero_defective": int((per_mod["defect_rate"] == 0).sum()),
    }

    fig, axes = plt.subplots(2, 1, figsize=(11, 5.6), gridspec_kw={"height_ratios": [1.4, 1]})
    ax = axes[0]
    for t in config.TYPES:
        sel = df["type"] == t
        ax.scatter(df.loc[sel, "cell_id"], m[sel], s=3, color=TYPE_COLORS[t], label=t, lw=0)
    for b in df["cell_id"].to_numpy()[1:][boundary]:
        ax.axvline(b - 0.5, color=INK_2, lw=0.4, alpha=0.5)
    ax.set_ylabel("Mean intensity")
    ax.set_title("Per-cell brightness in file order; grey lines = inferred 60-cell module boundaries")
    ax.legend(title="Module type", markerscale=4, loc="lower left", ncols=2)
    ax.set_xlim(0, len(df) + 1)
    ax = axes[1]
    ax.bar(per_mod.index, per_mod["defect_rate"] * 100, 0.85,
           color=[TYPE_COLORS[t] for t in per_mod["type"]])
    ax.set_xlabel("Pseudo-module index (file order)")
    ax.set_ylabel("% defective (p ≥ 0.5)")
    ax.set_title("Defective-cell rate per inferred module")
    ax.set_xlim(-0.6, len(per_mod) - 0.4)
    fig.tight_layout()
    plots.save(fig, "fig04_module_blocks", FIG)

    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    ax.plot(range(config.CELLS_PER_MODULE), f_ratio, color=TYPE_COLORS["mono"], lw=2, marker="o", ms=3)
    ax.annotate(f"offset 0: {f_ratio[0]:.1f}", (0, f_ratio[0]), xytext=(8, -4),
                textcoords="offset points", fontsize=8, color=INK_2)
    ax.set_xlabel("Block start offset (cells), cells 1–900")
    ax.set_ylabel("Between/within variance ratio")
    ax.set_title("Brightness block-alignment test (60-cell blocks)")
    plots.save(fig, "fig05_block_alignment", FIG)
    return pm


def near_duplicates(df, imgs, pm, groups, splits, S):
    pairs, D, res = dedup.find_pairs(df, imgs, pm)
    np.fill_diagonal(D, 99)
    nn = D.min(1)
    iu = np.triu_indices(len(df), 1)
    d = D[iu]
    r_rand = dedup.random_pair_r(res, groups.to_numpy())
    for name, sp in splits.items():
        pairs[f"cross_split_{name}"] = sp[pairs["idx_i"]] != sp[pairs["idx_j"]]
    ni = pairs[pairs["near_identical"]]
    cross_pm = ni[ni["pm_i"] != ni["pm_j"]]
    links = (cross_pm.assign(offset=cross_pm["cell_j"] - cross_pm["cell_i"])
             .groupby(["pm_i", "pm_j"]).agg(n_pairs=("offset", "size"), offset_median=("offset", "median"),
                                             offset_std=("offset", "std"))
             .reset_index().sort_values("n_pairs", ascending=False))
    links.to_csv(TAB / "eda_cross_module_links.csv", index=False)
    S["near_duplicates"] = {
        "method": f"64-bit pHash candidate if Hamming <= {dedup.PHASH_CANDIDATE_MAX}; near-identical if "
                  f"structure-residual r >= {dedup.RESIDUAL_R_MIN} (100x100, mean cell per type removed)",
        "exact_duplicate_files": S["quality"]["exact_duplicate_images"],
        "pairs_by_phash_distance_le": {k: int((d <= k).sum()) for k in (0, 2, 4, 6, 8)},
        "nn_phash_distance_quantiles": {q: float(np.quantile(nn, q)) for q in (0.01, 0.05, 0.5)},
        "cross_group_random_pair_residual_r_quantiles": {q: round(float(np.quantile(r_rand, q)), 3)
                                             for q in (0.5, 0.99, 0.999, 0.9999)},
        "n_candidates": int(len(pairs)),
        "n_near_identical": int(len(ni)),
        "cells_in_any_near_identical_pair": int(len(set(ni["cell_i"]) | set(ni["cell_j"]))),
        "near_identical_same_pseudo_module_pct": round(float((ni["pm_i"] == ni["pm_j"]).mean() * 100), 1),
        "near_identical_different_level_pct": round(float((ni["level_i"] != ni["level_j"]).mean() * 100), 1),
        "near_identical_cross_split": {name: int(ni[f"cross_split_{name}"].sum()) for name in splits},
        "cross_module_links_ge_min": links[links["n_pairs"] >= dedup.MIN_LINKS].to_dict(orient="records"),
    }

    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    ax.hist(nn, bins=np.arange(nn.min(), nn.max() + 2) - 0.5, color=TYPE_COLORS["mono"],
            edgecolor="white", linewidth=0.4)
    ax.axvline(dedup.PHASH_CANDIDATE_MAX + 0.5, color=INK_2, ls="--", lw=0.8)
    ax.text(dedup.PHASH_CANDIDATE_MAX + 0.8, ax.get_ylim()[1] * 0.9, "candidate cut-off", fontsize=8, color=INK_2)
    ax.set_xlabel("Nearest-neighbour pHash Hamming distance (bits of 64)")
    ax.set_ylabel("Number of cells")
    ax.set_title("Near-duplicate scan: distance to closest other cell")
    plots.save(fig, "fig06_phash_nearest_neighbour", FIG)

    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    bins = np.linspace(-0.4, 1, 57)
    ax.hist(r_rand, bins=bins, color=INK_2, alpha=0.55, density=True, label="random pairs, different groups")
    for flag, lab, col in ((False, "pHash candidates, not confirmed", TYPE_COLORS["mono"]),
                           (True, "near-identical", TYPE_COLORS["poly"])):
        ax.hist(pairs.loc[pairs["near_identical"] == flag, "residual_r"], bins=bins, color=col, alpha=0.7,
                density=True, label=lab)
    ax.axvline(dedup.RESIDUAL_R_MIN, color=INK_2, ls="--", lw=0.8)
    ax.set_xlabel("Structure-residual correlation r")
    ax.set_ylabel("Density")
    ax.set_title("Confirming candidates against a random-pair baseline")
    ax.legend(fontsize=8, loc="upper left")
    plots.save(fig, "fig07_residual_r_calibration", FIG)

    # Examples: top same-module pairs, plus the strongest repeated cross-module link
    show = [ni[ni["pm_i"] == ni["pm_j"]].nlargest(4, "residual_r")]
    far = links[(links["pm_j"] - links["pm_i"]).abs() > 1]  # non-adjacent: not a boundary artifact
    if len(far):
        a, b = far.iloc[0][["pm_i", "pm_j"]]
        show.append(cross_pm[(cross_pm["pm_i"] == a) & (cross_pm["pm_j"] == b)].nlargest(4, "residual_r"))
    show = pd.concat(show)
    fig, axes = plt.subplots(2, len(show), figsize=(1.5 * len(show), 3.6))
    for k, (_, p) in enumerate(show.iterrows()):
        for row, (idx, cid, lvl) in enumerate(((p.idx_i, p.cell_i, p.level_i), (p.idx_j, p.cell_j, p.level_j))):
            ax = axes[row, k]
            ax.imshow(imgs[idx], cmap="gray", vmin=0, vmax=255)
            ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
            ax.set_title(f"#{cid} p={level_name(lvl)}", fontsize=7)
        tag = "same module" if p.pm_i == p.pm_j else f"modules {p.pm_i}↔{p.pm_j}"
        axes[1, k].set_xlabel(f"r={p.residual_r:.2f}\n{tag}", fontsize=7)
    fig.suptitle("Near-identical cell pairs (top: cell i, bottom: cell j)", weight="bold")
    fig.tight_layout()
    plots.save(fig, "fig08_near_identical_examples", FIG)


def split_summary(df, splits, groups, S):
    S["splits"] = {}
    rows = []
    for name, sp in splits.items():
        t = df.assign(split=sp)
        tab = pd.crosstab([t["split"], t["type"]], t["level"].map(level_name))
        tab["n"] = tab.sum(axis=1)
        tab["defective_pct"] = (t.groupby(["split", "type"])["binary"].mean() * 100).round(1)
        tab.insert(0, "split_file", name)
        rows.append(tab.reset_index())
        test = t["split"] == "test"
        S["splits"][name] = {
            "sizes": t["split"].value_counts().to_dict(),
            "type_by_split": pd.crosstab(t["split"], t["type"]).to_dict(orient="index"),
            "defective_pct": (t.groupby("split")["binary"].mean() * 100).round(2).to_dict(),
            "test_cells_sharing_leakage_group_with_train_pct":
                round(float(groups[test].isin(set(groups[t["split"] == "train"])).mean() * 100), 1),
        }
    pd.concat(rows).to_csv(TAB / "eda_split_balance.csv", index=False)


def main():
    plots.apply_style()
    TAB.mkdir(parents=True, exist_ok=True)
    df = data.load_labels()
    imgs = data.load_images(df)
    splits = {}
    for name, path in (("locked", config.SPLIT_CSV), ("grouped", config.GROUPED_SPLIT_CSV)):
        s = pd.read_csv(path)
        assert (s["cell_id"].to_numpy() == df["cell_id"].to_numpy()).all()
        splits[name] = s["split"].to_numpy()
    groups = s["leakage_group"]

    S = {"elpv_commit": config.ELPV_COMMIT}
    counts(df, S)
    sample_grid(df, imgs)
    st = quality(df, imgs, S)
    pm = block_check(df, st, S)
    S["block_check"]["n_leakage_groups"] = int(groups.nunique())
    near_duplicates(df, imgs, pm, groups, splits, S)
    split_summary(df, splits, groups, S)

    with open(TAB / "eda_summary.json", "w") as f:
        json.dump(S, f, indent=2, default=str)
    print(json.dumps(S, indent=2, default=str))


if __name__ == "__main__":
    main()
