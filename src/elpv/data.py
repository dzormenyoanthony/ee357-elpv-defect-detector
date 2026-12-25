"""Loading ELPV labels/images, label tasks, pseudo-modules and splits."""
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split

from . import config


def load_labels(data_dir: Path = config.ELPV_DATA_DIR) -> pd.DataFrame:
    """Read labels.csv (whitespace-separated, no header) into a tidy DataFrame.

    Columns: cell_id (1-based, from filename), path, prob, level (0-3),
    binary (0/1, prob >= BINARY_THRESHOLD), type (mono/poly).
    """
    df = pd.read_csv(Path(data_dir) / "labels.csv", sep=r"\s+", header=None,
                     names=["path", "prob", "type"])
    df.insert(0, "cell_id", df["path"].str.extract(r"cell(\d+)\.png")[0].astype(int))
    df["level"] = np.rint(df["prob"] * (config.N_LEVELS - 1)).astype(int)
    df["binary"] = (df["prob"] >= config.BINARY_THRESHOLD).astype(int)
    assert np.allclose(df["level"] / (config.N_LEVELS - 1), df["prob"]), "unexpected prob values"
    return df[["cell_id", "path", "prob", "level", "binary", "type"]]


def load_images(df: pd.DataFrame, data_dir: Path = config.ELPV_DATA_DIR) -> np.ndarray:
    """Load images listed in df as a uint8 array of shape (N, H, W)."""
    out = []
    for p in df["path"]:
        with Image.open(Path(data_dir) / p) as im:
            out.append(np.asarray(im))
    return np.stack(out)


def type_runs(df: pd.DataFrame) -> pd.DataFrame:
    """Contiguous runs of the same module type along cell_id order."""
    t = df.sort_values("cell_id")["type"].to_numpy()
    starts = np.r_[0, np.flatnonzero(t[1:] != t[:-1]) + 1]
    ends = np.r_[starts[1:], len(t)]
    ids = df.sort_values("cell_id")["cell_id"].to_numpy()
    return pd.DataFrame({"type": t[starts], "first_cell": ids[starts],
                         "last_cell": ids[ends - 1], "n_cells": ends - starts})


def assign_pseudo_modules(df: pd.DataFrame, block: int = config.CELLS_PER_MODULE) -> pd.Series:
    """Approximate source-module ID per cell (HYPOTHESIS, not ground truth).

    Each same-type run is cut into round(n/block) consecutive chunks of `block`
    cells; the last chunk of a run absorbs the remainder (e.g. 714 -> 11x60 + 54).
    """
    order = df.sort_values("cell_id")
    module = np.empty(len(order), dtype=int)
    next_id, pos = 0, 0
    for n in type_runs(df)["n_cells"]:
        n_blocks = max(1, int(round(n / block)))
        local = np.minimum(np.arange(n) // block, n_blocks - 1)
        module[pos:pos + n] = next_id + local
        next_id += n_blocks
        pos += n
    return pd.Series(module, index=order.index, name="pseudo_module").reindex(df.index)


def strata(df: pd.DataFrame) -> pd.Series:
    """Stratification key: defect-confidence level x module type."""
    return df["level"].astype(str) + "_" + df["type"]


def make_stratified_split(df: pd.DataFrame, seed: int = config.SPLIT_SEED,
                          fracs=config.SPLIT_FRACS) -> pd.Series:
    """LOCKED split: random cell-level 70/15/15, stratified by level x type."""
    train_f, val_f, test_f = fracs
    idx_train, idx_tmp = train_test_split(df.index, test_size=val_f + test_f,
                                          stratify=strata(df), random_state=seed)
    idx_val, idx_test = train_test_split(idx_tmp, test_size=test_f / (val_f + test_f),
                                         stratify=strata(df.loc[idx_tmp]), random_state=seed)
    split = pd.Series("train", index=df.index, name="split")
    split[idx_val] = "val"
    split[idx_test] = "test"
    return split


def make_grouped_split(df: pd.DataFrame, groups: pd.Series, seed: int = config.SPLIT_SEED,
                       fracs=config.SPLIT_FRACS, n_trials: int = 20000) -> pd.Series:
    """CANDIDATE split: whole leakage groups per split.

    Seeded random search over group -> split assignments; keeps the one minimising
    |size fraction - target| + L1 distance of each split's (level x type) mix from the
    overall mix. With few groups, exact stratification is impossible; balance is reported.
    """
    names = np.array(["train", "val", "test"])
    key = strata(df)
    onehot = pd.get_dummies(key).to_numpy(float)               # cells x strata
    g_codes, g_uniq = pd.factorize(groups)
    G = np.zeros((len(g_uniq), onehot.shape[1]))
    np.add.at(G, g_codes, onehot)                               # groups x strata counts
    overall = G.sum(0) / G.sum()
    rng = np.random.default_rng(seed)
    best, best_score = None, np.inf
    for _ in range(n_trials):
        assign = rng.choice(3, size=len(g_uniq), p=fracs)
        score = 0.0
        for s in range(3):
            c = G[assign == s].sum(0)
            if c.sum() == 0:
                score = np.inf
                break
            score += abs(c.sum() / G.sum() - fracs[s]) + np.abs(c / c.sum() - overall).sum()
        if score < best_score:
            best, best_score = assign, score
    return pd.Series(names[best[g_codes]], index=df.index, name="split")


def make_grouped_folds(df: pd.DataFrame, groups: pd.Series, n_folds: int = 6, seed: int = config.SPLIT_SEED,
                       n_trials: int = 20000) -> pd.Series:
    """K-fold assignment of whole leakage groups (grouped CV), balanced by the same seeded search:
    minimise |fold size fraction - 1/K| + L1 distance of each fold's (level x type) mix from overall."""
    key = strata(df)
    onehot = pd.get_dummies(key).to_numpy(float)
    g_codes, g_uniq = pd.factorize(groups)
    G = np.zeros((len(g_uniq), onehot.shape[1]))
    np.add.at(G, g_codes, onehot)
    overall = G.sum(0) / G.sum()
    rng = np.random.default_rng(seed)
    best, best_score = None, np.inf
    for _ in range(n_trials):
        # balanced random assignment: each fold gets len(groups)/K groups (+-1)
        assign = rng.permutation(np.arange(len(g_uniq)) % n_folds)
        score = 0.0
        for k in range(n_folds):
            c = G[assign == k].sum(0)
            score += abs(c.sum() / G.sum() - 1 / n_folds) + np.abs(c / c.sum() - overall).sum()
        if score < best_score:
            best, best_score = assign, score
    return pd.Series(best[g_codes], index=df.index, name="fold")
