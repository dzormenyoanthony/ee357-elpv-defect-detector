"""Near-identical cell detection and leakage groups.

Two-stage check: (1) 64-bit pHash Hamming distance proposes candidate pairs;
(2) a candidate is confirmed "near-identical" when the Pearson correlation of the
two cells' structure residuals (image minus the mean cell of its module type,
at 100x100) is high. Removing the mean cell matters: raw pixel correlation is
dominated by shared busbar/cell layout and flags many unrelated mono cells.
"""
import numpy as np
import pandas as pd
import imagehash
from PIL import Image

PHASH_CANDIDATE_MAX = 8   # Hamming bits (of 64) to propose a candidate pair
RESIDUAL_R_MIN = 0.90     # structure-residual r to confirm a pair as near-identical
MIN_LINKS = 3             # near-identical pairs needed to link two pseudo-modules


def phash_packed(imgs: np.ndarray) -> np.ndarray:
    bits = np.array([imagehash.phash(Image.fromarray(im)).hash.ravel() for im in imgs])
    return np.packbits(bits, axis=1).view(">u8").ravel().astype(np.uint64)


def hamming_matrix(packed: np.ndarray) -> np.ndarray:
    return np.bitwise_count(packed[:, None] ^ packed[None, :]).astype(np.int16)


def structure_residuals(imgs: np.ndarray, types: np.ndarray, size: int = 100) -> np.ndarray:
    n, h, w = imgs.shape
    f = imgs.astype(np.float32).reshape(n, size, h // size, size, w // size).mean((2, 4)).reshape(n, -1)
    f = (f - f.mean(1, keepdims=True)) / f.std(1, keepdims=True)
    for t in np.unique(types):
        f[types == t] -= f[types == t].mean(0)
    return (f - f.mean(1, keepdims=True)) / f.std(1, keepdims=True)


def random_pair_r(res: np.ndarray, groups: np.ndarray, n: int = 20000, seed: int = 0) -> np.ndarray:
    """Baseline r for random pairs from DIFFERENT leakage groups (unrelated cells)."""
    rng = np.random.default_rng(seed)
    a, b = rng.integers(0, len(res), (2, n))
    keep = groups[a] != groups[b]
    return (res[a[keep]] * res[b[keep]]).mean(1)


def find_pairs(df: pd.DataFrame, imgs: np.ndarray, pseudo_module: pd.Series):
    """Return (candidate pairs DataFrame, full Hamming matrix, residuals)."""
    D = hamming_matrix(phash_packed(imgs))
    res = structure_residuals(imgs, df["type"].to_numpy())
    i, j = np.triu_indices(len(df), 1)
    keep = D[i, j] <= PHASH_CANDIDATE_MAX
    i, j = i[keep], j[keep]
    r = np.einsum("ij,ij->i", res[i], res[j]) / res.shape[1]
    pm = pseudo_module.to_numpy()
    pairs = pd.DataFrame({
        "idx_i": i, "idx_j": j,
        "cell_i": df["cell_id"].to_numpy()[i], "cell_j": df["cell_id"].to_numpy()[j],
        "phash_dist": D[i, j], "residual_r": r.round(4),
        "level_i": df["level"].to_numpy()[i], "level_j": df["level"].to_numpy()[j],
        "type_i": df["type"].to_numpy()[i], "type_j": df["type"].to_numpy()[j],
        "pm_i": pm[i], "pm_j": pm[j],
    })
    pairs["near_identical"] = pairs["residual_r"] >= RESIDUAL_R_MIN
    return pairs, D, res


def leakage_groups(pseudo_module: pd.Series, pairs: pd.DataFrame) -> pd.Series:
    """Merge pseudo-modules linked by >= MIN_LINKS near-identical pairs (union-find)."""
    parent = {m: m for m in pseudo_module.unique()}

    def find(m):
        while parent[m] != m:
            parent[m] = parent[parent[m]]
            m = parent[m]
        return m

    cross = pairs[pairs["near_identical"] & (pairs["pm_i"] != pairs["pm_j"])]
    links = cross.groupby(["pm_i", "pm_j"]).size()
    for (a, b), n in links.items():
        if n >= MIN_LINKS:
            parent[find(a)] = find(b)
    roots = pseudo_module.map(find)
    # relabel 0..K-1 in file order
    order = {r: k for k, r in enumerate(pd.unique(roots))}
    return roots.map(order).rename("leakage_group")
