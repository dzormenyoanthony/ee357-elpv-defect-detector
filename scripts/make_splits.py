"""Create the committed split CSVs.

    python scripts/make_splits.py

Writes:
  data/splits/elpv_split_seed42.csv          LOCKED: random cell-level, stratified 70/15/15
  data/splits/elpv_split_grouped_seed42.csv  whole leakage groups per split (v1 record; superseded by gcv)
  data/splits/elpv_gcv6_seed42.csv           6-fold grouped CV over leakage groups (protocol v2)
  data/splits/near_identical_candidates.csv  pHash candidate pairs + residual-r verdicts
Both split CSVs carry pseudo_module and leakage_group columns.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from elpv import config, data, dedup  # noqa: E402


def main():
    df = data.load_labels()
    imgs = data.load_images(df)
    df["pseudo_module"] = data.assign_pseudo_modules(df)
    pairs, _, _ = dedup.find_pairs(df, imgs, df["pseudo_module"])
    df["leakage_group"] = dedup.leakage_groups(df["pseudo_module"], pairs)

    config.SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    pairs.drop(columns=["idx_i", "idx_j"]).to_csv(config.SPLITS_DIR / "near_identical_candidates.csv",
                                                  index=False)
    locked = df.assign(split=data.make_stratified_split(df))
    locked.to_csv(config.SPLIT_CSV, index=False)
    grouped = df.assign(split=data.make_grouped_split(df, df["leakage_group"]))
    grouped.to_csv(config.GROUPED_SPLIT_CSV, index=False)
    gcv = df.assign(fold=data.make_grouped_folds(df, df["leakage_group"], n_folds=config.GCV_FOLDS))
    gcv.to_csv(config.GCV_CSV, index=False)

    print(f"pseudo-modules: {df['pseudo_module'].nunique()}, leakage groups: {df['leakage_group'].nunique()}")
    for name, s in (("locked stratified", locked), ("candidate grouped", grouped)):
        print(f"\n{name}: {s['split'].value_counts().reindex(['train', 'val', 'test']).to_dict()}")
        print(s.groupby(["split", "type"])["binary"].agg(["size", "mean"]).round(3))
    print("\ngrouped CV folds:")
    print(gcv.groupby("fold").agg(n=("cell_id", "size"), groups=("leakage_group", "nunique"),
                                  mono=("type", lambda t: (t == "mono").sum()),
                                  defective_pct=("binary", lambda b: round(b.mean() * 100, 1)),
                                  p23=("level", lambda l: (l == 2).sum())))


if __name__ == "__main__":
    main()
