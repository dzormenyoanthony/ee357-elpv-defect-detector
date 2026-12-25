"""Create the committed split CSVs.

    python scripts/make_splits.py

Writes:
  data/splits/elpv_split_seed42.csv          LOCKED: random cell-level, stratified 70/15/15
  data/splits/elpv_split_grouped_seed42.csv  CANDIDATE: whole leakage groups per split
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

    print(f"pseudo-modules: {df['pseudo_module'].nunique()}, leakage groups: {df['leakage_group'].nunique()}")
    for name, s in (("locked stratified", locked), ("candidate grouped", grouped)):
        print(f"\n{name}: {s['split'].value_counts().reindex(['train', 'val', 'test']).to_dict()}")
        print(s.groupby(["split", "type"])["binary"].agg(["size", "mean"]).round(3))


if __name__ == "__main__":
    main()
