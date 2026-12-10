"""Combine per-plate cells_features.csv files into a single release table
for MoA/compound classification, with a leak-safe train/test split assigned
per well.

Why split by well, not by cell: cells from the same well are correlated
(same image, same treatment, same batch effects). A random per-cell split
would let near-duplicate information leak from train into test and inflate
accuracy. Splitting by (plate, well) keeps every cell from a given well on
one side of the split.

Why labels (moa, compound) are kept as raw strings, not encoded here: label
encoding should be fit on the train split only. Encoding before the split
risks leaking test-set classes into the encoder's vocabulary.

Two more steps happen before the data is written:
  - Per-plate normalization: each plate's DMSO (control) cells are pooled
    to get a per-feature mean/std, then every cell on that plate (DMSO and
    treated alike) is z-scored against its own plate's control baseline.
    This removes plate-to-plate batch effects (imaging day, staining
    strength, etc.) so that differences reflect drug effect, not batch.
  - Correlation-based pruning: many CellProfiler features are near-
    duplicates of each other (e.g. Area vs ConvexArea). Features with
    |correlation| above --corr_threshold to an already-kept feature are
    dropped. This is computed on the TRAIN split only, so no information
    about which features are redundant leaks in from the test wells.
  - PCA (optional, separate output file): the pruned features are also
    projected onto their top principal components, fit on the TRAIN split
    only and applied to test. This gives a compact, decorrelated
    alternative input (release_table_pca.csv/.parquet) alongside the raw
    pruned features -- use whichever your model works better with. A
    scree plot (pca_scree.png) shows how much variance each component
    explains, to help pick how many components are worth keeping.

Input:  one or more "clean" folders produced by build_table.py, each with
        cells_features.csv and feature_columns.txt
Output (in --out):
  release_table.csv        all cells, all plates, normalized + pruned, + 'split'
  release_table.parquet    same data, Parquet
  feature_columns.txt      the final (pruned) feature columns (= X)
  release_table_pca.csv    same rows, features replaced by PCA components
  release_table_pca.parquet
  pca_scree.png            explained variance per component (+ cumulative)
  README.txt               column reference, incl. X / Y split, for whoever
                            receives the file

Run:  python make_release_table.py --clean_dirs "D:\\BamH1\\BBBC021_v1_images_*\\clean"
Needs: pip install pandas numpy scikit-learn pyarrow matplotlib
"""
import argparse
import glob
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.model_selection import GroupShuffleSplit

p = argparse.ArgumentParser()
p.add_argument("--clean_dirs", default=r"D:\BamH1\BBBC021_v1_images_*\clean",
                help="glob pattern matching one or more build_table.py --out folders")
p.add_argument("--out", default=r"D:\BamH1\release")
p.add_argument("--test_frac", type=float, default=0.2)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--control_compound", default="DMSO",
                help="compound name (case-insensitive) used as the per-plate control")
p.add_argument("--corr_threshold", type=float, default=0.95,
                help="drop a feature if |correlation| with an already-kept feature exceeds this")
p.add_argument("--pca_components", type=int, default=50,
                help="max number of principal components to keep (capped by n_samples/n_features)")
args = p.parse_args()

OUT = Path(args.out)
OUT.mkdir(parents=True, exist_ok=True)

dirs = sorted(Path(d) for d in glob.glob(args.clean_dirs) if Path(d).is_dir())
if not dirs:
    raise SystemExit(f"No folders matched {args.clean_dirs}")
print(f"Found {len(dirs)} clean folder(s):")
for d in dirs:
    print(f"  {d}")

# 1. Load each plate's cells and feature list; take the feature columns
#    common to every plate (a later plate's build may have dropped a
#    different set of high-NaN columns).
tables, feat_sets = [], []
for d in dirs:
    df = pd.read_csv(d / "cells_features.csv")
    feats = (d / "feature_columns.txt").read_text().splitlines()
    feats = [f for f in feats if f]
    tables.append(df)
    feat_sets.append(set(feats))

common_feats = sorted(set.intersection(*feat_sets))
dropped = sorted(set.union(*feat_sets) - set(common_feats))
if dropped:
    print(f"\n{len(dropped)} feature column(s) not shared by all plates, dropped:")
    print(f"  {dropped[:10]}{' ...' if len(dropped) > 10 else ''}")

id_cols = ["plate", "well", "site", "image_number", "object_number"]
label_cols = ["compound", "concentration", "moa"]
cells = pd.concat([t[id_cols + label_cols + common_feats] for t in tables], ignore_index=True)

# 2. Drop any row with a NaN in the common feature set (can happen when a
#    column survived plate A's NaN filter but has occasional NaNs in plate B).
n_before = len(cells)
cells = cells.dropna(subset=common_feats).reset_index(drop=True)
print(f"\nCells kept: {len(cells)} of {n_before} (rows with NaN in a shared feature removed)")

# 3. Per-plate normalization: z-score every cell on a plate against that
#    plate's own DMSO (control) cells.
cells[common_feats] = cells[common_feats].astype(float)
is_control = cells["compound"].astype(str).str.upper() == args.control_compound.upper()
for plate, idx in cells.groupby("plate").groups.items():
    plate_mask = cells.index.isin(idx)
    control_mask = plate_mask & is_control
    n_control = int(control_mask.sum())
    if n_control == 0:
        raise SystemExit(
            f"Plate {plate!r} has no '{args.control_compound}' cells to normalize against. "
            f"Every plate needs control wells, or pass --control_compound to match this "
            f"plate's control label.")
    mean = cells.loc[control_mask, common_feats].mean()
    std = cells.loc[control_mask, common_feats].std()
    flat = std == 0
    if flat.any():
        print(f"\nPlate {plate}: {int(flat.sum())} feature(s) constant across "
              f"{n_control} control cells, left un-scaled (mean-centered only) for those.")
        std[flat] = 1.0
    cells.loc[plate_mask, common_feats] = (cells.loc[plate_mask, common_feats] - mean) / std
cells = cells.copy()
print(f"\nNormalized {len(common_feats)} features per plate against each plate's "
      f"'{args.control_compound}' control cells.")

# 4. Assign a leak-safe split: whole (plate, well) groups go entirely to
#    train or entirely to test.
groups = cells["plate"] + "_" + cells["well"]
n_groups = groups.nunique()
cells["split"] = "train"
if n_groups < 2:
    print(f"\nOnly {n_groups} well(s) in the data -- cannot hold out a test well. "
          f"Everything assigned to 'train'; re-run once more wells/plates are available.")
else:
    gss = GroupShuffleSplit(n_splits=1, test_size=args.test_frac, random_state=args.seed)
    train_idx, test_idx = next(gss.split(cells, groups=groups))
    cells.loc[cells.index[test_idx], "split"] = "test"
    print(f"\nSplit by well: {n_groups} wells total, "
          f"{groups[train_idx].nunique()} train wells / {groups[test_idx].nunique()} test wells")

# 5. Correlation-based pruning, decided on the train split only so no
#    information about which features are redundant leaks in from test.
train_feats = cells.loc[cells["split"] == "train", common_feats]
corr = train_feats.corr().abs()
upper = corr.where(np.triu(np.ones(corr.shape, dtype=bool), k=1))
to_drop = [col for col in upper.columns if (upper[col] > args.corr_threshold).any()]
feats = [f for f in common_feats if f not in to_drop]
print(f"\nCorrelation pruning (threshold {args.corr_threshold}): "
      f"dropped {len(to_drop)} of {len(common_feats)} features, {len(feats)} remain.")

cols = id_cols + label_cols + ["split"] + feats
cells = cells[cols]

# 6. PCA, fit on the train split only, applied to all rows. Capped by
#    n_components <= min(n_features, n_train_samples) as PCA requires.
train_mask = cells["split"] == "train"
n_components = min(args.pca_components, len(feats), int(train_mask.sum()))
pca = PCA(n_components=n_components, random_state=args.seed)
pca.fit(cells.loc[train_mask, feats])
pcs = pca.transform(cells[feats])
pc_cols = [f"PC{i+1}" for i in range(n_components)]
cells_pca = pd.concat(
    [cells[id_cols + label_cols + ["split"]].reset_index(drop=True),
     pd.DataFrame(pcs, columns=pc_cols)], axis=1)
var_ratio = pca.explained_variance_ratio_
print(f"\nPCA: {n_components} components kept, "
      f"explaining {var_ratio.sum():.1%} of variance (train split).")

fig, ax1 = plt.subplots(figsize=(8, 5))
ax1.bar(range(1, n_components + 1), var_ratio, color="steelblue", label="per-component")
ax1.set_xlabel("Principal component")
ax1.set_ylabel("Explained variance ratio")
ax2 = ax1.twinx()
ax2.plot(range(1, n_components + 1), np.cumsum(var_ratio), color="firebrick",
         marker="o", markersize=3, label="cumulative")
ax2.set_ylabel("Cumulative explained variance")
ax2.set_ylim(0, 1.05)
fig.suptitle("PCA scree plot (fit on train split)")
fig.tight_layout()
fig.savefig(OUT / "pca_scree.png", dpi=150)
plt.close(fig)

# 7. Write outputs.
cells.to_csv(OUT / "release_table.csv", index=False)
cells.to_parquet(OUT / "release_table.parquet", index=False)
cells_pca.to_csv(OUT / "release_table_pca.csv", index=False)
cells_pca.to_parquet(OUT / "release_table_pca.parquet", index=False)
(OUT / "feature_columns.txt").write_text("\n".join(feats))
(OUT / "README.txt").write_text(f"""release_table.csv / release_table.parquet
One row per segmented cell, pooled across {len(dirs)} plate(s).

Features are z-scored per plate against that plate's own
'{args.control_compound}' control cells, and pruned for pairwise
correlation above {args.corr_threshold} (computed on the train split only).

To get X / Y for training:
  X = df[feature_columns]       (see feature_columns.txt, {len(feats)} columns)
  Y = df[["moa"]]  and/or  df[["compound"]]
  train = df[df.split == "train"];  test = df[df.split == "test"]

  moa / compound are left as raw strings on purpose: fit sklearn's
  LabelEncoder on train["moa"] only, then .transform() test["moa"] with
  it. Fitting the encoder on the full table first would leak test-set
  class identities into training.

Model output: the model should output one softmax probability per MoA
class (a probability distribution over classes), whether it's a PyTorch
NN, an sklearn classifier, or used for clustering:
  - PyTorch: use integer class labels from LabelEncoder (not one-hot) as
    the target for nn.CrossEntropyLoss -- it applies softmax internally.
  - sklearn classifiers (e.g. LogisticRegression, RandomForestClassifier):
    take the same integer (or raw string) labels directly; predict_proba()
    gives the softmax-equivalent class probabilities, no encoding needed
    beyond LabelEncoder if you want integer labels.
  - Clustering (e.g. KMeans) is unsupervised: it only uses X, no moa/
    compound labels at all. Labels are only used afterward, to check
    whether the clusters found line up with known MoAs.

Columns:
  plate, well, site, image_number, object_number
      identifiers from the source CellProfiler run; image_number/object_number
      are only unique within a single plate, use (plate, image_number,
      object_number) together if you need a global cell ID.
  compound, concentration
      treatment applied to the well. NaN/blank = no treatment metadata found.
  moa
      mechanism-of-action label. NaN/blank = DMSO control or a compound/
      concentration with no listed MoA -- filter these out if you only want
      labeled examples for supervised training.
  split
      "train" or "test", assigned per well (every cell from a given well is
      on the same side) so no well's cells leak across the split.
  {len(feats)} feature columns (see feature_columns.txt) = X
      numeric CellProfiler morphology/intensity/texture features, prefixed
      Nuclei_/Cells_/Cytoplasm_ by source object. Per-plate z-scored
      against '{args.control_compound}' controls, correlation-pruned.

Split sizes: train={int((cells['split'] == 'train').sum())}, test={int((cells['split'] == 'test').sum())}
MoA label counts:
{cells['moa'].value_counts(dropna=False).to_string()}
Compound label counts:
{cells['compound'].value_counts(dropna=False).to_string()}

release_table_pca.csv / release_table_pca.parquet
Same rows and id/label/split columns as release_table.csv, but the
{len(feats)} feature columns are replaced by {n_components} principal
components (PC1..PC{n_components}), fit by PCA on the train split's
correlation-pruned features and applied to all rows. Together they
explain {var_ratio.sum():.1%} of the train split's feature variance.
Use this as an alternative, more compact X if release_table.csv's raw
feature count is too large for your model/sample size -- same Y columns
and split logic apply. See pca_scree.png for per-component variance.
""")

print(f"\nWritten to {OUT}")
