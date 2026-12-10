"""Build one feature vector per WELL from the 11-plate BBBC021 subset
(4 MoAs x 4 compounds + DMSO) under F:\\BamH1, for MoA classification.

Per plate (F:\\BamH1\\measurements_WeekX_XXXXX\\):
  - Merge the raw CellProfiler object tables (Nuclei/Cells/Cytoplasm) into
    one row per cell.
  - Attach well/site from that plate's own Image table's Metadata_well /
    Metadata_site columns (one clean row per image, instead of trusting the
    duplicated Metadata_ columns inside Nuclei/Cells/Cytoplasm).
  - Attach compound/concentration/moa from the curated metadata CSV
    (D:\\BamH1\\BamH1_workshop_cellimaging\\BBBC021_moa_ge4_compounds_with_DMSO.csv),
    joined on (plate, well). Rows whose well isn't in that curated subset
    are dropped (not part of the 4-MoA experiment).
  - z-score every cell's features against that SAME plate's own DMSO
    cells, applied before any further processing. The baseline mean/std
    can be pooled two ways (--dmso_baseline):
      'cell' (default): pool all DMSO cells directly -- a DMSO well with
        more cells counts for more in the baseline.
      'well': average each DMSO well first, then pool those well-level
        means -- every DMSO well counts equally, regardless of cell count.
  - Average (mean) all cells within a well -> one feature vector per well.

Across all plates:
  - Intersect feature columns (a plate's own NaN filter may have dropped a
    different set).
  - Split by COMPOUND: for each of the 4 MoAs, its 4 compounds are split
    2 -> train, 1 -> test, 1 -> validation (deterministic, alphabetical,
    see COMPOUND_SPLIT_OVERRIDE below to pin specific compounds instead).
    DMSO wells are split into train/test/validation by the same
    train/test/val fractions, since DMSO isn't a held-out "drug" but is
    still needed in every split (as a class, and it's already used above
    for normalization regardless of split).
  - Drop wells averaged over fewer than --min_cells cells (default 50):
    a well's feature vector is the mean over its segmented cells, so a
    well with only a handful of cells gives a noisy, outlier-prone vector
    (one mis-segmented fragment can dominate the mean) that can swamp
    correlation/PCA with spurious variance. well_features_raw.csv keeps
    every well (unfiltered) so this cutoff can be inspected/redone.
  - Correlation-based pruning, decided on the train split only.
  - PCA to --pca_components (default 50), fit on train split only, plus a
    scree plot.

Output (in --out):
  well_features_raw.csv              one row per well (UNFILTERED by cell count): id/label/split + ALL common features, pre-pruning
  well_features.csv / .parquet       one row per well (--min_cells filtered): id/label/split + pruned features (X)
  well_features_pca.csv / .parquet   same rows, features replaced by PCA components
  feature_columns.txt                the pruned feature columns
  n_cells_distribution.png           cells-per-well histogram, with the --min_cells cutoff marked
  pca_scree.png                      explained variance per PCA component
  README.txt                         column reference + the compound/split assignment

Run:  python build_well_vectors.py
Needs: pip install pandas numpy scikit-learn pyarrow matplotlib
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split

p = argparse.ArgumentParser()
p.add_argument("--meas_root", default=r"F:\BamH1",
                help="folder containing measurements_WeekX_XXXXX subfolders")
p.add_argument("--curated", default=r"D:\BamH1\BamH1_workshop_cellimaging\BBBC021_moa_ge4_compounds_with_DMSO.csv",
                help="curated plate/well -> compound/concentration/moa metadata")
p.add_argument("--out", default=r"D:\BamH1\BamH1_workshop_cellimaging")
p.add_argument("--prefix", default="bbbc021_")
p.add_argument("--max_nan_col", type=float, default=0.05,
                help="drop a feature column if more than this fraction of its matched cells are NaN (per plate)")
p.add_argument("--control_compound", default="DMSO")
p.add_argument("--dmso_baseline", choices=["cell", "well"], default="cell",
                help="how to pool a plate's DMSO cells into the z-score mean/std: "
                     "'cell' pools all DMSO cells directly (a DMSO well with more cells "
                     "counts for more); 'well' averages each DMSO well first, then pools "
                     "those well-level means (every DMSO well counts equally)")
p.add_argument("--corr_threshold", type=float, default=0.95)
p.add_argument("--min_cells", type=int, default=50,
                help="drop wells averaged over fewer than this many segmented cells "
                     "(noisy, outlier-prone feature vectors)")
p.add_argument("--pca_components", type=int, default=50)
p.add_argument("--train_frac", type=float, default=0.5, help="DMSO-well fraction assigned to train")
p.add_argument("--test_frac", type=float, default=0.25, help="DMSO-well fraction assigned to test (remainder goes to validation)")
p.add_argument("--seed", type=int, default=0)
args = p.parse_args()

MEAS_ROOT, OUT = Path(args.meas_root), Path(args.out)
OUT.mkdir(parents=True, exist_ok=True)

# Manually pin specific compounds to a split here if the automatic
# alphabetical 2/1/1 assignment below isn't what you want, e.g.:
#   COMPOUND_SPLIT_OVERRIDE = {"cisplatin": "test", "chlorambucil": "validation"}
COMPOUND_SPLIT_OVERRIDE = {}

JUNK_RE_PARTS = ["Location_", "Center_", "BoundingBox", "Parent", "Children",
                  "ObjectNumber", "Number_Object_Number"]
import re
JUNK = re.compile("|".join(JUNK_RE_PARTS))
OBJ_PREFIXES = ("Nuclei_", "Cells_", "Cytoplasm_")


def find_file(plate_dir, name, plate_id):
    # Most plate folders name files "<prefix><name>_<plate_id>.csv", but a
    # few (e.g. Week1_22361) use the older "<prefix><name>.csv" form.
    candidates = [plate_dir / f"{args.prefix}{name}_{plate_id}.csv",
                  plate_dir / f"{args.prefix}{name}.csv"]
    for path in candidates:
        if path.exists():
            return path
    raise SystemExit(f"Could not find {name} table in {plate_dir} "
                       f"(tried {[c.name for c in candidates]})")


def read_object_table(plate_dir, name, plate_id):
    path = find_file(plate_dir, name, plate_id)
    df = pd.read_csv(path)
    df = df.drop(columns=[c for c in df.columns if c.startswith("Metadata_")])
    key_cols = {"ImageNumber", "ObjectNumber"}
    df = df.rename(columns={c: f"{name}_{c}" for c in df.columns if c not in key_cols})
    return df


def process_plate(plate_id, curated):
    plate_dir = MEAS_ROOT / f"measurements_{plate_id}"

    objs = {name: read_object_table(plate_dir, name, plate_id)
            for name in ["Nuclei", "Cells", "Cytoplasm"]}
    cells = objs["Nuclei"]
    for name in ["Cells", "Cytoplasm"]:
        cells = cells.merge(objs[name], on=["ImageNumber", "ObjectNumber"], how="inner")

    img_path = find_file(plate_dir, "Image", plate_id)
    img = pd.read_csv(img_path, usecols=["ImageNumber", "Metadata_well", "Metadata_site"])
    img = img.rename(columns={"Metadata_well": "well", "Metadata_site": "site"})
    cells = cells.merge(img, on="ImageNumber", how="left")
    cells.insert(0, "plate", plate_id)

    plate_curated = curated[curated["plate"] == plate_id][["well", "compound", "concentration", "moa"]]
    cells = cells.merge(plate_curated, on="well", how="inner")  # drop wells not in our 4-MoA subset

    feats = [c for c in cells.columns
              if c.startswith(OBJ_PREFIXES) and not JUNK.search(c)
              and pd.api.types.is_numeric_dtype(cells[c])]
    n0 = len(feats)
    cells[feats] = cells[feats].replace([np.inf, -np.inf], np.nan).astype(float)
    feats = [f for f in feats if cells[f].isna().mean() <= args.max_nan_col]
    feats = [f for f in feats if cells[f].nunique(dropna=True) > 1]
    n_before = len(cells)
    cells = cells.dropna(subset=feats).reset_index(drop=True)

    is_control = cells["compound"].astype(str).str.upper() == args.control_compound.upper()
    n_control = int(is_control.sum())
    if n_control == 0:
        raise SystemExit(f"Plate {plate_id}: no '{args.control_compound}' cells found, cannot normalize.")
    if args.dmso_baseline == "well":
        # average each DMSO well first, so a well with more cells doesn't outweigh one
        # with fewer -- every DMSO well counts as one equal replicate.
        control_well_means = cells.loc[is_control, feats + ["well"]].groupby("well").mean()
        mean = control_well_means.mean()
        std = control_well_means.std()
    else:
        # pool all DMSO cells directly -- a DMSO well with more cells implicitly
        # counts for more in the baseline than one with fewer.
        mean = cells.loc[is_control, feats].mean()
        std = cells.loc[is_control, feats].std()
    flat = std == 0
    if flat.any():
        std[flat] = 1.0
    cells[feats] = (cells[feats] - mean) / std

    well_df = (cells.groupby(["plate", "well"], as_index=False)
                .agg(compound=("compound", "first"),
                      concentration=("concentration", "first"),
                      moa=("moa", "first"),
                      n_cells=("site", "size"),
                      **{f: (f, "mean") for f in feats}))

    print(f"  {plate_id}: {n0} raw features -> {len(feats)} kept, "
          f"{len(cells)} of {n_before} cells kept, {len(well_df)} wells, "
          f"{n_control} control cells")
    return well_df, set(feats)


# 1. Curated plate/well -> compound/concentration/moa.
curated = pd.read_csv(args.curated)
curated = (curated[["Image_Metadata_Plate_DAPI", "Image_Metadata_Well_DAPI",
                      "Image_Metadata_Compound", "Image_Metadata_Concentration", "moa"]]
            .rename(columns={"Image_Metadata_Plate_DAPI": "plate",
                              "Image_Metadata_Well_DAPI": "well",
                              "Image_Metadata_Compound": "compound",
                              "Image_Metadata_Concentration": "concentration"})
            .drop_duplicates(["plate", "well"]))

# 2. Process every plate folder found under --meas_root.
plate_dirs = sorted(MEAS_ROOT.glob("measurements_*"))
if not plate_dirs:
    raise SystemExit(f"No measurements_* folders under {MEAS_ROOT}")
print(f"Found {len(plate_dirs)} plate folder(s) under {MEAS_ROOT}:")

well_tables, feat_sets = [], []
for d in plate_dirs:
    plate_id = d.name.removeprefix("measurements_")
    well_df, feats = process_plate(plate_id, curated)
    well_tables.append(well_df)
    feat_sets.append(feats)

common_feats = sorted(set.intersection(*feat_sets))
dropped = sorted(set.union(*feat_sets) - set(common_feats))
if dropped:
    print(f"\n{len(dropped)} feature(s) not common to every plate, dropped "
          f"(e.g. {dropped[:5]}{' ...' if len(dropped) > 5 else ''})")

id_cols = ["plate", "well", "n_cells"]
label_cols = ["compound", "concentration", "moa"]
wells = pd.concat([t[id_cols + label_cols + common_feats] for t in well_tables], ignore_index=True)
print(f"\n{len(wells)} wells total across all plates, {len(common_feats)} common features.")

# 3. Split by compound: 2/1/1 (train/test/validation) per MoA. DMSO wells
#    split by the same train/test/val fractions instead (not a "drug").
compound_split = {}
print("\nCompound split assignment (2 train / 1 test / 1 validation per MoA):")
for moa, grp in wells[wells["moa"] != args.control_compound].groupby("moa"):
    compounds = sorted(grp["compound"].unique())
    if len(compounds) != 4:
        print(f"  WARNING: MoA {moa!r} has {len(compounds)} compound(s), expected 4: {compounds}")
    assigned = {compounds[0]: "train", compounds[1]: "train",
                compounds[2]: "test", compounds[3]: "validation"} if len(compounds) >= 4 else \
               {c: "train" for c in compounds}
    assigned.update({c: s for c, s in COMPOUND_SPLIT_OVERRIDE.items() if c in compounds})
    compound_split.update(assigned)
    print(f"  {moa}: " + ", ".join(f"{c}->{s}" for c, s in assigned.items()))

wells["split"] = wells["compound"].map(compound_split)

is_control = wells["compound"].astype(str).str.upper() == args.control_compound.upper()
control_idx = wells.index[is_control]
train_idx, rest_idx = train_test_split(control_idx, train_size=args.train_frac, random_state=args.seed)
test_frac_of_rest = args.test_frac / (1 - args.train_frac)
test_idx, val_idx = train_test_split(rest_idx, train_size=test_frac_of_rest, random_state=args.seed)
wells.loc[train_idx, "split"] = "train"
wells.loc[test_idx, "split"] = "test"
wells.loc[val_idx, "split"] = "validation"
print(f"\nDMSO wells: {len(control_idx)} total -> "
      f"{len(train_idx)} train / {len(test_idx)} test / {len(val_idx)} validation")

missing_split = wells["split"].isna()
if missing_split.any():
    raise SystemExit(f"{missing_split.sum()} well(s) got no split assignment:\n"
                       f"{wells.loc[missing_split, ['plate', 'well', 'compound']]}")

print("\nSplit sizes (wells): " + ", ".join(
    f"{s}={int((wells['split'] == s).sum())}" for s in ["train", "test", "validation"]))

# Distribution of cells-per-well (all wells, before any filtering), to show
# why a minimum-cell cutoff is needed: wells averaged over only a handful
# of cells give noisy, outlier-prone feature vectors, not real measurements.
fig, ax = plt.subplots(figsize=(7, 4))
ax.hist(wells["n_cells"], bins=50, color="steelblue")
ax.axvline(args.min_cells, color="firebrick", linestyle="--", label=f"min_cells = {args.min_cells}")
ax.set_xlabel("Cells per well (n_cells)")
ax.set_ylabel("Number of wells")
ax.set_title("Cells-per-well distribution (all wells, pre-filtering)")
ax.legend()
fig.tight_layout()
fig.savefig(OUT / "n_cells_distribution.png", dpi=150)
plt.close(fig)

# Save the RAW per-well features (all common_feats, pre-pruning, UNFILTERED
# by cell count) so the workshop notebook can redo this filtering / the
# correlation pruning / PCA / plotting itself.
wells.to_csv(OUT / "well_features_raw.csv", index=False)

# 4. Drop wells averaged over too few cells: their per-well mean is noise,
#    not signal, and can dominate correlation/PCA with spurious outliers.
n_before = len(wells)
wells = wells[wells["n_cells"] >= args.min_cells].reset_index(drop=True)
print(f"\nDropped {n_before - len(wells)} of {n_before} wells with n_cells < {args.min_cells} "
      f"(noisy low-cell-count wells), {len(wells)} remain.")

# 5. Correlation-based pruning, decided on the train split only.
train_feats = wells.loc[wells["split"] == "train", common_feats]
corr_signed = train_feats.corr()
corr = corr_signed.abs()
upper = corr.where(np.triu(np.ones(corr.shape, dtype=bool), k=1))
to_drop = [col for col in upper.columns if (upper[col] > args.corr_threshold).any()]
feats = [f for f in common_feats if f not in to_drop]
print(f"\nCorrelation pruning (threshold {args.corr_threshold}): "
      f"dropped {len(to_drop)} of {len(common_feats)} features, {len(feats)} remain.")

# Heatmap of the full pre-pruning correlation matrix (all common_feats,
# train split), to visually inspect redundancy before pruning.
fig, ax = plt.subplots(figsize=(10, 9))
im = ax.imshow(corr_signed.values, cmap="RdBu_r", vmin=-1, vmax=1)
ax.set_title(f"Feature correlation, train split ({len(common_feats)} dimensions, pre-pruning)")
ax.set_xlabel("Feature index")
ax.set_ylabel("Feature index")
fig.colorbar(im, ax=ax, label="Pearson correlation")
fig.tight_layout()
fig.savefig(OUT / "correlation_heatmap.png", dpi=150)
plt.close(fig)

cols = id_cols + label_cols + ["split"] + feats
wells = wells[cols].reset_index(drop=True)

def scree_plot(var_ratio, title, path):
    n = len(var_ratio)
    fig, ax1 = plt.subplots(figsize=(8, 5))
    ax1.bar(range(1, n + 1), var_ratio, color="steelblue", label="per-component")
    ax1.set_xlabel("Principal component")
    ax1.set_ylabel("Explained variance ratio")
    ax2 = ax1.twinx()
    ax2.plot(range(1, n + 1), np.cumsum(var_ratio), color="firebrick",
              marker="o", markersize=3, label="cumulative")
    ax2.set_ylabel("Cumulative explained variance")
    ax2.set_ylim(0, 1.05)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# 6. PCA, fit on the train split only.
train_mask = wells["split"] == "train"
n_components = min(args.pca_components, len(feats), int(train_mask.sum()))
pca = PCA(n_components=n_components, random_state=args.seed)
pca.fit(wells.loc[train_mask, feats])
pcs = pca.transform(wells[feats])
pc_cols = [f"PC{i + 1}" for i in range(n_components)]
wells_pca = pd.concat(
    [wells[id_cols + label_cols + ["split"]].reset_index(drop=True),
      pd.DataFrame(pcs, columns=pc_cols)], axis=1)
var_ratio = pca.explained_variance_ratio_
print(f"\nPCA: {n_components} components kept, "
      f"explaining {var_ratio.sum():.1%} of variance (train split).")
scree_plot(var_ratio, "PCA scree plot (fit on train split, all feature types)",
            OUT / "pca_scree.png")

# 6b. Same PCA, separately per object type (Nuclei/Cells/Cytoplasm), on
#     that type's own (pruned) feature subset, for comparison.
for obj_name, obj_prefix in [("Nuclei", "Nuclei_"), ("Cells", "Cells_"), ("Cytoplasm", "Cytoplasm_")]:
    obj_feats = [f for f in feats if f.startswith(obj_prefix)]
    if not obj_feats:
        print(f"\n{obj_name}: no pruned features of this type, skipping scree plot.")
        continue
    n_obj_components = min(args.pca_components, len(obj_feats), int(train_mask.sum()))
    obj_pca = PCA(n_components=n_obj_components, random_state=args.seed)
    obj_pca.fit(wells.loc[train_mask, obj_feats])
    obj_var_ratio = obj_pca.explained_variance_ratio_
    print(f"{obj_name}: {len(obj_feats)} pruned features, {n_obj_components} components kept, "
          f"explaining {obj_var_ratio.sum():.1%} of variance (train split).")
    scree_plot(obj_var_ratio, f"PCA scree plot (fit on train split, {obj_name} features only)",
                OUT / f"pca_scree_{obj_name.lower()}.png")

# 7. Write outputs.
wells.to_csv(OUT / "well_features.csv", index=False)
wells.to_parquet(OUT / "well_features.parquet", index=False)
wells_pca.to_csv(OUT / "well_features_pca.csv", index=False)
wells_pca.to_parquet(OUT / "well_features_pca.parquet", index=False)
(OUT / "feature_columns.txt").write_text("\n".join(feats))

split_table = "\n".join(
    f"  {moa}: " + ", ".join(f"{c}->{s}" for c, s in sorted(compound_split.items())
                               if wells.loc[wells["compound"] == c, "moa"].eq(moa).any())
    for moa in sorted(wells.loc[wells["moa"] != args.control_compound, "moa"].unique()))
split_sizes_str = ", ".join(f"{s}={int((wells['split'] == s).sum())}"
                              for s in ["train", "test", "validation"])

(OUT / "README.txt").write_text(f"""well_features.csv / well_features.parquet
One row per WELL (mean over all cells in that well, across all its sites),
pooled across {len(plate_dirs)} plates.

Pipeline:
  1. Per-cell features extracted from CellProfiler Nuclei/Cells/Cytoplasm
     tables (F:\\BamH1).
  2. Each cell's features z-scored against its OWN PLATE's '{args.control_compound}'
     control cells (mean/std pooled from that plate's DMSO cells).
  3. All cells within a well averaged (mean) -> one vector per well.
  4. Wells with n_cells < {args.min_cells} dropped ({n_before - len(wells)} of {n_before}):
     a mean over too few cells is noise, not a real measurement, and can
     dominate correlation/PCA with spurious outliers (see n_cells_distribution.png).
  5. Correlation-pruned (threshold {args.corr_threshold}, decided on the
     train split only): {len(common_feats)} -> {len(feats)} features.

Compound/concentration/moa come from the curated metadata file
({Path(args.curated).name}), joined on (plate, well).

Split: assigned by COMPOUND, not randomly -- for each MoA, 2 of its 4
compounds -> train, 1 -> test, 1 -> validation (see mapping below).
DMSO wells are split {args.train_frac:.0%}/{args.test_frac:.0%}/
{1 - args.train_frac - args.test_frac:.0%} (train/test/validation) since
DMSO isn't a held-out "drug" but still needs representation in every split.

Compound -> split assignment:
{split_table}

To get X / Y for training:
  X = df[feature_columns]      (see feature_columns.txt, {len(feats)} columns)
  Y = df[["moa"]]  (5 classes: the 4 MoAs + DMSO)
  train = df[df.split == "train"]; test = df[df.split == "test"]; val = df[df.split == "validation"]

  moa is left as a raw string: fit sklearn's LabelEncoder on train["moa"]
  only, then .transform() test/val["moa"] with it.

Columns:
  plate, well, n_cells
      identifiers; n_cells = how many segmented cells were averaged into
      this well's vector.
  compound, concentration, moa
      treatment applied to the well.
  split
      "train" / "test" / "validation", assigned by compound (see above).
  {len(feats)} feature columns (see feature_columns.txt) = X
      numeric CellProfiler morphology/intensity/texture features, prefixed
      Nuclei_/Cells_/Cytoplasm_. Per-plate z-scored against DMSO controls,
      correlation-pruned, averaged per well.

Split sizes (wells): {split_sizes_str}
MoA counts:
{wells['moa'].value_counts(dropna=False).to_string()}

well_features_pca.csv / well_features_pca.parquet
Same rows and id/label/split columns, but the {len(feats)} feature columns
are replaced by {n_components} principal components (PC1..PC{n_components}),
fit by PCA on the train split's pruned features and applied to all rows.
Together they explain {var_ratio.sum():.1%} of the train split's variance.
See pca_scree.png for per-component variance.

pca_scree_nuclei.png / pca_scree_cells.png / pca_scree_cytoplasm.png
Same idea as pca_scree.png, but PCA fit separately on each object type's
own pruned feature subset (not used to build any output table, just to
compare how much variance each feature type carries on its own).

n_cells_distribution.png
Histogram of cells-per-well across ALL {n_before} wells (before the
--min_cells filter), with the cutoff ({args.min_cells}) marked. Shows why
the filter is needed: most wells have hundreds of cells, but a handful
have only a few, giving an unreliable per-well mean.

correlation_heatmap.png
Pearson correlation matrix of all {len(common_feats)} features (before
correlation pruning), computed on the train split. Axes are feature index
(not labeled individually -- too many to show), color is correlation
(-1 to 1). Visual check of how much redundancy --corr_threshold removed.
""")

print(f"\nWritten to {OUT}")
