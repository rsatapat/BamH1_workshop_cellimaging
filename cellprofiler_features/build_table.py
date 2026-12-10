"""Build clean feature tables from CellProfiler output for BBBC021.

Outputs (in --out):
  cells_features.csv        one row per cell: metadata + compound + MoA + features
  treatment_profiles.csv    one row per compound/concentration (median over cells)
  feature_columns.txt       the feature column names (use these as model input)

Run:  python build_table.py
Needs: pip install pandas numpy
"""
import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

p = argparse.ArgumentParser()
p.add_argument("--meas", default=r"D:\BamH1\BBBC021_v1_images_Week1_22123\measurements",
               help="folder with the CellProfiler CSVs")
p.add_argument("--meta", default=r"D:\BamH1",
               help="folder with BBBC021_v1_image.csv and BBBC021_v1_moa.csv")
p.add_argument("--out", default=r"D:\BamH1\BBBC021_v1_images_Week1_22123\clean")
p.add_argument("--prefix", default="bbbc021_")
p.add_argument("--max_nan_col", type=float, default=0.05,
               help="drop feature columns with more than this fraction of NaN")
args = p.parse_args()

MEAS, META, OUT = Path(args.meas), Path(args.meta), Path(args.out)
OUT.mkdir(parents=True, exist_ok=True)


def read_cp(name):
    files = sorted(MEAS.rglob(f"{args.prefix}{name}.csv"))
    if not files:
        raise SystemExit(f"Could not find {args.prefix}{name}.csv under {MEAS}")
    return pd.concat([pd.read_csv(f) for f in files], ignore_index=True)


def find_col(df, key, file):
    hits = [c for c in df.columns if key in c.lower()]
    if not hits:
        raise SystemExit(f"No column containing '{key}' in {file}.\n"
                         f"Columns are: {list(df.columns)}")
    return hits[0]


# 1. Object tables: one row per cell, merged across nuclei / cells / cytoplasm.
#    Cells and cytoplasm inherit the object number of their nucleus.
objs = {}
for name in ["Nuclei", "Cells", "Cytoplasm"]:
    df = read_cp(name)
    df = df.drop(columns=[c for c in df.columns if c.startswith("Metadata_")])
    key_cols = {"ImageNumber", "ObjectNumber"}
    df = df.rename(columns={c: f"{name}_{c}" for c in df.columns if c not in key_cols})
    objs[name] = df
cells = objs["Nuclei"]
for name in ["Cells", "Cytoplasm"]:
    cells = cells.merge(objs[name], on=["ImageNumber", "ObjectNumber"], how="inner")

# 2. Image table: plate, well and site from the file name.
img = read_cp("Image")
fn_col = next((c for c in img.columns
               if c.startswith("FileName_") and "DAPI" in c.upper()), None)
if fn_col is None:
    raise SystemExit(f"No FileName_..DAPI column in the Image table: {list(img.columns)}")
parts = img[fn_col].str.extract(
    r"^(?P<_barcode>.+?)_(?P<well>[A-Z]\d+)_s(?P<site>\d+)_w")
parts = parts.drop(columns=["_barcode"])
# Plate ID for metadata join is the measurements folder (e.g. "Week1_22123"),
# not the barcode prefix in the filename (e.g. "Week1_150607").
plate_id = re.search(r"(Week\d+_\d+)$", MEAS.parent.name).group(1)
parts.insert(0, "plate", plate_id)
img = pd.concat([img[["ImageNumber"]], parts], axis=1)
cells = cells.merge(img, on="ImageNumber", how="left")

# 3. Compound and concentration for each plate/well (BBBC021_v1_image.csv).
img_meta_file = META / "BBBC021_v1_image.csv"
moa_file = META / "BBBC021_v1_moa.csv"
for f in (img_meta_file, moa_file):
    if not f.exists():
        raise SystemExit(f"Missing {f}")
im = pd.read_csv(img_meta_file)
pc, wc = find_col(im, "plate", img_meta_file), find_col(im, "well", img_meta_file)
cc, nc = find_col(im, "compound", img_meta_file), find_col(im, "concentration", img_meta_file)
im = (im[[pc, wc, cc, nc]]
      .rename(columns={pc: "plate", wc: "well", cc: "compound", nc: "concentration"})
      .drop_duplicates(["plate", "well"]))
cells = cells.merge(im, on=["plate", "well"], how="left")

# 4. MoA labels (only a subset of compound/concentration pairs has one).
moa = pd.read_csv(moa_file)
mc, mn = find_col(moa, "compound", moa_file), find_col(moa, "concentration", moa_file)
mm = find_col(moa, "moa", moa_file)
moa = moa[[mc, mn, mm]].rename(columns={mc: "compound", mn: "concentration", mm: "moa"})
for d in (cells, moa):
    d["concentration"] = pd.to_numeric(d["concentration"], errors="coerce").round(6)
cells = cells.merge(moa.drop_duplicates(["compound", "concentration"]),
                    on=["compound", "concentration"], how="left")

# 5. Feature columns: drop IDs, positions and other non-biological columns.
prefixes = ("Nuclei_", "Cells_", "Cytoplasm_")
junk = re.compile(r"Location_|Center_|BoundingBox|Parent|Children|ObjectNumber|Number_Object_Number")
feats = [c for c in cells.columns
         if c.startswith(prefixes) and not junk.search(c)
         and pd.api.types.is_numeric_dtype(cells[c])]
n0 = len(feats)
cells[feats] = cells[feats].replace([np.inf, -np.inf], np.nan)
feats = [c for c in feats if cells[c].isna().mean() <= args.max_nan_col]
feats = [c for c in feats if cells[c].nunique(dropna=True) > 1]
n_before = len(cells)
cells = cells.dropna(subset=feats).reset_index(drop=True)

meta_cols = ["plate", "well", "site", "ImageNumber", "ObjectNumber",
             "compound", "concentration", "moa"]
cells = cells[meta_cols + feats].rename(
    columns={"ImageNumber": "image_number", "ObjectNumber": "object_number"})

# 6. Treatment-level profiles (median over cells).
prof = (cells.groupby(["compound", "concentration", "moa"], dropna=False)
        .agg(n_cells=("object_number", "size"), **{f: (f, "median") for f in feats})
        .reset_index())

cells.to_csv(OUT / "cells_features.csv", index=False)
prof.to_csv(OUT / "treatment_profiles.csv", index=False)
(OUT / "feature_columns.txt").write_text("\n".join(feats))

print(f"Features kept: {len(feats)} of {n0}")
print(f"Cells kept:    {len(cells)} of {n_before} (rows with NaN removed)")
print(f"Treatments:    {len(prof)}")
print(f"Cells with an MoA label: {cells['moa'].notna().sum()}")
print(cells["moa"].value_counts(dropna=False).to_string())
print(f"\nWritten to {OUT}")
