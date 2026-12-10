# UNI2-h well-level features 

Same 312 wells and train/validation/test split as `well_features.csv` (split by compound).

## Files
- `uni2h_well_features_pruned.parquet`: 312 wells × 846 features + `plate, well, compound, concentration, moa, split`
- `uni2h_feature_columns.txt`: names of the 846 feature columns (`uni_*`)
- `uni2h_well_features_pca.parquet`: same wells, 50 PCs (`PC1`–`PC50`)

## Pipeline
1. Downloaded BBBC021 images as in `BBBC021_moa_ge4_compounds_with_DMSO.csv`
2. One RGB image per field of view: actin = R, tubulin = G, DAPI = B (each clipped at 1st/99.5th percentile), resized to 224×224 (for running uni2h on CPU)
3. UNI2-h (MahmoodLab, ViT-H/14, histopathology-pretrained model) used to extract features (1536-d embedding per field of view)
4. Each FOV normalised against that plate's DMSO (Per-plate z-score)
5. Mean over FOV of each well to get one feature vector per well
6. Used the same split labels as Roshan (refer to the README.txt and build_well_vetors.py)
7. Correlation pruning on train wells only: 0.95 removed 1 feature, so threshold lowered to 0.72 to match the CellProfiler count (1536 reduced to 846)

## Usage
- Feature columns: read from `uni2h_feature_columns.txt`, or select columns starting with `uni_`
- Pruned features are not standardised: fit a scaler on train only (for Bruno - MLP)
- Labels: fit `LabelEncoder` on `train["moa"]` only (5 classes: 4 MoAs + DMSO)
- No `n_cells` column (units are FOV, not segmented cells)
