# BamH1 Workshop: Cell Imaging & Mechanism-of-Action Classification

**Authors:** [rsatapat](https://github.com/rsatapat), [BrunoSBS](https://github.com/BrunoSBS), [Shrisruti](https://github.com/Shrisruti), OsheenSharma

A workshop built around the [BBBC021](https://bbbc.broadinstitute.org/BBBC021) dataset: MCF-7 breast
cancer cells imaged after treatment with different compounds, each with a known mechanism of action
(MoA). The task throughout is: **given images (or features derived from them) of a treated well, predict
which MoA the compound belongs to** (4 MoAs + DMSO/untreated, with DMSO acting as the "no effect"
control class).

The same problem is tackled with three different feature-engineering philosophies, each in its own
subfolder, so the notebooks can be compared side by side:

| Approach | Where the features come from | What gets trained |
|---|---|---|
| `cellprofiler_features/` | hand-designed measurements of segmented cells (size, shape, intensity, texture) via CellProfiler | a small classifier (logistic regression / random forest / linear SVM) on well-level features |
| `EfficientNet/` | learned end to end from raw microscopy images | the whole CNN |
| `uni2h_features/` | a large pretrained foundation model (UNI2-h), frozen, used only to extract embeddings | a small classifier on top of frozen embeddings |
| `MLP/` | either the CellProfiler or UNI2-h features above | a PyTorch MLP (compares the two feature sources) |

Working notebook (scratchpad/planning doc): https://docs.google.com/document/d/1M_KZ5q-V83M_l7SjU36PYRZrx_mipG1LwCi4PXJ8snA/edit

## Folder structure

```
BamH1_workshop_cellimaging/
├── README.md                                    this file
├── BBBC021_Workshop.pptx                        workshop slides
├── Metadata_exploration.docx                     notes on the raw BBBC021 metadata
├── Downloading image data.ipynb                 downloads raw BBBC021 images from the Broad Institute
├── filtered_download.py                         script version: download only the plates/wells/channels we need
├── BBBC021_v1_image.csv / _compound.csv / _moa.csv   raw BBBC021 metadata, as published by the Broad Institute
├── BBBC021_moa_ge4_compounds_with_DMSO.csv      curated subset: 4 MoAs with >=4 compounds each, + DMSO
├── processed_metadata.csv, dmso_stats.csv, feature_columns.txt, README.txt   working files from in-progress data prep
│
├── cellprofiler_features/                      Approach 1: CellProfiler hand-crafted features
├── EfficientNet/                                Approach 2: end-to-end CNN on raw images
├── uni2h_features/                              Approach 3: UNI2-h foundation-model embeddings
└── MLP/                                         PyTorch MLP trained on CellProfiler or UNI2-h features
```