"""UMAP and t-SNE 2D embeddings of the well-level feature vectors
(well_features.csv / well_features_pca.csv already have a 'split' column
from build_well_vectors.py).

By default this uses ALL wells (train + test + validation) so every
compound shows up -- pass --split train/test/validation to restrict to
just one split instead.

Input defaults to well_features_pca.csv (the 50 PCA components) rather
than the raw ~650 pruned features -- both UMAP and t-SNE are commonly run
on top of a PCA reduction for high-dimensional data: it's faster, and PCA
already removed the correlated/redundant directions, so UMAP/t-SNE spend
their effort on the structure that's left instead of collinear noise.

Color = MoA (5 classes incl. DMSO), marker shape = compound (unique per
compound). DMSO is always a small circle.

Output (in --out):
  umap_<split>.png
  tsne_<split>.png

Run:  python plot_embeddings.py
Needs: pip install pandas numpy scikit-learn umap-learn matplotlib
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.manifold import TSNE
import umap

p = argparse.ArgumentParser()
p.add_argument("--data", default=r"D:\BamH1\BamH1_workshop_cellimaging\well_features_pca.csv",
                help="well-level feature table with a 'split' column (PCA version by default)")
p.add_argument("--out", default=r"D:\BamH1\BamH1_workshop_cellimaging")
p.add_argument("--split", default="all", choices=["all", "train", "test", "validation"],
                help="which wells to embed/plot")
p.add_argument("--seed", type=int, default=0)
p.add_argument("--umap_neighbors", type=int, default=10)
p.add_argument("--tsne_perplexity", type=float, default=15)
args = p.parse_args()

OUT = Path(args.out)
OUT.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(args.data)
data = df if args.split == "all" else df[df["split"] == args.split]
data = data.reset_index(drop=True)
print(f"{len(data)} '{args.split}' wells (of {len(df)} total).")

meta_cols = {"plate", "well", "n_cells", "compound", "concentration", "moa", "split"}
feat_cols = [c for c in data.columns if c not in meta_cols]
X = data[feat_cols].values
print(f"Using {len(feat_cols)} input dimensions from {Path(args.data).name}.")

moas = sorted(data["moa"].unique())
compounds = sorted(data["compound"].unique())
cmap = plt.get_cmap("tab10" if len(moas) <= 10 else "tab20")
moa_color = {m: cmap(i / max(len(moas) - 1, 1)) for i, m in enumerate(moas)}

MARKERS = ["s", "^", "D", "v", "P", "X", "*", "<", ">", "h", "p", "8", "d", "H", "1", "2", "3", "4"]
non_dmso_compounds = [c for c in sorted(df["compound"].unique()) if c != "DMSO"]
if len(non_dmso_compounds) > len(MARKERS):
    raise SystemExit(f"{len(non_dmso_compounds)} compounds but only {len(MARKERS)} marker shapes defined.")
compound_marker = {c: MARKERS[i] for i, c in enumerate(non_dmso_compounds)}
compound_marker["DMSO"] = "o"


def plot_embedding(emb, title, path):
    fig, ax = plt.subplots(figsize=(11, 7))
    for moa in moas:
        for compound in compounds:
            mask = (data["moa"] == moa) & (data["compound"] == compound)
            if not mask.any():
                continue
            size = 15 if compound == "DMSO" else 60
            ax.scatter(emb[mask.values, 0], emb[mask.values, 1],
                        color=moa_color[moa], marker=compound_marker[compound],
                        s=size, edgecolors="black", linewidths=0.3, alpha=0.85)
    moa_handles = [plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=moa_color[m],
                                 markersize=9, label=m) for m in moas]
    compound_handles = [plt.Line2D([0], [0], marker=compound_marker[c], color="black",
                                      linestyle="None",
                                      markersize=4 if c == "DMSO" else 8, label=c)
                         for c in compounds]
    leg1 = ax.legend(handles=moa_handles, title="MoA (color)", loc="upper left",
                       bbox_to_anchor=(1.02, 1.0), borderaxespad=0., labelspacing=1.0)
    ax.add_artist(leg1)
    leg2 = ax.legend(handles=compound_handles, title="Compound (shape)", loc="lower left",
               bbox_to_anchor=(1.02, 0.0), borderaxespad=0., fontsize=9)
    ax.set_title(title)
    ax.set_xlabel("dim 1")
    ax.set_ylabel("dim 2")
    fig.savefig(path, dpi=150, bbox_inches="tight", pad_inches=0.3,
                 bbox_extra_artists=[leg1, leg2])
    plt.close(fig)


n_neighbors = min(args.umap_neighbors, len(data) - 1)
reducer = umap.UMAP(n_neighbors=n_neighbors, random_state=args.seed)
umap_emb = reducer.fit_transform(X)
plot_embedding(umap_emb, f"UMAP ({args.split} split, n_neighbors={n_neighbors})", OUT / f"umap_{args.split}.png")
print(f"Wrote umap_{args.split}.png")

perplexity = min(args.tsne_perplexity, (len(data) - 1) / 3)
tsne = TSNE(n_components=2, perplexity=perplexity, random_state=args.seed, init="pca")
tsne_emb = tsne.fit_transform(X)
plot_embedding(tsne_emb, f"t-SNE ({args.split} split, perplexity={perplexity:.1f})", OUT / f"tsne_{args.split}.png")
print(f"Wrote tsne_{args.split}.png")
