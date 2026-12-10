"""Side-by-side sample PCA for DVP and the VSMC atlas."""

from pathlib import Path

import pandas as pd
from sklearn.decomposition import PCA

from .atlas_pca import draw_atlas_scores, sample_metadata

import matplotlib.pyplot as plt


def dvp_plaque_labels(columns: pd.Index) -> pd.Series:
    return columns.to_series().str.extract(r"^(EK[1-9][0-9]*)_.+$", expand=False)


def draw_dvp_pca(ax, legend_ax, samples: pd.DataFrame, plaques: pd.Series) -> None:
    plaque_order = sorted(plaques.dropna().unique(), key=lambda plaque: int(plaque[2:]))
    tab20 = plt.get_cmap("tab20").colors
    tab20b = plt.get_cmap("tab20b")
    colors = [*tab20[::2], *tab20[1::2], *(tab20b(i) for i in (0, 4, 8, 12))]
    if len(plaque_order) > len(colors):
        raise ValueError(f"Only {len(colors)} colors available for {len(plaque_order)} plaques")

    pca = PCA(n_components=2, svd_solver="full")
    scores = pca.fit_transform(samples.T)
    pc1_variance, pc2_variance = pca.explained_variance_ratio_
    groups = [
        (plaque, color, plaques.eq(plaque))
        for plaque, color in zip(plaque_order, colors[:len(plaque_order)], strict=True)
    ]
    if plaques.isna().any():
        groups.append(("Unlabeled", "0.45", plaques.isna()))
    for label, color, mask in groups:
        group = scores[mask.to_numpy()]
        ax.scatter(
            group[:, 0], group[:, 1], label=label, color=color,
            s=27, edgecolors="white", linewidths=0.35,
        )

    handles, labels = ax.get_legend_handles_labels()
    legend_ax.set_axis_off()
    legend_ax.legend(
        handles, labels, title="Plaque ID", loc="center", ncols=2,
        frameon=False, handletextpad=0.2, columnspacing=0.8,
    )
    ax.set(
        title="DVP sample PCA",
        xlabel=f"PC1 ({pc1_variance:.1%})",
        ylabel=f"PC2 ({pc2_variance:.1%})",
        axisbelow=True,
    )
    ax.grid(color="0.92", linewidth=0.8)
    ax.spines[["right", "top"]].set_visible(False)


def plot_dvp_atlas_pca(
    dvp: pd.DataFrame,
    atlas: pd.DataFrame,
    plaques: pd.Series,
    output: Path,
    *,
    title: str,
    atlas_title: str,
    original_atlas_samples: pd.Index | None = None,
) -> None:
    atlas_metadata = sample_metadata(atlas.columns)
    if original_atlas_samples is not None:
        atlas_metadata["status"] = "synthetic"
        atlas_metadata.loc[atlas_metadata.index.isin(original_atlas_samples), "status"] = "original"
    atlas_pca = PCA(n_components=2, svd_solver="full")
    atlas_scores = pd.DataFrame(
        atlas_pca.fit_transform(atlas.T), index=atlas.columns, columns=["PC1", "PC2"],
    )
    figure, (dvp_ax, dvp_legend, atlas_ax, atlas_legend) = plt.subplots(
        ncols=4, figsize=(16, 5), width_ratios=(4, 1.3, 4, 1.2), layout="constrained",
    )
    try:
        figure.suptitle(title)
        draw_dvp_pca(dvp_ax, dvp_legend, dvp, plaques)
        draw_atlas_scores(
            atlas_ax, atlas_legend, atlas_scores.join(atlas_metadata),
            atlas_pca.explained_variance_ratio_, title=atlas_title,
        )
        figure.savefig(output, dpi=300)
    finally:
        plt.close(figure)
