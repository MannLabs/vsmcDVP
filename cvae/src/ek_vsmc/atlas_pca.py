"""Shared preprocessing and plotting for atlas PCA diagnostics."""

from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


MARKERS = {
    "c": ("o", "Control"),
    "t": ("^", "Treated"),
    "original": ("D", "Original"),
    "synthetic": ("o", "Synthetic"),
}


def numeric_samples(samples: pd.DataFrame) -> pd.DataFrame:
    values = samples.apply(pd.to_numeric, errors="coerce")
    nonfinite = values.columns[~np.isfinite(values.to_numpy(dtype=float)).all(axis=0)]
    if len(nonfinite):
        raise ValueError(f"Nonfinite measurements in sample columns: {', '.join(nonfinite)}")
    return values


def standardize_samples(samples: pd.DataFrame) -> pd.DataFrame:
    sample_sd = samples.std(ddof=0)
    constant = sample_sd.index[sample_sd.eq(0)]
    if len(constant):
        raise ValueError(f"Zero variance in sample columns: {', '.join(constant)}")
    return (samples - samples.mean()) / sample_sd


def standardize_proteins(samples: pd.DataFrame) -> pd.DataFrame:
    variable = samples.loc[samples.min(axis=1).ne(samples.max(axis=1))]
    if len(variable) < 2:
        raise ValueError("Corrected PCA requires at least two nonconstant proteins")
    centered = variable.sub(variable.mean(axis=1), axis=0)
    return centered.div(variable.std(axis=1, ddof=0), axis=0)


def sample_metadata(columns: pd.Index) -> pd.DataFrame:
    metadata = columns.to_series().str.extract(
        r"^(?P<stimulus>(?P<treatment>[^_]+)(?:_.*)?)_(?P<status>[ct])[1-9][0-9]*$"
    )
    invalid = metadata.index[metadata.isna().any(axis=1)]
    if len(invalid):
        raise ValueError(f"Invalid sample labels: {', '.join(invalid)}")
    return metadata


def control_reference(samples: pd.DataFrame, metadata: pd.DataFrame) -> pd.DataFrame:
    profiles = []
    for stimulus, group in metadata.groupby("stimulus", sort=False):
        controls = group.index[group["status"].eq("c")]
        treated = group.index[group["status"].eq("t")]
        if treated.empty:
            continue
        if controls.empty:
            raise ValueError(f"No control samples for stimulus: {stimulus}")
        baseline = samples[controls].mean(axis=1)
        profiles.append(samples[treated].sub(baseline, axis=0))

    treated_order = metadata.index[metadata["status"].eq("t")]
    if len(treated_order) < 2:
        raise ValueError("Control-referenced PCA requires at least two treated samples")
    return pd.concat(profiles, axis=1).loc[:, treated_order]


def treatment_colors(treatments: pd.Series) -> dict:
    palette = plt.get_cmap("tab10")
    return {
        treatment: palette(index % palette.N)
        for index, treatment in enumerate(treatments.unique())
    }


def plot_scores(
    scores: pd.DataFrame, explained_variance: np.ndarray, output: Path, *, title: str
) -> None:
    figure, (ax, legend_ax) = plt.subplots(
        ncols=2, figsize=(8, 5), width_ratios=(4, 1), layout="constrained"
    )
    draw_atlas_scores(ax, legend_ax, scores, explained_variance, title=title)
    figure.savefig(output, dpi=300)
    plt.close(figure)


def draw_atlas_scores(
    ax, legend_ax, scores: pd.DataFrame, explained_variance: np.ndarray, *, title: str
) -> None:
    legend_ax.set_axis_off()
    colors = treatment_colors(scores["treatment"])
    for (treatment, status), group in scores.groupby(["treatment", "status"], sort=False):
        ax.scatter(
            group["PC1"], group["PC2"], color=colors[treatment], marker=MARKERS[status][0],
            s=24 if status == "synthetic" else 55,
            edgecolors="0.2" if status == "original" else "white", linewidths=0.6,
            zorder=3 if status == "original" else 1,
        )

    treatment_handles = [
        Line2D([], [], linestyle="none", marker="o", color=color, label=treatment)
        for treatment, color in colors.items()
    ]
    treatment_legend = legend_ax.legend(
        handles=treatment_handles, title="Treatment", loc="upper left", frameon=False,
    )
    if scores["status"].nunique() > 1:
        statuses = set(scores["status"])
        status_handles = [
            Line2D([], [], linestyle="none", marker=marker, color="0.25", label=label)
            for status, (marker, label) in MARKERS.items() if status in statuses
        ]
        legend_ax.add_artist(treatment_legend)
        legend_ax.legend(
            handles=status_handles, title="Sample status", loc="upper left",
            bbox_to_anchor=(0, 0.6), frameon=False,
        )
    ax.set(
        title=title,
        xlabel=f"PC1 ({explained_variance[0]:.1%})",
        ylabel=f"PC2 ({explained_variance[1]:.1%})",
        axisbelow=True,
    )
    ax.grid(color="0.92", linewidth=0.8)
    ax.spines[["right", "top"]].set_visible(False)


def plot_sample_boxplots(standardized: pd.DataFrame, metadata: pd.DataFrame, output: Path) -> None:
    figure, ax = plt.subplots(figsize=(13, 5), layout="constrained")
    colors = treatment_colors(metadata["treatment"])
    start = 1
    for treatment, group in metadata.groupby("treatment", sort=False):
        positions = np.arange(start, start + len(group))
        ax.boxplot(
            standardized[group.index].to_numpy(),
            positions=positions,
            tick_labels=[sample.rsplit("_", 1)[-1] for sample in group.index],
            widths=0.65,
            patch_artist=True,
            boxprops={"facecolor": colors[treatment], "alpha": 0.6},
            medianprops={"color": "0.15"},
            flierprops={"marker": ".", "markersize": 2, "markeredgecolor": "0.35", "alpha": 0.3},
        )
        ax.text(
            positions.mean(), -0.10, treatment, transform=ax.get_xaxis_transform(),
            ha="center", va="top", color=colors[treatment],
        )
        start = positions[-1] + 2

    ax.axhline(0, color="0.40", linestyle="--", linewidth=0.8, zorder=1)
    ax.set(title="Sample distributions before PCA", ylabel="Standardized abundance", axisbelow=True)
    ax.tick_params(axis="x", labelsize=8, length=0)
    ax.grid(axis="y", color="0.92", linewidth=0.8)
    ax.spines[["right", "top"]].set_visible(False)
    figure.savefig(output, dpi=300)
    plt.close(figure)


def export_pca(samples: pd.DataFrame, metadata: pd.DataFrame, output: Path, *, title: str) -> None:
    pca = PCA(n_components=2, svd_solver="full")
    scores = pd.DataFrame(
        pca.fit_transform(samples.T), index=samples.columns, columns=["PC1", "PC2"]
    )
    plot_scores(scores.join(metadata), pca.explained_variance_ratio_, output, title=title)
    print(f"Wrote PCA plot for {len(scores)} samples to {output}")
