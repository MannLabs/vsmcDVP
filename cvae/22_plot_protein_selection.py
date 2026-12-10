"""Render protein selection figures from the saved outputs of 21_protein_selection.py."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LogNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

ROOT = Path(__file__).resolve().parent
BASELINE_SUFFIX = "_baseline_corrected_log2"
PANEL_SIZES = (250, 500, 750, 1000)
MIN_FREQUENCY = 0.8
ATLAS_OMISSIONS = 5
DVP_OMISSIONS = 24
NETWORK_PARTNERS = 10
RETAINED = "#17665b"
POSITIVE = "#2375a8"
NEGATIVE = "#b34c37"
BAR_COLORS = (RETAINED, "#e4a941", "#8ab6d3", "#9467a5", "#777777")
BAR_LABELS = ("Retained", "Atlas only", "DVP only", "Both", "Score ≤ 0")


def omission_frequencies(ranking, size):
    prefix = f"top{size}"
    return ranking[f"{prefix}_atlas_omission_frequency"], ranking[f"{prefix}_dvp_omission_frequency"]


def panel_counts(ranking, input_dir, suffix=""):
    counts = []
    for size in PANEL_SIZES:
        top = ranking.iloc[:size]
        atlas, dvp = omission_frequencies(top, size)
        if len(top) != size or not (atlas.between(0, 1) & dvp.between(0, 1)).all():
            raise ValueError(f"Invalid top-{size} ranking or omission frequencies")
        atlas_pass = atlas >= MIN_FREQUENCY
        dvp_pass = dvp >= MIN_FREQUENCY
        positive = top["primary_score"] > 0
        retained = positive & atlas_pass & dvp_pass
        genes = top.index[retained].tolist()
        flags = ranking.index[ranking[f"top{size}_retained"].eq(True)].tolist()
        panel_path = input_dir / f"selected_top{size}{suffix}.txt"
        saved = panel_path.read_text(encoding="utf-8").splitlines()
        if genes != saved or genes != flags:
            raise ValueError(f"Top-{size} retention disagrees with saved genes or ranking flags")
        counts.append([
            retained.sum(),
            (positive & ~atlas_pass & dvp_pass).sum(),
            (positive & atlas_pass & ~dvp_pass).sum(),
            (positive & ~atlas_pass & ~dvp_pass).sum(),
            (~positive).sum(),
        ])
    return np.asarray(counts)


def plot_ranking(curve, bars, ranking, counts):
    curve.plot(ranking["primary_rank"], ranking["primary_score"], color="#293b51", lw=1.5)
    for size in PANEL_SIZES:
        curve.axvline(size, color="#687688", ls="--", lw=0.8)
    curve.set(
        title="A  Preservation score by rank",
        xlabel="Primary rank (candidate cutoffs marked)",
        ylabel="Preservation score",
        xlim=(1, len(ranking)),
    )

    bars.set(title="B  Retention and exclusion by cutoff", ylabel="Proteins")
    positions = np.arange(len(PANEL_SIZES))
    bottom = np.zeros(len(PANEL_SIZES), dtype=int)
    visible = counts.any(axis=0)
    for column, color in zip(counts.T, BAR_COLORS):
        bars.bar(positions, column, bottom=bottom, color=color, width=0.64)
        bottom += column
    bars.set_xticks([])
    bars.set_xlim(-0.5, len(PANEL_SIZES) - 0.5)
    table = bars.table(
        cellText=counts[:, visible].T,
        rowLabels=np.asarray(BAR_LABELS)[visible],
        rowColours=np.asarray(BAR_COLORS)[visible],
        colLabels=[f"Top {size:,}" for size in PANEL_SIZES],
        cellLoc="center",
        bbox=(0, -0.34, 1, 0.32),
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    for row in range(1, visible.sum() + 1):
        table[row, -1].get_text().set_color("white" if row in (1, 4, 5) else "#17222c")
    for cell in table.get_celld().values():
        cell.set_edgecolor("#d9e0e5")


def plot_stability(ax, top):
    atlas, dvp = omission_frequencies(top, 750)
    atlas_counts = np.rint(atlas * ATLAS_OMISSIONS).astype(int)
    dvp_counts = np.rint(dvp * DVP_OMISSIONS).astype(int)
    if not (np.allclose(atlas_counts / ATLAS_OMISSIONS, atlas)
            and np.allclose(dvp_counts / DVP_OMISSIONS, dvp)):
        raise ValueError("Top-750 frequencies do not match the expected omission totals")
    cells = np.zeros((DVP_OMISSIONS + 1, ATLAS_OMISSIONS + 1), dtype=int)
    np.add.at(cells, (dvp_counts, atlas_counts), 1)
    cmap = plt.get_cmap("Blues").with_extremes(bad="#f4f6f8")
    norm = LogNorm(1, max(2, cells.max()))
    ax.imshow(np.ma.masked_equal(cells, 0), origin="lower", aspect="auto", cmap=cmap, norm=norm)
    for (y, x), count in np.ndenumerate(cells):
        color = "white" if count and norm(count) > 0.58 else "#293b51"
        ax.text(x, y, str(count) if count else "·", ha="center", va="center", fontsize=8, color=color)

    atlas_threshold = np.ceil(MIN_FREQUENCY * ATLAS_OMISSIONS)
    dvp_threshold = np.ceil(MIN_FREQUENCY * DVP_OMISSIONS)
    ax.axvline(atlas_threshold - 0.5, color=NEGATIVE, ls="--", lw=1.4)
    ax.axhline(dvp_threshold - 0.5, color=NEGATIVE, ls="--", lw=1.4)
    ax.set(
        title="C  Top-750 stability (dashed lines mark ≥80%)",
        xlabel="Atlas omissions in top 750 (of 5)",
        ylabel="DVP omissions in top 750 (of 24)",
        xticks=range(ATLAS_OMISSIONS + 1),
        yticks=range(0, DVP_OMISSIONS + 1, 2),
    )
    x, y = atlas_counts.loc["AAAS"], dvp_counts.loc["AAAS"]
    ax.add_patch(Rectangle((x - 0.49, y - 0.49), 0.98, 0.98, fill=False, lw=1.6, ec="#13283e"))
    ax.set_xlabel(
        f"Atlas omissions in top 750 (of 5)\n"
        f"Outlined cell: AAAS · rank {top.loc['AAAS', 'primary_rank']:.0f} · "
        f"{x}/5 atlas · {y}/24 DVP"
    )


def correlation_axes(ax, xlabel, ylabel):
    ax.axhline(0, color="#d4dce4", lw=0.8)
    ax.axvline(0, color="#d4dce4", lw=0.8)
    ax.plot([-1, 1], [-1, 1], ls="--", lw=0.9, color="#8796a5")
    ax.set(xlim=(-1, 1), ylim=(-1, 1), xlabel=xlabel, ylabel=ylabel, aspect="equal")
    ax.set_xticks([-1, -0.5, 0, 0.5, 1])
    ax.set_yticks([-1, -0.5, 0, 0.5, 1])


def plot_neighborhood(axes, edges, gene, ranking, panel_letter):
    columns = ["atlas_correlation", "dvp_correlation"]
    partners = edges.loc[edges["Genes"].eq(gene)].copy()
    partners["strength"] = partners[columns].abs().max(axis=1)
    partners = partners.sort_values(["strength", "partner"], ascending=[False, True]).head(NETWORK_PARTNERS)
    if partners.empty or not partners["partner"].is_unique:
        raise ValueError(f"Missing or duplicate displayed partners for {gene}")
    angles = np.linspace(np.pi / 2, np.pi / 2 - 2 * np.pi, len(partners), endpoint=False)
    x, y = np.cos(angles), np.sin(angles)

    # Reuse the partner rows and coordinates in both domains and the same absolute scale.
    for ax, domain, column in zip(axes, ("Atlas", "DVP"), columns):
        for px, py, value in zip(x, y, partners[column]):
            color = POSITIVE if value > 0 else NEGATIVE if value < 0 else "#929ca5"
            ax.plot([0, px], [0, py], color=color, lw=0.4 + 3.2 * abs(value), zorder=1)
        ax.scatter(x, y, s=22, color="#293b51", zorder=2)
        for px, py, partner in zip(x, y, partners["partner"]):
            ax.text(px * 1.17, py * 1.16, partner, ha="center", va="center", fontsize=8)
        ax.text(0, 0, gene, ha="center", va="center", color="white", weight="bold",
                bbox={"boxstyle": "round,pad=0.27", "fc": "#293b51", "ec": "none"})
        ax.set(xlim=(-1.5, 1.5), ylim=(-1.33, 1.33), aspect="equal")
        ax.set_axis_off()
        ax.set_title(domain)

    rank = ranking.loc[gene, "primary_rank"]
    status = "retained" if ranking.loc[gene, "top750_retained"] else "excluded"
    axes[0].set_title(f"{panel_letter}  {gene} · rank {rank:.0f} · {status}\nAtlas")
    comparison = axes[2]
    correlation_axes(comparison, "Atlas correlation", "DVP correlation")
    agreement = partners["atlas_edge_sign"].eq(partners["dvp_edge_sign"])
    comparison.scatter(partners[columns[0]], partners[columns[1]], s=27,
                       c=np.where(agreement, RETAINED, NEGATIVE), edgecolors="white", linewidths=0.45)
    comparison.set_title("Displayed partners")


def main_figure(ranking, edges, counts):
    fig = plt.figure(figsize=(12, 14), layout="constrained")
    grid = fig.add_gridspec(5, 2, height_ratios=(1.1, 1.55, 1, 1, 0.25))
    plot_ranking(fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[1, 0]), ranking, counts)
    plot_stability(fig.add_subplot(grid[:2, 1]), ranking.iloc[:750])
    for row, gene, letter in ((2, "MAK16", "D"), (3, "AAAS", "E")):
        layout = grid[row, :].subgridspec(1, 3)
        axes = [fig.add_subplot(layout[0, column]) for column in range(3)]
        plot_neighborhood(axes, edges, gene, ranking, letter)
    footer = fig.add_subplot(grid[4, :])
    footer.set_axis_off()
    footer.text(
        0.5, 0.98,
        "Networks show the 10 shortlisted partners with the strongest absolute correlation in either domain.\n"
        "Edge width scales with |correlation|. Scatterplot colors indicate sign agreement.",
        ha="center", va="top", fontsize=10,
    )
    handles = [
        Line2D([], [], color=POSITIVE, lw=2, label="Positive edge"),
        Line2D([], [], color=NEGATIVE, lw=2, label="Negative edge"),
        Line2D([], [], color=RETAINED, marker="o", ls="", label="Same sign"),
        Line2D([], [], color=NEGATIVE, marker="o", ls="", label="Different signs"),
    ]
    footer.legend(handles=handles, loc="lower center", ncols=4, frameon=False)
    fig.suptitle("From shared proteins to stable candidate panels", weight="bold")
    return fig


def sensitivity_figure(ranking):
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.8), layout="constrained")
    retained = ranking["top750_retained"]
    primary = ranking["primary_score"]
    for ax, column, label in zip(
        axes, ("within_stimulus_atlas_score", "pooled_dvp_score"),
        ("Within-stimulus atlas score", "Pooled DVP score"),
    ):
        alternative = ranking[column]
        limits = (min(primary.min(), alternative.min()), max(primary.max(), alternative.max()))
        pad = (limits[1] - limits[0]) * 0.04
        limits = (limits[0] - pad, limits[1] + pad)
        ax.plot(limits, limits, ls="--", color="#647485", lw=0.9, zorder=0)
        ax.scatter(primary[~retained], alternative[~retained], s=6, color="#8796a5",
                   alpha=0.35, rasterized=True, label="Other shared proteins")
        ax.scatter(primary[retained], alternative[retained], s=9, color=RETAINED,
                   alpha=0.7, rasterized=True, label="Retained at top 750")
        ax.set(xlim=limits, ylim=limits, aspect="equal", xlabel="Primary score", ylabel=label)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=2, frameon=False)
    fig.suptitle("Sensitivity of preservation scores", weight="bold")
    return fig


def mutual_information_figure(edges):
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.6), layout="constrained", sharex=True, sharey=True)
    mi_columns = ["atlas_mi_bits", "dvp_mi_bits"]
    # A reciprocal shortlist entry represents the same protein pair.
    pair_keys = np.sort(edges[["Genes", "partner"]].to_numpy(dtype=str), axis=1)
    pairs = edges.loc[~pd.DataFrame(pair_keys).duplicated().to_numpy()]
    agree = pairs["atlas_edge_sign"].eq(pairs["dvp_edge_sign"])
    bins = np.linspace(0, pairs[mi_columns].max().max(), 61)
    densities = []
    for mask in (agree, ~agree):
        atlas, dvp = pairs.loc[mask, mi_columns].to_numpy().T
        hist, _, _ = np.histogram2d(atlas, dvp, bins=(bins, bins))
        densities.append(hist * (100 / max(1, len(atlas))))
    norm = LogNorm(vmin=min(hist[hist > 0].min() for hist in densities if hist.any()),
                   vmax=max(hist.max() for hist in densities))
    for ax, hist, label, count in zip(
        axes, densities, ("Same correlation sign", "Different correlation signs"), (agree.sum(), (~agree).sum()),
    ):
        mesh = ax.pcolormesh(bins, bins, np.ma.masked_equal(hist.T, 0), cmap="viridis", norm=norm)
        ax.set(title=f"{label}\n{count:,} pairs", xlabel="Atlas mutual information (bits)", aspect="equal")
    axes[0].set_ylabel("DVP mutual information (bits)")
    fig.colorbar(mesh, ax=axes, label="Pairs per bin (% within panel)")
    fig.suptitle("Mutual information of correlation-shortlisted pairs", weight="bold")
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=ROOT / "data/interim/network_feature_selection")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data/final/protein_selection_figures")
    args = parser.parse_args()
    baseline_ranking = args.input_dir / f"network_feature_selection{BASELINE_SUFFIX}.tsv"
    suffix = BASELINE_SUFFIX if baseline_ranking.is_file() else ""
    ranking_path = args.input_dir / f"network_feature_selection{suffix}.tsv"
    ranking = pd.read_csv(ranking_path, sep="\t", index_col="Genes")
    ranking = ranking.sort_values("primary_rank")
    if not ranking.index.is_unique or not np.array_equal(ranking["primary_rank"], np.arange(1, len(ranking) + 1)):
        raise ValueError("Expected unique genes with consecutive primary ranks")
    edges = pd.read_csv(args.input_dir / f"mutual_information_edges{suffix}.tsv", sep="\t")
    counts = panel_counts(ranking, args.input_dir, suffix)

    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
    args.output_dir.mkdir(parents=True, exist_ok=True)
    figures = {
        "protein_selection": main_figure(ranking, edges, counts),
        "preservation_score_sensitivity": sensitivity_figure(ranking),
        "shortlisted_mutual_information": mutual_information_figure(edges),
    }
    for name, figure in figures.items():
        for extension in ("pdf", "png"):
            figure.savefig(args.output_dir / f"{name}.{extension}", dpi=300)
        plt.close(figure)
    print(pd.DataFrame(counts, index=PANEL_SIZES, columns=BAR_LABELS).to_string())
    print(f"Figures saved to {args.output_dir}")


if __name__ == "__main__":
    main()
