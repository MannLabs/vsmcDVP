from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main() -> None:
    root = Path(__file__).resolve().parent
    source = root / "data/input/DVP_PG_matrix_filtered_imputed_log.xlsx"
    output = root / "data/interim/11_dvp_sample_pca.png"

    data = pd.read_excel(source, sheet_name="DVP_PG_matrix_filtered_imputed_", engine="openpyxl")
    samples = data.drop(columns="Genes")
    plaques = samples.columns.to_series().str.extract(r"^(EK[1-9][0-9]*)_.+$", expand=False)
    if plaques.isna().any():
        invalid = plaques.index[plaques.isna()]
        raise ValueError(f"Invalid DVP sample labels: {', '.join(invalid)}")

    measurements = samples.apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    invalid = samples.columns[~np.isfinite(measurements).all(axis=0)]
    if len(invalid):
        raise ValueError(f"Nonfinite measurements in sample columns: {', '.join(invalid)}")

    pca = PCA(n_components=2, svd_solver="full")
    scores = pca.fit_transform(measurements.T)
    pc1_variance, pc2_variance = pca.explained_variance_ratio_

    plaque_order = sorted(plaques.unique(), key=lambda plaque: int(plaque[2:]))
    tab20 = plt.get_cmap("tab20").colors
    tab20b = plt.get_cmap("tab20b")
    colors = [*tab20[::2], *tab20[1::2], *(tab20b(i) for i in (0, 4, 8, 12))]
    if len(plaque_order) > len(colors):
        raise ValueError(f"Only {len(colors)} plaque colors available for {len(plaque_order)} plaques")

    figure, (ax, legend_ax) = plt.subplots(
        ncols=2, figsize=(10, 6), width_ratios=(4, 1), layout="constrained"
    )
    for plaque, color in zip(plaque_order, colors[:len(plaque_order)], strict=True):
        plaque_scores = scores[plaques.eq(plaque).to_numpy()]
        ax.scatter(
            plaque_scores[:, 0], plaque_scores[:, 1], label=plaque, color=color,
            s=27, edgecolors="white", linewidths=0.35,
        )

    handles, labels = ax.get_legend_handles_labels()
    legend_ax.set_axis_off()
    legend_ax.legend(
        handles, labels, title="Plaque ID", loc="center",
        ncols=2, frameon=False, handletextpad=0.2, columnspacing=0.8,
    )
    ax.set(
        title="DVP sample PCA",
        xlabel=f"PC1 ({pc1_variance:.1%})",
        ylabel=f"PC2 ({pc2_variance:.1%})",
        axisbelow=True,
    )
    ax.grid(color="0.92", linewidth=0.8)
    ax.spines[["right", "top"]].set_visible(False)

    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=300)
    plt.close(figure)
    print(f"Wrote PCA plot for {len(scores)} samples across {len(plaque_order)} plaques to {output}")


if __name__ == "__main__":
    main()
