import argparse
from pathlib import Path

import pandas as pd

from ek_vsmc.atlas_baseline import ATLAS_BASELINE_CORRECTED_FILENAME
from ek_vsmc.atlas_pca import (
    control_reference,
    export_pca,
    numeric_samples,
    plot_sample_boxplots,
    sample_metadata,
    standardize_proteins,
    standardize_samples,
)
from ek_vsmc.atlas_selection import ATLAS_SELECTED_FILENAME, atlas_arm_indices


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot PCA of the selected atlas.")
    parser.add_argument(
        "--baseline-corrected", action="store_true",
        help="Plot all controls and treatments using the baseline-corrected log2 atlas.",
    )
    args = parser.parse_args()

    interim = Path(__file__).resolve().parent / "data/interim"
    if args.baseline_corrected:
        source = interim / ATLAS_BASELINE_CORRECTED_FILENAME
        samples = numeric_samples(pd.read_csv(source, sep="\t", index_col="Genes", keep_default_na=False))
        atlas_arm_indices(samples.columns)
        export_pca(
            standardize_proteins(samples), sample_metadata(samples.columns),
            interim / "01b_baseline_corrected_pca.png",
            title="PCA of the baseline-corrected atlas",
        )
        return

    source = interim / ATLAS_SELECTED_FILENAME
    output = interim / "01b_sample_pca.png"

    samples = numeric_samples(pd.read_csv(source, sep="\t", index_col="Genes"))
    metadata = sample_metadata(samples.columns)
    standardized = standardize_samples(samples)
    export_pca(standardized, metadata, output, title="PCA of standardized samples")
    boxplot_output = interim / "01b_sample_boxplot.png"
    plot_sample_boxplots(standardized, metadata, boxplot_output)
    print(f"Wrote boxplot for {len(standardized.columns)} samples to {boxplot_output}")

    referenced = control_reference(samples, metadata)
    export_pca(
        referenced, metadata, interim / "01b_control_referenced_pca.png",
        title="Control-referenced PCA of treated samples",
    )


if __name__ == "__main__":
    main()
