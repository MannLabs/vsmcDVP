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
)
from ek_vsmc.atlas_selection import atlas_arm_indices


def main() -> None:
    interim = Path(__file__).resolve().parent / "data/interim"
    source = interim / ATLAS_BASELINE_CORRECTED_FILENAME
    samples = numeric_samples(pd.read_csv(source, sep="\t", index_col="Genes", keep_default_na=False))
    atlas_arm_indices(samples.columns)
    metadata = sample_metadata(samples.columns)

    standardized = standardize_proteins(samples)
    export_pca(
        standardized, metadata, interim / "02b_sample_pca.pdf",
        title="PCA of the baseline-corrected atlas",
    )
    boxplot_output = interim / "02b_sample_boxplot.pdf"
    plot_sample_boxplots(standardized, metadata, boxplot_output)
    print(f"Wrote boxplot for {len(standardized.columns)} samples to {boxplot_output}")

    referenced = control_reference(samples, metadata)
    export_pca(
        referenced, metadata, interim / "02b_control_referenced_pca.pdf",
        title="Control-referenced PCA of corrected treated samples",
    )


if __name__ == "__main__":
    main()
