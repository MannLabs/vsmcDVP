"""Plot DVP and VSMC atlas PCAs side by side for each selected protein panel."""

import argparse
from pathlib import Path

import pandas as pd

from ek_vsmc.atlas_baseline import ATLAS_BASELINE_CORRECTED_FILENAME
from ek_vsmc.atlas_pca import numeric_samples, standardize_proteins
from ek_vsmc.dvp_atlas_pca import dvp_plaque_labels, plot_dvp_atlas_pca


INTERIM = Path(__file__).resolve().parent / "data/interim"
ATLAS_INPUT = INTERIM / f"{Path(ATLAS_BASELINE_CORRECTED_FILENAME).stem}_shared_genes.tsv"
DVP_INPUT = INTERIM / "DVP_PG_matrix_filtered_imputed_log_genes_expanded_shared_genes.tsv"
SELECTION_DIR = INTERIM / "network_feature_selection"
PANEL_SIZES = (250, 500, 750, 1000)


def read_samples(path: Path) -> pd.DataFrame:
    samples = pd.read_csv(path, sep="\t", index_col="Genes", keep_default_na=False)
    if not samples.index.is_unique:
        raise ValueError(f"{path}: expected one row per gene")
    return numeric_samples(samples)


def read_panel(path: Path, available_genes: pd.Index) -> pd.Index:
    genes = pd.Index(path.read_text(encoding="utf-8").split())
    if not genes.is_unique or len(genes) < 2:
        raise ValueError(f"{path}: expected at least two unique genes")
    missing = genes.difference(available_genes)
    if len(missing):
        raise ValueError(f"{path}: genes absent from the shared tables: {', '.join(missing)}")
    return genes


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=INTERIM)
    args = parser.parse_args()

    atlas = read_samples(ATLAS_INPUT)
    dvp = read_samples(DVP_INPUT)
    if set(atlas.index) != set(dvp.index):
        raise ValueError("Atlas and DVP tables must contain the same genes. Run 20_filter_shared_genes.py.")
    panels = {
        size: read_panel(
            SELECTION_DIR / f"selected_top{size}_baseline_corrected_log2.txt", atlas.index,
        )
        for size in PANEL_SIZES
    }
    plaques = dvp_plaque_labels(dvp.columns)
    if plaques.isna().any():
        raise ValueError(f"Invalid DVP sample labels: {', '.join(plaques.index[plaques.isna()])}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for size, genes in panels.items():
        output = args.output_dir / f"23_dvp_atlas_pca_top{size}.pdf"
        plot_dvp_atlas_pca(
            dvp.loc[genes], standardize_proteins(atlas.loc[genes]), plaques, output,
            title=f"Top {size:,} network selection panel ({len(genes):,} retained proteins)",
            atlas_title="Baseline-corrected VSMC atlas PCA",
        )
        print(f"Wrote {output}")


if __name__ == "__main__":
    main()
