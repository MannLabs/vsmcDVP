"""Augment atlas _t1 through _t5 profiles, normalize jointly with DVP, and export PCA."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from ek_vsmc.atlas_baseline import ATLAS_BASELINE_CORRECTED_FILENAME
from ek_vsmc.cvae_inputs import parse_samples, read_tsv
from ek_vsmc.dvp_atlas_pca import dvp_plaque_labels, plot_dvp_atlas_pca


INTERIM = Path(__file__).resolve().parent / "data/interim"
ATLAS_INPUT = INTERIM / f"{Path(ATLAS_BASELINE_CORRECTED_FILENAME).stem}_shared_genes.tsv"
DVP_INPUT = INTERIM / "DVP_PG_matrix_filtered_imputed_log_genes_expanded_shared_genes.tsv"
SELECTION_DIR = INTERIM / "network_feature_selection"
ATLAS_TREATED_SAMPLE = r"^(?P<stimulus>.+)_t[1-5]$"
SYNTHETIC_PER_TREATMENT = 100
DEFAULT_NEGATIVE_WEIGHT_CAP = 0.10


def read_panel(path: Path) -> pd.Index:
    genes = pd.Index(path.read_text(encoding="utf-8").split(), name="Genes")
    if genes.empty or not genes.is_unique:
        raise ValueError(f"{path}: expected a nonempty panel of unique gene symbols")
    return genes


def read_samples(path: Path, genes: pd.Index, *, treated_only: bool = False) -> pd.DataFrame:
    samples = read_tsv(path, ["Genes"]).set_index("Genes")
    if treated_only:
        samples = samples.loc[:, samples.columns.str.fullmatch(ATLAS_TREATED_SAMPLE)]
        if not len(samples.columns):
            raise ValueError(f"{path}: expected atlas samples ending in _t1 through _t5")
    if not samples.index.is_unique or not len(samples.columns):
        raise ValueError(f"{path}: expected one row per gene and at least one sample")
    missing = genes.difference(samples.index)
    if len(missing):
        raise ValueError(f"{path}: missing {len(missing)} panel genes, including {', '.join(missing[:5])}")
    try:
        selected = samples.loc[genes].astype(float)
    except ValueError as error:
        raise ValueError(f"{path}: expected numeric measurements for the selected genes") from error
    if not np.isfinite(selected.to_numpy()).all():
        raise ValueError(f"{path}: expected finite measurements for the selected genes")
    return selected


def sample_mixture_weights(rng: np.random.Generator, negative_weight_cap: float) -> np.ndarray:
    """Draw three weights that sum to one with bounded total negative weight."""
    while True:
        weights = rng.dirichlet(np.ones(3))
        # Expand the simplex to allow each weight to reach -cap, then enforce
        # the cap on their combined negative magnitude.
        weights += negative_weight_cap * (3 * weights - 1)
        if -weights[weights < 0].sum() <= negative_weight_cap:
            return weights


def augment_atlas(
    atlas: pd.DataFrame,
    rng: np.random.Generator,
    *,
    negative_weight_cap: float = DEFAULT_NEGATIVE_WEIGHT_CAP,
) -> pd.DataFrame:
    if not np.isfinite(negative_weight_cap) or negative_weight_cap < 0:
        raise ValueError("Negative weight cap must be finite and nonnegative")
    metadata = parse_samples(atlas.columns, ATLAS_TREATED_SAMPLE)
    synthetic = {}
    for stimulus, group in metadata.groupby("stimulus", sort=False):
        treated = group.index
        if len(treated) < 3:
            raise ValueError(f"{stimulus}: expected at least three atlas samples ending in _t1 through _t5")
        values = atlas[treated].to_numpy()
        # Reserve _t1 through _t5 for original replicates.
        for replicate in range(6, 6 + SYNTHETIC_PER_TREATMENT):
            sources = rng.choice(len(treated), size=3, replace=False)
            weights = sample_mixture_weights(rng, negative_weight_cap)
            synthetic[f"{stimulus}_t{replicate}"] = values[:, sources] @ weights
    return pd.concat([atlas, pd.DataFrame(synthetic, index=atlas.index)], axis=1)


def quantile_normalize(values: np.ndarray) -> np.ndarray:
    """Pool sample quantiles and assign tied values the mean of their target ranks."""
    order = np.argsort(values, axis=0)
    sorted_values = np.take_along_axis(values, order, axis=0)
    target = sorted_values.mean(axis=1)
    normalized = np.empty_like(sorted_values)
    for column, ranked in enumerate(sorted_values.T):
        starts = np.r_[0, np.flatnonzero(ranked[1:] != ranked[:-1]) + 1]
        counts = np.diff(starts, append=len(ranked))
        means = np.add.reduceat(target, starts) / counts
        normalized[order[:, column], column] = np.repeat(means, counts)
    return normalized


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    panels = parser.add_mutually_exclusive_group()
    panels.add_argument("--top", type=int, default=1000, help="Saved panel cutoff (default: 1000)")
    panels.add_argument("--panel-file", type=Path, help="Custom selected panel with one gene per line")
    parser.add_argument("--atlas", type=Path, default=ATLAS_INPUT)
    parser.add_argument("--dvp", type=Path, default=DVP_INPUT)
    parser.add_argument("--seed", type=int, default=42, help="Random seed for atlas augmentation (default: 42)")
    parser.add_argument(
        "--negative-weight-cap", type=float, default=DEFAULT_NEGATIVE_WEIGHT_CAP,
        help="Maximum sum of negative weight magnitudes per synthetic sample (default: 0.10; 0 disables)",
    )
    parser.add_argument("--output-dir", type=Path, default=INTERIM)
    args = parser.parse_args()
    if args.top < 1:
        parser.error("--top must be positive")
    if args.seed < 0:
        parser.error("--seed must be nonnegative")

    panel_path = args.panel_file or SELECTION_DIR / f"selected_top{args.top}_baseline_corrected_log2.txt"
    label = args.panel_file.stem if args.panel_file else f"top{args.top}"
    try:
        genes = read_panel(panel_path)
        dvp = read_samples(args.dvp, genes)
        atlas = read_samples(args.atlas, genes, treated_only=True)
        augmented = augment_atlas(
            atlas, np.random.default_rng(args.seed), negative_weight_cap=args.negative_weight_cap,
        )
    except (OSError, ValueError) as error:
        parser.error(str(error))

    normalized = quantile_normalize(np.column_stack([dvp.to_numpy(), augmented.to_numpy()]))
    dvp_values, atlas_values = np.split(normalized, [dvp.shape[1]], axis=1)
    normalized_dvp = pd.DataFrame(dvp_values, index=genes, columns=dvp.columns)
    normalized_atlas = pd.DataFrame(atlas_values, index=genes, columns=augmented.columns)
    outputs = (
        (f"30_dvp_{label}_quantile_normalized.tsv", normalized_dvp),
        (f"30_atlas_{label}_quantile_normalized.tsv", normalized_atlas),
    )
    pca_name = f"30_dvp_atlas_pca_{label}.pdf"
    can_plot = all(
        min(values.shape) >= 2 and np.ptp(values, axis=1).any()
        for values in (dvp_values, atlas_values)
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output_dir) as directory:
        staging = Path(directory)
        for name, samples in outputs:
            samples.to_csv(staging / name, sep="\t")
        if can_plot:
            plot_dvp_atlas_pca(
                normalized_dvp, normalized_atlas, dvp_plaque_labels(dvp.columns),
                staging / pca_name,
                title=f"Quantile-normalized DVP and atlas ({len(genes):,} retained proteins)",
                atlas_title="Augmented VSMC atlas PCA",
                original_atlas_samples=atlas.columns,
            )
        for name, samples in outputs:
            output = args.output_dir / name
            (staging / name).replace(output)
            print(f"Wrote {len(genes):,} genes and {samples.shape[1]:,} samples to {output}")
        if can_plot:
            output = args.output_dir / pca_name
            (staging / pca_name).replace(output)
            print(f"Wrote {output}")
        else:
            print("Skipped PCA because each matrix needs at least two genes, two samples, and sample variation.")
    print(f"Added {augmented.shape[1] - atlas.shape[1]:,} synthetic atlas samples")


if __name__ == "__main__":
    main()
