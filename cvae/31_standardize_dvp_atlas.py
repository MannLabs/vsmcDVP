"""Standardize quantile-normalized Atlas and DVP profiles and plot their PCAs."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from ek_vsmc.cvae_inputs import parse_samples, read_tsv
from ek_vsmc.dvp_atlas_pca import dvp_plaque_labels, plot_dvp_atlas_pca


INTERIM = Path(__file__).resolve().parent / "data/interim"
ATLAS_INPUT = INTERIM / "30_atlas_top1000_quantile_normalized.tsv"
DVP_INPUT = INTERIM / "30_dvp_top1000_quantile_normalized.tsv"
COMBINED_OUTPUT = "31_synthetic_atlas_dvp_zscored.tsv"
ORIGINAL_OUTPUT = "31_original_atlas_zscored.tsv"
PCA_OUTPUT = "31_dvp_atlas_pca_zscored.pdf"
ATLAS_SAMPLE = r"^.+_t(?P<replicate>[1-9][0-9]*)\Z"


def read_profiles(path: Path) -> pd.DataFrame:
    samples = read_tsv(path, ["Genes"]).set_index("Genes")
    genes = samples.index
    if samples.empty or not genes.is_unique or (genes.str.strip() == "").any():
        raise ValueError(f"{path}: expected nonempty, unique gene IDs and at least one sample")
    if genes.isin(["sample_id", "proteome", "treatment"]).any():
        raise ValueError(f"{path}: gene IDs must differ from the sample_id, proteome, and treatment output columns")

    try:
        samples = samples.astype(float)
    except ValueError as error:
        raise ValueError(f"{path}: expected numeric measurements") from error
    if not np.isfinite(samples.to_numpy()).all():
        raise ValueError(f"{path}: expected finite measurements")
    return samples.T.rename_axis(index="sample_id", columns=None)


def prepare(atlas_path: Path, dvp_path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    atlas = read_profiles(atlas_path)
    dvp = read_profiles(dvp_path)
    if set(atlas.columns) != set(dvp.columns):
        raise ValueError("Atlas and DVP must contain the same gene IDs")
    if not atlas.index.intersection(dvp.index).empty:
        raise ValueError("Atlas and DVP must have distinct sample IDs")
    dvp = dvp.loc[:, atlas.columns]

    metadata = parse_samples(atlas.index, ATLAS_SAMPLE)
    is_original = metadata["replicate"].str.fullmatch(r"[1-5]")
    original = atlas.loc[is_original]
    synthetic = atlas.loc[~is_original]
    if original.empty or synthetic.empty:
        raise ValueError("Atlas must include original (_t1 through _t5) and synthetic (_t6 onward) samples")

    atlas_scaler = StandardScaler().set_output(transform="pandas").fit(synthetic)
    dvp_scaler = StandardScaler().set_output(transform="pandas")
    scaled_synthetic = atlas_scaler.transform(synthetic)
    scaled_original = atlas_scaler.transform(original)
    scaled_dvp = dvp_scaler.fit_transform(dvp)
    if any(not np.isfinite(frame.to_numpy()).all() for frame in (scaled_synthetic, scaled_original, scaled_dvp)):
        raise ValueError("Standardization produced nonfinite measurements")

    scaled_synthetic.insert(0, "proteome", 0)
    scaled_synthetic.insert(1, "treatment", scaled_synthetic.index.str.split("_", n=1).str[0])
    scaled_original.insert(0, "proteome", 0)
    scaled_dvp.insert(0, "proteome", 1)
    scaled_dvp.insert(1, "treatment", "unknown")
    return pd.concat([scaled_synthetic, scaled_dvp]), scaled_original


def write_pca(combined: pd.DataFrame, original: pd.DataFrame, output: Path) -> bool:
    combined = combined.drop(columns="treatment")
    dvp = combined.loc[combined["proteome"].eq(1)].drop(columns="proteome").T
    synthetic = combined.loc[combined["proteome"].eq(0)]
    atlas = pd.concat([original, synthetic]).drop(columns="proteome").T
    if not all(min(matrix.shape) >= 2 and np.ptp(matrix.to_numpy(), axis=1).any() for matrix in (dvp, atlas)):
        return False

    plot_dvp_atlas_pca(
        dvp, atlas, dvp_plaque_labels(dvp.columns), output,
        title=f"Z-scored DVP and Atlas ({len(atlas):,} proteins)",
        atlas_title="Augmented VSMC atlas PCA",
        original_atlas_samples=original.index,
    )
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--atlas", type=Path, default=ATLAS_INPUT)
    parser.add_argument("--dvp", type=Path, default=DVP_INPUT)
    parser.add_argument("--output-dir", type=Path, default=INTERIM)
    args = parser.parse_args()

    try:
        combined, original = prepare(args.atlas, args.dvp)
        outputs = ((COMBINED_OUTPUT, combined), (ORIGINAL_OUTPUT, original))
        args.output_dir.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=args.output_dir) as directory:
            staging = Path(directory)
            for name, profiles in outputs:
                profiles.to_csv(staging / name, sep="\t")
            has_pca = write_pca(combined, original, staging / PCA_OUTPUT)
            for name, profiles in outputs:
                output = args.output_dir / name
                (staging / name).replace(output)
                print(f"Wrote {len(profiles):,} samples to {output}")
            if has_pca:
                output = args.output_dir / PCA_OUTPUT
                (staging / PCA_OUTPUT).replace(output)
                print(f"Wrote {output}")
            else:
                print("Skipped PCA because each matrix needs at least two proteins, two samples, and sample variation.")
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
