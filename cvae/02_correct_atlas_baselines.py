import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from ek_vsmc.atlas_baseline import ATLAS_BASELINE_CORRECTED_FILENAME, correct_atlas_baselines
from ek_vsmc.atlas_selection import ATLAS_SELECTED_FILENAME


def main() -> None:
    parser = argparse.ArgumentParser(description="Align stimulus-specific atlas control baselines.")
    parser.add_argument(
        "--input-scale", choices=("log2", "linear"), default="log2",
        help="Abundance scale of the selected atlas (default: log2).",
    )
    args = parser.parse_args()

    interim = Path(__file__).resolve().parent / "data/interim"
    source = interim / ATLAS_SELECTED_FILENAME
    output = interim / ATLAS_BASELINE_CORRECTED_FILENAME

    data = pd.read_csv(source, sep="\t", dtype=str, keep_default_na=False)
    if data.columns[:1].tolist() != ["Genes"]:
        raise ValueError(f"{source}: expected Genes as the first column")
    genes = data["Genes"]
    if not genes.is_unique or not genes.str.fullmatch(r"[^;\s]+", na=False).all():
        raise ValueError(f"{source}: expected one unique, nonempty gene label per row")
    corrected = correct_atlas_baselines(data.set_index("Genes"), input_scale=args.input_scale)

    with TemporaryDirectory(dir=interim) as directory:
        temporary = Path(directory) / output.name
        corrected.to_csv(temporary, sep="\t", encoding="utf-8")
        temporary.replace(output)

    print(f"Wrote {len(corrected):,} genes across {len(corrected.columns)} samples to {output}")


if __name__ == "__main__":
    main()
