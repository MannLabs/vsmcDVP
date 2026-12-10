from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from ek_vsmc.atlas_selection import (
    ATLAS_SELECTED_FILENAME,
    atlas_arm_indices,
    treatment_f_statistics_by_arm,
)


def treatment_f_statistics(samples: pd.DataFrame) -> np.ndarray:
    return treatment_f_statistics_by_arm(samples, atlas_arm_indices(samples.columns))


def select_gene_rows(data: pd.DataFrame) -> pd.DataFrame:
    if data.columns[:2].tolist() != ["Genes", "proteome"]:
        raise ValueError("Expected Genes and proteome as the first two columns")
    genes = data["Genes"]
    if not genes.str.fullmatch(r"[^;\s]+", na=False).all():
        raise ValueError("Expected one nonempty gene label per row")

    scores = pd.Series(treatment_f_statistics(data.iloc[:, 2:]), index=data.index)
    # idxmax chooses the earliest row on ties. Sort the winning indices into input order.
    winners = scores.groupby(genes, sort=False).idxmax().sort_values()
    return data.loc[winners]


def main() -> None:
    interim = Path(__file__).resolve().parent / "data/interim"
    source = interim / "VSMC_atlas_global_secretome_merged_filtered_imputed_genes_expanded.tsv"
    output = interim / ATLAS_SELECTED_FILENAME

    # Preserve the input representation of each retained measurement in the output TSV.
    data = pd.read_csv(source, sep="\t", dtype=str, keep_default_na=False)
    selected = select_gene_rows(data).drop(columns="proteome")
    with TemporaryDirectory(dir=interim) as directory:
        temporary = Path(directory) / output.name
        selected.to_csv(temporary, sep="\t", index=False, encoding="utf-8")
        temporary.replace(output)

    print(f"Wrote {len(selected):,} unique genes to {output}")


if __name__ == "__main__":
    main()
