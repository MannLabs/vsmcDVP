from pathlib import Path

import pandas as pd


def main() -> None:
    root = Path(__file__).resolve().parent
    source = root / "data/input/VSMC_atlas_global_secretome_merged_filtered_imputed.xlsx"
    output = root / "data/interim/VSMC_atlas_global_secretome_merged_filtered_imputed_genes_expanded.tsv"

    data = pd.read_excel(source, sheet_name="Sheet1", engine="openpyxl", usecols="A:AZ")
    data["Genes"] = data["Genes"].str.split(";", regex=False)
    expanded = data.explode("Genes", ignore_index=True)

    output.parent.mkdir(parents=True, exist_ok=True)
    expanded.to_csv(output, sep="\t", index=False, encoding="utf-8")
    print(f"Wrote {len(expanded):,} data rows to {output}")


if __name__ == "__main__":
    main()
