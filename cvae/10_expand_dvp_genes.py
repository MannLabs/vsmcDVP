from pathlib import Path

import pandas as pd


def main() -> None:
    root = Path(__file__).resolve().parent
    source = root / "data/input/DVP_PG_matrix_filtered_imputed_log.xlsx"
    output = root / "data/interim/DVP_PG_matrix_filtered_imputed_log_genes_expanded.tsv"

    data = pd.read_excel(
        source,
        sheet_name="DVP_PG_matrix_filtered_imputed_",
        engine="openpyxl",
        dtype={"Genes": str},
        keep_default_na=False,  # Preserve literal NA entries in Genes.
        na_values=[""],
    )
    data["Genes"] = data["Genes"].str.split(";", regex=False)
    expanded = data.explode("Genes", ignore_index=True)

    output.parent.mkdir(parents=True, exist_ok=True)
    expanded.to_csv(output, sep="\t", index=False, encoding="utf-8")
    print(f"Wrote {len(expanded):,} data rows to {output}")


if __name__ == "__main__":
    main()
