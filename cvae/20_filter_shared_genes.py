import csv
import math
from pathlib import Path
from statistics import pvariance
from tempfile import TemporaryDirectory


ATLAS_STEM = (
    "VSMC_atlas_global_secretome_merged_filtered_imputed_genes_f_selected_baseline_corrected_log2"
)
DVP_STEM = "DVP_PG_matrix_filtered_imputed_log_genes_expanded"


def read_gene_rows(path: Path) -> tuple[list[str], dict[str, list[list[str]]]]:
    with path.open(encoding="utf-8", newline="") as source:
        reader = csv.reader(source, delimiter="\t", strict=True)
        try:
            header = next(reader, [])
            if len(header) < 2 or header[0] != "Genes":
                raise ValueError(f"{path}: expected Genes followed by sample columns")
            if any(not sample.strip() for sample in header[1:]) or len(set(header)) != len(header):
                raise ValueError(f"{path}: expected nonempty, unique column names")

            rows_by_gene = {}
            for row in reader:
                if len(row) != len(header):
                    raise ValueError(f"{path}:{reader.line_num}: expected {len(header)} columns")
                gene = row[0]
                if not gene or ";" in gene or any(char.isspace() for char in gene):
                    raise ValueError(f"{path}:{reader.line_num}: expected one gene symbol")
                rows_by_gene.setdefault(gene, []).append(row)
        except csv.Error as error:
            raise ValueError(f"{path}:{reader.line_num}: {error}") from error

    return header, rows_by_gene


def population_variance(row: list[str], path: Path) -> float:
    try:
        values = [float(value) for value in row[1:]]
    except ValueError as error:
        raise ValueError(f"{path}: nonnumeric measurement for duplicate gene {row[0]}") from error
    if not all(map(math.isfinite, values)):
        raise ValueError(f"{path}: nonfinite measurement for duplicate gene {row[0]}")
    return pvariance(values)


def filter_shared_genes(interim: Path) -> tuple[int, int]:
    atlas_path = interim / f"{ATLAS_STEM}.tsv"
    dvp_path = interim / f"{DVP_STEM}.tsv"
    atlas_header, atlas_rows = read_gene_rows(atlas_path)
    dvp_header, dvp_rows = read_gene_rows(dvp_path)
    duplicate_atlas_gene = next((gene for gene, rows in atlas_rows.items() if len(rows) > 1), None)
    if duplicate_atlas_gene is not None:
        raise ValueError(f"{atlas_path}: expected one row per gene, found duplicates for {duplicate_atlas_gene}")

    shared_genes = [gene for gene in atlas_rows if gene in dvp_rows]
    if not shared_genes:
        raise ValueError(f"{atlas_path} and {dvp_path}: no shared genes")

    atlas_selected = [atlas_rows[gene][0] for gene in shared_genes]
    dvp_selected = []
    duplicates_resolved = 0
    for gene in shared_genes:
        candidates = dvp_rows[gene]
        if len(candidates) == 1:
            dvp_selected.append(candidates[0])
        else:
            # max returns the first candidate when variances are equal.
            winner = max(candidates, key=lambda row: population_variance(row, dvp_path))
            dvp_selected.append(winner)
            duplicates_resolved += 1

    outputs = (
        (f"{ATLAS_STEM}_shared_genes.tsv", atlas_header, atlas_selected),
        (f"{DVP_STEM}_shared_genes.tsv", dvp_header, dvp_selected),
    )
    with TemporaryDirectory(dir=interim) as directory:
        staging = Path(directory)
        for name, header, rows in outputs:
            with (staging / name).open("w", encoding="utf-8", newline="") as target:
                writer = csv.writer(target, delimiter="\t", lineterminator="\n")
                writer.writerow(header)
                writer.writerows(rows)
        for name, _, _ in outputs:
            (staging / name).replace(interim / name)

    return len(shared_genes), duplicates_resolved


def main() -> None:
    interim = Path(__file__).resolve().parent / "data/interim"
    shared_count, duplicates_resolved = filter_shared_genes(interim)
    print(f"Wrote {shared_count:,} shared genes to each TSV in {interim}")
    print(f"Resolved duplicate DVP rows for {duplicates_resolved:,} shared genes")


if __name__ == "__main__":
    main()
