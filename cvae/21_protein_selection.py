"""Explore cross-domain network preservation using the treated-only VSMC atlas."""

from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TextIO

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from ek_vsmc.rank_preservation import (
    RankNetwork,
    omission_frequencies,
    rank_network,
    rank_scores,
    score_networks,
)


INTERIM = Path(__file__).resolve().parent / "data/interim"
BASELINE_SUFFIX = "_baseline_corrected_log2"
ATLAS_NAME = (
    "VSMC_atlas_global_secretome_merged_filtered_imputed_genes_f_selected"
    f"{BASELINE_SUFFIX}_shared_genes.tsv"
)
DVP_NAME = "DVP_PG_matrix_filtered_imputed_log_genes_expanded_shared_genes.tsv"
ATLAS_SAMPLE = re.compile(r"(?P<group>.+)_(?P<arm>[ct])[1-9][0-9]*")
DVP_SAMPLE = re.compile(r"(?P<group>EK[1-9][0-9]*)(?:_repeat)?_Niche[1-9][0-9]*")
PANEL_SIZES = (250, 500, 750, 1000)
MIN_OMISSION_FREQUENCY = 0.8


def read_gene_matrix(path: Path) -> pd.DataFrame:
    """Read and validate the shape of a gene-by-sample TSV."""
    with path.open(encoding="utf-8", newline="") as source:
        reader = csv.reader(source, delimiter="\t", strict=True)
        header = next(reader, [])
        if len(header) < 2 or header[0] != "Genes":
            raise ValueError(f"{path}: expected Genes followed by sample columns")
        if len(set(header)) != len(header) or any(not name.strip() for name in header):
            raise ValueError(f"{path}: expected unique, nonempty column names")
        rows = []
        for row in reader:
            if len(row) != len(header) or not row[0].strip():
                raise ValueError(f"{path}:{reader.line_num}: malformed gene row")
            rows.append(row)
    matrix = pd.DataFrame(rows, columns=header).set_index("Genes")
    if not matrix.index.is_unique:
        raise ValueError(f"{path}: expected one row per gene")
    return matrix


def parse_samples(samples: pd.Index, pattern: re.Pattern[str]) -> list[re.Match[str]]:
    metadata = []
    for sample in samples:
        match = pattern.fullmatch(sample)
        if match is None:
            raise ValueError(f"Unrecognized sample name: {sample}")
        metadata.append(match)
    return metadata


def treated_atlas(atlas: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    metadata = parse_samples(atlas.columns, ATLAS_SAMPLE)
    treated = [match for match in metadata if match["arm"] == "t"]
    return atlas.loc[:, [match[0] for match in treated]], np.asarray(
        [match["group"] for match in treated]
    )


def measurements(matrix: pd.DataFrame, path: Path) -> np.ndarray:
    try:
        values = matrix.to_numpy(dtype=np.float64).T
    except ValueError as error:
        raise ValueError(f"{path}: expected numeric measurements") from error
    if not np.isfinite(values).all():
        raise ValueError(f"{path}: expected finite measurements")
    return values


def quantile_bins(network: RankNetwork) -> np.ndarray:
    """Assign weighted quantile bins by the midpoint of each tied value's mass."""
    bins = np.empty(network.ranks.shape, dtype=np.intp)
    for gene, column in enumerate(network.ranks.T):
        _, inverse = np.unique(column, return_inverse=True)
        mass = np.bincount(inverse, weights=network.weights)
        midpoints = mass.cumsum() - mass / 2
        bins[:, gene] = np.minimum((3 * midpoints[inverse]).astype(int), 2)
    return bins


def binned_mutual_information(
    bins: np.ndarray, weights: np.ndarray, gene: int, partners: np.ndarray
) -> np.ndarray:
    """Estimate MI in bits from weighted 3-by-3 contingency tables."""
    codes = 3 * bins[:, gene, None] + bins[:, partners]
    codes += 9 * np.arange(len(partners))
    joint = np.bincount(
        codes.ravel(),
        weights=np.broadcast_to(weights[:, None], codes.shape).ravel(),
        minlength=9 * len(partners),
    ).reshape(-1, 3, 3)
    independent = joint.sum(axis=1, keepdims=True) * joint.sum(axis=2, keepdims=True)
    occupied = joint > 0
    terms = np.zeros_like(joint)
    terms[occupied] = joint[occupied] * np.log2(joint[occupied] / independent[occupied])
    return np.round(terms.sum(axis=(1, 2)), decimals=12)


def edge_diagnostics(
    atlas: RankNetwork, dvp: RankNetwork, genes: pd.Index, target: TextIO
) -> pd.DataFrame:
    atlas_bins, dvp_bins = quantile_bins(atlas), quantile_bins(dvp)
    writer = csv.writer(target, delimiter="\t", lineterminator="\n")
    writer.writerow(
        ["Genes", "partner", "atlas_correlation", "dvp_correlation",
         "atlas_edge_sign", "dvp_edge_sign", "atlas_mi_bits", "dvp_mi_bits"]
    )
    overlap = np.full(len(genes), np.nan)
    mi_agreement = np.full(len(genes), np.nan)
    mi_count = np.zeros(len(genes), dtype=int)
    for i, (atlas_edges, dvp_edges) in enumerate(zip(atlas.edges, dvp.edges)):
        valid = np.isfinite(atlas_edges) & np.isfinite(dvp_edges)
        valid[i] = False
        shared = np.flatnonzero(valid)
        if not len(shared):
            continue
        atlas_top = shared[np.argsort(-np.abs(atlas_edges[shared]), kind="stable")[:50]]
        dvp_top = shared[np.argsort(-np.abs(dvp_edges[shared]), kind="stable")[:50]]
        common = np.intersect1d(atlas_top, dvp_top)
        same_sign = (np.sign(atlas_edges[common]) == np.sign(dvp_edges[common]))
        overlap[i] = np.count_nonzero(same_sign & (atlas_edges[common] != 0)) / len(atlas_top)

        partners = np.union1d(atlas_top[:25], dvp_top[:25])
        atlas_mi = binned_mutual_information(atlas_bins, atlas.weights, i, partners)
        dvp_mi = binned_mutual_information(dvp_bins, dvp.weights, i, partners)
        mi_count[i] = len(partners)
        if len(partners) >= 3 and np.ptp(atlas_mi) > 0 and np.ptp(dvp_mi) > 0:
            mi_agreement[i] = np.corrcoef(rankdata(atlas_mi), rankdata(dvp_mi))[0, 1]
        for j, a_mi, d_mi in zip(partners, atlas_mi, dvp_mi):
            a_edge, d_edge = atlas_edges[j], dvp_edges[j]
            writer.writerow(
                [genes[i], genes[j], a_edge, d_edge, int(np.sign(a_edge)),
                 int(np.sign(d_edge)), a_mi, d_mi]
            )
    return pd.DataFrame(
        {
            "signed_top50_overlap": overlap,
            "mi_partner_count": mi_count,
            "mi_partner_profile_spearman": mi_agreement,
        },
        index=genes,
    )


def rank_features(
    atlas_values: np.ndarray,
    atlas_groups: np.ndarray,
    dvp_values: np.ndarray,
    dvp_groups: np.ndarray,
    genes: pd.Index,
    edge_output: TextIO,
) -> tuple[pd.DataFrame, dict[int, pd.Index]]:
    atlas = rank_network(atlas_values)
    dvp = rank_network(dvp_values, dvp_groups)
    primary = score_networks(atlas, dvp)
    order, ranks = rank_scores(primary)
    if not len(order):
        raise ValueError("No genes have a defined network preservation score")
    metrics = pd.DataFrame({"primary_score": primary, "primary_rank": ranks}, index=genes)
    for label, scores in (
        ("within_stimulus_atlas", score_networks(rank_network(atlas_values, atlas_groups), dvp)),
        ("pooled_dvp", score_networks(atlas, rank_network(dvp_values))),
    ):
        metrics[f"{label}_score"] = scores
        metrics[f"{label}_rank"] = rank_scores(scores)[1]
    metrics = metrics.join(edge_diagnostics(atlas, dvp, genes, edge_output))

    atlas_frequency = omission_frequencies(
        atlas_values, atlas_groups, dvp,
        adjust_groups=False, panel_sizes=PANEL_SIZES, domain="atlas",
    )
    dvp_frequency = omission_frequencies(
        dvp_values, dvp_groups, atlas,
        adjust_groups=True, panel_sizes=PANEL_SIZES, domain="DVP",
    )
    panels = {}
    for column, size in enumerate(PANEL_SIZES):
        a_freq, d_freq = atlas_frequency[:, column], dvp_frequency[:, column]
        metrics[f"top{size}_atlas_omission_frequency"] = a_freq
        metrics[f"top{size}_dvp_omission_frequency"] = d_freq
        top = order[:size]
        stable = (
            (primary[top] > 0)
            & (a_freq[top] >= MIN_OMISSION_FREQUENCY)
            & (d_freq[top] >= MIN_OMISSION_FREQUENCY)
        )
        panels[size] = genes[top[stable]]
        metrics[f"top{size}_retained"] = genes.isin(panels[size])
    sorted_indices = np.concatenate((order, np.flatnonzero(~np.isfinite(primary))))
    return metrics.iloc[sorted_indices], panels


def run(atlas_path: Path, dvp_path: Path, output_dir: Path) -> None:
    atlas, atlas_groups = treated_atlas(read_gene_matrix(atlas_path))
    dvp = read_gene_matrix(dvp_path)
    if len(atlas.index.difference(dvp.index)) or len(dvp.index.difference(atlas.index)):
        raise ValueError("Atlas and DVP must contain the same gene symbols")
    dvp = dvp.loc[atlas.index]
    dvp_groups = np.asarray([match["group"] for match in parse_samples(dvp.columns, DVP_SAMPLE)])
    for name, groups in (("atlas", atlas_groups), ("DVP", dvp_groups)):
        _, counts = np.unique(groups, return_counts=True)
        if len(counts) < 2 or len(groups) - counts.max() < 3:
            raise ValueError(f"{name}: need at least three samples after each group omission")
    atlas_values, dvp_values = measurements(atlas, atlas_path), measurements(dvp, dvp_path)
    atlas_stem = atlas_path.stem.removesuffix("_shared_genes")
    output_suffix = BASELINE_SUFFIX if atlas_stem.endswith(BASELINE_SUFFIX) else ""

    output_dir.mkdir(parents=True, exist_ok=True)
    print(
        f"Scoring {len(atlas)} genes using {atlas.shape[1]} treated atlas samples "
        f"and {dvp.shape[1]} DVP neighborhoods",
        flush=True,
    )
    with TemporaryDirectory(dir=output_dir) as result_dir:
        staging = Path(result_dir)
        with (staging / f"mutual_information_edges{output_suffix}.tsv").open(
            "w", encoding="utf-8", newline=""
        ) as edges:
            metrics, panels = rank_features(
                atlas_values, atlas_groups, dvp_values, dvp_groups, atlas.index, edges
            )
        metrics.to_csv(staging / f"network_feature_selection{output_suffix}.tsv", sep="\t")
        for size, genes in panels.items():
            (staging / f"selected_top{size}{output_suffix}.txt").write_text(
                "".join(f"{gene}\n" for gene in genes), encoding="utf-8"
            )
        for result in staging.iterdir():
            result.replace(output_dir / result.name)
    print(f"Feature selection results: {output_dir}")
    for size, genes in panels.items():
        print(f"Top {size}: retained {len(genes)} genes")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--atlas", type=Path, default=INTERIM / ATLAS_NAME)
    parser.add_argument("--dvp", type=Path, default=INTERIM / DVP_NAME)
    parser.add_argument("--output-dir", type=Path, default=INTERIM / "network_feature_selection")
    args = parser.parse_args()
    run(args.atlas, args.dvp, args.output_dir)


if __name__ == "__main__":
    main()
