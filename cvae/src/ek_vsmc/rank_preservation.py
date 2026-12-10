"""Weighted rank networks and agreement between their signed edge profiles."""

from dataclasses import dataclass

import numpy as np
from scipy.stats import rankdata


@dataclass(frozen=True)
class RankNetwork:
    ranks: np.ndarray
    weights: np.ndarray
    edges: np.ndarray


def group_weights(groups):
    """Give each group equal total mass and each member equal mass within its group."""
    _, inverse, counts = np.unique(groups, return_inverse=True, return_counts=True)
    return 1.0 / (len(counts) * counts[inverse])


def rank_network(values, groups=None, *, center_groups=True):
    ranks = rankdata(values, axis=0, method="average")
    if groups is None:
        weights = np.full(len(ranks), 1.0 / len(ranks))
    else:
        groups = np.asarray(groups)
        weights = group_weights(groups)
        if center_groups:
            for group in np.unique(groups):
                members = groups == group
                ranks[members] -= ranks[members].mean(axis=0)
    ranks -= np.average(ranks, axis=0, weights=weights)
    weighted = ranks * np.sqrt(weights[:, None])
    norms = np.linalg.norm(weighted, axis=0)
    varies = np.ptp(ranks, axis=0) > 0
    np.divide(weighted, norms, out=weighted, where=varies)
    # Keep ties arising from integer ranks despite floating point roundoff.
    edges = np.clip(weighted.T @ weighted, -1.0, 1.0).round(12)
    edges[~varies, :] = np.nan
    edges[:, ~varies] = np.nan
    return RankNetwork(ranks, weights, edges)


def rowwise_network_profile_similarity(edges_a, edges_b):
    """Spearman-correlate matching rows over common partners, omitting self-edges."""
    n_genes = len(edges_a)
    scores = np.full(n_genes, np.nan)
    for start in range(0, n_genes, 128):
        stop = min(start + 128, n_genes)
        a, b = edges_a[start:stop], edges_b[start:stop]
        valid = np.isfinite(a) & np.isfinite(b)
        valid[np.arange(stop - start), np.arange(start, stop)] = False
        counts = valid.sum(axis=1)
        ranked = []
        for edges in (a, b):
            ranks = rankdata(np.where(valid, edges, np.nan), axis=1, nan_policy="omit")
            means = (counts + 1) / 2
            ranked.append(np.where(valid, ranks - means[:, None], 0.0))
        left, right = ranked
        norms = np.linalg.norm(left, axis=1) * np.linalg.norm(right, axis=1)
        np.divide(
            np.einsum("ij,ij->i", left, right),
            norms,
            out=scores[start:stop],
            where=(counts >= 3) & (norms > 0),
        )
    return scores


def score_networks(atlas, dvp):
    return rowwise_network_profile_similarity(atlas.edges, dvp.edges)


def rank_scores(scores):
    finite = np.flatnonzero(np.isfinite(scores))
    order = finite[np.argsort(-scores[finite], kind="stable")]
    ranks = np.full(len(scores), np.nan)
    ranks[order] = np.arange(1, len(order) + 1)
    return order, ranks


def omission_frequencies(
    values, groups, other, *, adjust_groups, panel_sizes, domain, center_groups=True
):
    """Count top-rank membership after removing one group at a time."""
    unique = np.unique(groups)
    counts = np.zeros((values.shape[1], len(panel_sizes)), dtype=int)
    for group in unique:
        keep = groups != group
        network = rank_network(
            values[keep], groups[keep] if adjust_groups else None, center_groups=center_groups
        )
        scores = score_networks(network, other) if domain == "atlas" else score_networks(other, network)
        order, _ = rank_scores(scores)
        for column, size in enumerate(panel_sizes):
            counts[order[:size], column] += 1
    return counts / len(unique)
