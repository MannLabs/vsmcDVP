"""Independent, group-aware domain checks for random forest release."""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from scipy.spatial.distance import cdist, pdist

from .cvae_evaluation import binary_auc, heldout_domain_probes
from .cvae_inputs import read_tsv
from .rank_preservation import group_weights
from .treatment_evaluation import domain_weights


def read_shared_states(path, metadata, basis):
    if path is None:
        return np.full(len(metadata), "", dtype=object)
    if not isinstance(basis, str) or not basis.strip():
        raise ValueError("Document the independent biological measurements in shared_states_basis")
    table = read_tsv(path, ["sample_id", "shared_state"])
    if (list(table.columns) != ["sample_id", "shared_state"] or not isinstance(table.index, pd.RangeIndex)
            or table.empty or not table.sample_id.is_unique
            or not set(table.sample_id) <= set(metadata.loc[~metadata.is_synthetic, "sample_id"])):
        raise ValueError("Shared states require unique sample IDs of original profiles and a shared_state column")
    states = table.shared_state.astype(str)
    if states.str.strip().eq("").any() or states.str.strip().ne(states).any():
        raise ValueError("Shared-state labels must be nonempty and have no surrounding whitespace")
    return metadata.sample_id.map(dict(zip(table.sample_id, states, strict=True))).fillna("").to_numpy()


def group_centroids(values, metadata):
    return np.stack([values[rows].mean(axis=0) for rows in
                     metadata.groupby(["proteome", "biological_group_id"], sort=True).indices.values()])


def median_bandwidth(values):
    distances = pdist(values)
    positive = distances[distances > 0]
    if not positive.size:
        return 1.0
    # Match the lower median used by the training diagnostic for an even sample count.
    middle = (positive.size - 1) // 2
    return float(max(np.partition(positive, middle)[middle], 1e-6))


def multiscale_mmd(a, b, bandwidth, multipliers):
    """Biased Gaussian MMD² including kernel diagonals."""
    variance = np.maximum(2 * (bandwidth * np.asarray(multipliers)) ** 2, 1e-12)

    def kernel(x, y):
        squared = cdist(x, y, metric="sqeuclidean")
        return np.mean([np.exp(-squared / width).mean() for width in variance])

    return float(max(0, kernel(a, a) + kernel(b, b) - 2 * kernel(a, b)))


def domain_auc_interval(scores, groups, replicates, seed):
    if not replicates:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    scores = scores.assign(group=groups)
    instances = []
    for _, subset in scores.groupby("proteome"):
        lists = [block.dvp_score.to_numpy() for _, block in subset.groupby("group")]
        if len(lists) < 3:
            return np.nan, np.nan
        instances.append(lists)
    draws = []
    for _ in range(replicates):
        sampled = [[groups[i] for i in rng.integers(len(groups), size=len(groups))] for groups in instances]
        values = np.concatenate([group for side in sampled for group in side])
        truth = np.repeat([0, 1], [sum(map(len, side)) for side in sampled])
        weights = np.concatenate([np.full(len(group), 1 / (len(side) * len(group)))
                                  for side in sampled for group in side])
        draws.append(binary_auc(truth, values, weights)[1])
    return np.quantile(draws, (0.025, 0.975))


class SharedStateAudit:
    def __init__(self, metadata, states, train, embeddings, config):
        self.metadata = metadata
        self.states = states
        self.train = train
        self.config = config
        self.labels = metadata.proteome.to_numpy()
        states_by_domain = [set(states[train][self.labels[train] == domain]) - {""} for domain in (0, 1)]
        self.shared = sorted(set.intersection(*states_by_domain))
        self.scalers = {}
        for name, embedding in embeddings.items():
            weights = domain_weights(metadata.iloc[train])
            self.scalers[name] = StandardScaler().fit(embedding, sample_weight=weights)
        standardized = self.scalers["unaligned"].transform(embeddings["unaligned"])
        centroids = group_centroids(standardized, metadata.iloc[train])
        self.width = median_bandwidth(centroids)

    def evaluate(self, holdout, training_means, holdout_means, seed):
        indices = np.r_[self.train, holdout]
        meta = self.metadata.iloc[indices].reset_index(drop=True)
        training = np.arange(len(indices)) < len(self.train)
        d = self.labels[indices]
        states = self.states[indices]
        representations = {
            name: scaler.transform(np.concatenate((training_means[name], holdout_means[name])))
            for name, scaler in self.scalers.items()
        }
        summaries, probes = [], []
        for state in self.shared:
            t = training & (states == state)
            h = ~training & (states == state)
            counts = {f"{split}_groups_{domain}": meta.loc[rows & (d == domain), "biological_group_id"].nunique()
                      for split, rows in (("train", t), ("holdout", h)) for domain in (0, 1)}
            supported = min(counts.values()) >= max(2, self.config["min_groups"])
            row = {"shared_state": state, "supported": supported, "bandwidth": self.width, **counts}
            if supported:
                for name, values in representations.items():
                    a, b = [group_centroids(values[h & (d == k)], meta.loc[h & (d == k)])
                            for k in (0, 1)]
                    row[f"{name}_mmd"] = multiscale_mmd(a, b, self.width, self.config["bandwidth_multipliers"])
                metrics, details = heldout_domain_probes(
                    representations["aligned"], d, t, h, domain_weights(meta.loc[t]), domain_weights(meta.loc[h]))
                detail = pd.DataFrame(details)
                for name, scores in detail.loc[detail.partition.eq("holdout")].groupby("probe"):
                    low, high = domain_auc_interval(scores, meta.loc[h, "biological_group_id"].to_numpy(),
                                                    self.config["bootstrap_replicates"], seed)
                    probes.append({"shared_state": state, "probe": name, "raw_auc": metrics[f"{name}_holdout_auc"],
                                   "folded_auc": metrics[f"{name}_holdout_directional_auc"],
                                   "folded_auc_lower_95": low, "folded_auc_upper_95": high})
            summaries.append(row)
        return summaries, probes


def release_reasons(aligned, comparator, unaligned_reconstruction, aligned_reconstruction, summaries, probes,
                    *, adapted, calibrated, coverage):
    """Use predeclared thresholds. Missing support always withholds release."""
    reasons = []
    if not adapted:
        reasons.append("no_adapted_encoder_selected")
    if not np.isfinite([aligned, comparator]).all() or aligned < comparator - 0.02:
        reasons.append("atlas_macro_f1_below_comparator_tolerance")
    if (not np.isfinite([aligned_reconstruction, unaligned_reconstruction]).all()
            or aligned_reconstruction > unaligned_reconstruction * 1.10):
        reasons.append("reconstruction_above_unaligned_tolerance")
    if not calibrated or not np.isfinite(coverage) or coverage <= 0:
        reasons.append("insufficient_atlas_rejection_calibration")
    if not summaries or not all(row["supported"] for row in summaries) or len(probes) != 3 * len(summaries):
        reasons.append("insufficient_independent_shared_state_support")
    else:
        discrepancy = [row["aligned_mmd"] - row["unaligned_mmd"] for row in summaries]
        if not np.isfinite(discrepancy).all() or np.mean(discrepancy) >= 0:
            reasons.append("no_shared_state_mmd_reduction")
        if any(not np.isfinite(row["folded_auc"]) or row["folded_auc"] > 0.60 for row in probes):
            reasons.append("shared_state_domain_probe_auc_above_threshold")
    return reasons
