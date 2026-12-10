"""Grouped evaluation for selected treatment phenotype models."""

import numpy as np
import pandas as pd
from scipy.special import log_softmax
from scipy.spatial.distance import cdist
import torch

from . import cvae_losses as losses
from .cvae_evaluation import association_rows, heldout_domain_probes, weighted_pca
from .rank_preservation import group_weights
from .treatment_reference import reliability_bins, score_predictions, selective_metrics, treatment_metrics


CONTRASTIVE_EVAL_CHUNK = 256


def atlas_retrieval(train, train_mean, query, query_mean, n_classes):
    """Class- and group-balanced 1-NN on original labeled Atlas means."""
    ref_rows = (train.proteome.eq(0) & train.treatment_index.ge(0)).to_numpy()
    query_rows = (query.proteome.eq(0) & query.treatment_index.ge(0)).to_numpy()
    train_mean, query_mean = train_mean[ref_rows], query_mean[query_rows]
    train, query = train.loc[ref_rows], query.loc[query_rows]
    groups = "split_group_id" if "split_group_id" in train else "biological_group_id"
    lineage = "lineage_id" if "lineage_id" in train else "sample_id"
    ref_labels, labels = train.treatment_index.to_numpy(), query.treatment_index.to_numpy()
    result = {"atlas_mean_1nn_balanced_accuracy": np.nan, "atlas_mean_1nn_queries": 0}
    classes = np.arange(n_classes)
    if not (np.array_equal(np.unique(ref_labels), classes) and np.array_equal(np.unique(labels), classes)):
        return result
    predicted = np.full(len(query), -1)
    for start in range(0, len(query), CONTRASTIVE_EVAL_CHUNK):
        batch = slice(start, start + CONTRASTIVE_EVAL_CHUNK)
        distance = cdist(query_mean[batch], train_mean, metric="sqeuclidean")
        for field in (groups, lineage):
            distance[query[field].to_numpy()[batch, None] == train[field].to_numpy()] = np.inf
        closest = distance.argmin(axis=1)
        available = np.isfinite(distance[np.arange(len(closest)), closest])
        predicted[batch] = np.where(available, ref_labels[closest], -1)
    evaluated = predicted >= 0
    result["atlas_mean_1nn_queries"] = int(evaluated.sum())
    if evaluated.all():
        recalls = []
        for k in classes:
            rows = labels == k
            weights = group_weights(query.biological_group_id.to_numpy()[rows])
            recalls.append(np.average(predicted[rows] == k, weights=weights))
        result["atlas_mean_1nn_balanced_accuracy"] = float(np.mean(recalls))
    return result


@torch.inference_mode()
def contrastive_evaluation(model, metadata, mean, temperature, weight, *, distribution=False):
    """Evaluate every held-out Atlas anchor against the entire original labeled split."""
    eligible = (metadata.proteome.eq(0) & metadata.treatment_index.ge(0) & ~metadata.is_synthetic).to_numpy()
    selected = metadata.loc[eligible]
    device = next(model.parameters()).device
    mean = torch.as_tensor(mean[eligible], device=device)
    labels = torch.tensor(selected.treatment_index.to_numpy(), dtype=torch.long, device=device)
    groups, ancestors, sample_ids = (
        torch.as_tensor(pd.factorize(selected[field], sort=True)[0], dtype=torch.long, device=device)
        for field in ("biological_group_id", "lineage_id", "sample_id"))
    normalized_mean = losses.normalize_contrastive(mean)
    projection = losses.normalize_contrastive(model.contrastive_head(mean))
    if not torch.isfinite(projection).all() or not torch.isfinite(normalized_mean).all():
        raise FloatingPointError("Nonfinite held-out contrastive coordinates")
    weights = torch.as_tensor(group_weights(selected.biological_group_id), device=device)
    totals, loss_sum = {}, 0.0
    cosine_sums, pair_masses, histograms = {}, {}, {}
    bins = np.linspace(-1, 1, 21)
    for start in range(0, max(1, len(labels)), CONTRASTIVE_EVAL_CHUNK):
        chunk = slice(start, start + CONTRASTIVE_EVAL_CHUNK)
        pos, neg = losses.contrastive_pair_masks(labels, groups, ancestors, sample_ids, chunk)
        valid, stats = losses.contrastive_pair_stats(labels[chunk], pos, neg, model.config.n_treatments)
        for key, count in stats.items():
            totals[key] = totals.get(key, 0) + count
        if not stats["valid_anchors"]:
            continue
        pos, neg = pos[valid], neg[valid]
        projected_cosine = projection[chunk][valid] @ projection.T
        loss_sum += losses.contrastive_anchor_losses(projected_cosine, pos, neg, temperature).sum().item()
        mass = weights[chunk][valid, None] * weights
        for space, cosine in (("projection", projected_cosine),
                              ("mean", normalized_mean[chunk][valid] @ normalized_mean.T)):
            for pair, mask in (("positive", pos), ("negative", neg)):
                key = (space, pair)
                values, pair_weights = cosine[mask], mass[mask]
                cosine_sums[key] = cosine_sums.get(key, 0) + (values * pair_weights).sum().item()
                pair_masses[key] = pair_masses.get(key, 0) + pair_weights.sum().item()
                if distribution:
                    histogram, _ = np.histogram(values.cpu().numpy().clip(-1, 1), bins,
                                                weights=pair_weights.cpu().numpy())
                    histograms[key] = histograms.get(key, 0) + histogram
    if not np.isfinite(loss_sum):
        raise FloatingPointError("Nonfinite held-out supervised contrastive loss")
    valid_count = totals.get("valid_anchors", 0)
    raw = loss_sum / valid_count if valid_count else np.nan
    metrics = {f"supcon_{key}": count for key, count in totals.items()}
    metrics.update(supcon_loss=raw, weighted_supcon_loss=weight * raw, contrastive_weight=weight,
                   contrastive_temperature=temperature, supcon_eligible_anchors=len(labels),
                   supcon_valid_anchors=valid_count, supcon_valid_fraction=valid_count / max(1, len(labels)),
                   supcon_independent_groups=selected.biological_group_id.nunique(),
                   supcon_unique_ancestors=selected.lineage_id.nunique(),
                   supcon_candidates_per_anchor=(totals.get("positive_pairs", 0)
                                                  + totals.get("negative_pairs", 0)) / max(1, valid_count))
    for pair in ("positive", "negative"):
        metrics[f"supcon_mean_{pair}s_per_valid_anchor"] = totals.get(f"{pair}_pairs", 0) / max(1, valid_count)
        for space in ("projection", "mean"):
            key = (space, pair)
            metrics[f"supcon_{space}_{pair}_cosine"] = (
                cosine_sums[key] / pair_masses[key] if key in pair_masses else np.nan)
    histogram_rows = [{"space": space, "pair": pair, "left": left, "right": right,
                       "fraction": value / pair_masses[space, pair]}
                      for (space, pair), values in histograms.items()
                      for left, right, value in zip(bins[:-1], bins[1:], values, strict=True)]
    return metrics, histogram_rows


def domain_weights(metadata):
    weights = np.zeros(len(metadata))
    for k in (0, 1):
        chosen = metadata.proteome.eq(k).to_numpy()
        if chosen.any():
            weights[chosen] = group_weights(metadata.loc[chosen, "biological_group_id"]) / 2
    return weights


def known_metrics(metadata, top, probability):
    known = (metadata.proteome.eq(0) & metadata.treatment_index.ge(0)).to_numpy()
    labels = metadata.treatment_index.to_numpy()[known]
    groups = metadata.biological_group_id.to_numpy()[known]
    scores, matrix = treatment_metrics(labels, top[known], groups, probability[known])
    scores.update(atlas_labeled_samples=int(known.sum()), atlas_labeled_groups=len(set(groups)))
    for k in range(probability.shape[1]):
        rows = labels == k
        support = matrix[k].sum()
        scores.update({f"atlas_class_samples_{k}": int(rows.sum()),
                       f"atlas_class_groups_{k}": len(set(groups[rows])),
                       f"atlas_class_recall_{k}": matrix[k, k] / support if support else np.nan})
    return scores, matrix


def evaluated_objective(data, indices, output, config, coefficients):
    """Evaluate the baseline objective using posterior means instead of sampled latents."""
    metadata = data.metadata.iloc[indices]
    domain = metadata.proteome.to_numpy(copy=True)
    labels = metadata.treatment_index.to_numpy()
    reconstruction = losses.reconstruction(
        torch.from_numpy(output["reconstruction"]), torch.from_numpy(data.values[indices]),
        torch.from_numpy(data.observed[indices]), torch.from_numpy(domain),
        huber=config["reconstruction"] == "huber").item()
    mean, logvar = output["mean"], output["logvar"]
    kl = losses.kl_elements(torch.from_numpy(mean), torch.from_numpy(logvar)).numpy()
    l1 = np.abs(mean).mean()
    known = (domain == 0) & (labels >= 0)
    classification = (-log_softmax(output["logits"][known], axis=1)[np.arange(known.sum()), labels[known]].mean()
                      if "logits" in output and known.any() else np.nan)
    domain_ce, domain_accuracy = np.nan, np.nan
    weighted_alignment = 0.0
    if "domain_logits" in output:
        logits = output["domain_logits"]
        domain_ce = -log_softmax(logits, axis=1)[np.arange(len(domain)), domain].mean()
        correct = logits.argmax(axis=1) == domain
        domain_accuracy = np.mean([correct[domain == k].mean() for k in np.unique(domain)])
        weighted_alignment = -coefficients["alignment_weight"] * domain_ce
    weighted_kl = coefficients["beta"] * (kl.mean() if config["kl_reduction"] == "mean" else kl.sum(axis=1).mean())
    weighted_cls = coefficients["classification_weight"] * classification if np.isfinite(classification) else 0.0
    weighted_l1 = coefficients["l1_weight"] * l1
    return {**coefficients, "reconstruction": reconstruction, "kl_mean": kl.mean(), "kl_sum": kl.sum(axis=1).mean(),
            "l1_raw": l1, "classification_ce": classification, "discriminator_ce": domain_ce,
            "domain_balanced_accuracy": domain_accuracy, "weighted_kl": weighted_kl,
            "weighted_classification": weighted_cls if np.isfinite(classification) else np.nan,
            "weighted_alignment": weighted_alignment, "weighted_l1": weighted_l1,
            "objective": reconstruction + weighted_kl + weighted_cls + weighted_alignment + weighted_l1}


def domain_probe_metrics(data, train_index, indices, train_output, output):
    train_metadata = data.metadata.iloc[train_index]
    metadata = data.metadata.iloc[indices]
    embedding = np.concatenate((train_output["mean"], output["mean"]))
    domains = np.r_[train_metadata.proteome, metadata.proteome]
    training = np.arange(len(domains)) < len(train_index)
    scores, distributions = heldout_domain_probes(
        embedding, domains, training, ~training, domain_weights(train_metadata), domain_weights(metadata))
    probe = pd.DataFrame(distributions)
    probe["sample_id"] = np.tile(np.r_[train_metadata.sample_id, metadata.sample_id], probe.probe.nunique())
    return scores, probe


def reconstruction_metrics(values, observed, metadata, output):
    result = {}
    residual = output["reconstruction"] - values
    weights = domain_weights(metadata)
    for k, domain in enumerate(("atlas", "dvp")):
        rows = metadata.proteome.eq(k).to_numpy()
        for metric, error in (("mse", residual ** 2), ("mae", np.abs(residual))):
            means = np.where(observed, error, 0).sum(axis=1) / observed.sum(axis=1)
            result[f"{domain}_reconstruction_{metric}"] = np.average(means[rows], weights=weights[rows])
        mean = output["mean"][rows]
        center = np.average(mean, axis=0, weights=weights[rows])
        variance = np.average((mean - center) ** 2, axis=0, weights=weights[rows])
        eigenvalues = np.linalg.eigvalsh(((mean - center) * weights[rows, None]).T @ (mean - center))
        positive = eigenvalues[eigenvalues > np.finfo(float).eps]
        mass = positive / positive.sum() if len(positive) else positive
        result[f"{domain}_latent_effective_rank"] = float(np.exp(-(mass * np.log(mass)).sum())) if len(mass) else 0.0
        result[f"{domain}_latent_variance"] = variance.sum()
        result[f"{domain}_active_latent_dimensions"] = int((variance > 1e-4).sum())
        result[f"{domain}_latent_norm"] = np.average(np.linalg.norm(mean, axis=1), weights=weights[rows])
    result["reconstruction_mse"] = (result["atlas_reconstruction_mse"] + result["dvp_reconstruction_mse"]) / 2
    return result


def conditional_diagnostics(metadata, output, pseudo, vocabulary, config, width, *, local=False):
    import torch

    from . import cvae_losses as losses

    mean = torch.from_numpy(output["mean"])
    domain = torch.tensor(metadata.proteome.to_numpy())
    labels = torch.tensor(metadata.treatment_index.to_numpy())
    groups = torch.tensor(pd.factorize(metadata.biological_group_id)[0])
    pseudo = torch.tensor(pseudo)
    rows = []
    for k, name in enumerate(vocabulary):
        a = (domain == 0) & (labels == k)
        d = (domain == 1) & (pseudo == k)
        n_a, n_d = int(a.sum()), int(d.sum())
        ga, gd = groups[a].unique().numel(), groups[d].unique().numel()
        supported = min(n_a, n_d) >= config["min_profiles"] and min(ga, gd) >= config["min_groups"]
        rng = np.random.default_rng(0)
        ai, di = np.flatnonzero(a), np.flatnonzero(d)
        if n_a > 512:
            ai = rng.choice(ai, 512, replace=False)
        if n_d > 512:
            di = rng.choice(di, 512, replace=False)
        a_values, d_values = mean[ai], mean[di]
        row = {"treatment": name, "atlas_profiles": n_a, "dvp_accepted_profiles": n_d,
               "atlas_groups": ga, "dvp_groups": gd, "supported": supported,
               "mmd": float(losses.multiscale_mmd(a_values, d_values, width, config["bandwidth_multipliers"]))
               if supported else np.nan,
               "coral": float(losses.coral(a_values, d_values)) if supported else np.nan}
        if local:
            row["local_cross_domain_fraction"] = np.nan
            if supported:
                indices = np.r_[ai, di]
                values = mean[indices]
                domain_values = domain.numpy()[indices]
                group_values = groups.numpy()[indices]
                gap = torch.cdist(values, values).numpy()
                same_domain = domain_values[:, None] == domain_values
                same_group = group_values[:, None] == group_values
                gap[same_domain & same_group] = np.inf
                neighbors = np.argsort(gap, axis=1)[:, :min(10, len(indices) - 1)]
                available = np.isfinite(np.take_along_axis(gap, neighbors, axis=1))
                cross = (~np.take_along_axis(same_domain, neighbors, axis=1) & available).sum(axis=1)
                scores = cross / available.sum(axis=1)
                row["local_cross_domain_fraction"] = np.mean([
                    np.average(scores[domain_values == k], weights=group_weights(group_values[domain_values == k]))
                    for k in (0, 1)])
        rows.append(row)
    return pd.DataFrame(rows)


def validation_metrics(data, indices, output, reference, config, width, *, local=False):
    metadata = data.metadata.iloc[indices].reset_index(drop=True)
    predictions, top, probability, pseudo = score_predictions(output, reference, data.vocabulary)
    scores, confusion = known_metrics(metadata, top, probability)
    scores.update(reconstruction_metrics(data.values[indices], data.observed[indices], metadata, output))
    dvp = metadata.proteome.eq(1).to_numpy()
    scores["dvp_coverage"] = np.average(pseudo[dvp] >= 0, weights=group_weights(metadata.biological_group_id[dvp]))
    conditional = conditional_diagnostics(metadata, output, pseudo, data.vocabulary, config, width, local=local)
    scores["conditional_mmd"] = conditional.mmd.mean()
    scores["supported_classes"] = int(conditional.supported.sum())
    return scores, conditional, predictions, confusion, top, probability


def confusion_frame(matrix, vocabulary):
    result = pd.DataFrame(matrix, columns=vocabulary)
    result.insert(0, "observed_treatment", vocabulary)
    result.insert(1, "recall", matrix.diagonal() / np.maximum(matrix.sum(axis=1), 1e-30))
    return result


def bootstrap_atlas(metadata, top, probability, replicates, seed):
    known = (metadata.proteome.eq(0) & metadata.treatment_index.ge(0)).to_numpy()
    data = metadata.loc[known].reset_index(drop=True)
    top, probability = top[known], probability[known]
    groups = list(data.groupby("biological_group_id", sort=True).indices.values())
    if len(groups) < 3 or not replicates:
        return []
    rng = np.random.default_rng(seed)
    scores = []
    for _ in range(replicates):
        sampled = rng.integers(len(groups), size=len(groups))
        indices = np.concatenate([groups[group] for group in sampled])
        labels = data.treatment_index.to_numpy()[indices]
        if len(set(labels)) != probability.shape[1]:
            continue
        instance = np.repeat(np.arange(len(groups)), [len(groups[group]) for group in sampled])
        metrics, _ = treatment_metrics(labels, top[indices], instance, probability[indices])
        scores.append(metrics)
    if len(scores) < 2:
        return []
    table = pd.DataFrame(scores)
    return [{"metric": key, "lower_95": table[key].quantile(0.025), "upper_95": table[key].quantile(0.975),
             "replicates": len(table), "biological_groups": len(groups)}
            for key in ("atlas_macro_f1", "atlas_balanced_accuracy")]


def evaluate_selected(data, stage, outputs, indices, reference, config, width, seed, *, coefficients=None):
    metrics = []
    train_index = indices["train"]
    for split in ("validation", "test"):
        idx = indices[split]
        output = outputs[split]
        metadata = data.metadata.iloc[idx].reset_index(drop=True)
        probes, probe = domain_probe_metrics(data, train_index, idx, outputs["train"], output)
        probe.to_csv(stage / f"domain_probe_scores_{split}.tsv", sep="\t", index=False)
        probe.groupby(["probe", "partition", "proteome", "predicted_domain"]).weight.sum().rename(
            "weight").to_csv(stage / f"domain_probe_confusion_{split}.tsv", sep="\t")
        objective = evaluated_objective(data, idx, output, config, coefficients) if coefficients else {}
        if reference is None:
            scores = reconstruction_metrics(data.values[idx], data.observed[idx], metadata, output)
            metrics.append({"split": split, **scores, **objective, **probes,
                            "atlas_accuracy": np.nan, "atlas_balanced_accuracy": np.nan, "atlas_macro_f1": np.nan})
            continue
        scores, conditional, predictions, matrix, top, probability = validation_metrics(
            data, idx, output, reference, config, width, local=True)
        atlas = metadata.proteome.eq(0).to_numpy()
        selective_rows = atlas & metadata.treatment.ne("unknown").to_numpy() if data.audit["five_class"] else atlas
        selective, coverage = selective_metrics(
            metadata.treatment_index.to_numpy()[selective_rows], top[selective_rows],
            metadata.biological_group_id.to_numpy()[selective_rows], predictions[selective_rows])
        aggregate = pd.concat([metadata, predictions], axis=1)
        probability_columns = [f"p__{name}" for name in data.vocabulary]
        target = aggregate.loc[~atlas].assign(accepted=predictions.status.eq("accepted"))
        by_plaque = target.groupby("biological_group_id")
        plaque = by_plaque[["accepted", "entropy", "prototype_distance", *probability_columns]].mean()
        plaque["profiles"] = by_plaque.size()
        target_frequency = pd.crosstab(target.biological_group_id,
                                       target.predicted_treatment.where(target.accepted, "rejected"))
        plaque.join(target_frequency.add_prefix("count__")).to_csv(stage / f"plaques_{split}.tsv", sep="\t")
        known = atlas & metadata.treatment_index.ge(0).to_numpy()
        pd.DataFrame(reliability_bins(metadata.treatment_index.to_numpy()[known], top[known],
                                      metadata.biological_group_id.to_numpy()[known], probability[known])).to_csv(
            stage / f"calibration_bins_{split}.tsv", sep="\t", index=False)
        known_group = aggregate.loc[known].assign(correct=metadata.treatment_index.to_numpy()[known] == top[known],
                                                  accepted=predictions.status.eq("accepted"))
        atlas_geometry = []
        centroid = np.asarray(reference["centroids"])
        for k, treatment in enumerate(data.vocabulary):
            rows = metadata.treatment_index.eq(k).to_numpy()
            groups = metadata.biological_group_id[rows]
            weights = group_weights(groups)
            embedding = output["mean"][rows]
            center = np.average(embedding, axis=0, weights=weights)
            squared_radius = np.sum((embedding - center) ** 2, axis=1)
            atlas_geometry.append({"treatment": treatment, "groups": groups.nunique(),
                                   "within_class_variance": np.average(squared_radius, weights=weights),
                                   "centroid_drift_from_train": np.linalg.norm(center - centroid[k]),
                                   "nearest_other_train_centroid_distance": np.linalg.norm(
                                       center - centroid[np.arange(len(centroid)) != k], axis=1).min()})
        pd.DataFrame(atlas_geometry).to_csv(stage / f"atlas_geometry_{split}.tsv", sep="\t", index=False)
        known_group.groupby(["biological_group_id", "treatment"])[["correct", "accepted"]].agg(
            ["size", "mean"]).to_csv(stage / f"atlas_groups_{split}.tsv", sep="\t")
        pd.DataFrame(coverage).to_csv(stage / f"selective_{split}.tsv", sep="\t", index=False)
        confusion_frame(matrix, data.vocabulary).to_csv(stage / f"confusion_{split}.tsv", sep="\t", index=False)
        conditional.to_csv(stage / f"conditional_alignment_{split}.tsv", sep="\t", index=False)
        if split == "test":
            bootstrap = bootstrap_atlas(metadata, top, probability, config["bootstrap_replicates"], seed)
            if bootstrap:
                pd.DataFrame(bootstrap).to_csv(stage / "atlas_test_bootstrap.tsv", sep="\t", index=False)
        metrics.append({"split": split, **scores, **selective, **probes, **objective})
    test_metadata = data.metadata.iloc[indices["test"]].reset_index(drop=True)
    if any(column.startswith("annotation_") for column in test_metadata):
        annotations = test_metadata.assign(domain=np.where(test_metadata.proteome.eq(1), "dvp", "atlas"),
                                           plaque_id=test_metadata.biological_group_id)
        embedding = pd.DataFrame(outputs["test"]["mean"],
                                 columns=[f"z_{k + 1}" for k in range(outputs["test"]["mean"].shape[1])])
        rows = association_rows(embedding, annotations, stage.parent.name, "train_fitted_zscore")
        pd.DataFrame(rows, columns=["scale", "model", "annotation", "coding", "coordinate",
                                    "n_test_plaques", "spearman_r"]).to_csv(
            stage / "dvp_annotation_associations_test.tsv", sep="\t", index=False)
    if "control_id" in test_metadata:
        matched_control_diagnostics(data, stage, indices["test"], outputs["test"])
    reconstruction_diagnostics(data, stage, indices["test"], outputs["test"])
    return metrics


def reconstruction_diagnostics(data, stage, indices, output):
    metadata = data.metadata.iloc[indices]
    rows = []
    for domain in (0, 1):
        selected = metadata.proteome.eq(domain).to_numpy()
        actual, predicted = data.values[indices][selected], output["reconstruction"][selected]
        observed = data.observed[indices][selected]
        weights = group_weights(metadata.biological_group_id[selected])
        for k, protein in enumerate(data.proteins):
            mask = observed[:, k]
            x, y, weight = actual[mask, k], predicted[mask, k], weights[mask]
            row = {"proteome": domain, "protein": protein, "observed": int(mask.sum()), "r2": np.nan,
                   "pearson": np.nan}
            if len(x) >= 2:
                vx = np.average((x - np.average(x, weights=weight)) ** 2, weights=weight)
                vy = np.average((y - np.average(y, weights=weight)) ** 2, weights=weight)
                if vx > 0:
                    row["r2"] = 1 - np.average((x - y) ** 2, weights=weight) / vx
                    if vy > 0:
                        row["pearson"] = np.average((x - np.average(x, weights=weight))
                                                    * (y - np.average(y, weights=weight)), weights=weight) / np.sqrt(vx * vy)
            rows.append(row)
    pd.DataFrame(rows).to_csv(stage / "protein_reconstruction_test.tsv", sep="\t", index=False)


def matched_control_diagnostics(data, stage, indices, output):
    """Compare observed and decoded within-split effects for explicitly matched controls."""
    metadata = data.metadata.iloc[indices].reset_index(drop=True)
    by_id = dict(zip(metadata.sample_id, metadata.index, strict=True))
    observed = data.observed[indices]
    actual = data.raw_values[indices]
    reconstruction = output["reconstruction"] * np.asarray(data.preprocessing["scale"])
    rows = []
    for row in metadata.itertuples():
        if row.proteome != 0 or not row.control_id:
            continue
        control = by_id.get(row.control_id)
        result = {"sample_id": row.sample_id, "control_id": row.control_id, "treatment": row.treatment,
                  "biological_group_id": row.biological_group_id, "matched_proteins": 0}
        if (control is None or control == row.Index or metadata.proteome.iloc[control] != 0
                or metadata.biological_group_id.iloc[control] != row.biological_group_id):
            rows.append({**result, "reason": "requires_distinct_atlas_control_in_same_test_group"})
            continue
        common = observed[row.Index] & observed[control]
        effect = actual[row.Index, common] - actual[control, common]
        predicted = reconstruction[row.Index, common] - reconstruction[control, common]
        result["matched_proteins"] = int(common.sum())
        if len(effect) < 2:
            rows.append({**result, "reason": "insufficient_joint_observations"})
            continue
        rows.append({**result, "reason": "", "effect_mae": np.abs(effect - predicted).mean(),
                     "direction_agreement": (np.sign(effect) == np.sign(predicted)).mean(),
                     "pearson": np.corrcoef(effect, predicted)[0, 1]
                     if np.ptp(effect) > 0 and np.ptp(predicted) > 0 else np.nan})
    if rows:
        pd.DataFrame(rows).to_csv(stage / "atlas_matched_control_effects_test.tsv", sep="\t", index=False)


def projection_tables(stage, data, indices, outputs, config):
    """Fit each projection on original training embeddings and transform validation and test."""
    train = indices["train"]
    metadata = data.metadata.iloc[train]
    weights = domain_weights(metadata)
    fit_mean = outputs["train"]["mean"]
    all_mean = np.concatenate([outputs[split]["mean"] for split in indices])
    fit_rows = np.arange(len(all_mean)) < len(train)
    pca, _ = weighted_pca(all_mean, fit_rows, weights, dimensions=2)
    if pca.shape[1] == 1:
        pca = np.column_stack((pca[:, 0], np.zeros(len(pca))))
    projections = {"pca": pca}
    if config["umap"]:
        try:
            from umap import UMAP
        except ModuleNotFoundError as error:
            raise ValueError("Install umap-learn to use the optional UMAP projection") from error
        if len(train) <= 3:
            raise ValueError("UMAP requires at least four original training profiles")
        mapper = UMAP(n_components=2, n_neighbors=min(15, len(train) - 1), min_dist=0.1, init="random",
                      random_state=config["split_seed"], n_jobs=1).fit(fit_mean)
        projections["umap"] = np.concatenate((mapper.embedding_, mapper.transform(all_mean[~fit_rows])))
    start = 0
    for split, rows in indices.items():
        end = start + len(rows)
        frame = data.metadata.iloc[rows][["sample_id", "proteome", "split", "treatment"]].reset_index(drop=True)
        predictions = stage / f"predictions_{split}.tsv"
        if predictions.is_file():
            frame = frame.join(pd.read_csv(predictions, sep="\t", usecols=["predicted_treatment", "status"]))
        else:
            frame = frame.assign(predicted_treatment="", status="unscored")
        for name, coordinates in projections.items():
            frame.assign(x=coordinates[start:end, 0], y=coordinates[start:end, 1]).to_csv(
                stage / f"{name}_{split}.tsv", sep="\t", index=False)
        start = end
