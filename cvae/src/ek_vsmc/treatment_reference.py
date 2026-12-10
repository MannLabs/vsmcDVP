"""Atlas calibration and selective phenotype prediction from a single model coordinate system."""

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import log_softmax, softmax
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score

from .rank_preservation import group_weights


def temperature_scale(logits, labels, weights):
    def nll(log_temperature):
        log_probability = log_softmax(logits / np.exp(log_temperature), axis=1)
        return -np.average(log_probability[np.arange(len(labels)), labels], weights=weights)

    return float(np.exp(minimize_scalar(nll, bounds=(-3, 3), method="bounded").x))


def distances(mean, reference):
    centroids = np.asarray(reference["centroids"])
    if reference["metric"] == "cosine":
        norm = np.linalg.norm(mean, axis=1, keepdims=True) * np.linalg.norm(centroids, axis=1)
        return np.maximum(0, 1 - mean @ centroids.T / np.maximum(norm, 1e-12))
    delta = mean[:, None] - centroids
    if reference["metric"] == "mahalanobis":
        delta = delta / np.sqrt(reference["diagonal_variance"])
    return np.linalg.norm(delta, axis=2)


def weighted_quantile(values, weights, quantile):
    order = np.argsort(values)
    cumulative = np.cumsum(weights[order]) / weights.sum()
    return float(values[order[min(np.searchsorted(cumulative, quantile), len(order) - 1)]])


def fit_reference(train, train_output, validation, validation_output, vocabulary, config):
    fit_labels = train.treatment_index.to_numpy()
    centers, variances, counts = [], [], []
    for k in range(len(vocabulary)):
        selected = fit_labels == k
        groups = train.loc[selected, "biological_group_id"]
        weights = group_weights(groups)
        mean = train_output["mean"][selected]
        center = np.average(mean, axis=0, weights=weights)
        centers.append(center.tolist())
        variances.append(np.average((mean - center) ** 2, axis=0, weights=weights))
        counts.append(groups.nunique())
    pooled = np.mean(variances, axis=0)
    diagonal = np.maximum(0.9 * pooled + 0.1 * pooled.mean(), 1e-6)
    reference = {
        "metric": config["prototype_metric"], "centroids": centers,
        "diagonal_variance": diagonal.tolist(), "train_groups": counts,
        "confidence_threshold": config["confidence_threshold"], "margin_threshold": config["margin_threshold"],
    }
    known = (validation.proteome.eq(0) & validation.treatment_index.ge(0)).to_numpy()
    labels = validation.loc[known, "treatment_index"].to_numpy()
    groups = validation.loc[known, "biological_group_id"].to_numpy()
    reference["temperature"] = temperature_scale(validation_output["logits"][known], labels, group_weights(groups))
    observed = distances(validation_output["mean"][known], reference)
    reference["distance_thresholds"] = [
        max(1e-8, weighted_quantile(observed[labels == k, k], group_weights(groups[labels == k]),
                                   config["distance_quantile"]))
        for k in range(len(vocabulary))
    ]
    reference["validation_groups"] = [int(len(set(groups[labels == k]))) for k in range(len(vocabulary))]
    reference["exploratory_rejection"] = min(reference["validation_groups"]) < config["min_calibration_groups"]
    development_unknown = validation.proteome.eq(0).to_numpy() & ~known
    if config.get("five_class"):
        development_unknown &= validation.treatment.ne("unknown").to_numpy()
    unknown_groups = validation.biological_group_id.to_numpy()[development_unknown]
    reference["unknown_calibration_groups"] = int(len(set(unknown_groups)))
    reference["distance_multiplier"] = 1.0
    if (not reference["exploratory_rejection"]
            and reference["unknown_calibration_groups"] >= config["min_calibration_groups"]):
        atlas = known | development_unknown
        output = {key: values[atlas] for key, values in validation_output.items()}
        scores, _, _, _ = score_predictions(output, reference, vocabulary)
        valid = scores.rejection_reason.map(
            lambda reasons: not any(reason and reason != "outside_class_radius" for reason in reasons.split(";")))
        atlas_known = known[atlas]
        known_weight, unknown_weight = group_weights(groups), group_weights(unknown_groups)
        radius = scores.distance_ratio.to_numpy()
        initial = valid.to_numpy() & (radius <= 1)
        known_coverage = np.average(initial[atlas_known], weights=known_weight)
        if known_coverage > 0:
            candidates = set(np.minimum(radius[(radius > 0) & (radius <= 1)], 1)) | {1.0}

            def objective(multiplier):
                accepted = valid.to_numpy() & (radius <= multiplier)
                coverage = np.average(accepted[atlas_known], weights=known_weight)
                false_accept = np.average(accepted[~atlas_known], weights=unknown_weight)
                return (false_accept, -coverage, -multiplier)

            floor = known_coverage * config["min_known_rejection_coverage_ratio"]
            multiplier = min((m for m in candidates if -objective(m)[1] >= floor), key=objective)
            reference["distance_multiplier"] = float(multiplier)
            reference["distance_thresholds"] = [radius * multiplier for radius in reference["distance_thresholds"]]
    return reference


def score_predictions(output, reference, vocabulary):
    logits = output["logits"].astype(np.float64)
    head_probability = softmax(logits, axis=1)
    probability = softmax(logits / reference["temperature"], axis=1)
    top = probability.argmax(axis=1)
    row = np.arange(len(top))
    maximum = probability[row, top]
    margin = maximum - np.partition(probability, -2, axis=1)[:, -2]
    distance = distances(output["mean"], reference)
    nearest = distance.argmin(axis=1)
    class_distance = distance[row, top]
    distance_ratio = class_distance / np.asarray(reference["distance_thresholds"])[top]
    outside = distance_ratio > 1
    distant = (distance / np.asarray(reference["distance_thresholds"])).min(axis=1) > 1
    disagree = nearest != top
    low_probability = maximum < reference["confidence_threshold"]
    low_margin = margin < reference["margin_threshold"]
    reasons = [
        ";".join(name for name, flag in zip(
            ("outside_class_radius", "prototype_disagreement", "low_probability", "low_margin"), flags, strict=True
        ) if flag)
        for flags in zip(outside, disagree, low_probability, low_margin, strict=True)
    ]
    accepted = np.array([not reason for reason in reasons])
    status = np.where(accepted, "accepted", np.where(distant, "unknown", "ambiguous"))
    vocabulary = np.asarray(vocabulary)
    table = pd.DataFrame({
        "predicted_treatment": vocabulary[top], "status": status, "rejected": ~accepted,
        "max_probability": maximum, "entropy": -(probability * np.log(probability.clip(1e-300))).sum(axis=1),
        "margin": margin, "nearest_prototype": vocabulary[nearest], "prototype_distance": distance[row, nearest],
        "predicted_class_distance": class_distance, "distance_ratio": distance_ratio,
        "out_of_reference_score": (distance / np.asarray(reference["distance_thresholds"])).min(axis=1),
        "rejection_reason": reasons,
        "rejection_exploratory": reference["exploratory_rejection"],
    })
    for k, label in enumerate(vocabulary):
        table[f"p__{label}"] = probability[:, k]
        table[f"p_head__{label}"] = head_probability[:, k]
    return table, top, probability, np.where(accepted, top, -1)


def treatment_metrics(labels, predicted, groups, probability):
    classes = np.arange(probability.shape[1])
    if not len(labels):
        return dict.fromkeys(("atlas_accuracy", "atlas_macro_f1", "atlas_balanced_accuracy", "atlas_nll",
                              "atlas_brier", "atlas_ece", "atlas_auc_ovr"), np.nan), np.zeros(
            (len(classes), len(classes)))
    weights = group_weights(groups)
    matrix = confusion_matrix(labels, predicted, labels=classes, sample_weight=weights)
    support = matrix.sum(axis=1)
    present = support > 0
    truth = np.eye(len(classes))[labels]
    correct = labels == predicted
    pmax = probability.max(axis=1)
    bins = np.minimum((pmax * 10).astype(int), 9)
    ece = sum(abs(np.sum(weights[bins == k] * (correct[bins == k] - pmax[bins == k]))) for k in range(10))
    metrics = {
        "atlas_accuracy": np.average(correct, weights=weights),
        "atlas_macro_f1": f1_score(labels, predicted, labels=classes, average="macro",
                                 sample_weight=weights, zero_division=0),
        "atlas_balanced_accuracy": np.mean(matrix.diagonal()[present] / support[present]),
        "atlas_nll": -np.average(np.log(probability[np.arange(len(labels)), labels].clip(1e-300)), weights=weights),
        "atlas_brier": np.average(((probability - truth) ** 2).sum(axis=1), weights=weights),
        "atlas_ece": ece,
        "atlas_auc_ovr": (roc_auc_score(labels, probability, average="macro", multi_class="ovr",
                                      sample_weight=weights) if len(classes) > 2 and len(set(labels)) == len(classes)
                          else roc_auc_score(labels, probability[:, 1], sample_weight=weights)
                          if len(classes) == 2 and len(set(labels)) == 2 else np.nan),
    }
    return metrics, matrix


def selective_metrics(labels, predicted, groups, predictions):
    known = labels >= 0
    metrics, curve = {}, []
    weights = np.zeros(len(labels))
    if known.any():
        weights[known] = group_weights(groups[known])
        eligible = predictions.status.eq("accepted").to_numpy()
        selections = [("deployed", eligible)]
        selections.extend((str(round(t, 2)), predictions.max_probability.to_numpy() >= t)
                          for t in np.linspace(0, 1, 21))
        for rule, accepted in selections:
            selected = known & accepted
            coverage = weights[selected].sum()
            accuracy = np.average(labels[selected] == predicted[selected], weights=weights[selected]) if coverage else np.nan
            curve.append({"rule": rule, "known_coverage": coverage, "known_selective_accuracy": accuracy})
        metrics.update({key: value for key, value in curve[0].items() if key != "rule"})
    if (~known).any():
        weights[~known] = group_weights(groups[~known])
        metrics["unknown_false_known_acceptance"] = np.average(
            predictions.status[~known].eq("accepted"), weights=weights[~known])
        if known.any():
            metrics["known_unknown_auc"] = roc_auc_score(~known, predictions.out_of_reference_score,
                                                        sample_weight=weights)
    return metrics, curve


def reliability_bins(labels, predicted, groups, probability):
    weights = group_weights(groups)
    confidence = probability.max(axis=1)
    bins = np.minimum((confidence * 10).astype(int), 9)
    rows = []
    for k in range(10):
        selected = bins == k
        rows.append({"confidence_lower": k / 10, "confidence_upper": (k + 1) / 10,
                     "profiles": int(selected.sum()), "group_weight_mass": weights[selected].sum(),
                     "confidence": np.average(confidence[selected], weights=weights[selected]) if selected.any() else np.nan,
                     "accuracy": np.average(labels[selected] == predicted[selected], weights=weights[selected])
                     if selected.any() else np.nan})
    return rows
