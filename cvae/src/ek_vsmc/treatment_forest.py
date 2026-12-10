"""Grouped random forests on frozen Step 31 treatment representations."""

from dataclasses import dataclass
from itertools import product
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from scipy.special import softmax
from sklearn.ensemble import RandomForestClassifier

from .rank_preservation import group_weights
from .treatment_data import digest, dump, export_table, fit_preprocessing, transform
from .treatment_embeddings import read_external
from .treatment_evaluation import bootstrap_atlas, confusion_frame
from .treatment_reference import fit_reference, score_predictions, selective_metrics, treatment_metrics
from .treatment_transfer_gate import SharedStateAudit, read_shared_states, release_reasons


COMPARATORS = ("proteins", "unaligned", "aligned")


def class_group_weights(metadata, vocabulary):
    labels = metadata.treatment_index.to_numpy()
    if set(labels) != set(range(len(vocabulary))):
        raise ValueError("Forest requires all known Atlas treatment classes")
    weights = np.zeros(len(labels))
    for k in range(len(vocabulary)):
        selected = labels == k
        weights[selected] = group_weights(metadata.biological_group_id[selected]) / len(vocabulary)
    return weights


def tune_forest(train, training, validation, development, vocabulary, seed):
    weights = class_group_weights(training, vocabulary)
    class_group_weights(development, vocabulary)  # Verify that model selection is closed-set.
    y_train = training.treatment_index.to_numpy()
    y_val = development.treatment_index.to_numpy()
    groups = development.biological_group_id.to_numpy()
    best, trials = None, []
    for depth, leaf in product((8, None), (5, 3, 1)):
        forest = RandomForestClassifier(n_estimators=500, max_depth=depth, min_samples_leaf=leaf,
                                        max_features="sqrt", random_state=seed, n_jobs=1)
        forest.fit(train, y_train, sample_weight=weights * len(y_train))
        if not np.array_equal(forest.classes_, np.arange(len(vocabulary))):
            raise ValueError("Forest class order does not match the Atlas vocabulary")
        probability = forest.predict_proba(validation)
        metrics, _ = treatment_metrics(y_val, probability.argmax(axis=1), groups, probability)
        order = (metrics["atlas_macro_f1"], metrics["atlas_balanced_accuracy"])
        trials.append({"max_depth": depth, "min_samples_leaf": leaf, **metrics})
        if best is None or order > best[0]:
            best = (order, forest)
    return best[1], trials


def forest_output(forest, values):
    return {"mean": values, "logits": np.log(forest.predict_proba(values).clip(1e-12))}


def fit_forest_reference(forest, train, values, development, dev_values, vocabulary, config):
    dev_output = forest_output(forest, dev_values)
    # Learn distances only from training centroids and held-out Atlas distances.
    reference = fit_reference(train, forest_output(forest, values), development, dev_output, vocabulary,
                              {**config, "prototype_metric": "mahalanobis", "confidence_threshold": 0.50})
    labels = development.treatment_index.to_numpy()
    groups = development.biological_group_id.to_numpy()
    best = None
    for confidence in (0.50, 0.60, 0.70, 0.80, 0.90, 0.95, 0.99):
        trial = {**reference, "confidence_threshold": confidence}
        scored, top, _, _ = score_predictions(dev_output, trial, vocabulary)
        metrics, _ = selective_metrics(labels, top, groups, scored)
        coverage, accuracy = metrics["known_coverage"], metrics["known_selective_accuracy"]
        enough_unknown = reference["unknown_calibration_groups"] >= config["min_calibration_groups"]
        unknown_ok = not enough_unknown or metrics.get("unknown_false_known_acceptance", 1) <= 0.10
        if coverage > 0 and accuracy >= 0.90 and unknown_ok:
            order = (coverage, accuracy, confidence)
            if best is None or order > best[0]:
                best = (order, trial)
    calibrated = best is not None and not reference["exploratory_rejection"]
    if best is not None:
        return best[1], calibrated, float(best[0][0])
    return reference, False, 0.0


def atlas_rows(metadata):
    return metadata.proteome.eq(0).to_numpy()


def atlas_score(metadata, output, temperature, vocabulary, reference=None):
    if reference is None:
        probability = softmax(output["logits"] / temperature, axis=1)
        top = probability.argmax(axis=1)
        scored = None
    else:
        scored, top, probability, _ = score_predictions(output, reference, vocabulary)
    labels = metadata.treatment_index.to_numpy()
    groups = metadata.biological_group_id.to_numpy()
    known = labels >= 0
    metrics, matrix = treatment_metrics(labels[known], top[known], groups[known], probability[known])
    curve = []
    if scored is not None:
        selective, curve = selective_metrics(labels, top, groups, scored)
        metrics.update(selective)
    return metrics, matrix, top, probability, curve


def write_predictions(output_dir, metadata, prediction, encoder_sha, model_sha, split, vocabulary):
    rows = metadata[["sample_id", "biological_group_id"]].reset_index(drop=True)
    table = rows.join(prediction).assign(proteome=1, split=split, encoder_sha256=encoder_sha,
                                         forest_sha256=model_sha)
    table.to_csv(output_dir / f"dvp_predictions_{split}.tsv", sep="\t", index=False)
    by_plaque = table.groupby("biological_group_id")
    coverage = by_plaque.agg(profiles=("sample_id", "size"), coverage=("rejected", lambda r: 1 - r.mean()))
    calls = table.predicted_treatment.where(table.status.eq("accepted"), table.status)
    counts = pd.crosstab(table.biological_group_id, calls).add_prefix("count__")
    probabilities = by_plaque[[f"p__{label}" for label in vocabulary]].mean()
    coverage.join(counts).join(probabilities).to_csv(output_dir / f"dvp_plaques_{split}.tsv", sep="\t")


@dataclass
class Repeat:
    seed: int
    directory: Path
    encoders: dict
    training_means: dict
    forests: dict
    reference: dict
    audit: SharedStateAudit
    comparison: str
    development: dict
    calibrated: bool
    dev_coverage: float
    development_reasons: list


def audit_rows(repeat, split, data, indices, outputs):
    idx = indices[split]
    means = {name: output["mean"] for name, output in outputs.items()}
    summaries, probes = repeat.audit.evaluate(idx, repeat.training_means, means, repeat.seed)
    export_table(repeat.directory / f"shared_states_{split}.tsv", summaries or
                 pd.DataFrame(columns=["shared_state", "supported"]))
    export_table(repeat.directory / f"shared_state_probes_{split}.tsv", probes or
                 pd.DataFrame(columns=["shared_state", "probe", "folded_auc"]))
    reconstruction = {name: output["reconstruction_mse"] for name, output in outputs.items()}
    return summaries, probes, reconstruction


def assess_partition(repeat, data, indices, split, proteins, outputs, config):
    idx = indices[split]
    meta = data.metadata.iloc[idx].reset_index(drop=True)
    atlas = atlas_rows(meta)
    atlas_meta = meta.loc[atlas].reset_index(drop=True)
    features = {"proteins": proteins[idx][atlas],
                **{name: output["mean"][atlas] for name, output in outputs.items()}}
    scores = {}
    for name in COMPARATORS:
        reference = repeat.reference if name == "aligned" else None
        values = forest_output(repeat.forests[name], features[name])
        metrics, matrix, top, probability, curve = atlas_score(atlas_meta, values, 1, data.vocabulary, reference)
        scores[name] = metrics
        confusion_frame(matrix, data.vocabulary).to_csv(
            repeat.directory / f"{name}_confusion_{split}.tsv", sep="\t", index=False)
        if curve:
            export_table(repeat.directory / f"{name}_selective_{split}.tsv", curve)
        if split == "test":
            intervals = bootstrap_atlas(atlas_meta, top, probability, config["bootstrap_replicates"], repeat.seed)
            if intervals:
                export_table(repeat.directory / f"{name}_atlas_test_bootstrap.tsv", intervals)
    if split == "validation":
        repeat.comparison = max(("proteins", "unaligned"),
                                key=lambda name: (scores[name]["atlas_macro_f1"], scores[name]["atlas_balanced_accuracy"]))
    summaries, probes, reconstruction = audit_rows(repeat, split, data, indices, outputs)
    aligned_f1 = scores["aligned"]["atlas_macro_f1"]
    comparator_f1 = scores[repeat.comparison]["atlas_macro_f1"]
    reasons = release_reasons(
        aligned_f1, comparator_f1, reconstruction["unaligned"], reconstruction["aligned"], summaries, probes,
        adapted=repeat.encoders["aligned"].status == "selected_using_predicted_target_strata",
        calibrated=repeat.calibrated, coverage=repeat.dev_coverage)
    rows = [{"seed": repeat.seed, "split": split, "model": name, **metrics,
             "reconstruction_mse": reconstruction.get(name, np.nan)}
            for name, metrics in scores.items()]
    return scores, rows, reasons


def run(data, config, indices, encoder_pairs, args, root):
    stage = root / "random_forest"
    stage.mkdir()
    state_basis = args.shared_states_basis or config["shared_states_basis"]
    states = read_shared_states(args.shared_states, data.metadata, state_basis)
    if args.shared_states:
        dump(stage / "shared_states_provenance.json",
             {"source": str(args.shared_states), "sha256": digest(args.shared_states),
              "measurement_basis": state_basis})
    train = indices["train"]
    validation = indices["validation"]
    training_meta = data.metadata.iloc[train].reset_index(drop=True)
    validation_meta = data.metadata.iloc[validation].reset_index(drop=True)
    atlas_train = atlas_rows(training_meta)
    atlas_development = atlas_rows(validation_meta)
    known_development = atlas_development & validation_meta.treatment_index.ge(0).to_numpy()
    source_rows = np.zeros(len(data.metadata), dtype=bool)
    source_rows[train[atlas_train]] = True
    supported = data.observed[source_rows].any(axis=0)
    preparation = fit_preprocessing(data.raw_values[:, supported], data.observed[:, supported], source_rows)
    # The source-only comparator uses the identical panel with unsupported columns neutralized.
    proteins = np.zeros(data.raw_values.shape, dtype=np.float32)
    proteins[:, supported] = transform(data.raw_values[:, supported], data.observed[:, supported], preparation)
    dump(stage / "protein_forest_preprocessing.json", {**preparation,
         "fitted_proteins": np.asarray(data.proteins)[supported].tolist(),
         "zeroed_proteins": np.asarray(data.proteins)[~supported].tolist(),
         "fit_ids": data.metadata.sample_id[source_rows].tolist()})
    repeats, metrics, gates, encoders_manifest = [], [], [], []
    for seed in config["seeds"]:
        directory = stage / f"seed_{seed}"
        directory.mkdir()
        encoders = encoder_pairs[seed]
        for name, encoder in encoders.items():
            encoders_manifest.append({"seed": seed, "representation": name, "latent_columns": encoder.columns,
                                      "checkpoint": encoder.record["path"], "sha256": encoder.sha256,
                                      "selection": encoder.status})
        training_values = {"proteins": proteins[train], **{
            name: encoder.read("train", training_meta)["mean"] for name, encoder in encoders.items()}}
        development_outputs = {name: encoder.read("validation", validation_meta) for name, encoder in encoders.items()}
        development_values = {"proteins": proteins[validation], **{
            name: output["mean"] for name, output in development_outputs.items()}}
        atl_train = training_meta.loc[atlas_train].reset_index(drop=True)
        atl_development = validation_meta.loc[atlas_development].reset_index(drop=True)
        forests = {}
        for name in COMPARATORS:
            estimator, trials = tune_forest(training_values[name][atlas_train], atl_train,
                                           development_values[name][known_development],
                                           validation_meta.loc[known_development], data.vocabulary, seed)
            forests[name] = estimator
            export_table(directory / f"{name}_forest_tuning.tsv", trials)
        reference, calibrated, coverage = fit_forest_reference(
            forests["aligned"], atl_train, training_values["aligned"][atlas_train], atl_development,
            development_values["aligned"][atlas_development], data.vocabulary, config)
        dump(directory / "forest_reference.json", {**reference, "calibration_supported": calibrated,
             "fit_ids": atl_train.sample_id.tolist(), "calibration_ids": atl_development.sample_id.tolist()})
        training_means = {name: training_values[name] for name in encoders}
        audit = SharedStateAudit(data.metadata, states, train, training_means, config)
        repeat = Repeat(seed, directory, encoders, training_means, forests, reference, audit, "", {}, calibrated, coverage, [])
        repeat.development, rows, repeat.development_reasons = assess_partition(
            repeat, data, indices, "validation", proteins, development_outputs, config)
        metrics.extend(rows)
        gates.append({"seed": seed, "split": "validation", "comparator": repeat.comparison,
                      "passed": not repeat.development_reasons, "reasons": ";".join(repeat.development_reasons)})
        repeats.append(repeat)
        print(f"Random forest seed {seed}: development gate "
              f"{'passed' if not repeat.development_reasons else 'withheld'}", flush=True)

    qualified = [repeat for repeat in repeats if not repeat.development_reasons]
    primary = max(qualified, key=lambda repeat: (repeat.development["aligned"]["atlas_macro_f1"],
                  repeat.development["aligned"]["atlas_balanced_accuracy"], -repeat.seed), default=None)
    summary = {"workflow": "step31_treatment_random_forest", "seeds": config["seeds"],
               "cvae_run": str(args.cvae_run.resolve()), "sklearn_version": sklearn.__version__,
               "split_seed": config["split_seed"], "classes": data.vocabulary,
               "primary_seed": primary.seed if primary else None, "test_evaluated": primary is not None,
               "thresholds": {"atlas_macro_f1_tolerance": 0.02, "reconstruction_tolerance": 0.10,
                              "worst_folded_probe_auc": 0.60, "development_selective_accuracy": 0.90},
               "status": "withheld_development", "dvp_interpretation": "Atlas treatment-like molecular phenotypes"}
    if primary is not None:
        # Seed and comparator selection are frozen before opening the test partition.
        parameters = primary.forests["aligned"].get_params()
        dump(stage / "frozen_selection.json", {
            "seed": primary.seed, "comparator": primary.comparison,
            "encoder_sha256": primary.encoders["aligned"].sha256,
            "forest_parameters": {key: parameters[key] for key in ("n_estimators", "max_depth", "min_samples_leaf")},
            "reference_sha256": digest(primary.directory / "forest_reference.json"),
        })
        test = indices["test"]
        meta = data.metadata.iloc[test].reset_index(drop=True)
        target = ~atlas_rows(meta)
        target_meta = meta.loc[target]
        passing_test = []
        for repeat in repeats:
            outputs = {name: encoder.read("test", meta) for name, encoder in repeat.encoders.items()}
            _, rows, final_reasons = assess_partition(repeat, data, indices, "test", proteins, outputs, config)
            metrics.extend(rows)
            gates.append({"seed": repeat.seed, "split": "test", "comparator": repeat.comparison,
                          "passed": not final_reasons, "reasons": ";".join(final_reasons)})
            if not final_reasons and not repeat.development_reasons:
                passing_test.append((repeat.seed, outputs["aligned"]["mean"][target]))
        summary["status"] = "withheld_test"
        passing = dict(passing_test)
        if primary.seed in passing:
            summary["status"] = "released"
            encoder = primary.encoders["aligned"]
            estimator = primary.forests["aligned"]
            path = stage / "selected_forest.joblib"
            joblib.dump({"model": estimator, "reference": primary.reference, "treatment_vocabulary": data.vocabulary,
                         "encoder_sha256": encoder.sha256, "latent_columns": encoder.columns}, path)
            forest_sha = digest(path)
            confidence, _, _, _ = score_predictions(
                forest_output(estimator, passing[primary.seed]), primary.reference, data.vocabulary)
            write_predictions(stage, target_meta, confidence, encoder.sha256, forest_sha, "test", data.vocabulary)
            repeat_tables = []
            for repeat in repeats:
                if repeat.seed in passing:
                    scores, _, _, _ = score_predictions(
                        forest_output(repeat.forests["aligned"], passing[repeat.seed]), repeat.reference, data.vocabulary)
                    calls = scores.predicted_treatment.where(scores.status.eq("accepted"), scores.status)
                    repeat_tables.append(pd.DataFrame({"sample_id": target_meta.sample_id.to_numpy(),
                                                       "plaque": target_meta.biological_group_id.to_numpy(),
                                                       "seed": repeat.seed, "decision": calls}))
            if len(repeat_tables) >= 2:
                joined = pd.concat(repeat_tables, ignore_index=True)
                stable = joined.groupby(["plaque", "sample_id"]).decision.agg(
                    lambda calls: calls.value_counts(normalize=True).max())
                stable.groupby(level="plaque").mean().rename("mean_modal_agreement").to_csv(
                    stage / "dvp_test_plaque_seed_agreement.tsv", sep="\t")
            summary["passing_test_seeds"] = sorted(passing)
            summary["encoder"] = encoder.record["path"]
            summary["encoder_sha256"] = encoder.sha256
            summary["forest_sha256"] = forest_sha
            if args.inference_embeddings:
                external, values = read_external(args.inference_embeddings, encoder, data.metadata.sample_id)
                predictions, *_ = score_predictions(
                    forest_output(estimator, values), primary.reference, data.vocabulary)
                external.join(predictions).assign(split="external", encoder_sha256=encoder.sha256,
                                                   forest_sha256=forest_sha).to_csv(
                    stage / "dvp_predictions_external.tsv", sep="\t", index=False)
    export_table(stage / "metrics.tsv", metrics)
    export_table(stage / "release_gates.tsv", gates)
    dump(stage / "encoders.json", encoders_manifest)
    dump(root / "run_summary.json", summary)
    return summary
