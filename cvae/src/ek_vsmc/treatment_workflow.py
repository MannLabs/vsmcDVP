"""Orchestrate the grouped treatment benchmark and publish complete run artifacts."""

import argparse
from contextlib import contextmanager
from importlib import import_module
from pathlib import Path
import platform
from types import SimpleNamespace

import numpy as np
import pandas as pd
import sklearn
from scipy.special import softmax
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
import torch
from threadpoolctl import threadpool_limits

from . import cvae_losses as losses
from .cvae_inputs import tsv_header
from .rank_preservation import group_weights
from .treatment_config import HEADLESS_MODELS, MODELS, resolve_config
from .treatment_data import SPLITS, digest, dump, export_table, fit_preprocessing, prepare_data, staged_output, transform
from .treatment_evaluation import (
    atlas_retrieval, bootstrap_atlas, confusion_frame, contrastive_evaluation, evaluate_selected, known_metrics,
    projection_tables,
)
from .treatment_reference import reliability_bins, score_predictions, temperature_scale
from .treatment_training import fit


DEFAULT_OUTPUT = Path(__file__).resolve().parents[2] / "data/final/cvae/step31_treatment"
EXPLORATORY_SCOPE = "within_source_exploratory"


def main(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--config", type=Path, help="Verified input contract and settings for the treatment benchmark")
    parser.add_argument("--model-config", type=Path,
                        help="Model architecture JSON (default for Step 31 z-scores: 41_da_cvae.json)")
    parser.add_argument("--input", type=Path, help="Profile TSV (default: data/interim/31_synthetic_atlas_dvp_zscored.tsv)")
    parser.add_argument("--metadata", type=Path, help="Verified sample groups and lineage, with optional treatment labels when inline")
    parser.add_argument("--mask", type=Path, help="Observation mask TSV")
    parser.add_argument("--inline-treatment", action="store_true",
                        help="Train with inline Atlas labels on Step 31 z-scores using all supplied rows")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--exploratory-atlas-split", action="store_true",
                        help="Randomly split Atlas rows within treatments for within-source diagnostics")
    parser.add_argument("--models", nargs="+", choices=tuple(MODELS))
    parser.add_argument("--split-seed", type=int)
    seed_group = parser.add_mutually_exclusive_group()
    seed_group.add_argument("--seed", type=int, help="Run one training seed")
    seed_group.add_argument("--seeds", nargs="+", type=int, help="Run several training seeds on the same split")
    parser.add_argument("--latent-dim", type=int)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--inference-input", type=Path, help="Optional external abundance TSV")
    parser.add_argument("--inference-scale", help="Declared abundance scale of the external input")
    parser.add_argument("--inference-mask", type=Path)
    parser.add_argument("--inference-modes", nargs="+", choices=("predict", "embed", "reconstruct", "translate"))
    args = parser.parse_args()
    treatment = any((args.config, args.metadata, args.exploratory_atlas_split,
                     args.models and any(name in HEADLESS_MODELS for name in args.models)))
    if treatment and args.inline_treatment:
        parser.error("--inline-treatment is for direct training on Step 31 z-scores")
    if not treatment:
        from .standardized_workflow import run as run_standardized

        try:
            run_standardized(args)
        except (OSError, ValueError, RuntimeError, FloatingPointError) as error:
            parser.error(str(error))
        return
    if args.config is None or args.input is None:
        parser.error("The treatment benchmark requires --config and --input")
    if args.output_dir is None:
        args.output_dir = (DEFAULT_OUTPUT.with_name("step31_treatment_exploratory")
                           if args.exploratory_atlas_split else DEFAULT_OUTPUT)
    try:
        run(args)
    except (OSError, ValueError, RuntimeError, FloatingPointError) as error:
        parser.error(str(error))


def direct_baseline(data, stage, name, seed, config, indices):
    estimator = (LogisticRegression(max_iter=1000, random_state=seed) if name == "logistic"
                 else MLPClassifier(hidden_layer_sizes=(64,), learning_rate_init=config["learning_rate"],
                                    alpha=config["weight_decay"], max_iter=config["epochs"], random_state=seed))
    source = data.metadata.proteome.eq(0).to_numpy()
    groups = data.metadata.biological_group_id.to_numpy()
    labels = data.metadata.treatment_index.to_numpy()
    known_source = source & (labels >= 0)
    training = indices["train"][known_source[indices["train"]]]
    validation = indices["validation"][known_source[indices["validation"]]]
    weights = group_weights(groups[training])
    fit_rows = np.zeros(len(data.metadata), dtype=bool)
    fit_rows[training] = True
    supported = data.observed[fit_rows].any(axis=0)
    preprocessing = fit_preprocessing(data.raw_values[:, supported], data.observed[:, supported], fit_rows)
    values = np.zeros_like(data.values)
    values[:, supported] = transform(data.raw_values[:, supported], data.observed[:, supported], preprocessing)
    dump(stage / "classifier_preprocessing.json", {**preprocessing, "panel": np.asarray(data.proteins)[supported].tolist(),
                                                   "zeroed_proteins": np.asarray(data.proteins)[~supported].tolist()})
    estimator.fit(values[training], labels[training], sample_weight=weights * len(training))
    if not np.array_equal(estimator.classes_, np.arange(len(data.vocabulary))):
        raise ValueError("Direct baseline has unexpected class ordering")

    def get_logits(idx):
        return np.log(estimator.predict_proba(values[idx]).clip(1e-30))

    temperature = temperature_scale(get_logits(validation), labels[validation], group_weights(groups[validation]))
    metrics = []
    for split in ("validation", "test"):
        idx = indices[split]
        metadata = data.metadata.iloc[idx].reset_index(drop=True)
        probability = softmax(get_logits(idx) / temperature, axis=1)
        top = probability.argmax(axis=1)
        scores, matrix = known_metrics(metadata, top, probability)
        known = (metadata.proteome.eq(0) & metadata.treatment_index.ge(0)).to_numpy()
        export_table(stage / f"calibration_bins_{split}.tsv",
                     reliability_bins(metadata.treatment_index.to_numpy()[known], top[known],
                                      metadata.biological_group_id.to_numpy()[known], probability[known]))
        metrics.append({"split": split, **scores})
        confusion_frame(matrix, data.vocabulary).to_csv(stage / f"confusion_{split}.tsv", sep="\t", index=False)
        if split == "test":
            bootstrap = bootstrap_atlas(metadata, top, probability, config["bootstrap_replicates"], seed)
            if bootstrap:
                export_table(stage / "atlas_test_bootstrap.tsv", bootstrap)
        predictions = metadata[["sample_id", "proteome", "split", "treatment"]].assign(
            predicted_treatment=np.asarray(data.vocabulary)[top], status="unassessed")
        if data.audit["exploratory_atlas_split"]:
            predictions = predictions.assign(evaluation_scope=EXPLORATORY_SCOPE)
        predictions.join(pd.DataFrame(probability, columns=[f"p__{name}" for name in data.vocabulary])).to_csv(
            stage / f"predictions_{split}.tsv", sep="\t", index=False)
    return metrics


def train_and_export(data, root, model_dir, name, seed, device, indices, config):
    model_code = import_module("41_da_cvae")
    (model, selected, baseline, pareto, width, status,
     history, evaluations, coverage, caches, class_history, precontrastive) = fit(
        data, name, config, seed, device, indices)
    fields = {
        "preprocessing": data.preprocessing,
        "treatment_vocabulary": data.vocabulary if model.treatment_head is not None else [],
        "treatment_mapping": data.audit["treatment_mapping"],
        "experiment": name, "seed": seed, "split_seed": config["split_seed"],
        "split_sha256": digest(root / "sample_splits.tsv"),
        "config_sha256": digest(root / "resolved_config.yaml"),
        "alignment_bandwidth": width,
        "preprocessing_sha256": data.audit["preprocessing_sha256"],
        "alignment_selection": status,
    }

    exploratory = data.audit["exploratory_atlas_split"]
    baseline_comparison = data.audit["five_class"] or name in HEADLESS_MODELS
    coefficient_keys = ("beta", "alignment_weight", "classification_weight", "l1_weight")
    if exploratory:
        fields["evaluation_scope"] = EXPLORATORY_SCOPE
    if baseline_comparison:
        fields["five_class"] = data.audit["five_class"]
        fields["loss_schedule"] = {key: config[key] for key in
                                   ("kl_weight", "kl_warmup", "kl_reduction", "alignment_start",
                                    "alignment_warmup", "reconstruction", "early_stopping_start", "epochs")}
        fields["loss_schedule"]["alignment_weight"] = (
            config["alignment_weight"] if MODELS[name][0] != "none" else 0.0)
        fields["loss_schedule"]["classification_weight"] = history[0]["classification_weight"]
        fields["loss_schedule"]["l1_weight"] = config["l1_weight"]
        if model.treatment_head is not None and config["contrastive_weight"] and "contrastive_support" in data.audit:
            fields["loss_schedule"]["matched_selection_start"] = config["contrastive_start"] + config["contrastive_warmup"] - 1
    if model.contrastive_head is not None:
        fields["contrastive"] = {
            "pair_policy": "atlas_biological_groups_and_lineage_v1",
            "weight": config["contrastive_weight"], "temperature": config["contrastive_temperature"],
            "start": config["contrastive_start"], "warmup": config["contrastive_warmup"],
            "sampler": "BalancedBatches", "candidate_scope": "single_batch",
            "evaluation_candidate_scope": "original_labeled_atlas_within_split",
            "manifest_sha256": data.audit["manifest_sha256"],
            "atlas_group_basis": data.audit["input_contract"]["atlas_group_basis"],
            "dvp_group_basis": data.audit["input_contract"]["dvp_group_basis"],
        }

    def save(filename, candidate):
        path = model_dir / filename
        model.load_state_dict(candidate.state)
        weights = {"effective_loss_weights": {key: history[candidate.epoch - 1][key] for key in coefficient_keys}}
        if model.contrastive_head is not None:
            weights["effective_loss_weights"]["contrastive_weight"] = history[candidate.epoch - 1]["contrastive_weight"]
        model_code.save_treatment_checkpoint(path, model, data.proteins, **fields,
                                             selected_epoch=candidate.epoch, reference=candidate.reference,
                                             selected_model=candidate.origin, **weights)
        return path

    deployment = save("selected.pt", selected)
    entries = [{"kind": "selected", "path": str(deployment.relative_to(root)), "epoch": selected.epoch,
                "sha256": digest(deployment), "selected_model": selected.origin, "selection": status}]
    if baseline is not None:
        kind = "supervised_reference" if model.treatment_head is not None else "prealignment_reference"
        starting_model = save(f"{kind}.pt", baseline)
        entries.append({"kind": kind, "path": str(starting_model.relative_to(root)),
                        "sha256": digest(starting_model), "epoch": baseline.epoch, "selected_model": baseline.origin})
    if precontrastive is not None:
        path = save("precontrastive.pt", precontrastive)
        entries.append({"kind": "precontrastive", "path": str(path.relative_to(root)), "sha256": digest(path),
                        "epoch": precontrastive.epoch, "selected_model": precontrastive.origin})
    if pareto:
        (model_dir / "pareto").mkdir()
    for candidate in pareto:
        path = save(f"pareto/epoch_{candidate.epoch}.pt", candidate)
        criteria = ({key: candidate.scores[key] for key in
                     ("reconstruction_mse", "atlas_macro_f1", "atlas_balanced_accuracy",
                      "linear_holdout_directional_auc", "rbf_holdout_directional_auc") if key in candidate.scores}
                    if baseline_comparison else {"matched_class_mmd_improvement": candidate.improvement})
        entries.append({"kind": "pareto", "path": str(path.relative_to(root)), "epoch": candidate.epoch,
                        "sha256": digest(path), "selected_model": candidate.origin, **criteria})
    export_table(model_dir / "training_history.tsv", history)
    export_table(model_dir / "validation_history.tsv", evaluations)
    export_table(model_dir / "validation_conditional_history.tsv", class_history)
    export_table(model_dir / "pseudo_label_history.tsv", pd.DataFrame(coverage) if coverage else
                 pd.DataFrame(columns=["epoch", "accepted_fraction", "teacher_student_disagreement", "dvp_profiles"]))
    if caches:
        export_table(model_dir / "pseudo_label_train_cache.tsv", pd.concat(caches, ignore_index=True))
    reference = selected.reference
    if reference is not None:
        export_table(model_dir / "treatment_prototypes.tsv",
                     pd.DataFrame(reference["centroids"], columns=[f"z_{i + 1}" for i in range(model.latent_dim)])
                     .assign(treatment=data.vocabulary, distance_threshold=reference["distance_thresholds"],
                             atlas_train_groups=reference["train_groups"],
                             atlas_validation_groups=reference["validation_groups"]))
        dump(model_dir / "calibration.json", reference)
    model.load_state_dict(selected.state)
    domains = data.metadata.proteome.to_numpy()
    outputs = {split: model_code.treatment_outputs(model, data.values[idx], domains[idx], config["batch_size"])
               for split, idx in indices.items()}
    for split, idx in indices.items():
        metadata = data.metadata.iloc[idx].reset_index(drop=True)
        output = outputs[split]
        output_metadata = metadata[["sample_id", "proteome", "split", "biological_group_id", "treatment"]]
        if exploratory:
            output_metadata = output_metadata.assign(evaluation_scope=EXPLORATORY_SCOPE)
        embedding_metadata = output_metadata
        if reference is not None:
            predictions, *_ = score_predictions(output, reference, data.vocabulary)
            if exploratory:
                target = metadata.proteome.eq(1)
                predictions.loc[target, "status"] = "exploratory_only"
                predictions.loc[target, "rejected"] = True
                predictions.loc[target, "rejection_reason"] = "exploratory_atlas_split"
                predictions["rejection_exploratory"] = True
            result = output_metadata.join(predictions).assign(checkpoint_sha256=entries[0]["sha256"])
            export_table(model_dir / f"predictions_{split}.tsv", result)
            embedding_metadata = output_metadata.join(predictions[["predicted_treatment", "status"]])
        export_table(model_dir / f"embeddings_{split}.tsv",
                     model_code.latent_frame(embedding_metadata, output["mean"]))
        kl = losses.kl_elements(torch.from_numpy(output["mean"]), torch.from_numpy(output["logvar"])).numpy()
        dimensions = []
        for domain in (0, 1):
            rows = metadata.proteome.eq(domain).to_numpy()
            weight = group_weights(metadata.biological_group_id[rows])
            means = output["mean"][rows]
            average = np.average(means, axis=0, weights=weight)
            centered = means - average
            covariance = (centered * weight[:, None]).T @ centered
            eigenvalues = np.linalg.eigvalsh(covariance)[::-1]
            for k in range(model.latent_dim):
                dimensions.append({"proteome": domain, "dimension": k + 1,
                                   "mean": average[k], "variance": covariance[k, k],
                                   "kl": np.average(kl[rows, k], weights=weight),
                                   "posterior_sd": np.average(np.exp(output["logvar"][rows, k] / 2), weights=weight),
                                   "covariance_eigenvalue_by_rank": eigenvalues[k]})
        export_table(model_dir / f"latent_diagnostics_{split}.tsv", dimensions)
    coefficients = {key: history[selected.epoch - 1][key] for key in coefficient_keys} if baseline_comparison else None
    metrics = evaluate_selected(data, model_dir, outputs, indices, reference, config, width, seed,
                                coefficients=coefficients)
    if reference is not None and not exploratory:
        train_meta = data.metadata.iloc[indices["train"]]
        for record in metrics:
            split = record["split"]
            metadata = data.metadata.iloc[indices[split]]
            mean = outputs[split]["mean"]
            record.update(atlas_retrieval(train_meta, outputs["train"]["mean"], metadata, mean, len(data.vocabulary)))
            if model.contrastive_head is not None:
                supcon_metrics, distribution = contrastive_evaluation(
                    model, metadata, mean, config["contrastive_temperature"],
                    history[selected.epoch - 1]["contrastive_weight"], distribution=True)
                record.update(supcon_metrics)
                export_table(model_dir / f"supcon_cosine_{split}.tsv",
                             pd.DataFrame(distribution, columns=["space", "pair", "left", "right", "fraction"]))
    if exploratory:
        for record in metrics:
            record["evaluation_scope"] = EXPLORATORY_SCOPE
    export_table(model_dir / "metrics.tsv", metrics)
    artifacts = {}
    for record in metrics:
        split = record["split"]
        reconstruction = model_dir / f"reconstruction_{split}.json"
        dump(reconstruction, {"reconstruction_mse": float(record["reconstruction_mse"])})
        embedding = model_dir / f"embeddings_{split}.tsv"
        artifacts[split] = {
            "embeddings": {"path": str(embedding.relative_to(root)), "sha256": digest(embedding)},
            "reconstruction": {"path": str(reconstruction.relative_to(root)), "sha256": digest(reconstruction)},
        }
    train_embedding = model_dir / "embeddings_train.tsv"
    artifacts["train"] = {
        "embeddings": {"path": str(train_embedding.relative_to(root)), "sha256": digest(train_embedding)}
    }
    entries[0].update({
        "embedding_contract_version": 1, "split_sha256": fields["split_sha256"],
        "preprocessing_sha256": fields["preprocessing_sha256"],
        "latent_columns": [f"z_{k + 1}" for k in range(model.latent_dim)],
        "artifacts": artifacts,
    })
    projection_tables(model_dir, data, indices, outputs, config)
    return metrics, entries


def abundance_audit(stage, data):
    rows = []
    for split in SPLITS:
        for domain in (0, 1):
            selected = (data.metadata.split.eq(split) & data.metadata.proteome.eq(domain)).to_numpy()
            observed = data.observed[selected]
            quantified = np.where(observed, data.raw_values[selected], np.nan)
            for k, protein in enumerate(data.proteins):
                x = quantified[observed[:, k], k]
                rows.append({"split": split, "proteome": domain, "protein": protein, "detection_frequency": observed[:, k].mean(),
                             "min_abundance": x.min() if x.size else np.nan, "max_abundance": x.max() if x.size else np.nan})
            profile = data.metadata.loc[selected, ["sample_id", "proteome", "split"]].assign(
                detected_proteins=observed.sum(axis=1), observed_abundance_median=np.nanmedian(quantified, axis=1),
                observed_abundance_range=np.nanmax(quantified, axis=1) - np.nanmin(quantified, axis=1))
            export_table(stage / f"sample_quantification_{split}_{domain}.tsv", profile)
    export_table(stage / "protein_detection.tsv", rows)


@contextmanager
def grouped_run(args, config):
    """Prepare a grouped dataset and publish artifacts after the benchmark completes."""
    device = torch.device(args.device or "cpu")
    output = args.output_dir.resolve()
    if output.exists():
        raise ValueError(f"Choose a new treatment output directory: {output}")
    data = prepare_data(args.input, args.metadata, args.mask, config, config["split_seed"],
                        exploratory_atlas_split_enabled=args.exploratory_atlas_split)
    indices = {split: np.flatnonzero(data.metadata.split.eq(split) & ~data.metadata.is_synthetic) for split in SPLITS}
    if device.type == "cpu":
        torch.set_num_threads(2)
    if config["deterministic"] and device.type == "cuda":
        import os

        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    previous = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(config["deterministic"])
    try:
        with staged_output(output) as stage, threadpool_limits(limits=2):
            dump(stage / "resolved_config.yaml", config)  # JSON syntax is valid YAML.
            export_table(stage / "sample_splits.tsv", data.metadata)
            dump(stage / "preprocessing.json", data.preprocessing)
            dump(stage / "lineage_preprocessing_audit.json", data.audit)
            abundance_audit(stage, data)
            yield stage, data, indices, device
    finally:
        torch.use_deterministic_algorithms(previous)


def run(args):
    exploratory = args.exploratory_atlas_split
    models = args.models
    if exploratory and models is None:
        models = ["logistic", "treatment_cvae"]
    model_config = getattr(args, "model_config", None)
    architecture = import_module("41_da_cvae").read_model_settings(model_config) if model_config else {}
    if args.latent_dim is not None:
        architecture["latent_dim"] = args.latent_dim
    config = resolve_config(
        args.config, models=models, seeds=args.seeds if args.seed is None else [args.seed],
        split_seed=args.split_seed, epochs=args.epochs, batch_size=args.batch_size,
        five_class=True if tsv_header(args.input)[2:3] == ["treatment"] else None, **architecture)
    validate_inference_options(args, config)
    if exploratory:
        if any(MODELS[name][0] not in ("direct", "none") for name in config["models"]):
            raise ValueError("The exploratory Atlas split uses unaligned CVAEs and direct baselines")
        if getattr(args, "inference_input", None) is not None:
            raise ValueError("External inference requires an independent Atlas group holdout")
        print("Exploratory run: Atlas rows share biological groups; DVP plaques remain grouped.", flush=True)
    with grouped_run(args, config) as (stage, data, indices, device):
        results, checkpoints, all_training, all_validation = [], [], [], []
        for name in config["models"]:
            for seed in config["seeds"]:
                model_dir = stage / name / f"seed_{seed}"
                model_dir.mkdir(parents=True)
                if MODELS[name][0] == "direct":
                    scores = direct_baseline(data, model_dir, name, seed, config, indices)
                    export_table(model_dir / "metrics.tsv", scores)
                else:
                    scores, artifacts = train_and_export(
                        data, stage, model_dir, name, seed, device, indices, config)
                    checkpoints.extend({"model": name, "seed": seed, **record} for record in artifacts)
                    training = pd.read_csv(model_dir / "training_history.tsv", sep="\t").copy()
                    validation = pd.read_csv(model_dir / "validation_history.tsv", sep="\t").copy()
                    all_training.append(training.assign(model=name, seed=seed))
                    all_validation.append(validation.assign(model=name, seed=seed))
                results.extend({"model": name, "seed": seed, **record} for record in scores)
                print(f"Evaluated {name}, seed {seed}", flush=True)
        metrics = pd.DataFrame(results)
        export_table(stage / "metrics.tsv", metrics)
        if all_training:
            export_table(stage / "training_history.tsv", pd.concat(all_training, ignore_index=True))
            export_table(stage / "validation_history.tsv", pd.concat(all_validation, ignore_index=True))
        dump(stage / "checkpoint_manifest.json", checkpoints)
        if not exploratory:
            stability_report(stage, checkpoints, data.vocabulary)
        inference = run_inference(args, stage, checkpoints, config)
        dump(stage / "run_summary.json", {
            "workflow": "treatment_exploratory_step31" if exploratory else "treatment_supervised_step31",
            "classes": data.vocabulary, "five_class": data.audit["five_class"], "seeds": config["seeds"],
            "split_seed": config["split_seed"], "device": str(device), "python": platform.python_version(),
            "torch": str(torch.__version__), "numpy": str(np.__version__), "pandas": str(pd.__version__),
            "sklearn": str(sklearn.__version__), "deterministic": config["deterministic"],
            "evaluation": ("Randomized within-treatment Atlas rows from shared biological groups; DVP plaque holdout"
                           if exploratory else "Grouped inductive holdout; synthetic rows used only in training"),
            "dvp_interpretation": ("Exploratory scores only; upstream preprocessing independence and Atlas group "
                                   "generalization are unverified" if exploratory else
                                   "Atlas treatment-like molecular phenotypes; DVP treatment truth unavailable"),
            "conditional_alignment": "Descriptive comparison within model-predicted DVP strata",
            "contrastive_support": data.audit.get("contrastive_support", []),
            "direct_baselines": "Scored comparators; deployment checkpoints are CVAEs",
            "inference": inference,
        })
        import_module("44_plot_da_cvae_metrics").write_report(stage, stage / "training_evaluation.pdf")
    scope = "exploratory treatment run" if exploratory else "grouped treatment benchmark"
    print(f"Saved {scope} to {args.output_dir.resolve()}")


def stability_report(stage, checkpoints, vocabulary):
    selected = pd.DataFrame([row for row in checkpoints
                             if row["kind"] == "selected" and row["model"] not in HEADLESS_MODELS])
    if selected.empty:
        return
    results = []
    for model, runs in selected.groupby("model"):
        if len(runs) < 2:
            continue
        tables = []
        for record in runs.itertuples():
            table = pd.read_csv((stage / record.path).parent / "predictions_test.tsv", sep="\t",
                                dtype={"sample_id": str, "biological_group_id": str})
            table = table.loc[table.proteome.eq(1)]
            decisions = table.predicted_treatment.where(table.status.eq("accepted"), table.status)
            tables.append(table.assign(decision=decisions, seed=record.seed))
        joined = pd.concat(tables)
        by_sample = joined.groupby(["sample_id", "biological_group_id"])
        summary = by_sample.decision.agg(lambda labels: labels.value_counts().max() / len(labels)).rename("modal_agreement")
        spread = by_sample[[f"p__{label}" for label in vocabulary]].std().add_prefix("seed_sd__")
        results.append(summary.to_frame().join(spread).reset_index().assign(model=model, seeds=len(runs)))
    if results:
        combined = pd.concat(results, ignore_index=True)
        export_table(stage / "dvp_test_seed_stability.tsv", combined)
        spread = ["modal_agreement", *[f"seed_sd__p__{label}" for label in vocabulary]]
        plaque = combined.groupby(["model", "biological_group_id"])[spread].mean()
        plaque["profiles"] = combined.groupby(["model", "biological_group_id"]).size()
        plaque.to_csv(stage / "dvp_test_plaque_seed_stability.tsv", sep="\t")


def validate_inference_options(args, config):
    source = getattr(args, "inference_input", None)
    if source is None:
        if any(getattr(args, name, None) is not None for name in
               ("inference_scale", "inference_mask", "inference_modes")):
            raise ValueError("External inference options require --inference-input")
        return
    if not source.is_file():
        raise ValueError(f"External inference input does not exist: {source}")
    scale = config["input_contract"].get("abundance_scale")
    if not scale or args.inference_scale != scale:
        raise ValueError(f"--inference-scale must match input_contract.abundance_scale ({scale!r})")
    if args.inference_mask and not args.inference_mask.is_file():
        raise ValueError(f"External inference mask does not exist: {args.inference_mask}")


def run_inference(args, stage, checkpoints, config):
    source = getattr(args, "inference_input", None)
    if source is None:
        return []
    modes = getattr(args, "inference_modes", None) or ["predict", "embed"]
    summary = []
    for entry in checkpoints:
        if entry["kind"] != "selected":
            continue
        checkpoint = stage / entry["path"]
        for mode in modes:
            if mode == "predict" and entry["model"] in HEADLESS_MODELS:
                continue
            output = checkpoint.parent / f"inference_{mode}.tsv"
            import_module("43_infer_da_cvae").run(SimpleNamespace(
                input=source, output=output, checkpoint=checkpoint, mode=mode,
                batch_size=config["batch_size"], device=args.device,
                input_scale=args.inference_scale, mask=args.inference_mask))
            summary.append({"checkpoint": entry["path"], "mode": mode, "output": str(output.relative_to(stage))})
    direct = {name for name in config["models"] if MODELS[name][0] == "direct"}
    if direct:
        summary.extend({"model": name, "status": "skipped: scored comparator has no CVAE checkpoint"} for name in sorted(direct))
    if not summary:
        summary.append({"status": "skipped: this run produced no CVAE checkpoints"})
    return summary
