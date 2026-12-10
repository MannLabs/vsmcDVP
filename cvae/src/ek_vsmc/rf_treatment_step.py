"""Orchestrate the standalone Step 50 fit, evaluation and prediction modes."""

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
from importlib.metadata import version
from numbers import Integral
from pathlib import Path
import platform
import shutil
from tempfile import TemporaryDirectory, mkdtemp

import joblib
import numpy as np
import pandas as pd

from .rf_treatment import (
    CLASSES, CONFIDENCE, DEFAULT_FOREST, KEYS, PREDICTION_COLUMNS, SCORES,
    check_ids, check_model, dvp_predictions, dvp_summary, fit_rf, load_embeddings,
    probabilities, read_table, validate_embeddings,
)
from .rf_treatment_validation import (
    IDENTITIES, LINEAGE_FIELDS, dvp_representation_scope, evaluate, file_sidecar,
    legacy_full_fit, read_lineage, read_provenance, relate_atlas, support,
    upstream_use, validation_plan,
)
from .treatment_data import digest, dump, export_table
from .treatment_embeddings import read_json

ROOT = Path(__file__).resolve().parents[2]
STEP31_DIR = ROOT / "data/final/cvae/step31_zscore"
MODEL_METADATA = "rf_model_metadata.json"
EVALUATION = "rf_evaluation.json"
INDEPENDENT = {"independent_atlas_holdout", "independent_atlas_grouped_cv"}
PATH_OPTIONS = ("input", "output_dir", "metadata", "embedding_provenance", "model")
DEFAULTS = {
    **DEFAULT_FOREST,
    "input": STEP31_DIR / "inference_embeddings.tsv",
    "output_dir": STEP31_DIR / "random_forest",
    "metadata": None, "embedding_provenance": None, "model": None,
    "validation": "grouped", "folds": 5, "exploratory_row_cv_folds": 0,
    "allow_exploratory": False, "predict_only": False, "overwrite": False, "plots": True,
}
WARNINGS = [
    "Predictions describe Atlas treatment-like molecular phenotypes. They do not measure exposure, causality or cell fractions.",
    "DVP treatment labels are unknown. Target accuracy, recall and F1 are unavailable.",
    "Raw Random Forest scores are closed-set and not calibrated for DVP. A top class is returned for every profile.",
]


def parser_for_step():
    parser = argparse.ArgumentParser(description=__doc__, argument_default=argparse.SUPPRESS)
    for name in PATH_OPTIONS:
        parser.add_argument("--" + name.replace("_", "-"), type=Path)
    parser.add_argument("--config", type=Path, help="JSON settings, overridden by explicit CLI options")
    parser.add_argument("--validation", choices=("grouped", "exploratory", "none"))
    parser.add_argument("--folds", type=int, help="Maximum number of grouped CV folds (2–5)")
    parser.add_argument("--exploratory-row-cv-folds", type=int, help="Optional descriptive Atlas row CV")
    parser.add_argument("--seed", dest="random_state", type=int)
    parser.add_argument("--n-estimators", type=int)
    parser.add_argument("--n-jobs", type=int)
    for name in ("allow-exploratory", "predict-only", "overwrite", "plots"):
        parser.add_argument("--" + name, action=argparse.BooleanOptionalAction)
    return parser


def resolve_config(args):
    overrides = vars(args).copy()
    path = overrides.pop("config", None)
    if path:
        path = path.resolve()
    data = read_json(path) if path else {}
    if not isinstance(data, dict) or set(data) - set(DEFAULTS):
        raise ValueError(f"{path}: expected a JSON object using Step 50 settings. Unknown keys: "
                         f"{sorted(set(data) - set(DEFAULTS)) if isinstance(data, dict) else []}")
    config = {**DEFAULTS, **data, **overrides}
    for name in PATH_OPTIONS:
        value = config[name]
        if value is None and name in ("metadata", "embedding_provenance", "model"):
            continue
        if not isinstance(value, (str, Path)) or not str(value).strip():
            raise ValueError(f"{name} must be a nonempty path")
        config[name] = Path(value).absolute()
    for name in ("allow_exploratory", "predict_only", "overwrite", "plots"):
        if type(config[name]) is not bool:
            raise ValueError(f"{name} must be a boolean")
    for name in ("folds", "exploratory_row_cv_folds", "random_state", "n_estimators", "n_jobs"):
        if isinstance(config[name], bool) or not isinstance(config[name], Integral):
            raise ValueError(f"{name} must be an integer")
    if not 2 <= config["folds"] <= 5:
        raise ValueError("folds must be between two and five")
    if not 0 <= config["random_state"] < 2**32 or config["n_estimators"] < 1 or config["n_jobs"] == 0:
        raise ValueError("Seed must be in [0, 2**32), n_estimators must be positive, and n_jobs must be nonzero")
    if config["validation"] not in ("grouped", "exploratory", "none"):
        raise ValueError("validation must be grouped, exploratory, or none")
    row_folds = config["exploratory_row_cv_folds"]
    if row_folds < 0 or row_folds == 1 or (row_folds and config["validation"] != "exploratory"):
        raise ValueError("Row CV requires --validation exploratory and at least two folds")
    if config["predict_only"] != (config["model"] is not None):
        raise ValueError("--predict-only and --model must be used together. Load only a trusted local Step 50 model.")
    if config["predict_only"] and (row_folds or config["validation"] != "grouped"):
        raise ValueError("Prediction-only mode inherits the saved Atlas evaluation scope")
    if not config["predict_only"] and config["validation"] != "grouped" and not config["allow_exploratory"]:
        raise ValueError("Use --allow-exploratory to fit and score DVP without independent validation")
    return config, path


def check_output(output, protected, overwrite):
    resolved = output.resolve()
    if output.is_symlink() or any(path.resolve().is_relative_to(resolved) for path in protected):
        raise ValueError(f"Output directory would replace an input, upstream artifact, or symlink: {output}")
    if not output.exists():
        return
    if not overwrite or not output.is_dir():
        raise ValueError(f"Output already exists: {output}. Choose a new directory or use --overwrite.")
    files = {path.name for path in output.iterdir()}
    if not files:
        return
    marker = output / EVALUATION
    if not marker.is_file() or marker.is_symlink():
        raise ValueError(f"--overwrite requires an empty directory or a completed Step 50 output: {output}")
    report = read_json(marker)
    if (not isinstance(report, dict) or report.get("step") != 50
            or not isinstance(report.get("artifacts"), list)
            or files != {EVALUATION, *report["artifacts"]}
            or any(not item.is_file() or item.is_symlink() for item in output.iterdir())):
        raise ValueError(f"--overwrite requires a completed Step 50 directory without extra files: {output}")


@contextmanager
def publish_run(output, protected, overwrite):
    check_output(output, protected, overwrite)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".step50-", dir=output.parent) as temp:
        stage = Path(temp) / "run"
        stage.mkdir()
        yield stage
        check_output(output, protected, overwrite)
        if not output.exists():
            stage.rename(output)
            return
        backup = Path(mkdtemp(prefix=".step50-backup-", dir=output.parent))
        saved = backup / "run"
        try:
            output.rename(saved)
            try:
                stage.rename(output)
            except OSError:
                saved.rename(output)
                raise
        finally:
            # Leave a recoverable backup in place if both publication and restoration fail.
            if not saved.exists():
                backup.rmdir()
        shutil.rmtree(backup)


def local_file(path):
    return {"path": str(path.resolve()), "sha256": digest(path)}


def versions(plots):
    packages = ("scikit-learn", "pandas", "numpy", "joblib", "scipy")
    if plots:
        packages = (*packages, "matplotlib")
    return {"python": platform.python_version(), **{name: version(name) for name in packages}}


def save_confusion(stage, suffix, values):
    counts, normalized = values
    for name, matrix in (("rf_confusion_matrix", counts), ("rf_confusion_matrix_normalized", normalized)):
        frame = pd.DataFrame(matrix, columns=CLASSES).assign(observed_treatment=CLASSES)
        export_table(stage / f"{name}{suffix}.tsv", frame[["observed_treatment", *CLASSES]])


def save_predictions(path, predictions, dvp):
    export_table(path, predictions)
    saved = read_table(path)
    if (list(saved) != list(predictions) or not set([*KEYS, *PREDICTION_COLUMNS]) <= set(saved)
            or not saved.sample_id.equals(dvp.sample_id)
            or not saved.proteome.eq("1").all() or not saved.treatment.eq("unknown").all()):
        raise ValueError("Written DVP prediction records do not match the embedding input")
    p = saved[SCORES].astype(float).to_numpy()
    confidence = saved[CONFIDENCE].astype(float).to_numpy()
    if (not np.isfinite(p).all() or (p < 0).any() or not np.allclose(p.sum(axis=1), 1.0, rtol=0, atol=1e-8)
            or not np.isfinite(confidence).all() or (confidence < 0).any() or (confidence > 1 + 1e-8).any()):
        raise ValueError("Written DVP score or confidence columns contain invalid values")


def fit_and_evaluate(stage, embeddings, lineage, upstream, legacy, config, report):
    atlas = relate_atlas(embeddings.atlas, lineage)
    folds, kind, scope, reason = validation_plan(atlas, lineage, upstream, config, legacy=legacy)
    independent = scope in INDEPENDENT
    grouped = config["validation"] == "grouped"
    parameters = {name: config[name] for name in DEFAULT_FOREST}
    report.update({
        "atlas": support(atlas, grouped=lineage is not None),
        "evaluation_scope": scope,
        "atlas_validation": kind,
        "independent_atlas_metrics": "available" if independent else "not_estimable",
        "independent_atlas_limitation": reason,
        "rf_parameters": parameters,
        "atlas_metrics": None, "folds": [],
    })
    if reason:
        report["warnings"].append(reason)
    if legacy and legacy.get("recorded_atlas_input"):
        report["atlas"]["recorded_synthetic_profiles"] = len(atlas)
        report["atlas"]["recorded_original_profiles"] = 0

    confusion = None
    if folds:
        evaluated = evaluate(atlas, embeddings.features, parameters, folds, scope, grouped=grouped)
        predictions, splits, fold_metrics, metrics, counts, normalized = evaluated
        report.update(atlas_metrics=metrics, folds=fold_metrics, evaluation_profiles=len(predictions))
        report["group_balanced_method"] = "Equal total weight per connected group across evaluated profiles" if grouped else None
        if kind == "exploratory_row_cv":
            stem, suffix = "exploratory_row_cv", "_exploratory_row_cv"
        else:
            partition = folds[0].name if kind == "fixed_holdout" else "oof"
            stem = partition if independent else f"rf_only_exploratory_{partition}"
            suffix = "" if independent else "_rf_only_exploratory"
        export_table(stage / f"rf_atlas_{stem}_predictions.tsv", predictions)
        export_table(stage / "rf_validation_splits.tsv", splits.assign(rf_evaluation_scope=scope))
        confusion = (counts, normalized)
        save_confusion(stage, suffix, confusion)
    else:
        report["evaluation_profiles"] = 0

    # Evaluation uses distinct models. The deployed model can use all eligible Atlas profiles.
    eligible = atlas.loc[atlas.split.ne("excluded")] if lineage is not None and "split" in atlas else atlas
    model = fit_rf(eligible, embeddings.features, parameters)
    manifest_columns = [*KEYS, *(name for name in LINEAGE_FIELDS if lineage is not None and name in eligible)]
    manifest = eligible[manifest_columns].assign(rf_partition="deployment_fit")
    export_table(stage / "rf_training_manifest.tsv", manifest)
    report["deployment_fit"] = {
        **support(eligible, grouped=lineage is not None),
        "profiles": len(eligible), "excluded_profiles": len(atlas) - len(eligible),
        "role": "all_eligible_atlas_refit_separate_from_evaluation_models",
    }
    importance = pd.DataFrame({
        "feature": embeddings.features, "importance": model.feature_importances_,
        "method": "mean_decrease_in_impurity",
    })
    export_table(stage / "rf_feature_importance.tsv", importance)
    return model, confusion, importance


def deployment_model(config, embeddings, provenance, report):
    path = config["model"]
    metadata = read_json(path.with_name(MODEL_METADATA))
    if (not isinstance(metadata, dict) or metadata.get("step") != 50
            or metadata.get("model_role") != "deployment"
            or metadata.get("model_sha256") != digest(path)):
        raise ValueError("Model and Step 50 model metadata do not match")
    if metadata.get("latent_features") != embeddings.features or metadata.get("ordered_classes") != list(CLASSES):
        raise ValueError("Saved model metadata has a different feature schema or class vocabulary")
    previous = metadata["embedding_provenance"]
    matches = []
    for field in IDENTITIES:
        left = previous["record"].get(field) or previous["row_identities"].get(field)
        right = provenance["record"].get(field) or provenance["row_identities"].get(field)
        if left is not None and right is not None and left != right:
            raise ValueError(f"Prediction embeddings have a different {field} from the fitted model")
        matches.append(bool(previous["record"].get(field) and provenance["record"].get(field)))
    verified = all(matches)
    original_scope = metadata.get("evaluation_scope")
    if (not verified or original_scope not in INDEPENDENT) and not config["allow_exploratory"]:
        raise ValueError("Unverified latent identity or exploratory model evaluation. Use --allow-exploratory "
                         "only if you can establish a compatible latent space for descriptive prediction.")
    scope = original_scope if verified else "prediction_only_unverified_exploratory"
    report.update({
        "evaluation_scope": scope, "saved_model_evaluation_scope": original_scope,
        "atlas_validation": "not_run_in_prediction_only_mode",
        "independent_atlas_metrics": "not_evaluated_in_prediction_only_mode",
        "atlas_metrics": None, "folds": [], "evaluation_profiles": 0,
        "model": local_file(path), "prediction_embedding_compatibility": "verified" if verified else "unverified",
        "rf_parameters": metadata["rf_parameters"],
    })
    if not verified:
        report["warnings"].append("Checkpoint and preprocessing identities could not both be verified for the prediction input.")
    # joblib deserializes Python objects. This interface is for trusted local files only.
    model = joblib.load(path)
    check_model(model, embeddings.features)
    return model


def save_model(stage, model, embeddings, provenance, report, config, expected):
    path = stage / "rf_model.joblib"
    joblib.dump(model, path, compress=3)
    restored = joblib.load(path)
    if not np.array_equal(probabilities(restored, embeddings.dvp, embeddings.features), expected):
        raise ValueError("Reloaded model produced different DVP probabilities")
    metadata = {
        "step": 50, "model_role": "deployment", "model_sha256": digest(path),
        "created_utc": report["created_utc"], "input": report["input"],
        "latent_features": embeddings.features, "ordered_classes": list(CLASSES),
        "fitted_classes": model.classes_.tolist(), "rf_parameters": model.get_params(),
        "versions": report["versions"], "effective_configuration": config,
        "evaluation_scope": report["evaluation_scope"],
        "independent_atlas_metrics": report["independent_atlas_metrics"],
        "evaluation_profiles": report["evaluation_profiles"], "dvp_profiles": report["dvp"]["profiles"],
        "deployment_fit": report["deployment_fit"], "calibration_status": "not_calibrated",
        "embedding_provenance": provenance, "lineage_metadata": report["lineage_metadata"],
        "legacy_upstream_run": report["legacy_upstream_run"],
        "step40_input_preparation": report.get("step40_input_preparation"),
        "manifests": {name: digest(stage / name) for name in ("rf_training_manifest.tsv", "rf_validation_splits.tsv")
                      if (stage / name).is_file()},
    }
    dump(stage / MODEL_METADATA, metadata)


class IneligibleStep40Export(ValueError):
    """The exported profiles lack the observed labels or domains for a Step 50 fit."""


def step40_embeddings(path, training_dir):
    """Use observed manifest labels for a matching Step 42 export, including manifest-only labels."""
    frame = read_table(path)
    atlas = frame.proteome.eq("0")
    dvp = frame.proteome.eq("1")
    if not atlas.any() or not dvp.any():
        raise IneligibleStep40Export("the export needs both Atlas and DVP profiles")

    metadata = None
    preparation = {"manifest_label_count": 0, "excluded_unlabeled_atlas_ids": []}
    native = file_sidecar(path)
    if training_dir is not None and native.is_file():
        candidate = training_dir / "sample_splits.tsv"
        if candidate.is_file() and read_json(native).get("split_sha256") == digest(candidate):
            manifest = read_table(candidate)
            check_ids(manifest, candidate)
            manifest = manifest.set_index("sample_id")
            atlas_ids = frame.loc[atlas, "sample_id"]
            if atlas_ids.isin(manifest.index).all():
                metadata = candidate
                observed = manifest.loc[atlas_ids, "treatment"].set_axis(atlas_ids.index)
                if "treatment" not in frame:
                    frame["treatment"] = "unknown"
                    frame.loc[atlas, "treatment"] = observed
                    preparation["manifest_label_count"] = int(atlas.sum())
                elif not frame.loc[atlas, "treatment"].str.strip().str.lower().eq(observed).all():
                    raise ValueError("Step 40 exported Atlas labels disagree with the saved Step 42 split manifest")
                controls = observed.loc[observed.eq("unknown")].index
                preparation["excluded_unlabeled_atlas_ids"] = frame.loc[controls, "sample_id"].tolist()
                frame = frame.drop(index=controls)
                atlas = frame.proteome.eq("0")

    if "treatment" not in frame or set(frame.loc[atlas, "treatment"].str.strip().str.lower()) != set(CLASSES):
        raise IneligibleStep40Export("the export needs observed Atlas labels for all five Step 50 treatments")
    return validate_embeddings(frame, path), metadata, preparation


def run(config, config_path=None, *, step40=False, training_dir=None):
    input_path, output = config["input"], config["output_dir"]
    native = file_sidecar(input_path)
    model_metadata = config["model"].with_name(MODEL_METADATA) if config["model"] else None
    protected = [path for path in (input_path, config_path, config["metadata"], config["embedding_provenance"],
                  native, config["model"], model_metadata) if path is not None]
    for name in ("run_summary.json", "embeddings.tsv", "model.pt"):
        sibling = input_path.with_name(name)
        if sibling.exists():
            protected.append(sibling)
    check_output(output, protected, config["overwrite"])
    input_record = local_file(input_path)
    preparation = None
    if step40:
        embeddings, workflow_metadata, preparation = step40_embeddings(input_path, training_dir)
        config = {**config, "metadata": workflow_metadata}
        if workflow_metadata is not None:
            protected.append(workflow_metadata)
    else:
        embeddings = load_embeddings(input_path, predict_only=config["predict_only"])
    if digest(input_path) != input_record["sha256"]:
        raise ValueError("Embedding input changed during loading")
    provenance = read_provenance(input_path, config["embedding_provenance"], embeddings, input_record["sha256"])
    legacy = legacy_full_fit(input_path, embeddings, training_dir)
    metadata_path = config["metadata"]
    lineage_record = local_file(metadata_path) if metadata_path else None
    lineage = read_lineage(metadata_path, embeddings) if metadata_path else None
    if lineage_record and digest(metadata_path) != lineage_record["sha256"]:
        raise ValueError("Lineage metadata changed during loading")
    upstream = upstream_use(provenance, lineage, lineage_record["sha256"] if lineage_record else None)
    if step40 and lineage is not None:
        # A subset export may lack full original Atlas support in the saved partitions.
        original = lineage.loc[lineage.proteome.eq(0) & ~lineage.is_synthetic
                               & lineage.sample_id.isin(embeddings.atlas.sample_id)]
        if all(set(original.loc[original.split.eq(part), "treatment"]) == set(CLASSES)
               for part in ("train", "test")):
            config["validation"] = "grouped"
    effective = {key: str(value) if isinstance(value, Path) else value for key, value in config.items()}
    report = {
        "step": 50, "created_utc": datetime.now(timezone.utc).isoformat(),
        "input": input_record, "lineage_metadata": lineage_record, "embedding_provenance": provenance,
        "legacy_upstream_run": legacy,
        "effective_configuration": effective, "configuration_file": local_file(config_path) if config_path else None,
        "versions": versions(config["plots"]), "ordered_classes": list(CLASSES),
        "latent_features": embeddings.features, "atlas_input_profiles": len(embeddings.atlas),
        "dvp_input_profiles": len(embeddings.dvp), "duplicate_latent_vectors": embeddings.duplicate_vectors,
        "label_normalization": {"method": "strip whitespace and lowercase", "changed_rows": embeddings.label_changes},
        "warnings": WARNINGS.copy(), "calibration_status": "not_calibrated",
        "dvp_representation_scope": "transductive_upstream_dvp" if legacy else
            dvp_representation_scope(embeddings.dvp, lineage, upstream),
    }
    if preparation is not None:
        report["step40_input_preparation"] = preparation
        report["atlas_input_profiles"] += len(preparation["excluded_unlabeled_atlas_ids"])
    if legacy:
        report["warnings"].append("The matching legacy run used all supplied Atlas and DVP profiles upstream.")
        if legacy.get("recorded_atlas_input"):
            report["warnings"].append("The Step 31 Atlas inputs were synthetic mixtures.")
    with publish_run(output, protected, config["overwrite"]) as stage:
        confusion = importance = None
        if config["predict_only"]:
            model = deployment_model(config, embeddings, provenance, report)
        else:
            model, confusion, importance = fit_and_evaluate(stage, embeddings, lineage, upstream, legacy, config, report)
        predictions = dvp_predictions(model, embeddings.dvp, embeddings.features, report["evaluation_scope"])
        plaques_by_id = lineage.set_index("sample_id").plaque_id if lineage is not None and "plaque_id" in lineage else None
        predictions, plaques, report["dvp"] = dvp_summary(predictions, plaques_by_id)
        save_predictions(stage / "rf_dvp_predictions.tsv", predictions, embeddings.dvp)
        export_table(stage / "rf_dvp_plaque_summary.tsv", plaques)
        if not config["predict_only"]:
            save_model(stage, model, embeddings, provenance, report, effective, predictions[SCORES].to_numpy())
        if config["plots"]:
            from .rf_treatment_report import write_report
            write_report(stage / "rf_report.pdf", predictions, plaques, report, confusion, importance)
        report["artifacts"] = sorted(path.name for path in stage.iterdir())
        dump(stage / EVALUATION, report)
    return report


def announce_run(report, output):
    print(f"Step 50 scored {report['dvp_input_profiles']:,} DVP profiles across "
          f"{report['dvp']['plaques']:,} matched plaques ({report['evaluation_scope']}).")
    print(f"Artifacts written to {output}")


def run_after_step40(input_path, training_dir):
    parent = input_path.parent
    output = parent / "random_forest"
    suffix = 2
    while output.exists() or output.is_symlink() or output == input_path:
        output = parent / f"random_forest_{suffix}"
        suffix += 1
    config = {**DEFAULTS, "input": input_path, "output_dir": output,
              "validation": "exploratory", "allow_exploratory": True}
    try:
        report = run(config, step40=True, training_dir=training_dir)
    except IneligibleStep40Export as error:
        print(f"Step 50 skipped because {error}.")
    except (OSError, ValueError, RuntimeError) as error:
        raise ValueError(f"Step 50 failed after publishing the Step 40 embeddings and reports. {error}") from error
    else:
        announce_run(report, output)


def main():
    parser = parser_for_step()
    try:
        config, config_path = resolve_config(parser.parse_args())
        report = run(config, config_path)
    except (OSError, ValueError, RuntimeError) as error:
        parser.error(str(error))
    announce_run(report, config["output_dir"])
