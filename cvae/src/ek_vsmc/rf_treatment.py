"""Five-class Random Forest on the posterior means from one frozen encoder."""

import csv
from dataclasses import dataclass
import re

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from .cvae_inputs import DVP_SAMPLE, TREATMENT_VOCABULARY

CLASSES = TREATMENT_VOCABULARY
KEYS = ["sample_id", "proteome", "treatment"]
LATENT = re.compile(r"z_([1-9][0-9]*)")
PLAQUE = r"^(EK[0-9]+)_Niche[0-9]+$"
SCORES = [f"rf_p_{label}" for label in CLASSES]
CONFIDENCE = ["rf_max_probability", "rf_probability_margin", "rf_normalized_entropy"]
PREDICTION_COLUMNS = ["rf_predicted_treatment", *SCORES, *CONFIDENCE, "rf_evaluation_scope"]
DEFAULT_FOREST = {
    "random_state": 42, "n_estimators": 500, "criterion": "gini", "max_depth": 8,
    "min_samples_split": 10, "min_samples_leaf": 5, "max_features": "sqrt",
    "bootstrap": True, "class_weight": None, "n_jobs": -1,
}


@dataclass
class Embeddings:
    atlas: pd.DataFrame
    dvp: pd.DataFrame
    features: list[str]
    label_changes: dict
    duplicate_vectors: dict
    identity_columns: dict


def read_table(path):
    """Check widths before interpreting any data, including quoted fields."""
    with path.open(newline="", encoding="utf-8-sig") as source:
        reader = csv.reader(source, delimiter="\t", strict=True)
        try:
            header = next(reader, [])
            if not header or not all(name.strip() for name in header) or len(set(header)) != len(header):
                raise ValueError(f"{path}: missing, empty or duplicate TSV headers")
            rows = []
            for row in reader:
                if len(row) != len(header):
                    raise ValueError(f"{path}: invalid TSV width at line {reader.line_num}; "
                                     f"expected {len(header)}, found {len(row)}")
                rows.append(row)
        except csv.Error as error:
            raise ValueError(f"{path}: malformed TSV at line {reader.line_num}: {error}") from error
    return pd.DataFrame(rows, columns=header, dtype="string")


def check_ids(table, path):
    ids = table.sample_id
    if (ids.str.strip().eq("").any() or ids.str.strip().ne(ids).any()
            or ids.str.contains(r"[\r\n\t]").any()):
        raise ValueError(f"{path}: sample_id must be nonempty and contain no surrounding whitespace or TSV delimiters")
    if ids.duplicated().any():
        raise ValueError(f"{path}: duplicate sample IDs: {ids[ids.duplicated()].unique()[:5].tolist()}")


def check_classes(labels, context):
    observed = set(labels)
    if observed != set(CLASSES):
        raise ValueError(f"{context}: expected all five Atlas treatments; "
                         f"missing {sorted(set(CLASSES) - observed)}, unexpected {sorted(observed - set(CLASSES))}")


def spare_column(columns, name):
    while name in columns:
        name = f"input__{name}"
    return name


def load_embeddings(path, *, predict_only=False):
    return validate_embeddings(read_table(path), path, predict_only=predict_only)


def validate_embeddings(frame, path, *, predict_only=False):
    if missing := set(KEYS) - set(frame):
        raise ValueError(f"{path}: missing columns {sorted(missing)}")
    if frame.empty:
        raise ValueError(f"{path}: embedding table is empty")
    check_ids(frame, path)
    if not frame.proteome.isin(["0", "1"]).all():
        raise ValueError(f"{path}: proteome must be 0 (Atlas) or 1 (DVP)")
    frame["proteome"] = frame.proteome.astype(int)
    ordered = sorted((int(match[1]), name) for name in frame if (match := LATENT.fullmatch(name)))
    if not ordered or [i for i, _ in ordered] != list(range(1, len(ordered) + 1)):
        raise ValueError(f"{path}: expected contiguous latent columns z_1 ... z_L")
    features = [name for _, name in ordered]
    values = frame[features].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
    with np.errstate(over="ignore", invalid="ignore"):
        invalid = ~np.isfinite(values.astype(np.float32))
    if invalid.any():
        i, j = np.argwhere(invalid)[0]
        raise ValueError(f"{path}: missing, non-numeric or nonfinite latent value in {features[j]} "
                         f"for {frame.sample_id.iloc[i]!r} (values must be finite at forest precision)")
    frame[features] = values
    original = frame.treatment
    frame["treatment"] = original.str.strip().str.lower()
    changed = frame.treatment.ne(original)
    if changed.any():
        frame[spare_column(frame.columns, "input__treatment")] = original
    atlas = frame.loc[frame.proteome.eq(0)].reset_index(drop=True)
    dvp = frame.loc[frame.proteome.eq(1)].reset_index(drop=True)
    if dvp.empty or (not predict_only and atlas.empty):
        raise ValueError(f"{path}: expected DVP profiles and, for fitting, Atlas profiles")
    if not dvp.treatment.eq("unknown").all():
        raise ValueError(f"{path}: DVP treatment must be unknown")
    if not atlas.empty:
        check_classes(atlas.treatment, str(path))
    changes = {name: int(changed[frame.proteome.eq(code)].sum()) for code, name in enumerate(("atlas", "dvp"))}
    duplicates = {name: int(rows.duplicated(features).sum()) for name, rows in
                  (("all", frame), ("atlas", atlas), ("dvp", dvp))}
    identities = {}
    for field in ("checkpoint_sha256", "preprocessing_sha256"):
        if field in frame:
            values = frame[field].unique().tolist()
            if values != [""]:
                if len(values) != 1 or not re.fullmatch(r"[0-9a-f]{64}", values[0]):
                    raise ValueError(f"{path}: inconsistent or invalid row-level {field}; use one latent space")
                identities[field] = values[0]
    return Embeddings(atlas, dvp, features, changes, duplicates, identities)


def fit_rf(atlas, features, parameters):
    if not atlas.proteome.eq(0).all():
        raise ValueError("Forest fitting requires Atlas profiles only")
    check_classes(atlas.treatment, "Forest training rows")
    forest = RandomForestClassifier(**parameters)
    return forest.fit(atlas[features], atlas.treatment)


def check_model(model, features):
    if (not isinstance(model, RandomForestClassifier)
            or list(getattr(model, "feature_names_in_", [])) != list(features)):
        raise ValueError("Fitted forest feature schema mismatch")
    check_classes(model.classes_, "Fitted forest vocabulary")


def probabilities(model, rows, features):
    check_model(model, features)
    # Parallel tree fitting is reproducible with a fixed seed. Stable summation
    # order also makes close scores and ties reproducible during prediction.
    with joblib.parallel_config(backend="sequential"):
        raw = model.predict_proba(rows[features])
    columns = [list(model.classes_).index(label) for label in CLASSES]
    return raw[:, columns]


def scored_rows(rows, p, scope, *, features=()):
    if (p.shape != (len(rows), len(CLASSES)) or not np.isfinite(p).all()
            or (p < 0).any() or not np.allclose(p.sum(axis=1), 1.0, rtol=0, atol=1e-8)):
        raise ValueError("Invalid Random Forest class probabilities")
    metadata = rows.drop(columns=list(features)).reset_index(drop=True)
    result = metadata[KEYS].copy()
    top = p.argmax(axis=1)
    result["rf_predicted_treatment"] = np.asarray(CLASSES)[top]
    result[SCORES] = p
    result["rf_max_probability"] = p[np.arange(len(p)), top]
    result["rf_probability_margin"] = result.rf_max_probability - np.partition(p, -2, axis=1)[:, -2]
    entropy = -(p * np.log(np.clip(p, np.finfo(float).tiny, 1))).sum(axis=1) / np.log(len(CLASSES))
    result["rf_normalized_entropy"] = np.clip(entropy, 0, 1)
    result["rf_evaluation_scope"] = scope
    for name in metadata.columns.drop(KEYS):
        result[spare_column([*result, "fold"], name)] = metadata[name]
    return result


def dvp_predictions(model, dvp, features, scope):
    if not dvp.proteome.eq(1).all() or not dvp.treatment.eq("unknown").all():
        raise ValueError("Expected unlabeled DVP prediction rows")
    return scored_rows(dvp, probabilities(model, dvp, features), scope, features=features)


def records_by_class(frame, column):
    counts = frame[column].value_counts()
    return {label: int(counts.get(label, 0)) for label in CLASSES}


def parse_plaques(sample_ids):
    standard = sample_ids.str.extract(PLAQUE, expand=False)
    repeat = sample_ids.str.extract(DVP_SAMPLE, expand=False).where(sample_ids.str.contains("_repeat_"))
    return standard, repeat


def dvp_summary(predictions, authoritative_plaque):
    """Keep unmatched IDs in predictions and report their effect on plaque summaries."""
    predictions = predictions.copy()
    if "plaque_id" in predictions:
        name = spare_column(predictions.columns, "plaque_id")
        predictions = predictions.rename(columns={"plaque_id": name})
    standard, repeat = parse_plaques(predictions.sample_id)
    parsed = standard.fillna(repeat).fillna("")
    verified = pd.Series("", index=predictions.index, dtype="string")
    if authoritative_plaque is None:
        basis = "sample_id_regex_with_repository_repeat_pattern"
    else:
        verified = predictions.sample_id.map(authoritative_plaque).fillna("")
        basis = "metadata_with_sample_id_patterns_as_fallback"
    predictions["plaque_id"] = verified.where(verified.ne(""), parsed).astype("string")
    repeat_ids = predictions.loc[verified.eq("") & standard.isna() & repeat.notna(), "sample_id"].tolist()
    unmatched = predictions.loc[predictions.plaque_id.eq(""), "sample_id"].tolist()
    rows = []
    for plaque, profiles in predictions.loc[predictions.plaque_id.ne("")].groupby("plaque_id"):
        counts = records_by_class(profiles, "rf_predicted_treatment")
        rows.append({
            "plaque_id": plaque, "niches": len(profiles),
            **{f"count_{label}": counts[label] for label in CLASSES},
            **{f"fraction_{label}": counts[label] / len(profiles) for label in CLASSES},
            **{f"mean_{score}": profiles[score].mean() for score in SCORES},
            **{f"median_{column}": profiles[column].median() for column in CONFIDENCE},
        })
    columns = ["plaque_id", "niches", *(f"count_{c}" for c in CLASSES), *(f"fraction_{c}" for c in CLASSES),
               *(f"mean_{c}" for c in SCORES), *(f"median_{c}" for c in CONFIDENCE)]
    plaques = pd.DataFrame(rows, columns=columns)
    counts = records_by_class(predictions, "rf_predicted_treatment")
    summary = {
        "profiles": len(predictions), "predicted_class_counts": counts,
        "niche_weighted_class_fractions": {label: counts[label] / len(predictions) for label in CLASSES},
        "plaque_weighted_class_fractions_among_matched": {
            label: float(plaques[f"fraction_{label}"].mean()) for label in CLASSES} if rows else None,
        "score_distributions": predictions[CONFIDENCE].describe(
            percentiles=[0.05, 0.25, 0.5, 0.75, 0.95]).to_dict(),
        "plaques": len(plaques), "plaque_id_basis": basis, "sample_ids_matched_by_repeat_pattern": repeat_ids,
        "profiles_with_plaque": len(predictions) - len(unmatched), "unmatched_sample_ids": unmatched,
    }
    # Standard deviation is undefined for a single profile.
    for stats in summary["score_distributions"].values():
        if not np.isfinite(stats["std"]):
            stats["std"] = None
    if int(plaques.niches.sum()) + len(unmatched) != len(predictions):
        raise ValueError("Plaque summaries do not reconcile with the DVP predictions")
    return predictions, plaques, summary
