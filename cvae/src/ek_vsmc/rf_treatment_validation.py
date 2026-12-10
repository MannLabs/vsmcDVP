"""Lineage and embedding provenance checks for downstream Atlas evaluation."""

from dataclasses import dataclass
from pathlib import Path
import re

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, log_loss
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

from .rank_preservation import group_weights
from .rf_treatment import (
    CLASSES, KEYS, SCORES, check_classes, check_ids, fit_rf, parse_plaques, probabilities,
    read_table, records_by_class, scored_rows,
)
from .treatment_data import connected_ids, contrastive_lineage, digest
from .treatment_embeddings import read_json

IDENTITIES = ("checkpoint_sha256", "preprocessing_sha256")
USAGE = ("encoder_fit_ids", "preprocessing_fit_ids", "model_selection_ids")
LINEAGE_FIELDS = ["biological_group_id", "parent_ids", "is_synthetic", "ancestor_id",
                  "lineage_id", "split_group_id", "split"]
SHA256 = re.compile(r"[0-9a-f]{64}")


@dataclass
class Fold:
    name: str
    train: np.ndarray
    evaluate: np.ndarray


def read_lineage(path, embeddings):
    """Adapt authoritative repository manifests and join the embedded samples by ID."""
    table = read_table(path)
    if "sample_id" not in table:
        raise ValueError(f"{path}: metadata requires sample_id")
    check_ids(table, path)
    profiles = pd.concat([embeddings.atlas[KEYS], embeddings.dvp[KEYS]], ignore_index=True).set_index("sample_id")
    present = table.sample_id.isin(profiles.index)
    missing = embeddings.atlas.loc[~embeddings.atlas.sample_id.isin(table.sample_id), "sample_id"]
    if len(missing):
        raise ValueError(f"{path}: metadata is missing Atlas IDs: {missing.head().tolist()}")
    profiles["proteome"] = profiles.proteome.astype("string")
    embedded = profiles.reindex(table.sample_id).reset_index(drop=True)
    for name in ("proteome", "treatment"):
        if name not in table:
            table[name] = ""
        table[name] = table[name].str.strip().str.lower()
        expected = embedded[name].astype("string")
        if (present & table[name].ne("") & table[name].ne(expected)).any():
            raise ValueError(f"{path}: metadata {name} disagrees with embedding labels or domains")
        table.loc[present, name] = expected[present]
    if (not table.proteome.isin(["0", "1"]).all()
            or not table.loc[table.proteome.eq("0"), "treatment"].isin([*CLASSES, "unknown"]).all()
            or not table.loc[table.proteome.eq("1"), "treatment"].eq("unknown").all()):
        raise ValueError(f"{path}: metadata-only IDs require explicit domain and canonical treatment")
    table["proteome"] = table.proteome.astype(int)
    if "biological_group" in table:
        if "biological_group_id" in table and not table.biological_group_id.eq(table.biological_group).all():
            raise ValueError(f"{path}: biological_group and biological_group_id disagree")
        table["biological_group_id"] = table.biological_group
    required = {"biological_group_id", "is_synthetic"}
    if not required <= set(table) or not {"parent_ids", "original_sample_id"}.intersection(table):
        raise ValueError(f"{path}: provide biological_group_id, is_synthetic and parent_ids "
                         "(or biological_group and original_sample_id for a single-parent lineage)")
    groups = table.biological_group_id
    if groups.str.strip().eq("").any() or groups.str.strip().ne(groups).any():
        raise ValueError(f"{path}: expected nonempty, exact biological group IDs")
    flags = table.is_synthetic.str.strip().str.lower()
    if not flags.isin(["0", "1", "true", "false"]).all():
        raise ValueError(f"{path}: use 0/1 or false/true for is_synthetic")
    table["is_synthetic"] = flags.isin(["1", "true"])
    if "original_sample_id" in table:
        parent = table.original_sample_id.where(table.is_synthetic, "")
        root = table.original_sample_id.where(~table.is_synthetic, "")
        for name, alias in (("parent_ids", parent), ("ancestor_id", root)):
            if name in table:
                if (table[name].ne("") & alias.ne("") & table[name].ne(alias)).any():
                    raise ValueError(f"{path}: {name} disagrees with original_sample_id")
                table[name] = table[name].where(table[name].ne(""), alias)
            else:
                table[name] = alias
    original = table.loc[~table.is_synthetic].set_index("sample_id")
    if original.parent_ids.ne("").any():
        raise ValueError(f"{path}: original profiles must have empty parent_ids")
    for row in table.loc[table.is_synthetic].itertuples():
        parents = row.parent_ids.split(";")
        if len(set(parents)) != len(parents) or not all(parent in original.index for parent in parents):
            raise ValueError(f"{path}: {row.sample_id} requires distinct original ancestor IDs in parent_ids")
        ancestors = original.loc[parents]
        if not ancestors.proteome.eq(row.proteome).all() or not ancestors.treatment.eq(row.treatment).all():
            raise ValueError(f"{path}: lineage for {row.sample_id} conflicts with domain or treatment")
    if "ancestor_id" not in table:
        table["ancestor_id"] = ""
    if "split" in table and not table.split.isin(["", "train", "validation", "test", "excluded"]).all():
        raise ValueError(f"{path}: split must be train, validation, test, excluded or empty")
    if "plaque_id" in table and table.plaque_id.str.strip().ne(table.plaque_id).any():
        raise ValueError(f"{path}: plaque IDs must not have surrounding whitespace")
    # Shared parent/replicate roots can connect rows assigned to different biological groups.
    table = contrastive_lineage(table)
    target = table.loc[table.proteome.eq(1)]
    if not target.empty:
        standard, repeat = parse_plaques(target.sample_id)
        parsed = standard.fillna(repeat)
        if "plaque_id" in target:
            parsed = target.plaque_id.where(target.plaque_id.ne(""), parsed)
        by_plaque = target.split_group_id.groupby(parsed)
        merged = connected_ids(groups.unique() for _, groups in by_plaque)
        table.loc[target.index, "split_group_id"] = target.split_group_id.map(lambda group: merged.get(group, group))
    return table


def file_sidecar(input_path):
    return input_path.with_name(f"{input_path.name}.provenance.json")


def read_provenance(input_path, explicit, embeddings, input_hash):
    native = file_sidecar(input_path)
    paths = list(dict.fromkeys(path for path in (native if native.exists() else None, explicit) if path))
    merged, files = {}, []
    for path in paths:
        value = read_json(path)
        if not isinstance(value, dict) or value.get("embedding_contract_version") != 1:
            raise ValueError(f"{path}: expected embedding_contract_version 1")
        if value.get("embedding_sha256") != input_hash or value.get("latent_columns") != embeddings.features:
            raise ValueError(f"{path}: embedding hash or latent schema mismatch")
        for field in (*IDENTITIES, "split_sha256", "metadata_sha256"):
            if value.get(field) is not None and (not isinstance(value[field], str) or not SHA256.fullmatch(value[field])):
                raise ValueError(f"{path}: invalid {field}")
        for field, item in value.items():
            if field in merged and merged[field] is not None and item is not None and merged[field] != item:
                raise ValueError(f"{path}: conflicting embedding provenance field {field}")
            if item is not None:
                merged[field] = item
        files.append({"path": str(path), "sha256": digest(path)})
    for field, value in embeddings.identity_columns.items():
        if field in merged and merged[field] != value:
            raise ValueError(f"Embedding row-level {field} disagrees with provenance")
    return {"files": files, "record": merged, "row_identities": embeddings.identity_columns,
            "unrecorded_identities": [key for key in IDENTITIES if not merged.get(key)],
            "latent_identity": "recorded" if all(merged.get(k) for k in IDENTITIES) else "unverified"}


def legacy_full_fit(input_path, embeddings, training_dir=None):
    """Recognize the legacy Step 40 export from its matching training embeddings and run summary."""
    directory = training_dir or input_path.parent
    summary = directory / "run_summary.json"
    reference = directory / "embeddings.tsv"
    if not summary.is_file() or not reference.is_file():
        return None
    run = read_json(summary)
    if (not isinstance(run, dict)
            or run.get("evaluation") != "Exploratory fit on all supplied profiles using upstream Step 31 standardization"
            or run.get("latent_dim") != len(embeddings.features)
            or run.get("profiles") != len(embeddings.atlas) + len(embeddings.dvp)):
        return None
    table = read_table(reference)
    profiles = pd.concat([embeddings.atlas, embeddings.dvp], ignore_index=True)
    if not set([*KEYS, *embeddings.features]) <= set(table) or len(table) != len(profiles):
        return None
    if set(table.sample_id) != set(profiles.sample_id) or not table.sample_id.is_unique:
        return None
    table = table.set_index("sample_id").loc[profiles.sample_id].reset_index()
    if (not table.proteome.eq(profiles.proteome.astype("string")).all()
            or not table.treatment.eq(profiles.treatment).all()
            or not np.allclose(table[embeddings.features].apply(pd.to_numeric, errors="coerce"),
                               profiles[embeddings.features], rtol=0, atol=1e-6)):
        return None
    info = {
        "evaluation": run["evaluation"],
        "run_summary": {"path": str(summary), "sha256": digest(summary)},
        "matching_training_embeddings": {"path": str(reference), "sha256": digest(reference)},
        "recorded_upstream_input_sha256": run.get("input_sha256"),
    }
    if isinstance(run.get("input"), str):
        source = Path(run["input"])
        if source.is_absolute() and source.is_file() and digest(source) == run.get("input_sha256"):
            info["verified_upstream_input_path"] = str(source)
            standard = Path(__file__).resolve().parents[2] / "data/interim/31_synthetic_atlas_dvp_zscored.tsv"
            if source.resolve() == standard:
                info["recorded_atlas_input"] = "Step 31 synthetic profiles generated by Step 30"
    return info


def upstream_use(provenance, lineage, metadata_hash):
    """Check a complete, explicitly supplied fit and selection audit against sample lineage."""
    record = provenance["record"]
    if metadata_hash is not None and record.get("metadata_sha256", metadata_hash) != metadata_hash:
        raise ValueError("Embedding provenance metadata_sha256 does not match --metadata")
    basis = record.get("audit_basis")
    if (lineage is None or provenance["latent_identity"] != "recorded"
            or not isinstance(basis, str) or not basis.strip()
            or not record.get("metadata_sha256") or not all(key in record for key in USAGE)):
        return None
    ids = set()
    for field in USAGE:
        values = record[field]
        if (not isinstance(values, list) or not all(isinstance(value, str) and value for value in values)
                or len(set(values)) != len(values)):
            raise ValueError(f"{field} in embedding provenance must list unique sample IDs")
        if missing := set(values) - set(lineage.sample_id):
            raise ValueError(f"{field} contains IDs missing from --metadata: {sorted(missing)[:5]}")
        if field == "encoder_fit_ids" and not values:
            raise ValueError("encoder_fit_ids must include the profiles used to fit the checkpoint, including external IDs")
        ids.update(values)
    return lineage.loc[lineage.sample_id.isin(ids)].copy()


def relate_atlas(atlas, lineage):
    if lineage is None:
        return atlas
    related = lineage.set_index("sample_id").loc[atlas.sample_id, [name for name in LINEAGE_FIELDS if name in lineage]]
    related.index = atlas.index
    return atlas.drop(columns=LINEAGE_FIELDS, errors="ignore").join(related)


def support(rows, *, grouped):
    result = {"profiles_per_class": records_by_class(rows, "treatment")}
    if grouped:
        result["independent_groups_per_class"] = {
            label: int(rows.loc[rows.treatment.eq(label), "split_group_id"].nunique()) for label in CLASSES
        }
        result["independent_groups"] = int(rows.split_group_id.nunique())
        result["synthetic_profiles"] = int(rows.is_synthetic.sum())
        result["original_profiles"] = int((~rows.is_synthetic).sum())
    return result


def group_split(atlas, lineage, folds, seed):
    if lineage is None:
        raise ValueError("Grouped validation requires --metadata with verified biological groups and ancestry. "
                         "Use --validation exploratory --allow-exploratory for descriptive prediction.")
    if "split" in atlas and atlas.split.ne("").any():
        if atlas.split.eq("").any():
            raise ValueError("A predefined split must assign every Atlas embedding a partition (or excluded)")
        # Check the whole manifest, including related originals absent from the embedding export.
        active = lineage.loc[lineage.proteome.eq(0) & lineage.split.isin(["train", "validation", "test"])]
        split_counts = active.groupby("split_group_id").split.nunique()
        if (split_counts > 1).any():
            raise ValueError("Predefined split leaks a related biological group or ancestor across partitions: "
                             f"{split_counts[split_counts > 1].index[:5].tolist()}")
        holdout = "test" if atlas.split.eq("test").any() else "validation"
        original_train = atlas.loc[atlas.split.eq("train") & ~atlas.is_synthetic]
        check_classes(original_train.treatment, "Predefined original Atlas training partition")
        planned = lineage.set_index("sample_id").split
        for sample in atlas.loc[atlas.split.eq("train") & atlas.is_synthetic].itertuples():
            if not planned.loc[sample.parent_ids.split(";")].eq("train").all():
                raise ValueError(f"Synthetic training profile {sample.sample_id} requires all parents in train")
        train = np.flatnonzero(atlas.split.eq("train"))
        test = np.flatnonzero(atlas.split.eq(holdout) & ~atlas.is_synthetic)
        check_classes(atlas.iloc[test].treatment, f"Predefined original Atlas {holdout} partition")
        return [Fold(holdout, train, test)], "fixed_holdout"
    originals = atlas.loc[~atlas.is_synthetic]
    counts = support(originals, grouped=True)["independent_groups_per_class"]
    for n in range(min(folds, min(counts.values())), 1, -1):
        # Try deterministic group assignments using only lineage and class support.
        for offset in range(16):
            split = StratifiedGroupKFold(n_splits=n, shuffle=True, random_state=(seed + offset) % 2**32)
            result = []
            for i, (fit, holdout) in enumerate(split.split(originals, originals.treatment, originals.split_group_id), 1):
                train = originals.iloc[fit]
                test = originals.iloc[holdout]
                if (set(train.treatment) != set(CLASSES) or set(test.treatment) != set(CLASSES)
                        or set(train.split_group_id) & set(test.split_group_id)):
                    break
                eligible = atlas.split_group_id.isin(train.split_group_id)
                result.append(Fold(f"fold_{i}", np.flatnonzero(eligible), test.index.to_numpy()))
            if len(result) == n:
                return result, "grouped_oof"
    raise ValueError("No class-complete grouped split is feasible. Provide independent original Atlas "
                     f"groups for every treatment or a verified fixed holdout. Original groups per class: {counts}")


def validation_plan(atlas, lineage, upstream, config, *, legacy=None):
    mode = config["validation"]
    if mode == "grouped":
        folds, kind = group_split(atlas, lineage, config["folds"], config["random_state"])
        if legacy:
            reason = "The matching legacy Step 40 run fitted the representation on all supplied Atlas and DVP profiles."
        elif upstream is None:
            reason = ("Missing a complete embedding provenance audit covering checkpoint, preprocessing, "
                      "representation fit and model selection IDs. See docs/rf_treatment.md.")
        else:
            exposed_groups = set(upstream.loc[upstream.proteome.eq(0), "split_group_id"])
            overlap = exposed_groups.intersection(
                group for fold in folds for group in atlas.iloc[fold.evaluate].split_group_id
            )
            reason = f"Upstream fitting or selection used held-out Atlas related groups: {sorted(overlap)[:5]}" if overlap else None
        if reason and not config["allow_exploratory"]:
            raise ValueError(reason)
        scope = "rf_only_exploratory" if reason else "independent_atlas_holdout" if kind == "fixed_holdout" else "independent_atlas_grouped_cv"
        return folds, kind, scope, reason
    folds = []
    n = config["exploratory_row_cv_folds"]
    if n:
        if n > min(records_by_class(atlas, "treatment").values()):
            raise ValueError("Exploratory row CV needs at least one profile per treatment per fold")
        split = StratifiedKFold(n_splits=n, shuffle=True, random_state=config["random_state"])
        folds = [Fold(f"fold_{i}", train, test) for i, (train, test) in
                 enumerate(split.split(atlas, atlas.treatment), 1)]
    reason = ("Biological independence and upstream holdout were not established in this mode."
              if mode == "exploratory" else "No Atlas validation was performed.")
    return folds, "exploratory_row_cv" if folds else "none", "exploratory", reason


def atlas_metrics(predictions, groups=None):
    observed = predictions.treatment
    predicted = predictions.rf_predicted_treatment
    probability = predictions[SCORES].to_numpy()
    counts = confusion_matrix(observed, predicted, labels=CLASSES)
    normalized = counts / counts.sum(axis=1, keepdims=True)

    def scores(weight=None):
        matrix = confusion_matrix(observed, predicted, labels=CLASSES, sample_weight=weight)
        return {
            "macro_f1": f1_score(observed, predicted, labels=CLASSES, average="macro",
                                 sample_weight=weight, zero_division=0),
            "balanced_accuracy": float(np.mean(matrix.diagonal() / matrix.sum(axis=1))),
            "accuracy": accuracy_score(observed, predicted, sample_weight=weight),
            "log_loss": log_loss(observed, probability, labels=CLASSES, sample_weight=weight),
        }

    per_class = classification_report(observed, predicted, labels=CLASSES, output_dict=True, zero_division=0)
    metrics = {**scores(), "per_class": {label: per_class[label] for label in CLASSES}}
    if groups is not None:
        metrics["group_balanced"] = {**scores(group_weights(groups)), "independent_groups": int(groups.nunique())}
    return metrics, counts, normalized


def evaluate(atlas, features, parameters, folds, scope, *, grouped):
    predictions, memberships, results = [], [], []
    for fold in folds:
        train, test = atlas.iloc[fold.train], atlas.iloc[fold.evaluate]
        model = fit_rf(train, features, parameters)
        scores = scored_rows(test, probabilities(model, test, features), scope, features=features)
        scores.insert(0, "fold", fold.name)
        scores.index = test.index
        if grouped:
            for name in LINEAGE_FIELDS:
                if name in test:
                    scores[name] = test[name]
        predictions.append(scores)
        for part, rows in (("train", train), ("evaluation", test)):
            columns = [*KEYS, *(name for name in LINEAGE_FIELDS if grouped and name in rows)]
            memberships.append(rows[columns].assign(fold=fold.name, partition=part))
        metrics, _, _ = atlas_metrics(scores, test.split_group_id if grouped else None)
        results.append({"fold": fold.name, "train": support(train, grouped=grouped),
                        "evaluation": support(test, grouped=grouped), "metrics": metrics})
    pooled = pd.concat(predictions).sort_index()
    if not pooled.sample_id.is_unique:
        raise ValueError("An Atlas sample was evaluated more than once")
    groups = atlas.loc[pooled.index, "split_group_id"] if grouped else None
    metrics, counts, normalized = atlas_metrics(pooled, groups)
    return pooled, pd.concat(memberships, ignore_index=True), results, metrics, counts, normalized


def dvp_representation_scope(dvp, lineage, upstream):
    if upstream is None or lineage is None:
        return "upstream_dvp_independence_unverified"
    target = lineage.loc[lineage.proteome.eq(1)]
    groups = set(target.loc[target.sample_id.isin(dvp.sample_id), "split_group_id"])
    if groups.intersection(upstream.loc[upstream.proteome.eq(1), "split_group_id"]):
        return "transductive_upstream_dvp"
    if not dvp.sample_id.isin(target.sample_id).all():
        return "upstream_dvp_independence_unverified"
    return "dvp_groups_excluded_from_documented_upstream_fitting_and_selection"
