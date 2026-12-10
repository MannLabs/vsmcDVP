"""Explicit provenance, group assignment and train-fitted scaling for Step 31."""

from contextlib import contextmanager
from dataclasses import dataclass
from hashlib import file_digest, sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import lil_matrix

from .cvae_inputs import (
    PROFILE_KEYS, TREATMENT_CODES, TREATMENT_VOCABULARY, UNKNOWN_TREATMENT,
    normalize_treatments, read_profile_table, read_tsv, validate_treatments,
)
from .treatment_config import SUPCON_MODELS


KEYS = PROFILE_KEYS
SPLITS = ("train", "validation", "test")
MANIFEST_FIELDS = ["treatment", "biological_group_id", "parent_ids", "is_synthetic"]
SCALE = "train_original_observed_zscore_v1"


@dataclass
class TreatmentData:
    metadata: pd.DataFrame
    proteins: list
    values: np.ndarray
    raw_values: np.ndarray
    observed: np.ndarray
    vocabulary: list
    preprocessing: dict
    audit: dict


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def dump(path, values):
    path.write_text(json.dumps(values, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def export_table(path, rows):
    pd.DataFrame(rows).to_csv(path, sep="\t", index=False)


@contextmanager
def staged_output(output):
    """Publish a complete run to a fresh directory, or discard the partial run."""
    if output.exists():
        raise ValueError(f"Choose a new output directory: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        stage = Path(temp) / "run"
        stage.mkdir()
        yield stage
        if output.exists():
            raise ValueError(f"Output directory was created during the run: {output}")
        stage.rename(output)


def read_abundances(path, proteins=None, mask_path=None, *, vocabulary=TREATMENT_VOCABULARY):
    metadata, frame = read_profile_table(path, vocabulary=vocabulary)
    panel = frame.columns.tolist()
    if proteins is not None and set(panel) != set(proteins):
        raise ValueError(f"{path}: protein panel mismatch")
    proteins = panel if proteins is None else list(proteins)
    if mask_path:
        mask = read_tsv(mask_path, KEYS).astype(str)
        if (not isinstance(mask.index, pd.RangeIndex) or not mask.sample_id.is_unique
                or set(mask.sample_id) != set(metadata.sample_id) or set(mask.columns[2:]) != set(panel)):
            raise ValueError("Observation mask must match all sample IDs and proteins")
        mask = mask.set_index("sample_id").loc[metadata.sample_id]
        if not np.array_equal(mask.proteome, metadata.proteome.astype(str)) or not mask[proteins].isin(["0", "1"]).all().all():
            raise ValueError("Observation mask requires matching domain codes and binary 0/1 entries")
        observed = mask[proteins].eq("1").to_numpy()
    else:
        observed = np.ones((len(frame), len(proteins)), dtype=bool)
    values = frame[proteins].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
    invalid = observed & ~np.isfinite(values)
    if invalid.any():
        i, j = np.argwhere(invalid)[0]
        raise ValueError(f"{path}: nonfinite observed value for {metadata.sample_id.iloc[i]!r}, {proteins[j]!r}")
    if not observed.any(axis=1).all():
        raise ValueError("Every profile must have at least one observed protein")
    return metadata, proteins, values, observed


def read_manifest(path, metadata, mapping, *, five_class=False, allow_controls=False, unique_originals=False):
    inline = "treatment" in metadata
    fields = MANIFEST_FIELDS[1:] if inline else MANIFEST_FIELDS
    if path is None:
        if not inline or not unique_originals:
            raise ValueError("Supply the group and lineage manifest, or declare that each inline sample is an independent original")
        table = metadata[KEYS].astype(str).assign(
            biological_group_id=metadata.sample_id, parent_ids="", is_synthetic="0")
    else:
        table = read_tsv(path, KEYS, string_columns=(*MANIFEST_FIELDS, "ancestor_id")).astype(str)
    if (not set(fields).issubset(table) or not isinstance(table.index, pd.RangeIndex)
            or not table.sample_id.is_unique or set(table.sample_id) != set(metadata.sample_id)):
        raise ValueError("Manifest requires one row per abundance sample and all provenance fields")
    table = table.set_index("sample_id").loc[metadata.sample_id].reset_index()
    if not np.array_equal(table.proteome, metadata.proteome.astype(str)):
        raise ValueError("Manifest and abundance domain codes disagree")
    table["proteome"] = metadata.proteome
    groups = table.biological_group_id
    if (not table.is_synthetic.isin(["0", "1"]).all() or groups.str.strip().eq("").any()
            or groups.str.strip().ne(groups).any()):
        raise ValueError("Manifest requires explicit is_synthetic=0/1 and nonempty biological_group_id")
    table["is_synthetic"] = table.is_synthetic.eq("1")
    atlas = table.proteome.eq(0)
    if five_class:
        if "treatment" in table:
            labels = normalize_treatments(table.treatment)
            table["treatment"] = labels.replace(mapping)
            validate_treatments(table, TREATMENT_VOCABULARY)
            if inline and table.treatment.ne(metadata.treatment).any():
                raise ValueError("Manifest and inline treatment labels disagree")
        else:
            table["treatment"] = metadata.treatment
        if not allow_controls and (atlas & table.treatment.eq("unknown")).any():
            raise ValueError("Every Atlas treatment-response row needs a known label. "
                             "Explicitly enable unlabeled Atlas controls to retain verified untreated controls.")
    else:
        if table.loc[~atlas, "treatment"].str.strip().ne("").any():
            raise ValueError("DVP treatment labels must be empty")
        if not table.loc[atlas, "treatment"].isin(mapping).all():
            raise ValueError("Every Atlas row needs a verified treatment in the declared treatment_mapping")
        table["treatment"] = table.treatment.map(mapping).fillna("")
    originals = table.loc[~table.is_synthetic].set_index("sample_id")
    parent_groups = {}
    for row in table.itertuples():
        if not row.is_synthetic:
            if row.parent_ids:
                raise ValueError(f"{row.sample_id}: original rows must have empty parent_ids")
            continue
        parents = row.parent_ids.split(";")
        if len(set(parents)) != len(parents) or not all(parent in originals.index for parent in parents):
            raise ValueError(f"{row.sample_id}: list distinct original ancestor IDs in parent_ids")
        ancestors = originals.loc[parents]
        groups = sorted(ancestors.biological_group_id.unique())
        if (not ancestors.proteome.eq(row.proteome).all()
                or not ancestors.treatment.eq(row.treatment).all()
                or row.biological_group_id not in groups):
            raise ValueError(f"{row.sample_id}: lineage conflicts with domain, treatment or biological group")
        parent_groups[row.sample_id] = groups
    return table, parent_groups


def connected_ids(memberships):
    """Use a stable representative for each connected component of string identifiers."""
    roots = {}

    def root(key):
        roots.setdefault(key, key)
        while roots[key] != key:
            roots[key] = roots[roots[key]]
            key = roots[key]
        return key

    for members in memberships:
        first, *rest = members
        result = root(first)
        for member in rest:
            a, b = sorted((result, root(member)))
            roots[b] = result = a
    return {key: root(key) for key in roots}


def contrastive_lineage(table):
    """Connect all original ancestors, and biological groups linked by their descendants."""
    table = table.copy()
    original = table.loc[~table.is_synthetic]
    original_lineage = original.sample_id
    if "ancestor_id" in table:
        if table.loc[table.is_synthetic, "ancestor_id"].ne("").any():
            raise ValueError("Synthetic rows must specify ancestry with parent_ids")
        # Optional technical-replicate roots name an original row of the same treatment and domain.
        original_lineage = original.ancestor_id.where(original.ancestor_id.ne(""), original.sample_id)
        by_sample = original.set_index("sample_id")
        roots_by_sample = pd.Series(original_lineage.to_numpy(), index=by_sample.index)
        if (not original_lineage.isin(by_sample.index).all()
                or not np.array_equal(by_sample.loc[original_lineage, "proteome"], original.proteome)
                or not np.array_equal(by_sample.loc[original_lineage, "treatment"], original.treatment)
                or not np.array_equal(roots_by_sample.loc[original_lineage], original_lineage)):
            raise ValueError("ancestor_id must identify an original lineage root of the same domain and treatment")
    lineage_by_sample = dict(zip(original.sample_id, original_lineage, strict=True))
    memberships = [
        row.parent_ids.split(";") if row.is_synthetic else [row.sample_id, lineage_by_sample[row.sample_id]]
        for row in table.itertuples()
    ]
    lineage = connected_ids(memberships)
    table["lineage_id"] = [lineage[members[0]] for members in memberships]
    split_groups = {}
    for domain, profiles in table.groupby("proteome"):
        split_groups[domain] = connected_ids(group.biological_group_id.unique()
                                             for _, group in profiles.groupby("lineage_id"))
    table["split_group_id"] = [split_groups[row.proteome][row.biological_group_id] for row in table.itertuples()]
    return table


def atlas_assignment(originals, rng, unknown_validation, unknown_test, required_classes=None, *, prefer_pairs=False):
    classes = set(originals.treatment) - {"unknown"} if required_classes else set(originals.treatment)
    unknown = unknown_validation | unknown_test
    if not unknown <= classes or unknown_validation & unknown_test:
        raise ValueError("Open-set development and test treatments must be distinct labels in the manifest")
    known = list(required_classes) if required_classes else sorted(classes - unknown)
    if set(known) - classes:
        raise ValueError(f"Missing original Atlas treatment classes: {sorted(set(known) - classes)}")
    if len(known) < 2:
        raise ValueError("Treatment classification requires at least two known Atlas classes")
    groups = sorted(originals.biological_group_id.unique())
    group_index = {group: i for i, group in enumerate(groups)}
    supports = {name: np.array([group_index[group] for group in
                               sorted(originals.loc[originals.treatment.eq(name), "biological_group_id"].unique())])
                for name in classes}
    requirements = [(name, i) for name in known for i in range(3)]
    requirements.extend((name, i) for i, labels in ((1, unknown_validation), (2, unknown_test))
                        for name in sorted(labels))
    insufficient = {name: len(supports[name]) for name in known if len(supports[name]) < 3}
    if insufficient:
        raise ValueError(f"Closed-set Atlas needs at least three independent groups per known class: {insufficient}")
    n_groups = len(groups)

    def assign(minimum, count):
        for _ in range(512):
            order = rng.permutation(n_groups)
            assignments = np.zeros(n_groups, dtype=int)
            assignments[order[:count]] = 1
            assignments[order[count:2 * count]] = 2
            if all((assignments[supports[name]] == split).sum() >= size
                   for (name, split), size in zip(requirements, minimum, strict=True)):
                return assignments
        # Exact feasibility fallback for overlapping or rare treatment/group combinations.
        matrix = lil_matrix((n_groups + len(requirements), 3 * n_groups))
        for i in range(n_groups):
            matrix[i, 3 * i:3 * i + 3] = 1
        for i, (name, split) in enumerate(requirements, n_groups):
            matrix[i, supports[name] * 3 + split] = 1
        result = milp(rng.random(3 * n_groups), integrality=np.ones(3 * n_groups),
                      bounds=Bounds(0, 1),
                      constraints=LinearConstraint(matrix.tocsr(), np.r_[np.ones(n_groups), minimum],
                                                   np.r_[np.ones(n_groups), np.full(len(requirements), np.inf)]))
        if result.success:
            return result.x.reshape(-1, 3).argmax(axis=1)

    count = max(1, round(0.2 * n_groups))
    assignments = None
    if prefer_pairs:
        preferred = [2 if name in known and len(supports[name]) >= (4 if split == 0 else 6) else 1
                     for name, split in requirements]
        if max(preferred) > 1:
            heldout_pairs = any(size == 2 and split != 0
                                for (_, split), size in zip(requirements, preferred, strict=True))
            assignments = assign(preferred, max(count, 2) if heldout_pairs else count)
            if assignments is None and heldout_pairs:
                train_preferred = [size if split == 0 else 1
                                   for (_, split), size in zip(requirements, preferred, strict=True)]
                assignments = assign(train_preferred, count)
    if assignments is None:
        assignments = assign(np.ones(len(requirements)), count)
    if assignments is None:
        raise ValueError("Could not assign whole Atlas groups with the required class coverage. "
                         "Check crossed groups, unknown-class requirements and independent unit counts.")
    return dict(zip(groups, np.asarray(SPLITS)[assignments], strict=True)), known


def dvp_assignment(originals, rng, dvp_holdout):
    plaques = rng.permutation(sorted(originals.biological_group_id.unique()))
    if dvp_holdout < 1 or len(plaques) <= 2 * dvp_holdout:
        raise ValueError(f"DVP needs at least {2 * dvp_holdout + 1} independent plaques. "
                         "Set dvp_holdout to a feasible positive count.")
    return {group: SPLITS[1 if i < dvp_holdout else 2 if i < 2 * dvp_holdout else 0]
            for i, group in enumerate(plaques)}


def exploratory_atlas_split(table, seed, dvp_holdout, *, required_classes=None):
    """Split original Atlas rows within each treatment and keep DVP plaques intact."""
    rng = np.random.default_rng(seed)
    atlas = table.proteome.eq(0)
    original = ~table.is_synthetic
    target_groups = dvp_assignment(table.loc[~atlas & original], rng, dvp_holdout)
    table = table.copy()
    table["split"] = table.biological_group_id.map(target_groups).where(~atlas, "train")
    classes = []
    for treatment, rows in table.loc[atlas & original].groupby("treatment", sort=True):
        if required_classes and treatment == "unknown":
            continue
        if len(rows) < 3:
            raise ValueError(f"{treatment}: randomized Atlas splits require at least three original profiles")
        classes.append(treatment)
        count = max(1, round(0.2 * len(rows)))
        order = rng.permutation(rows.sort_values("sample_id").index.to_numpy())
        table.loc[order[:count], "split"] = "validation"
        table.loc[order[count:2 * count], "split"] = "test"
    if len(classes) < 2:
        raise ValueError("Treatment classification requires at least two Atlas classes")
    table.loc[~original, "split"] = "excluded"
    table["exclusion_reason"] = np.where(original, "", "synthetic_excluded_in_exploratory_split")
    return require_treatment_coverage(table, list(required_classes) if required_classes else classes)


def require_treatment_coverage(table, required_classes):
    atlas = table.proteome.eq(0)
    original = ~table.is_synthetic
    vocabulary = list(required_classes)
    for split in SPLITS:
        covered = set(table.loc[atlas & original & table.split.eq(split), "treatment"])
        if set(vocabulary) - covered:
            raise ValueError(f"{split} is missing required Atlas training classes")
    codes = TREATMENT_CODES if tuple(vocabulary) == TREATMENT_VOCABULARY else {
        name: i for i, name in enumerate(vocabulary)}
    table["treatment_index"] = table.treatment.map(codes).fillna(UNKNOWN_TREATMENT).astype(np.int64)
    return table, vocabulary


def split_manifest(table, parent_groups, seed, dvp_holdout, *, unknown_validation=(), unknown_test=(),
                   required_classes=None, strict_lineage=False):
    rng = np.random.default_rng(seed)
    atlas = table.proteome.eq(0)
    original = ~table.is_synthetic
    uv, ut = set(unknown_validation), set(unknown_test)
    groups = "split_group_id" if strict_lineage else "biological_group_id"
    units = table.assign(biological_group_id=table[groups])
    atlas_groups, required_classes = atlas_assignment(
        units.loc[atlas & original], rng, uv, ut, required_classes, prefer_pairs=strict_lineage)
    dvp_groups = dvp_assignment(units.loc[~atlas & original], rng, dvp_holdout)
    table = table.copy()
    table["split"] = table[groups].map(atlas_groups).where(atlas, table[groups].map(dvp_groups))
    if strict_lineage:
        table["assigned_split"] = table["split"]
    excluded_unknown = ((table.treatment.isin(uv) & table.split.ne("validation"))
                        | (table.treatment.isin(ut) & table.split.ne("test")))
    table["exclusion_reason"] = np.where(excluded_unknown, "unknown_class_outside_designated_split", "")
    for i, row in table.loc[table.is_synthetic].iterrows():
        if strict_lineage:
            splits = {row.split}
        else:
            assignments = atlas_groups if row.proteome == 0 else dvp_groups
            splits = {assignments[group] for group in parent_groups[row.sample_id]}
        if splits != {"train"}:
            table.at[i, "exclusion_reason"] = ("cross_split_ancestry" if len(splits) > 1
                                                else "synthetic_holdout")
    table.loc[table.exclusion_reason.ne(""), "split"] = "excluded"
    return require_treatment_coverage(table, required_classes)


def fit_preprocessing(values, observed, fit):
    training = np.where(observed[fit], values[fit], np.nan)
    if np.isnan(training).all(axis=0).any():
        raise ValueError("Each protein must be observed in at least one original training profile")
    center = np.nanmean(training, axis=0)
    scale = np.nanstd(training, axis=0)
    scale[scale == 0] = 1
    return {"version": SCALE, "center": center.tolist(), "scale": scale.tolist()}


def transform(values, observed, preprocessing):
    if preprocessing["version"] != SCALE:
        raise ValueError("Unsupported treatment preprocessing contract")
    with np.errstate(over="ignore", invalid="ignore"):
        result = np.where(observed, (values - preprocessing["center"]) / preprocessing["scale"], 0).astype(np.float32)
    if not np.isfinite(result).all():
        raise ValueError("Preprocessing produced nonfinite values")
    return result


def prepare_data(path, manifest, mask, config, seed, *, exploratory_atlas_split_enabled=False):
    if path.name in {"31_synthetic_atlas_dvp_zscored.tsv", "31_original_atlas_zscored.tsv"}:
        raise ValueError(f"{path}: archived Step 31 z-scores were fitted before holdout. Supply independent-scale inputs.")
    strict_lineage = bool(SUPCON_MODELS.intersection(config["models"]))
    if strict_lineage and (manifest is None or exploratory_atlas_split_enabled):
        raise ValueError("SupCon requires a verified group and lineage --metadata manifest and independent splits")
    provenance = config["input_contract"]
    required = ("abundance_scale", "panel_basis", "atlas_group_basis", "dvp_group_basis",
                "treatment_definition", "upstream_preprocessing")
    problems = []
    if not exploratory_atlas_split_enabled and provenance.get("heldout_independent") is not True:
        problems.append("heldout_independent is unverified. Confirm that upstream transformations were fitted "
                        "without holdout data, or supply inputs prepared independently of the holdout")
    missing = [key for key in required if not isinstance(provenance.get(key), str) or not provenance[key].strip()]
    if missing:
        detail = f"missing required input_contract fields {', '.join(missing)}"
        if "atlas_group_basis" in missing:
            detail += ". Document the verified Atlas experimental units and enter their IDs in the manifest"
        problems.append(detail)
    if problems:
        raise ValueError(f"{path}: " + ". ".join(problems) + ".")
    metadata, proteins, values, observed = read_abundances(path, mask_path=mask)
    five_class = config.get("five_class", False) or "treatment" in metadata
    mapping = config["treatment_mapping"]
    if (not isinstance(mapping, dict) or (not mapping and not five_class)
            or any(not isinstance(value, str) or not value.strip() for value in (*mapping, *mapping.values()))):
        raise ValueError("Supply the verified raw-to-canonical treatment_mapping in the configuration")
    required_classes = TREATMENT_VOCABULARY if five_class else None
    if five_class:
        if config["unknown_validation"] or config["unknown_test"]:
            raise ValueError("Five-class supervision requires all five treatments in every split")
        normalized = normalize_treatments(pd.Series(list(mapping), dtype="string"))
        mapped = normalize_treatments(pd.Series(list(mapping.values()), dtype="string"))
        mapping = dict(zip(normalized, mapped, strict=True))
        if (len(mapping) != len(normalized) or set(mapping.values()) - set(TREATMENT_VOCABULARY)
                or set(mapping) & {"unknown"} or any(name in TREATMENT_CODES and name != value
                                                     for name, value in mapping.items())):
            raise ValueError("Use unambiguous aliases for the five canonical treatments in treatment_mapping")
    table, parent_groups = read_manifest(
        manifest, metadata, mapping, five_class=five_class,
        allow_controls=config.get("allow_unlabeled_atlas_controls", False),
        unique_originals=provenance.get("sample_ids_are_independent_groups") is True)
    if strict_lineage:
        table = contrastive_lineage(table)
    if exploratory_atlas_split_enabled:
        if config["unknown_validation"] or config["unknown_test"]:
            raise ValueError("The exploratory Atlas row split requires closed-set treatments")
        table, vocabulary = exploratory_atlas_split(table, seed, config["dvp_holdout"],
                                                   required_classes=required_classes)
    else:
        table, vocabulary = split_manifest(
            table, parent_groups, seed, config["dvp_holdout"],
            unknown_validation=config["unknown_validation"], unknown_test=config["unknown_test"],
            required_classes=required_classes, strict_lineage=strict_lineage,
        )
    fit = (table.split.eq("train") & ~table.is_synthetic).to_numpy()
    preprocessing = fit_preprocessing(values, observed, fit)
    preprocessing.update({"abundance_scale": provenance["abundance_scale"], "panel": proteins})
    audit = {
        "exploratory_atlas_split": exploratory_atlas_split_enabled,
        "five_class": five_class,
        "input_contract": provenance, "treatment_mapping": mapping, "split_seed": seed,
        "input_file": str(path), "manifest_file": str(manifest) if manifest else None,
        "mask_file": str(mask) if mask else None,
        "input_sha256": digest(path), "manifest_sha256": digest(manifest) if manifest else None,
        "mask_sha256": digest(mask) if mask else None,
        "observation_mask": "provided" if mask else "unavailable; all supplied entries treated as observed",
        "preprocessing_fit_ids": table.loc[fit, "sample_id"].tolist(),
        "preprocessing_sha256": sha256(json.dumps(preprocessing, sort_keys=True).encode()).hexdigest(),
        "excluded": table.loc[table.split.eq("excluded"), "exclusion_reason"].value_counts().to_dict(),
        "group_counts": (table.loc[table.split.ne("excluded") & ~table.is_synthetic]
                         .groupby(["split", "proteome", "treatment"]).biological_group_id.nunique()
                         .rename("groups").reset_index().to_dict("records")),
    }
    if strict_lineage:
        labeled = table.loc[table.proteome.eq(0) & table.treatment_index.ge(0) & ~table.is_synthetic]
        support = (labeled.groupby(["split", "treatment"])[["biological_group_id", "split_group_id", "lineage_id"]]
                   .nunique().rename(columns={"biological_group_id": "biological_groups",
                                              "split_group_id": "independent_components", "lineage_id": "lineages"})
                   .reset_index())
        support["independent_positives"] = support.biological_groups.ge(2) & support.lineages.ge(2)
        audit["contrastive_support"] = support.to_dict("records")
        supported_training = support.loc[support.split.eq("train"), "independent_positives"]
        if config["contrastive_weight"] and not supported_training.any():
            raise ValueError("SupCon has no training treatment with independent cross-group positives")
    return TreatmentData(table, proteins, transform(values, observed, preprocessing), values, observed,
                         vocabulary, preprocessing, audit)
