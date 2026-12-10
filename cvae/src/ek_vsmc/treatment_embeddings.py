"""Read the PyTorch-free embedding contract shared by Steps 42, 43 and 51."""

from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .cvae_inputs import read_tsv
from .treatment_data import SPLITS, digest, read_abundances


REEXPORT = "Re-export a supervised Step 42 run with treatment_cvae and treatment_cmmd."


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def checked_file(root, item):
    if not isinstance(item, dict) or not item.get("path") or not item.get("sha256"):
        raise ValueError(f"Incomplete Step 42 artifact manifest. {REEXPORT}")
    path = (root / item["path"]).resolve()
    if not path.is_relative_to(root) or not path.is_file() or digest(path) != item["sha256"]:
        raise ValueError(f"Missing file or hash mismatch for Step 42 artifact {item['path']}. {REEXPORT}")
    return path


def embedding_values(frame, sample_ids, columns):
    if (frame.empty or not isinstance(frame.index, pd.RangeIndex) or not frame.sample_id.is_unique
            or frame.sample_id.str.strip().eq("").any() or set(frame.sample_id) != set(sample_ids)
            or [column for column in frame if column.startswith("z_")] != columns):
        raise ValueError("Embeddings must match unique sample IDs and latent column order")
    values = frame.set_index("sample_id").loc[list(sample_ids), columns].to_numpy(dtype=np.float32)
    if not np.isfinite(values).all():
        raise ValueError("Embeddings contain nonfinite coordinates")
    return values


@dataclass(frozen=True)
class Encoder:
    root: Path
    record: dict

    @property
    def sha256(self):
        return self.record["sha256"]

    @property
    def columns(self):
        return self.record["latent_columns"]

    @property
    def status(self):
        return self.record["selection"]

    def read(self, partition, metadata):
        item = self.record["artifacts"][partition]
        path = checked_file(self.root, item.get("embeddings"))
        frame = read_tsv(path, ["sample_id", "proteome"], string_columns=("biological_group_id",))
        mean = embedding_values(frame, metadata.sample_id, self.columns)
        ordered = frame.set_index("sample_id").loc[metadata.sample_id]
        if ("split" not in ordered or not ordered.split.eq(partition).all()
                or "biological_group_id" not in ordered
                or not np.array_equal(ordered.biological_group_id.astype(str), metadata.biological_group_id)
                or not np.array_equal(ordered.proteome, metadata.proteome.astype(str))):
            raise ValueError(f"{path}: embeddings disagree with the saved domain, group or split")
        result = {"mean": mean}
        if partition != "train":
            path = checked_file(self.root, item.get("reconstruction"))
            mse = read_json(path).get("reconstruction_mse")
            if not isinstance(mse, (float, int)) or not np.isfinite(mse) or mse < 0:
                raise ValueError(f"{path}: expected a finite nonnegative reconstruction MSE")
            result["reconstruction_mse"] = mse
        return result


@dataclass
class ForestInputs:
    metadata: pd.DataFrame
    proteins: list[str]
    raw_values: np.ndarray
    observed: np.ndarray
    vocabulary: list[str]


def load_run(root, abundance, mask, seeds):
    root = root.resolve()
    try:
        summary = read_json(root / "run_summary.json")
        if summary.get("workflow") == "treatment_exploratory_step31":
            raise ValueError("Step 51 requires an independent Atlas group holdout. Exploratory row splits cannot be used.")
        if summary.get("workflow") != "treatment_supervised_step31":
            raise ValueError(
                f"{root} is not a treatment-supervised Step 42 run. "
                "Train treatment_cvae and treatment_cmmd in a new output directory using independently "
                "prepared abundances and a verified Atlas treatment and biological-group manifest. "
                "See docs/step31_treatment.md."
            )
        audit = read_json(root / "lineage_preprocessing_audit.json")
        preprocessing = read_json(root / "preprocessing.json")
        config = read_json(root / "resolved_config.yaml")
        records = read_json(root / "checkpoint_manifest.json")
        splits = root / "sample_splits.tsv"
        split_hash = digest(splits)
    except FileNotFoundError as error:
        raise ValueError(f"Missing Step 42 artifact {error.filename}. {REEXPORT}") from error
    preprocessing_hash = sha256(json.dumps(preprocessing, sort_keys=True).encode()).hexdigest()
    if (preprocessing_hash != audit.get("preprocessing_sha256")
            or digest(abundance) != audit.get("input_sha256")
            or (digest(mask) if mask else None) != audit.get("mask_sha256")):
        raise ValueError("Original abundance, observation mask or preprocessing hash differs from the Step 42 audit")
    selected = {}
    names = {"treatment_cvae": "unaligned", "treatment_cmmd": "aligned"}
    for record in records:
        if record.get("kind") == "selected" and record.get("model") in names:
            key = (record["seed"], names[record["model"]])
            if key in selected:
                raise ValueError("Duplicate selected Step 42 checkpoints for a seed")
            selected[key] = record
    available = sorted({seed for seed, _ in selected if (seed, "unaligned") in selected and (seed, "aligned") in selected})
    if not available or (seeds is not None and (len(seeds) != len(set(seeds)) or set(seeds) - set(available))):
        raise ValueError(f"Require distinct paired Step 42 encoder seeds. Available pairs: {available}. {REEXPORT}")
    seeds = available if seeds is None else seeds
    encoders = {}
    for seed in seeds:
        encoders[seed] = {}
        for role in names.values():
            record = selected[seed, role]
            columns = record.get("latent_columns")
            if (record.get("embedding_contract_version") != 1 or not record.get("sha256")
                    or record.get("split_sha256") != split_hash or record.get("preprocessing_sha256") != preprocessing_hash
                    or not columns or columns != [f"z_{k + 1}" for k in range(len(columns))]
                    or set(record.get("artifacts", {})) != set(SPLITS) or "selection" not in record):
                raise ValueError(f"Incomplete or inconsistent embedding provenance for seed {seed}. {REEXPORT}")
            encoders[seed][role] = Encoder(root, record)
        if encoders[seed]["aligned"].sha256 == encoders[seed]["unaligned"].sha256:
            raise ValueError(f"Expected two distinct encoder checkpoints for seed {seed}")
    metadata = read_tsv(splits, ["sample_id", "proteome"], string_columns=("biological_group_id", "treatment"))
    required = {"split", "biological_group_id", "is_synthetic", "treatment", "treatment_index"}
    if (not required.issubset(metadata) or not isinstance(metadata.index, pd.RangeIndex)
            or not metadata.sample_id.is_unique or not metadata.split.isin([*SPLITS, "excluded"]).all()
            or not pd.api.types.is_bool_dtype(metadata.is_synthetic) or not metadata.proteome.isin(["0", "1"]).all()):
        raise ValueError("Invalid Step 42 sample splits")
    metadata["proteome"] = metadata.proteome.astype(int)
    metadata["biological_group_id"] = metadata.biological_group_id.astype(str)
    if metadata.biological_group_id.str.strip().eq("").any():
        raise ValueError("Step 42 sample splits require nonempty group IDs")
    raw_meta, proteins, raw_values, observed = read_abundances(abundance, preprocessing["panel"], mask)
    if set(metadata.sample_id) != set(raw_meta.sample_id):
        raise ValueError("Step 42 splits and abundance sample IDs differ")
    metadata = metadata.set_index("sample_id").loc[raw_meta.sample_id].reset_index()
    if not np.array_equal(metadata.proteome, raw_meta.proteome):
        raise ValueError("Step 42 splits and abundance domains differ")
    if "treatment" in raw_meta and not metadata.treatment.eq(raw_meta.treatment).all():
        raise ValueError("Step 42 splits and inline abundance treatments differ")
    vocabulary = summary.get("classes", [])
    if len(vocabulary) < 2 or vocabulary != sorted(set(vocabulary)):
        raise ValueError("Step 42 requires a stable multiclass treatment vocabulary")
    indices = {part: np.flatnonzero(metadata.split.eq(part) & ~metadata.is_synthetic) for part in SPLITS}
    originals = metadata.loc[~metadata.is_synthetic & metadata.split.isin(SPLITS)]
    if not originals.groupby(["proteome", "biological_group_id"]).split.nunique().eq(1).all():
        raise ValueError("Step 42 biological groups overlap between splits")
    source = metadata.proteome.eq(0)
    mapped = metadata.treatment.map({label: i for i, label in enumerate(vocabulary)}).fillna(-1).astype(int)
    if (not np.array_equal(metadata.treatment_index, mapped)
            or not metadata.loc[~source, "treatment"].isin(["", "unknown"]).all()
            or (metadata.split.eq("train") & source & mapped.lt(0)).any()):
        raise ValueError("Step 42 treatments do not match the Atlas vocabulary or unlabeled DVP contract")
    for split, rows in indices.items():
        subset = metadata.iloc[rows]
        if (set(subset.loc[subset.treatment_index.ge(0), "treatment"]) != set(vocabulary)
                or not subset.proteome.eq(1).any()):
            raise ValueError(f"Step 42 {split} lacks known Atlas classes or DVP profiles")
    return (ForestInputs(metadata, proteins, raw_values, observed, vocabulary), {**config, "seeds": seeds},
            indices, encoders)


def read_external(path, encoder, benchmark_ids):
    sidecar = path.with_name(f"{path.name}.provenance.json")
    if not sidecar.is_file():
        raise ValueError(f"Missing {sidecar.name}. Re-export the profiles with Step 43 --mode embed and the v3 checkpoint.")
    provenance = read_json(sidecar)
    expected = {"embedding_contract_version": 1, "checkpoint_sha256": encoder.sha256,
                "embedding_sha256": digest(path), "latent_columns": encoder.columns,
                "split_sha256": encoder.record["split_sha256"],
                "preprocessing_sha256": encoder.record["preprocessing_sha256"]}
    if any(provenance.get(key) != value for key, value in expected.items()):
        raise ValueError("External embeddings differ from the released checkpoint, latent columns or file hash")
    frame = read_tsv(path, ["sample_id", "proteome"])
    if not frame.proteome.eq("1").all() or set(frame.sample_id) & set(benchmark_ids):
        raise ValueError("External embeddings require DVP IDs outside the benchmark")
    values = embedding_values(frame, frame.sample_id, encoder.columns)
    return frame[["sample_id", "proteome"]], values
