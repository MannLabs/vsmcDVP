"""Embed, reconstruct, translate or score treatment similarity with a DA-CVAE checkpoint."""

import argparse
from importlib import import_module
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import torch

from ek_vsmc.cvae_inputs import TREATMENT_VOCABULARY


model_code = import_module("41_da_cvae")


def write_results(tables, *, embedding_provenance=None):
    from ek_vsmc.treatment_data import digest, dump

    for path in tables:
        path.parent.mkdir(parents=True, exist_ok=True)
    for path, table in tables.items():
        with TemporaryDirectory(dir=path.parent) as directory:
            staged = Path(directory) / "profiles.tsv"
            table.to_csv(staged, sep="\t", index=False)
            if embedding_provenance is not None:
                sidecar = Path(directory) / "provenance.json"
                dump(sidecar, {**embedding_provenance, "embedding_sha256": digest(staged)})
            staged.replace(path)
            if embedding_provenance is not None:
                sidecar.replace(path.with_name(f"{path.name}.provenance.json"))


def run(args, *, announce=True):
    from ek_vsmc.treatment_data import digest, read_abundances, transform
    from ek_vsmc.treatment_reference import score_predictions

    output = args.output.resolve()
    mask = getattr(args, "mask", None)
    outputs = [output]
    sidecar = output.with_name(f"{output.name}.domains.tsv")
    if args.mode == "translate":
        outputs.append(sidecar)
    protected = {path.resolve() for path in (args.input, args.checkpoint, mask) if path is not None}
    if any(path in protected for path in outputs):
        raise ValueError("outputs must differ from the input TSV, mask and checkpoint")
    device = torch.device(args.device)
    if device.type == "cpu":
        torch.set_num_threads(2)
    model, proteins = model_code.load_checkpoint(args.checkpoint, device)
    deployment = getattr(model, "deployment", None)
    if args.mode == "predict" and (model.treatment_head is None or not deployment or not deployment.get("reference")):
        raise ValueError("Predict requires a v3 checkpoint with a treatment head")
    if deployment:
        if args.mode == "predict" and deployment.get("evaluation_scope") == "within_source_exploratory":
            raise ValueError("Treatment inference requires a checkpoint evaluated with an independent Atlas group holdout")
        preprocessing = deployment["preprocessing"]
        if getattr(args, "input_scale", None) != preprocessing["abundance_scale"]:
            raise ValueError(f"Supply --input-scale {preprocessing['abundance_scale']!r} with abundances "
                             "before the checkpoint's train-fitted scaling")
        vocabulary = deployment["treatment_vocabulary"]
        if not deployment.get("five_class"):
            vocabulary = [*TREATMENT_VOCABULARY, *vocabulary, *deployment.get("treatment_mapping", {}).values()]
        elif not vocabulary:
            vocabulary = TREATMENT_VOCABULARY
        metadata, _, raw, observed = read_abundances(args.input, proteins, mask, vocabulary=vocabulary)
        values = transform(raw, observed, preprocessing)
    else:
        if mask or getattr(args, "input_scale", None):
            raise ValueError("Legacy checkpoints require finite Step 31 z-scores")
        metadata, _, values = model_code.read_profiles(args.input, proteins)
    source = metadata["proteome"].to_numpy(dtype=np.int64, copy=True)
    target = {"embed": None, "reconstruct": source, "translate": 1 - source, "predict": None}[args.mode]
    posterior_sd = getattr(args, "posterior_sd", False)
    if posterior_sd and (not deployment or args.mode not in ("predict", "embed")):
        raise ValueError("Posterior standard deviation columns require v3 predict or embed mode")
    if args.mode == "predict" or posterior_sd:
        details = model_code.treatment_outputs(model, values, source, args.batch_size)
    if args.mode == "predict":
        scores, *_ = score_predictions(details, deployment["reference"], deployment["treatment_vocabulary"])
        if "treatment" not in metadata:
            metadata = metadata.assign(treatment="unknown")
        result = metadata.join(scores).assign(checkpoint_sha256=digest(args.checkpoint))
        if getattr(args, "reconstruction_errors", False):
            error = np.where(observed, (details["reconstruction"] - values) ** 2, np.nan)
            result = result.join(pd.DataFrame(error, columns=[f"squared_error__{protein}" for protein in proteins]))
    else:
        means, decoded = model_code.predict_profiles(model, values, source, args.batch_size, targets=target)
        if target is None:
            result = model_code.latent_frame(metadata, means)
        else:
            result_meta = metadata.drop(columns="treatment", errors="ignore") if args.mode == "translate" else metadata
            result = result_meta.assign(proteome=target).join(pd.DataFrame(decoded, columns=proteins))
    if posterior_sd:
        sd = np.exp(details["logvar"] / 2)
        result = result.join(pd.DataFrame(sd, columns=[f"posterior_sd__z_{i + 1}" for i in range(sd.shape[1])]))
    tables = {output: result}
    if args.mode == "translate":
        tables[sidecar] = metadata[["sample_id"]].assign(source_proteome=source, target_proteome=target,
                                                       checkpoint_sha256=digest(args.checkpoint))
        if "treatment" in metadata:
            tables[sidecar]["source_treatment"] = metadata.treatment
    provenance = None
    if args.mode == "embed" and deployment:
        if output.with_name(f"{output.name}.provenance.json").resolve() in protected:
            raise ValueError("embedding provenance output must differ from the input TSV, mask and checkpoint")
        provenance = {
            "embedding_contract_version": 1, "checkpoint_sha256": digest(args.checkpoint),
            "split_sha256": deployment.get("split_sha256"),
            "preprocessing_sha256": deployment.get("preprocessing_sha256"),
            "latent_columns": [f"z_{k + 1}" for k in range(model.latent_dim)],
        }
    write_results(tables, embedding_provenance=provenance)
    if announce:
        print(f"Wrote {len(result):,} profiles to {args.output}")

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mode", choices=("embed", "reconstruct", "translate", "predict"), default="embed")
    parser.add_argument("--input-scale", help="Declared abundance scale for a v3 checkpoint")
    parser.add_argument("--mask", type=Path)
    parser.add_argument("--posterior-sd", action="store_true")
    parser.add_argument("--reconstruction-errors", action="store_true", help="Per-protein squared errors in predict mode")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("batch-size must be positive")
    try:
        run(args)
    except (OSError, ValueError, RuntimeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
