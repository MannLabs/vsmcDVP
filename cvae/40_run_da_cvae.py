"""Train an Atlas–DVP CVAE, export its embeddings and reports, then run Step 50."""

import argparse
from importlib import import_module
import json
from pathlib import Path
from shutil import copyfile
import subprocess
import sys
from tempfile import TemporaryDirectory


ALL_HEADS_MODEL = "treatment_negative_ce_supcon"


def find_training_dir(checkpoint):
    directory = checkpoint.parent
    summary = directory / "run_summary.json"
    if summary.is_file() and (directory / "training_history.tsv").is_file():
        if json.loads(summary.read_text()).get("scale") == "step31_zscore":
            return directory

    for candidate in checkpoint.parents:
        manifest = candidate / "checkpoint_manifest.json"
        if manifest.is_file():
            records = json.loads(manifest.read_text())
            if any((candidate / record["path"]).resolve() == checkpoint for record in records):
                return candidate
    return None


def run(args, *, reuse_training_report=False):
    training_dir = args.training_dir or find_training_dir(args.checkpoint.resolve())
    output = args.output.resolve()
    directory = output.parent
    report_names = ["pca_embeddings.pdf"]
    if training_dir is not None:
        report_names.append("training_evaluation.pdf")
    names = [output.name, f"{output.name}.provenance.json", *report_names]
    protected = {path.resolve() for path in (args.input, args.checkpoint, args.mask) if path is not None}
    if len(set(names)) != len(names) or any(directory / name in protected for name in names):
        raise ValueError("Output paths must differ from each other and from the input TSV, mask and checkpoint")

    inference = import_module("43_infer_da_cvae")
    plots = import_module("44_plot_da_cvae_metrics")
    directory.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=directory) as temporary:
        stage = Path(temporary)
        embeddings = stage / output.name
        inference_args = argparse.Namespace(**vars(args))
        inference_args.output = embeddings
        inference.run(inference_args, announce=False)
        plots.write_report(stage, stage / "pca_embeddings.pdf", projections_only=True, embeddings=embeddings)
        if training_dir is not None:
            report = training_dir / "training_evaluation.pdf"
            if reuse_training_report and report.is_file():
                if report.resolve() != directory / report.name:
                    copyfile(report, stage / report.name)
            else:
                plots.write_report(training_dir, stage / report.name)
        for artifact in stage.iterdir():
            artifact.replace(directory / artifact.name)

    for name in (output.name, *report_names):
        print(f"Wrote {directory / name}")
    if training_dir is None:
        print("Training metrics PDF skipped. Supply a Step 42 run directory with --training-dir.")

    from ek_vsmc.rf_treatment_step import run_after_step40

    run_after_step40(output, training_dir)


def train(args, model_code):
    from ek_vsmc.cvae_inputs import tsv_header
    from ek_vsmc.treatment_workflow import DEFAULT_OUTPUT

    grouped = args.config is not None or args.metadata is not None
    if grouped and any(path is None for path in (args.config, args.metadata, args.input)):
        raise ValueError("All-heads training requires --config, --metadata and --input")
    if not grouped and any(value is not None for value in (args.input_scale, args.mask, args.inference_mask)):
        raise ValueError("Scale and observation-mask options require grouped training or an existing v3 checkpoint")
    if args.inference_mask is not None and args.inference_input is None:
        raise ValueError("--inference-mask requires --inference-input")
    for path in (args.inference_input, args.inference_mask):
        if path is not None and not path.is_file():
            raise ValueError(f"Inference file not found: {path}")

    default_dir = DEFAULT_OUTPUT if grouped else model_code.STANDARDIZED_RUN_DIR
    run_dir = args.output_dir or default_dir
    if args.output_dir is None:
        suffix = 2
        while run_dir.exists():
            run_dir = default_dir.with_name(f"{default_dir.name}_{suffix}")
            suffix += 1
    seed = 13 if args.seed is None else args.seed
    options = {
        "--model-config": args.model_config or model_code.DEFAULT_MODEL_CONFIG,
        "--output-dir": run_dir,
        "--input": args.input,
        "--config": args.config,
        "--metadata": args.metadata,
        "--mask": args.mask,
        "--epochs": args.epochs,
        "--batch-size": args.batch_size,
        "--seed": seed,
        "--device": args.device,
        "--models": ALL_HEADS_MODEL if grouped else None,
    }
    trainer = Path(__file__).with_name("42_train_da_cvae.py")
    command = [sys.executable, str(trainer)]
    if not grouped and tsv_header(args.input or model_code.STANDARDIZED_INPUT)[2:3] == ["treatment"]:
        command.append("--inline-treatment")
    for option, value in options.items():
        if value is not None:
            command.extend([option, str(value)])
    subprocess.run(command, check=True)

    checkpoint = run_dir / ALL_HEADS_MODEL / f"seed_{seed}" / "selected.pt" if grouped else run_dir / "model.pt"
    scale = json.loads((run_dir / "preprocessing.json").read_text())["abundance_scale"] if grouped else None
    return run_dir, checkpoint, scale


def main():
    model_code = import_module("41_da_cvae")
    run_dir = model_code.STANDARDIZED_RUN_DIR
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, help="Export from an existing Step 42 checkpoint")
    parser.add_argument("--input", type=Path, help="Training TSV, or inference TSV with --checkpoint")
    parser.add_argument("--config", type=Path, help="Study configuration for all-heads training")
    parser.add_argument("--metadata", type=Path, help="Verified sample groups and lineage for all-heads training")
    parser.add_argument("--model-config", type=Path, help="Architecture JSON (default: 41_da_cvae.json)")
    parser.add_argument("--output-dir", type=Path, help="Fresh Step 42 training run directory")
    parser.add_argument("--epochs", type=int, help="Override the training epoch budget")
    parser.add_argument("--seed", type=int, help="Training seed (default: 13)")
    parser.add_argument("--inference-input", type=Path, help="Embed this TSV after training (default: training TSV)")
    parser.add_argument("--inference-mask", type=Path, help="Observation mask for --inference-input")
    parser.add_argument("--output", type=Path, help="Embeddings TSV (default: inference_embeddings.tsv in the run directory)")
    parser.add_argument("--training-dir", type=Path, help="Step 42 run directory for the training metrics PDF")
    parser.add_argument("--input-scale", help="Declared abundance scale for a v3 checkpoint")
    parser.add_argument("--mask", type=Path, help="Optional observation mask for a v3 checkpoint")
    parser.add_argument("--batch-size", type=int, help="Override the training and inference batch sizes")
    parser.add_argument("--device", default="cpu")
    parser.set_defaults(mode="embed")
    args = parser.parse_args()
    if args.batch_size is not None and args.batch_size < 1:
        parser.error("batch-size must be positive")
    try:
        training = args.checkpoint is None
        if training:
            if args.training_dir is not None:
                raise ValueError("--training-dir applies only to exports from an existing --checkpoint")
            run_dir, args.checkpoint, scale = train(args, model_code)
            args.training_dir = run_dir
            args.input_scale = args.input_scale if args.input_scale is not None else scale
            if args.inference_input is not None:
                args.input, args.mask = args.inference_input, args.inference_mask
        elif any(value is not None for value in (args.config, args.metadata, args.model_config, args.output_dir,
                                                 args.epochs, args.seed, args.inference_input, args.inference_mask)):
            raise ValueError("Training options require running without --checkpoint. Use --input for export-only inference.")
        if not args.checkpoint.is_file():
            raise ValueError(f"Checkpoint not found at {args.checkpoint}")
        args.input = args.input or model_code.STANDARDIZED_INPUT
        args.output = args.output or run_dir / "inference_embeddings.tsv"
        args.batch_size = args.batch_size or 64
        run(args, reuse_training_report=training)
    except subprocess.CalledProcessError as error:
        parser.exit(error.returncode, "Step 42 training failed.\n")
    except (OSError, ValueError, RuntimeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
