"""Train an Atlas–DVP CVAE directly on precomputed Step 31 z-scores."""

from dataclasses import asdict
from importlib import import_module
from types import SimpleNamespace

import numpy as np
import torch
from torch.nn import functional as F

from .cvae_losses import classification, kl_elements, supervised_contrastive
from .treatment_data import digest, dump, export_table, staged_output
from .treatment_training import frozen_discriminator


def fit(model, values, domains, *, seed, epochs, batch_size, treatments=None):
    device = next(model.parameters()).device
    values = torch.from_numpy(values).to(device)
    domains = torch.from_numpy(domains).to(device)
    if treatments is not None:
        treatments = torch.from_numpy(treatments).to(device)
    counts = domains.cpu().bincount(minlength=2)
    if (counts == 0).any():
        raise ValueError("Training requires Atlas (proteome 0) and DVP (proteome 1) profiles")
    weights = 1.0 / counts[domains.cpu()]
    generator = torch.Generator().manual_seed(seed)
    optimizer = torch.optim.AdamW(model.autoencoder_parameters(), lr=3e-4, weight_decay=1e-5)
    domain_optimizer = torch.optim.AdamW(model.discriminator.parameters(), lr=3e-4, weight_decay=1e-5)
    history = []
    for epoch in range(1, epochs + 1):
        ramp = min(1.0, epoch / 15)
        reconstruction_sum = objective_sum = discriminator_sum = 0.0
        classification_sum = contrastive_sum = 0.0
        labeled_draws = valid_anchors = 0
        sampled = torch.multinomial(weights, len(values), replacement=True, generator=generator)
        for batch in sampled.split(batch_size):
            batch = batch.to(device)
            profiles, source = values[batch], domains[batch]
            mean, logvar = model.encode(profiles, source)

            domain_optimizer.zero_grad(set_to_none=True)
            discriminator_ce = F.cross_entropy(model.discriminator(mean.detach()), source)
            discriminator_ce.backward()
            torch.nn.utils.clip_grad_norm_(model.discriminator.parameters(), 5.0, error_if_nonfinite=True)
            domain_optimizer.step()

            optimizer.zero_grad(set_to_none=True)
            latent = model.sample(mean, logvar)
            reconstruction = F.mse_loss(model.decode(latent, source), profiles)
            with frozen_discriminator(model.discriminator):
                domain_loss = F.cross_entropy(model.discriminator(mean), source)
                objective = reconstruction + ramp * (0.01 * kl_elements(mean, logvar).mean() - 0.1 * domain_loss)
                if treatments is not None:
                    labels = treatments[batch]
                    treatment_ce = classification(mean, source, labels, head=model.treatment_head)
                    supcon, stats = supervised_contrastive(model, mean, source, labels, None, None, batch,
                                                          sample_only=True)
                    objective = objective + 0.5 * treatment_ce + 0.1 * ramp * supcon
                    draws = int(((source == 0) & (labels >= 0)).sum())
                    anchors = stats["valid_anchors"]
                    classification_sum += treatment_ce.item() * draws
                    contrastive_sum += supcon.item() * anchors
                    labeled_draws += draws
                    valid_anchors += anchors
                objective.backward()
            torch.nn.utils.clip_grad_norm_(model.autoencoder_parameters(), 5.0, error_if_nonfinite=True)
            optimizer.step()
            reconstruction_sum += reconstruction.item() * len(batch)
            objective_sum += objective.item() * len(batch)
            discriminator_sum += discriminator_ce.item() * len(batch)
        record = {"epoch": epoch, "train_reconstruction_mse": reconstruction_sum / len(values),
                  "train_objective": objective_sum / len(values),
                  "train_discriminator_ce": discriminator_sum / len(values)}
        if treatments is not None:
            if not valid_anchors:
                raise ValueError(f"Epoch {epoch} had no valid Atlas contrastive anchors. Increase --batch-size "
                                 "or supply more labeled Atlas profiles per treatment.")
            record.update(train_treatment_ce=classification_sum / labeled_draws,
                          train_supcon_loss=contrastive_sum / valid_anchors,
                          train_supcon_valid_anchors=valid_anchors)
        history.append(record)
    return history


def run(args):
    if any(value is not None for value in (args.mask, args.models, args.split_seed, args.seeds)):
        raise ValueError("--mask, --models, --split-seed and --seeds require the treatment benchmark")
    inference_input = getattr(args, "inference_input", None)
    if any(getattr(args, name, None) is not None for name in ("inference_scale", "inference_mask")):
        raise ValueError("External inference in this run takes finite Step 31 z-scores directly")
    modes = getattr(args, "inference_modes", None)
    if modes and inference_input is None:
        raise ValueError("--inference-modes requires --inference-input")
    if modes and "predict" in modes:
        raise ValueError("Treatment prediction requires a treatment benchmark checkpoint")
    if inference_input is not None and not inference_input.is_file():
        raise ValueError(f"External inference input does not exist: {inference_input}")

    model_code = import_module("41_da_cvae")
    model_config = args.model_config or model_code.DEFAULT_MODEL_CONFIG
    inline = args.inline_treatment
    settings = model_code.read_model_settings(model_config, backbone_only=not inline)
    if args.latent_dim is not None:
        settings["latent_dim"] = args.latent_dim
    epochs = 150 if args.epochs is None else args.epochs
    batch_size = 128 if args.batch_size is None else args.batch_size
    seed = 13 if args.seed is None else args.seed
    if min(epochs, batch_size) < 1:
        raise ValueError("epochs and batch-size must be positive")
    if not 0 <= seed < 2**32:
        raise ValueError("seed must be an unsigned 32-bit integer")

    source = (args.input or model_code.STANDARDIZED_INPUT).resolve()
    output = (args.output_dir or model_code.STANDARDIZED_RUN_DIR).resolve()
    metadata, proteins, values = model_code.read_profiles(source)
    domains = metadata.proteome.to_numpy(dtype=np.int64, copy=True)
    vocabulary, treatments = [], None
    if inline:
        if "treatment" not in metadata:
            raise ValueError("Inline training requires a treatment column immediately after proteome")
        vocabulary = sorted(set(metadata.treatment) - {"unknown"})
        codes = {label: index for index, label in enumerate(vocabulary)}
        treatments = metadata.treatment.map(codes).fillna(-1).to_numpy(dtype=np.int64)
        _, class_counts = np.unique(treatments[treatments >= 0], return_counts=True)
        if len(vocabulary) < 2 or class_counts.max() < 2:
            raise ValueError("Inline contrastive training requires at least two Atlas treatments and at least "
                             "two distinct samples in one treatment")
        if batch_size < 3:
            raise ValueError("Inline contrastive training requires --batch-size of at least 3")
        if settings.setdefault("projection_dim", 32) == 0:
            raise ValueError("Inline contrastive training requires a positive projection_dim in the model JSON")
        settings["n_treatments"] = len(vocabulary)
    architecture = model_code.ModelConfig(**settings)
    device = torch.device(args.device)
    if device.type == "cpu":
        torch.set_num_threads(2)
    torch.manual_seed(seed)

    with staged_output(output) as stage:
        model = model_code.DomainAdversarialCVAE(len(proteins), config=architecture).to(device)
        print(f"Training on {len(values):,} profiles and {len(proteins):,} proteins from {source}", flush=True)
        history = fit(model, values, domains, seed=seed, epochs=epochs, batch_size=batch_size, treatments=treatments)
        checkpoint = stage / "model.pt"
        model_code.save_standardized_checkpoint(checkpoint, model, proteins, treatment_vocabulary=vocabulary)
        means, _ = model_code.predict_profiles(model, values, domains, batch_size)
        export_table(stage / "embeddings.tsv", model_code.latent_frame(metadata, means))
        export_table(stage / "training_history.tsv", history)
        dump(stage / "run_summary.json", {
            "input": str(source), "input_sha256": digest(source), "scale": model_code.STANDARDIZED_SCALE,
            "domain_codes": model_code.DOMAIN_CODES, "profiles": len(values), "proteins": len(proteins),
            "seed": seed, "latent_dim": architecture.latent_dim, "epochs": epochs, "batch_size": batch_size,
            "model_config": str(model_config.resolve()), "architecture": asdict(architecture),
            "evaluation": "Exploratory fit on all supplied profiles using upstream Step 31 standardization",
            **({"treatment_vocabulary": vocabulary, "contrastive_pairing": "distinct Atlas sample IDs"} if inline else {}),
        })
        if inference_input is not None:
            inference = import_module("43_infer_da_cvae")
            for mode in dict.fromkeys(modes or ["embed"]):
                inference.run(SimpleNamespace(checkpoint=checkpoint, input=inference_input, mode=mode,
                                              output=stage / f"inference_{mode}.tsv", batch_size=batch_size,
                                              device=args.device))
    print(f"Saved the Step 31 CVAE to {output}")
