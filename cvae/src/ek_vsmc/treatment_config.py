"""Configuration and model registry for the treatment-supervised Step 31 benchmark."""

import json
import math


MODELS = {
    "logistic": ("direct", False),
    "atlas_mlp": ("direct", False),
    "treatment_cvae": ("none", False),
    "treatment_supcon": ("none", True),
    "treatment_mmd": ("mmd", False),
    "treatment_coral": ("coral", False),
    "treatment_confusion": ("confusion", False),
    "treatment_negative_ce": ("negative_ce", False),
    "treatment_negative_ce_supcon": ("negative_ce", True),
    "treatment_cmmd": ("conditional_mmd", False),
    "treatment_cmmd_supcon": ("conditional_mmd", True),
    "cvae_baseline": ("none", False),
    "da_cvae_baseline": ("negative_ce", False),
}
HEADLESS_MODELS = {"cvae_baseline", "da_cvae_baseline"}
DEFAULTS = {
    "models": ["logistic", "atlas_mlp", "treatment_cvae"], "seeds": [13], "split_seed": 13,
    "dvp_holdout": 5, "unknown_validation": [], "unknown_test": [],
    "input_contract": {}, "treatment_mapping": {},
    "five_class": False, "allow_unlabeled_atlas_controls": False,
    "latent_dim": 16, "encoder_hidden": [512, 256], "decoder_hidden": [256, 512], "discriminator_hidden": [128, 64],
    "condition_encoder": True, "dropout": 0.1, "treatment_hidden": 64, "projection_dim": 0,
    "epochs": 150, "batch_size": 128, "learning_rate": 3e-4, "discriminator_lr": 3e-4,
    "weight_decay": 1e-5, "gradient_clip": 5.0, "patience": 30, "early_stopping_start": 1, "deterministic": True,
    "reconstruction": "mse", "kl_reduction": "mean", "kl_weight": 0.01, "kl_warmup": 15,
    "l1_weight": 0.0, "classification_weight": 0.5, "contrastive_weight": 0.0,
    "contrastive_temperature": 0.1, "contrastive_start": 16, "contrastive_warmup": 1,
    "alignment_weight": 0.1, "alignment_start": 31, "alignment_warmup": 30,
    "bandwidth_multipliers": [0.25, 0.5, 1, 2, 4], "min_profiles": 4, "min_groups": 2,
    "min_source_f1": 0.5, "source_f1_tolerance": 0.02, "reconstruction_tolerance": 0.10,
    "ema_decay": 0.99, "refresh_epochs": 5, "confidence_threshold": 0.95, "margin_threshold": 0.05,
    "distance_quantile": 0.95, "prototype_metric": "euclidean", "min_calibration_groups": 3,
    "min_known_rejection_coverage_ratio": 0.9, "umap": False,
    "min_target_coverage": 0.05, "synthetic_fraction": 0.25, "gradient_diagnostic_every": 5,
    "shared_states_basis": "",
    "bootstrap_replicates": 200,
}
FIVE_CLASS_DEFAULTS = {
    "models": ["cvae_baseline", "da_cvae_baseline", "treatment_cvae", "treatment_negative_ce", "logistic"],
    "batch_size": 64, "learning_rate": 0.001, "discriminator_lr": 0.001,
    "kl_warmup": 20, "alignment_start": 21, "alignment_warmup": 40, "early_stopping_start": 61,
    "contrastive_start": 11, "contrastive_warmup": 10,
}

SUPCON_MODELS = {name for name, (_, enabled) in MODELS.items() if enabled}


def resolve_config(path, **overrides):
    settings = {}
    if path:
        raw = path.read_text()
        try:
            settings = json.loads(raw)
        except json.JSONDecodeError:
            try:
                import yaml
            except ModuleNotFoundError as error:
                raise ValueError("Use JSON configuration or install PyYAML for YAML syntax") from error
            try:
                settings = yaml.safe_load(raw)
            except yaml.YAMLError as error:
                raise ValueError(f"{path}: invalid YAML configuration") from error
    if not isinstance(settings, dict):
        raise ValueError("Expected a mapping of treatment benchmark settings")
    overrides = {key: value for key, value in overrides.items() if value is not None}
    for source in (settings, overrides):
        retired_weight = source.pop("program_weight", 0)
        if type(retired_weight) not in (int, float) or retired_weight != 0:
            raise ValueError("Biological program supervision has been removed. Remove program_weight to continue.")
        source.pop("program_contract", None)
        source.pop("program_loss", None)
    if set(settings) - DEFAULTS.keys():
        raise ValueError(f"Unknown configuration fields: {set(settings) - DEFAULTS.keys()}")
    five_class = overrides.get("five_class", settings.get("five_class", False))
    config = {**DEFAULTS, **(FIVE_CLASS_DEFAULTS if five_class is True else {}), **settings, **overrides}
    for key in ("models", "seeds", "encoder_hidden", "decoder_hidden", "discriminator_hidden", "bandwidth_multipliers",
                "unknown_validation", "unknown_test"):
        values = config[key]
        if not isinstance(values, list) or (not values and not key.startswith("unknown_")):
            raise ValueError(f"{key} must be a list with values")
    if set(config["models"]) - MODELS.keys() or len(set(config["models"])) != len(config["models"]):
        raise ValueError(f"Choose distinct models from {', '.join(MODELS)}")
    supcon = bool(SUPCON_MODELS.intersection(config["models"]))
    if supcon:
        for key, default in (("projection_dim", 32), ("contrastive_weight", 0.1)):
            if key not in settings and key not in overrides:
                config[key] = default
    if (len(set(config["seeds"])) != len(config["seeds"])
            or any(type(seed) is not int or not 0 <= seed < 2**32 for seed in [config["split_seed"], *config["seeds"]])):
        raise ValueError("Use distinct unsigned 32-bit training seeds and an unsigned 32-bit split seed")
    for key in ("dvp_holdout", "latent_dim", "epochs", "batch_size", "patience", "kl_warmup", "contrastive_start",
                "contrastive_warmup",
                "alignment_start", "alignment_warmup", "min_profiles", "min_groups", "refresh_epochs",
                "min_calibration_groups", "gradient_diagnostic_every", "early_stopping_start"):
        if type(config[key]) is not int or config[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    for key in ("treatment_hidden", "bootstrap_replicates", "projection_dim"):
        if type(config[key]) is not int or config[key] < 0:
            raise ValueError(f"{key} must be a nonnegative integer")
    for key in ("encoder_hidden", "decoder_hidden", "discriminator_hidden"):
        if any(type(width) is not int or width < 1 for width in config[key]):
            raise ValueError(f"{key} requires positive integer widths")
    for key in ("input_contract", "treatment_mapping"):
        if not isinstance(config[key], dict):
            raise ValueError(f"{key} must be a mapping")
    if not isinstance(config["shared_states_basis"], str):
        raise ValueError("shared_states_basis must describe the independent annotation source")
    for key in ("condition_encoder", "deterministic", "umap", "five_class", "allow_unlabeled_atlas_controls"):
        if type(config[key]) is not bool:
            raise ValueError(f"{key} must be Boolean")
    for key in ("dropout", "ema_decay", "synthetic_fraction", "confidence_threshold", "margin_threshold",
                "distance_quantile", "min_target_coverage", "min_source_f1", "source_f1_tolerance",
                "min_known_rejection_coverage_ratio"):
        if not isinstance(config[key], (float, int)) or not 0 <= config[key] <= 1:
            raise ValueError(f"{key} must be in [0, 1]")
    if config["dropout"] == 1 or config["ema_decay"] == 1 or config["synthetic_fraction"] == 1:
        raise ValueError("dropout, synthetic_fraction and ema_decay must be below 1")
    for key in ("learning_rate", "discriminator_lr", "gradient_clip", "contrastive_temperature",
                "classification_weight"):
        if type(config[key]) not in (int, float) or not math.isfinite(config[key]) or config[key] <= 0:
            raise ValueError(f"{key} must be positive and finite")
    for key in ("weight_decay", "kl_weight", "l1_weight", "alignment_weight", "contrastive_weight",
                "reconstruction_tolerance"):
        if type(config[key]) not in (int, float) or not math.isfinite(config[key]) or config[key] < 0:
            raise ValueError(f"{key} must be nonnegative and finite")
    if any(not math.isfinite(value) or value <= 0 for value in config["bandwidth_multipliers"]):
        raise ValueError("bandwidth_multipliers must be positive and finite")
    choices = {"reconstruction": ("mse", "huber"),
               "prototype_metric": ("euclidean", "cosine", "mahalanobis"), "kl_reduction": ("mean", "sum")}
    for key, values in choices.items():
        if config[key] not in values:
            raise ValueError(f"{key} must be one of {values}")
    for key in ("unknown_validation", "unknown_test"):
        if any(not isinstance(value, str) or not value.strip() for value in config[key]):
            raise ValueError(f"{key} must contain canonical treatment labels")
    if (config["alignment_start"] < 2 and config["alignment_weight"]
            and any(MODELS[name][0] not in ("none", "direct") for name in config["models"])):
        raise ValueError("An adaptation run needs alignment_start >= 2 to fit a supervised reference")
    if config["batch_size"] < 2:
        raise ValueError("Domain-balanced batches require batch_size >= 2")
    if config["contrastive_weight"]:
        if not supcon or not config["projection_dim"]:
            raise ValueError("Positive contrastive_weight requires a SupCon model and positive projection_dim")
        if config["batch_size"] < 5:
            raise ValueError("SupCon requires room for at least three Atlas profiles in a mixed-domain batch")
        if config["epochs"] < config["contrastive_start"] + config["contrastive_warmup"] - 1:
            raise ValueError("SupCon training must reach the full contrastive weight within epochs")
    if supcon and not config["projection_dim"]:
        raise ValueError("A SupCon model requires positive projection_dim")
    if config["five_class"]:
        allowed = HEADLESS_MODELS | {"logistic", "atlas_mlp", "treatment_cvae", "treatment_negative_ce",
                                    "treatment_supcon", "treatment_negative_ce_supcon"}
        if set(config["models"]) - allowed:
            raise ValueError("Five-class comparisons support CVAE, negative-CE alignment and direct baselines")
        if config["unknown_validation"] or config["unknown_test"]:
            raise ValueError("Five-class supervision requires all five treatments in every split")
        if config["alignment_weight"] and any(MODELS[name][0] == "negative_ce" for name in config["models"]):
            full_alignment = config["alignment_start"] + config["alignment_warmup"] - 1
            if config["epochs"] <= full_alignment:
                raise ValueError("Five-class aligned runs need at least one epoch after the alignment ramp")
    return config
