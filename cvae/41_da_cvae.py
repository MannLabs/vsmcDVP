"""Model, TSV input, and checkpoint format for the step 31 DA-CVAE."""

from dataclasses import asdict, dataclass
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from ek_vsmc.cvae_inputs import PROFILE_KEYS, TREATMENT_VOCABULARY, read_profile_table


DOMAIN_CODES = {"atlas": 0, "dvp": 1}
METADATA_COLUMNS = PROFILE_KEYS
STANDARDIZED_INPUT = Path(__file__).resolve().parent / "data/interim/31_synthetic_atlas_dvp_zscored.tsv"
STANDARDIZED_RUN_DIR = STANDARDIZED_INPUT.parents[1] / "final/cvae/step31_zscore"
STANDARDIZED_SCALE = "step31_zscore"
DEFAULT_MODEL_CONFIG = Path(__file__).resolve().with_suffix(".json")
STANDARDIZED_CHECKPOINT_VERSION = 4
CHECKPOINT_VERSION = 3
HIDDEN_LAYER_KEYS = ("encoder_hidden", "decoder_hidden", "discriminator_hidden")
BACKBONE_SETTINGS = {"latent_dim", "condition_encoder", "dropout", *HIDDEN_LAYER_KEYS}
MODEL_SETTINGS = BACKBONE_SETTINGS | {"treatment_hidden", "projection_dim"}


def read_profiles(path, proteins=None):
    """Read model-scale profiles and optionally align them to a fitted panel."""
    metadata, frame = read_profile_table(path)
    input_proteins = frame.columns
    if proteins is None:
        proteins = input_proteins.tolist()
    else:
        missing = [name for name in proteins if name not in input_proteins]
        extra = [name for name in input_proteins if name not in proteins]
        if missing or extra:
            raise ValueError(f"{path}: protein panel mismatch (missing {missing[:5]}, extra {extra[:5]})")

    numeric = frame.loc[:, proteins].apply(pd.to_numeric, errors="coerce")
    with np.errstate(over="ignore"):
        values = numeric.to_numpy(dtype=np.float32, copy=True)
    invalid = ~np.isfinite(values)
    if invalid.any():
        row, column = np.argwhere(invalid)[0]
        raise ValueError(f"{path}: nonfinite or nonnumeric value for protein {proteins[column]!r}, "
                         f"sample_id {metadata.sample_id.iloc[row]!r}")
    return metadata, list(proteins), values


def _mlp(input_dim, widths, dropout=0.1):
    layers = []
    for width in widths:
        layers.extend((nn.Linear(input_dim, width), nn.LayerNorm(width), nn.GELU(), nn.Dropout(dropout)))
        input_dim = width
    return nn.Sequential(*layers)


@dataclass(frozen=True)
class ModelConfig:
    latent_dim: int = 16
    condition_encoder: bool = True
    encoder_hidden: tuple = (512, 256)
    decoder_hidden: tuple = (256, 512)
    dropout: float = 0.1
    n_treatments: int = 0
    treatment_hidden: int = 64
    projection_dim: int = 0
    discriminator: bool = True
    discriminator_hidden: tuple = (128, 64)

    def __post_init__(self):
        if type(self.latent_dim) is not int or self.latent_dim < 1:
            raise ValueError("latent_dim must be a positive integer")
        for key in ("treatment_hidden", "projection_dim"):
            value = getattr(self, key)
            if type(value) is not int or value < 0:
                raise ValueError(f"{key} must be a nonnegative integer")
        if type(self.condition_encoder) is not bool:
            raise ValueError("condition_encoder must be true or false")
        if type(self.dropout) not in (int, float) or not 0 <= self.dropout < 1:
            raise ValueError("dropout must be a number in [0, 1)")
        for key in HIDDEN_LAYER_KEYS:
            widths = getattr(self, key)
            if not isinstance(widths, (list, tuple)) or not widths or any(
                type(width) is not int or width < 1 for width in widths
            ):
                raise ValueError(f"{key} must list one or more positive integer layer widths")
            object.__setattr__(self, key, tuple(widths))


def read_model_settings(path, *, backbone_only=False):
    """Read the architecture overrides supplied by the user for a training run."""
    try:
        settings = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(f"{path}: invalid model configuration JSON ({error})") from error
    if not isinstance(settings, dict):
        raise ValueError(f"{path}: expected a JSON object with model settings")
    unknown = settings.keys() - MODEL_SETTINGS
    if unknown:
        raise ValueError(f"{path}: unknown model settings: {', '.join(sorted(unknown))}")
    try:
        ModelConfig(**settings)
    except ValueError as error:
        raise ValueError(f"{path}: {error}") from error
    if backbone_only:
        return {key: value for key, value in settings.items() if key in BACKBONE_SETTINGS}
    return settings


class DomainAdversarialCVAE(nn.Module):
    """A conditional decoder with an optional conditional encoder and latent-mean discriminator."""

    def __init__(self, input_dim, latent_dim=16, *, condition_encoder=True, config=None):
        super().__init__()
        config = config or ModelConfig(latent_dim=latent_dim, condition_encoder=condition_encoder)
        self.config = config
        self.condition_encoder = config.condition_encoder
        self.latent_dim = config.latent_dim
        encoder_input_dim = input_dim + len(DOMAIN_CODES) if self.condition_encoder else input_dim
        self.encoder = _mlp(encoder_input_dim, config.encoder_hidden, config.dropout)
        self.mean = nn.Linear(config.encoder_hidden[-1], self.latent_dim)
        self.log_variance = nn.Linear(config.encoder_hidden[-1], self.latent_dim)
        self.decoder = nn.Sequential(
            _mlp(self.latent_dim + len(DOMAIN_CODES), config.decoder_hidden, config.dropout),
            nn.Linear(config.decoder_hidden[-1], input_dim),
        )
        self.discriminator = None
        if config.discriminator:
            self.discriminator = nn.Sequential(_mlp(self.latent_dim, config.discriminator_hidden, config.dropout),
                                               nn.Linear(config.discriminator_hidden[-1], len(DOMAIN_CODES)))
        self.treatment_head = None
        if config.n_treatments:
            self.treatment_head = (
                nn.Sequential(_mlp(self.latent_dim, (config.treatment_hidden,), config.dropout),
                              nn.Linear(config.treatment_hidden, config.n_treatments))
                if config.treatment_hidden else nn.Linear(self.latent_dim, config.n_treatments)
            )
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)

        self.contrastive_head = None
        if config.projection_dim:
            # Keep paired runs on the same backbone initialization and training RNG stream.
            device = self.mean.weight.device
            with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
                self.contrastive_head = nn.Sequential(
                    nn.Linear(self.latent_dim, 64), nn.GELU(), nn.Linear(64, config.projection_dim))
                for layer in (self.contrastive_head[0], self.contrastive_head[2]):
                    nn.init.xavier_uniform_(layer.weight)
                    nn.init.zeros_(layer.bias)

    @staticmethod
    def _condition(values, domain):
        labels = F.one_hot(domain, num_classes=len(DOMAIN_CODES)).to(dtype=values.dtype)
        return torch.cat((values, labels), dim=1)

    def encode(self, values, domain):
        inputs = self._condition(values, domain) if self.condition_encoder else values
        hidden = self.encoder(inputs)
        return self.mean(hidden), self.log_variance(hidden).clamp(-12.0, 8.0)

    @staticmethod
    def sample(mean, log_variance):
        return mean + torch.randn_like(mean) * (0.5 * log_variance).exp()

    def decode(self, embedding, domain):
        return self.decoder(self._condition(embedding, domain))

    def autoencoder_parameters(self):
        for module in (self.encoder, self.mean, self.log_variance, self.decoder,
                       self.treatment_head, self.contrastive_head):
            if module is not None:
                yield from module.parameters()


def latent_frame(metadata, means):
    coordinates = pd.DataFrame(means, index=metadata.index,
                               columns=[f"z_{i + 1}" for i in range(means.shape[1])])
    return metadata.join(coordinates)


@torch.inference_mode()
def predict_profiles(model, values, sources, batch_size, *, targets=None):
    """Return posterior means and optionally decode them under target conditions."""
    device = next(model.parameters()).device
    model.eval()
    means = []
    reconstructions = []
    for start in range(0, len(values), batch_size):
        batch = slice(start, start + batch_size)
        x = torch.as_tensor(values[batch], device=device)
        source = torch.as_tensor(sources[batch], dtype=torch.long, device=device)
        mean, _ = model.encode(x, source)
        means.append(mean.cpu().numpy())
        if targets is not None:
            target = torch.as_tensor(targets[batch], dtype=torch.long, device=device)
            reconstructions.append(model.decode(mean, target).cpu().numpy())
    return np.concatenate(means), np.concatenate(reconstructions) if reconstructions else None


def _checkpoint_model_state(checkpoint, path):
    """Read the architecture and discard only verified legacy program-head tensors."""
    architecture = checkpoint["architecture"]
    program_count = architecture.pop("n_programs", 0)
    if type(program_count) is not int or program_count < 0:
        raise ValueError(f"{path}: invalid legacy program head size")
    config = ModelConfig(**architecture)
    state = checkpoint["state_dict"]
    if program_count:
        for key, shape in (("program_head.weight", (program_count, config.latent_dim)),
                           ("program_head.bias", (program_count,))):
            tensor = state.pop(key, None)
            if not isinstance(tensor, torch.Tensor) or tensor.shape != shape:
                raise ValueError(f"{path}: invalid legacy program head parameter {key}")
    checkpoint.pop("programs", None)
    return config, state


def load_checkpoint(path, device):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if isinstance(checkpoint, dict) and checkpoint.get("version") == CHECKPOINT_VERSION:
        from ek_vsmc.treatment_data import SCALE

        config, state = _checkpoint_model_state(checkpoint, path)
        proteins = checkpoint["proteins"]
        vocabulary = checkpoint["treatment_vocabulary"]
        preprocessing = checkpoint["preprocessing"]
        preprocessing_hash = checkpoint.get("preprocessing_sha256")
        if (checkpoint.get("domain_codes") != DOMAIN_CODES or checkpoint.get("scale") != SCALE
                or len(vocabulary) != config.n_treatments or vocabulary != sorted(set(vocabulary))
                or (checkpoint.get("five_class") and config.n_treatments and tuple(vocabulary) != TREATMENT_VOCABULARY)
                or preprocessing.get("version") != SCALE or preprocessing.get("panel") != proteins
                or (preprocessing_hash is not None
                    and preprocessing_hash != sha256(json.dumps(preprocessing, sort_keys=True).encode()).hexdigest())):
            raise ValueError(f"{path}: invalid treatment checkpoint contract")
        model = DomainAdversarialCVAE(len(proteins), config=config)
        model.load_state_dict(state)
        model.deployment = {key: value for key, value in checkpoint.items() if key != "state_dict"}
        return model.to(device).eval(), proteins
    if (not isinstance(checkpoint, dict) or checkpoint.get("version") not in (1, 2, STANDARDIZED_CHECKPOINT_VERSION)
            or checkpoint.get("domain_codes") != DOMAIN_CODES or checkpoint.get("scale") != STANDARDIZED_SCALE):
        raise ValueError(f"{path}: expected a supported step 31 DA-CVAE checkpoint")
    proteins = checkpoint["proteins"]
    state = checkpoint["state_dict"]
    if checkpoint["version"] == STANDARDIZED_CHECKPOINT_VERSION:
        config, state = _checkpoint_model_state(checkpoint, path)
    else:
        condition_encoder = True if checkpoint["version"] == 1 else checkpoint.get("condition_encoder")
        if not isinstance(condition_encoder, bool):
            raise ValueError(f"{path}: checkpoint must specify whether the encoder is domain-conditioned")
        config = ModelConfig(latent_dim=checkpoint["latent_dim"], condition_encoder=condition_encoder)
    model = DomainAdversarialCVAE(len(proteins), config=config)
    model.load_state_dict(state)
    return model.to(device).eval(), proteins


def save_standardized_checkpoint(path, model, proteins, *, treatment_vocabulary=()):
    torch.save({
        "version": STANDARDIZED_CHECKPOINT_VERSION, "proteins": list(proteins),
        "architecture": asdict(model.config),
        **({"treatment_vocabulary": list(treatment_vocabulary)} if treatment_vocabulary else {}),
        "domain_codes": DOMAIN_CODES, "scale": STANDARDIZED_SCALE,
        "state_dict": {name: tensor.detach().cpu() for name, tensor in model.state_dict().items()},
    }, path)


def save_treatment_checkpoint(path, model, proteins, **deployment):
    from ek_vsmc.treatment_data import SCALE

    torch.save({
        **deployment, "version": CHECKPOINT_VERSION, "architecture": asdict(model.config),
        "domain_codes": DOMAIN_CODES, "scale": SCALE, "proteins": list(proteins),
        "state_dict": {name: tensor.detach().cpu() for name, tensor in model.state_dict().items()},
    }, path)


@torch.inference_mode()
def treatment_outputs(model, values, domains, batch_size):
    model.eval()
    device = next(model.parameters()).device
    batches = []
    for start in range(0, len(values), batch_size):
        batch = slice(start, start + batch_size)
        x = torch.as_tensor(values[batch], device=device)
        domain = torch.as_tensor(domains[batch], device=device)
        mean, logvar = model.encode(x, domain)
        output = {"mean": mean, "logvar": logvar, "reconstruction": model.decode(mean, domain)}
        if model.treatment_head is not None:
            output["logits"] = model.treatment_head(mean)
        if model.discriminator is not None:
            output["domain_logits"] = model.discriminator(mean)
        batches.append({name: tensor.cpu().numpy() for name, tensor in output.items()})
    return {name: np.concatenate([batch[name] for batch in batches]) for name in batches[0]}
