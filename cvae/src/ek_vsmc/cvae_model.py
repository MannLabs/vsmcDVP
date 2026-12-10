"""Compact domain-conditional VAE for comparing the prepared inputs."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class ConditionalVAE(nn.Module):
    def __init__(self, proteins, dimensions, hidden=64):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(proteins, hidden), nn.GELU())
        self.mean = nn.Linear(hidden, dimensions)
        self.log_variance = nn.Linear(hidden, dimensions)
        self.decoder = nn.Sequential(
            nn.Linear(dimensions + 2, hidden), nn.GELU(), nn.Linear(hidden, proteins)
        )

    def encode(self, values):
        hidden = self.encoder(values)
        return self.mean(hidden), self.log_variance(hidden).clamp(-12.0, 8.0)

    def decode(self, embedding, domain):
        condition = F.one_hot(domain, num_classes=2).to(embedding.dtype)
        return self.decoder(torch.cat((embedding, condition), dim=1))


def fit_cvae(
    values, domain, train, weights, *, dimensions, epochs, batch_size, alignment,
    seed, proteins, scale, checkpoint,
):
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    generator = torch.Generator().manual_seed(seed)
    x = torch.tensor(values, dtype=torch.float32)
    labels = torch.tensor(domain, dtype=torch.long)
    training_x, training_labels = x[train], labels[train]
    sampling_weights = torch.tensor(weights)
    n_rows, n_proteins = training_x.shape
    model = ConditionalVAE(n_proteins, dimensions)
    discriminator = nn.Sequential(nn.Linear(dimensions, 32), nn.GELU(), nn.Linear(32, 2))
    optimiser = torch.optim.AdamW(model.parameters(), lr=1e-3)
    domain_optimiser = torch.optim.AdamW(discriminator.parameters(), lr=1e-3)
    domain_power = torch.stack([
        (training_x[training_labels == group].square().mean(dim=1)
         * sampling_weights[training_labels == group]).sum() * 2
        for group in range(2)
    ]).float()
    if not torch.isfinite(domain_power).all() or (domain_power <= 0).any():
        raise ValueError("Training input RMS must be positive in both domains")

    for epoch in range(epochs):
        ramp = min(1.0, (epoch + 1) / max(1, epochs // 4))
        sampled = torch.multinomial(sampling_weights, n_rows, replacement=True, generator=generator)
        for batch in sampled.split(batch_size):
            inputs, domains = training_x[batch], training_labels[batch]
            mean, log_variance = model.encode(inputs)
            latent = mean + torch.randn_like(mean) * (0.5 * log_variance).exp()

            if alignment:
                domain_optimiser.zero_grad(set_to_none=True)
                F.cross_entropy(discriminator(mean.detach()), domains).backward()
                domain_optimiser.step()

            optimiser.zero_grad(set_to_none=True)
            prediction = model.decode(latent, domains)
            reconstruction = ((prediction - inputs).square().mean(dim=1) / domain_power[domains]).mean()
            kl = -0.5 * (1 + log_variance - mean.square() - log_variance.exp()).mean()
            objective = reconstruction + ramp * 0.01 * kl
            if alignment:
                discriminator.requires_grad_(False)
                objective -= ramp * alignment * F.cross_entropy(discriminator(mean), domains)
            if not torch.isfinite(objective):
                raise FloatingPointError(f"Nonfinite CVAE loss at epoch {epoch + 1}")
            objective.backward()
            optimiser.step()
            discriminator.requires_grad_(True)

    model.eval()
    with torch.inference_mode():
        embedding, _ = model.encode(x)
        prediction = model.decode(embedding, labels)
    torch.save({
        "state_dict": model.state_dict(), "proteins": proteins, "latent_dim": dimensions,
        "scale": scale, "domain_codes": {"atlas": 0, "dvp": 1},
    }, checkpoint)
    return embedding.numpy().astype(np.float64), prediction.numpy()
