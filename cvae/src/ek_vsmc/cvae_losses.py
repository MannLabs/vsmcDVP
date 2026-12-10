"""Float32 objectives for the treatment-supervised CVAE."""

import math

import torch
from torch.nn import functional as F


def reconstruction(prediction, values, observed, domains, *, huber=False):
    """Average over observed proteins, then over profiles, then over present domains."""
    count = observed.sum(dim=1)
    if (count == 0).any():
        raise ValueError("Reconstruction requires an observed protein per profile")
    prediction, values = prediction.float(), values.float()
    prediction = torch.where(observed, prediction, 0)
    values = torch.where(observed, values, 0)
    errors = F.huber_loss(prediction, values, reduction="none") if huber else (prediction - values).square()
    per_profile = errors.sum(dim=1) / count
    return torch.stack([per_profile[domains == domain].mean() for domain in domains.unique()]).mean()


def kl_elements(mean, logvar):
    """Elementwise Gaussian KL. Average all elements for legacy-equivalent scaling."""
    mean, logvar = mean.float(), logvar.float()
    return -0.5 * (1 + logvar - mean.square() - logvar.exp())


def classification(values, domains, labels, *, head=None):
    """Atlas-only CE from raw logits or posterior means and their classifier."""
    labeled = (domains == 0) & (labels >= 0)
    if not labeled.any():
        return values.sum() * 0
    eligible = values[labeled]
    logits = head(eligible) if head is not None else eligible
    return F.cross_entropy(logits.float(), labels[labeled])


def contrastive_pair_masks(labels, groups, ancestors, sample_ids, anchors=slice(None), *, additional_groups=None):
    same_label = labels[anchors, None] == labels
    distinct = ((sample_ids[anchors, None] != sample_ids)
                & (ancestors[anchors, None] != ancestors))
    shared_group = groups[anchors, None] == groups
    if additional_groups is not None:
        # A multi-parent profile depends on every verified parent group.
        membership = torch.cat((groups[:, None], additional_groups), dim=1)
        for group in membership[anchors].unbind(dim=1):
            shared_group |= ((group[:, None, None] == membership) & (group[:, None, None] >= 0)).any(dim=2)
    positive = distinct & same_label & ~shared_group
    negative = distinct & ~same_label
    return positive, negative


def contrastive_pair_stats(labels, positive, negative, n_classes):
    has_positive, has_negative = positive.any(dim=1), negative.any(dim=1)
    valid = has_positive & has_negative
    stats = {
        "eligible_anchors": len(labels),
        "valid_anchors": int(valid.sum()),
        "positive_pairs": int(positive[valid].sum()),
        "negative_pairs": int(negative[valid].sum()),
        "anchors_without_positive": int((~has_positive).sum()),
        "anchors_without_negative": int((~has_negative).sum()),
    }
    per_class = (labels == torch.arange(n_classes, device=labels.device)[:, None])
    for metric, mask in (("eligible", torch.ones_like(valid)), ("valid", valid),
                         ("without_positive", ~has_positive), ("without_negative", ~has_negative)):
        stats.update({f"{metric}_class_{k}": n
                      for k, n in enumerate((per_class & mask).sum(dim=1).tolist())})
    return valid, stats


def normalize_contrastive(values):
    return F.normalize(values.float(), p=2, dim=1, eps=1e-8)


def contrastive_anchor_losses(cosine, positive, negative, temperature):
    """Reduce over positives after normalizing over each anchor's candidates."""
    # Center before logsumexp to preserve precision at small temperatures.
    logits = cosine.masked_fill(~(positive | negative), -torch.inf)
    logits = (logits - logits.amax(dim=1, keepdim=True)) / temperature
    log_probability = logits - torch.logsumexp(logits, dim=1, keepdim=True)
    return -log_probability.masked_fill(~positive, 0).sum(dim=1) / positive.sum(dim=1)


def supervised_contrastive(model, mean, domains, labels, groups, ancestors, sample_ids, temperature=0.1,
                           *, additional_groups=None, sample_only=False):
    """Compute Atlas-only SupCon and directed pair counts for a training batch."""
    if model.contrastive_head is None:
        raise ValueError("SupCon requires a contrastive projection head")
    if type(temperature) not in (int, float) or not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("contrastive temperature must be positive and finite")
    if mean.ndim != 2 or not mean.is_floating_point():
        raise ValueError("SupCon posterior means must be a floating point matrix")
    if sample_only and any(value is not None for value in (groups, ancestors, additional_groups)):
        raise ValueError("Sample-only SupCon takes sample IDs without group or lineage metadata")
    metadata = (domains, labels, sample_ids) if sample_only else (domains, labels, sample_ids, groups, ancestors)
    if any(value is None or value.shape != (len(mean),) or value.dtype != torch.long or value.device != mean.device
           for value in metadata):
        raise ValueError("SupCon metadata must be row-aligned int64 vectors on the mean device")
    if additional_groups is not None and (
            additional_groups.ndim != 2 or len(additional_groups) != len(mean)
            or additional_groups.dtype != torch.long or additional_groups.device != mean.device):
        raise ValueError("Additional parent groups must be a row-aligned int64 matrix on the mean device")
    n_classes = model.config.n_treatments
    atlas = domains == 0
    eligible = atlas & (labels >= 0)
    if ((~atlas & (domains != 1)).any()
            or ((labels[atlas] < -1) | (labels[atlas] >= n_classes)).any()):
        raise ValueError("Invalid SupCon domain or Atlas treatment code")
    labels, sample_ids = labels[eligible], sample_ids[eligible]
    if not torch.isfinite(mean).all():
        raise FloatingPointError("Nonfinite posterior mean for SupCon")
    if sample_only:
        if (sample_ids < 0).any():
            raise ValueError("Sample-only SupCon requires valid sample IDs")
        distinct = sample_ids[:, None] != sample_ids
        same_label = labels[:, None] == labels
        positive, negative = distinct & same_label, distinct & ~same_label
    else:
        groups, ancestors = groups[eligible], ancestors[eligible]
        if any((value < 0).any() for value in (groups, ancestors, sample_ids)):
            raise ValueError("SupCon eligible Atlas rows require verified group, lineage and sample IDs")
        positive, negative = contrastive_pair_masks(
            labels, groups, ancestors, sample_ids,
            additional_groups=additional_groups[eligible] if additional_groups is not None else None)
    valid, stats = contrastive_pair_stats(labels, positive, negative, n_classes)
    if not stats["valid_anchors"]:
        return mean.float().reshape(-1)[:0].sum(), stats

    projected = model.contrastive_head(mean[eligible])
    with torch.autocast(device_type=mean.device.type, enabled=False):
        normalized = normalize_contrastive(projected)
        cosine = normalized[valid] @ normalized.T
        loss = contrastive_anchor_losses(cosine, positive[valid], negative[valid], temperature).mean()
    if not (torch.isfinite(loss) & torch.isfinite(normalized).all()):
        raise FloatingPointError("Nonfinite supervised contrastive loss")
    return loss, stats


def bandwidth(values):
    """Detached median positive Euclidean distance, excluding exact duplicates."""
    distance = torch.pdist(values.detach().float())
    positive = distance[distance > 0]
    return positive.median().clamp_min(1e-6) if positive.numel() else values.new_tensor(1.0)


def multiscale_mmd(a, d, width=None, multipliers=(0.25, 0.5, 1, 2, 4)):
    """Biased Gaussian MMD² including kernel diagonals, in float32."""
    if not len(a) or not len(d):
        return (a.sum() + d.sum()) * 0
    a, d = a.float(), d.float()
    width = bandwidth(torch.cat((a, d))) if width is None else torch.as_tensor(width, device=a.device).detach()
    variance = (2 * (width * a.new_tensor(multipliers)).square()).clamp_min(1e-12)

    def kernel(x, y):
        squared = torch.cdist(x, y, compute_mode="donot_use_mm_for_euclid_dist").square()
        return torch.exp(-squared[..., None] / variance).mean()

    return (kernel(a, a) + kernel(d, d) - 2 * kernel(a, d)).clamp_min(0)


def coral(a, d):
    """Centered sample covariance discrepancy. Skip unsupported covariance estimates."""
    if min(len(a), len(d)) < 2:
        return (a.sum() + d.sum()) * 0

    def covariance(values):
        centered = values.float() - values.float().mean(dim=0)
        return centered.T @ centered / (len(values) - 1)

    return (covariance(a) - covariance(d)).square().mean() / 4


def uniform_confusion(logits):
    return F.kl_div(F.log_softmax(logits.float(), dim=1), torch.full_like(logits.float(), 1 / logits.shape[1]),
                    reduction="batchmean")


def conditional_mmd(mean, domains, labels, pseudo, groups, n_classes, *, minimum, min_groups, width, multipliers):
    """Average MMD² across supported shared classes. Pseudo labels use -1 for rejection."""
    terms, counts = [], []
    for k in range(n_classes):
        a = (domains == 0) & (labels == k)
        d = (domains == 1) & (pseudo.detach() == k)
        n_a, n_d = int(a.sum()), int(d.sum())
        supported = min(n_a, n_d) >= minimum and min(groups[a].unique().numel(), groups[d].unique().numel()) >= min_groups
        counts.append((n_a, n_d, supported))
        if supported:
            terms.append(multiscale_mmd(mean[a], mean[d], width, multipliers))
    return (torch.stack(terms).mean() if terms else mean.sum() * 0), counts
