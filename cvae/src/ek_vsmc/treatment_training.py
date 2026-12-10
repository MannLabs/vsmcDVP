"""Fit source-supervised and staged domain-adaptive Step 31 models."""

from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass
from importlib import import_module

import numpy as np
import pandas as pd
from scipy.special import softmax
import torch
from torch.nn import functional as F

from . import cvae_losses as losses
from .rank_preservation import group_weights
from .treatment_config import HEADLESS_MODELS, MODELS
from .treatment_evaluation import (
    atlas_retrieval, conditional_diagnostics, contrastive_evaluation, domain_probe_metrics, evaluated_objective,
    known_metrics, reconstruction_metrics, validation_metrics,
)
from .treatment_reference import fit_reference, score_predictions


def ramp(epoch, start, duration):
    return min(1.0, max(0.0, (epoch - start + 1) / duration))


class BalancedBatches:
    """Balance domains, rotate Atlas classes, and draw groups with equal mass."""

    def __init__(self, metadata, config, seed):
        self.rng = np.random.default_rng(seed)
        self.batch_size = config["batch_size"]
        self.steps = int(np.ceil(len(metadata) / self.batch_size))
        atlas = metadata.proteome.eq(0)
        known = metadata.treatment_index.ge(0)
        self.classes = sorted(metadata.loc[atlas & known, "treatment_index"].unique())
        controls = metadata.loc[atlas & ~known & ~metadata.is_synthetic]
        originals = metadata.loc[atlas & ~metadata.is_synthetic]
        self.control_fraction = min(0.25, len(controls) / len(originals))
        self.pools = {}
        self.class_cycle = iter(())
        pools = [(0, label) for label in self.classes] + [(1, -1)]
        if self.control_fraction:
            pools.append((0, -1))
        for domain, label in pools:
            subset = metadata.loc[metadata.proteome.eq(domain) & metadata.treatment_index.eq(label)]
            original = subset.loc[~subset.is_synthetic]
            groups = {name: table.index.to_numpy()
                      for name, table in original.groupby("biological_group_id", sort=True)}
            synthetic = {group: [] for group in groups}
            parents = original.set_index("sample_id").biological_group_id
            for index, row in subset.loc[subset.is_synthetic].iterrows():
                for group in {parents[parent] for parent in row.parent_ids.split(";")}:
                    synthetic[group].append(index)
            self.pools[domain, label] = (list(groups), groups, synthetic)
        self.synthetic_fraction = config["synthetic_fraction"]

    def draw(self, domain, label, size):
        names, groups, synthetic = self.pools[domain, label]
        selected = []
        while len(selected) < size:
            for group in self.rng.permutation(names)[:size - len(selected)]:
                options = synthetic[group]
                use_synthetic = options and self.rng.random() < self.synthetic_fraction
                unused = [i for i in (options if use_synthetic else groups[group]) if i not in selected]
                pool = unused or (options if use_synthetic else groups[group])
                selected.append(self.rng.choice(pool))
        return selected

    def __iter__(self):
        for step in range(self.steps):
            # Rotate complete class permutations across batches, including when K exceeds half a batch.
            atlas_count = self.batch_size // 2 + (self.batch_size % 2) * (step % 2)
            control_count = (min(max(1, atlas_count - 1), self.rng.binomial(atlas_count, self.control_fraction))
                             if self.control_fraction else 0)
            classes = []
            for _ in range(atlas_count - control_count):
                label = next(self.class_cycle, None)
                if label is None:
                    self.class_cycle = iter(self.rng.permutation(self.classes))
                    label = next(self.class_cycle)
                classes.append(label)
            batch = []
            for label, count in zip(*np.unique(classes, return_counts=True), strict=True):
                batch.extend(self.draw(0, label, count))
            if control_count:
                batch.extend(self.draw(0, -1, control_count))
            batch.extend(self.draw(1, -1, self.batch_size - atlas_count))
            yield self.rng.permutation(batch)


@torch.no_grad()
def update_teacher(teacher, model, decay):
    for old, new in zip(teacher.parameters(), model.parameters(), strict=True):
        if old.is_floating_point():
            old.lerp_(new.detach(), 1 - decay)
        else:
            old.copy_(new)
    for old, new in zip(teacher.buffers(), model.buffers(), strict=True):
        old.copy_(new)


@contextmanager
def frozen_discriminator(discriminator):
    training = discriminator.training
    requires_grad = [parameter.requires_grad for parameter in discriminator.parameters()]
    discriminator.eval().requires_grad_(False)
    try:
        yield
    finally:
        discriminator.train(training)
        for parameter, required in zip(discriminator.parameters(), requires_grad, strict=True):
            parameter.requires_grad_(required)


def training_contrastive_ids(metadata, rows, device):
    required = ("biological_group_id", "lineage_id", "sample_id", "split_group_id")
    if not set(required).issubset(metadata):
        raise ValueError("SupCon requires verified group and lineage metadata")
    group_keys = pd.MultiIndex.from_frame(metadata[["proteome", "biological_group_id"]])
    groups, lineages, samples = (pd.factorize(key, sort=True)[0]
                                  for key in (group_keys, metadata.lineage_id, metadata.sample_id))
    group_by_sample = dict(zip(metadata.sample_id, groups, strict=True))
    parent_groups = [sorted({group_by_sample[parent] for parent in row.parent_ids.split(";")} - {group})
                     if row.is_synthetic and row.proteome == 0 else []
                     for row, group in zip(metadata.iloc[rows].itertuples(index=False), groups[rows], strict=True)]
    width = max(map(len, parent_groups), default=0)
    extra = None
    if width:
        extra = np.full((len(rows), width), -1, dtype=np.int64)
        for i, members in enumerate(parent_groups):
            extra[i, :len(members)] = members
    return tuple(torch.as_tensor(ids, dtype=torch.long, device=device) if ids is not None else None
                 for ids in (groups[rows], lineages[rows], samples[rows], extra))


def optimize_batch(model, optimizer, domain_optimizer, tensors, batch, pseudo, config, epoch, alignment,
                   strength, supcon, width, gradient_diagnostic, *, train_discriminator=False,
                   contrastive_ids=None):
    positions = torch.as_tensor(batch, device=tensors[0].device)
    x, observed, domains, labels, groups, original = [tensor[positions] for tensor in tensors]
    mean, logvar = model.encode(x, domains)
    optimizer.zero_grad(set_to_none=True)
    stats = {}
    if (strength or train_discriminator) and domain_optimizer is not None:
        domain_optimizer.zero_grad(set_to_none=True)
        domain_logits = model.discriminator(mean.detach())
        domain_ce = F.cross_entropy(domain_logits, domains)
        if not torch.isfinite(domain_ce):
            raise FloatingPointError("Nonfinite discriminator loss")
        domain_ce.backward()
        torch.nn.utils.clip_grad_norm_(model.discriminator.parameters(), config["gradient_clip"],
                                       error_if_nonfinite=True)
        domain_optimizer.step()
        domain_optimizer.zero_grad(set_to_none=True)
        stats["discriminator_ce"] = domain_ce.item()
        stats["domain_balanced_accuracy"] = torch.stack([
            (domain_logits.argmax(dim=1)[domains == k] == k).float().mean() for k in domains.unique()
        ]).mean().item()

    latent = model.sample(mean, logvar)
    rec = losses.reconstruction(model.decode(latent, domains), x, observed, domains,
                                huber=config["reconstruction"] == "huber")
    kl = losses.kl_elements(mean, logvar)
    beta = config["kl_weight"] * ramp(epoch, 1, config["kl_warmup"])
    kl_objective = kl.mean() if config["kl_reduction"] == "mean" else kl.sum(dim=1).mean()
    terms = {"reconstruction": rec, "kl": beta * kl_objective,
             "l1": config["l1_weight"] * latent.abs().mean()}
    classification_weight = config["classification_weight"] if model.treatment_head is not None else 0.0
    labeled = int(((domains == 0) & (labels >= 0)).sum())
    stats.update(classification_weight=classification_weight, atlas_labeled_draws=labeled)
    if classification_weight:
        classification = losses.classification(mean, domains, labels, head=model.treatment_head)
        terms["classification"] = classification_weight * classification
        if labeled:
            stats["classification_ce"] = classification.item()
    stats.update({"beta": beta, "kl_mean": kl.mean().item(), "kl_sum": kl.sum(dim=1).mean().item(),
                  "posterior_sd": (0.5 * logvar).exp().mean().item(), "l1_raw": latent.abs().mean().item(),
                  "l1_weight": config["l1_weight"]})
    for i, value in enumerate(kl.mean(dim=0).detach().tolist()):
        stats[f"kl_z_{i + 1}"] = value
    if supcon:
        weight = config["contrastive_weight"] * ramp(epoch, config["contrastive_start"], config["contrastive_warmup"])
        stats.update(contrastive_weight=weight, contrastive_temperature=config["contrastive_temperature"])
        if weight:
            if contrastive_ids is None:
                raise ValueError("SupCon requires verified group, lineage and sample IDs")
            group_ids, ancestors, sample_ids, additional = contrastive_ids
            contrastive, pairs = losses.supervised_contrastive(
                model, mean, domains, labels, group_ids[positions], ancestors[positions], sample_ids[positions],
                temperature=config["contrastive_temperature"],
                additional_groups=additional[positions] if additional is not None else None)
            terms["contrastive"] = weight * contrastive
            stats.update({f"supcon_{key}": count for key, count in pairs.items()})
            stats["train_supcon_loss"] = contrastive.item()
            eligible = positions[(domains == 0) & (labels >= 0)]
            stats["supcon_repeated_profile_draws"] = labeled - sample_ids[eligible].unique().numel()
            stats["supcon_repeated_lineage_draws"] = labeled - ancestors[eligible].unique().numel()
    if strength:
        a, d = mean[domains == 0], mean[domains == 1]
        if alignment == "mmd":
            align = losses.multiscale_mmd(a, d, width, config["bandwidth_multipliers"])
        elif alignment == "coral":
            align = losses.coral(a, d)
        elif alignment == "conditional_mmd":
            _, unique_positions = np.unique(batch, return_index=True)
            unique_positions.sort()
            unique_positions = torch.as_tensor(unique_positions, device=mean.device)
            real_labels = torch.where(original, labels, -1)
            real_pseudo = torch.where(original, pseudo[positions], -1)
            align, counts = losses.conditional_mmd(
                mean[unique_positions], domains[unique_positions], real_labels[unique_positions],
                real_pseudo[unique_positions], groups[unique_positions], model.config.n_treatments,
                minimum=config["min_profiles"], min_groups=config["min_groups"],
                width=width, multipliers=config["bandwidth_multipliers"])
            for k, (n_a, n_d, supported) in enumerate(counts):
                stats[f"alignment_atlas_{k}"] = n_a
                stats[f"alignment_dvp_{k}"] = n_d
                stats[f"alignment_supported_{k}"] = int(supported)
        else:
            with frozen_discriminator(model.discriminator):
                logits = model.discriminator(mean)
                align = (losses.uniform_confusion(logits) if alignment == "confusion"
                         else -F.cross_entropy(logits, domains))
        terms["alignment"] = strength * align
        stats["alignment_loss"] = align.item()
    objective = sum(terms.values())
    if not torch.isfinite(objective):
        raise FloatingPointError(f"Nonfinite objective at epoch {epoch}")
    if gradient_diagnostic:
        encoder = tuple(model.encoder.parameters())
        for name, term in terms.items():
            gradient = torch.autograd.grad(term, encoder, retain_graph=True, allow_unused=True)
            stats[f"encoder_gradient_{name}"] = np.sqrt(sum(g.detach().square().sum().item()
                                                             for g in gradient if g is not None))
    objective.backward()
    torch.nn.utils.clip_grad_norm_(model.autoencoder_parameters(), config["gradient_clip"], error_if_nonfinite=True)
    optimizer.step()
    stats.update({"objective": objective.item(), "reconstruction": rec.item(),
                  "alignment_weight": strength, "synthetic_fraction": (~original).float().mean().item(),
                  "atlas_groups": groups[domains == 0].unique().numel(),
                  "dvp_groups": groups[domains == 1].unique().numel()})
    for name in ("kl", "l1", "alignment", "classification", "contrastive"):
        stats[f"weighted_{name}"] = terms[name].item() if name in terms else 0.0
    return stats


@dataclass
class Candidate:
    epoch: int
    state: dict
    reference: dict
    scores: dict
    conditional: pd.DataFrame
    origin: str
    improvement: float = 0


def snapshot(model, epoch, reference, scores, conditional, origin):
    return Candidate(epoch, {name: value.detach().cpu().clone() for name, value in model.state_dict().items()},
                     reference, scores, conditional, origin)


def source_order(scores):
    return scores["atlas_macro_f1"], -scores["reconstruction_mse"]


def epoch_stats(batches):
    table = pd.DataFrame(batches)
    result = table.mean().to_dict()
    result.setdefault("discriminator_ce", None)
    result.setdefault("domain_balanced_accuracy", None)
    result["atlas_labeled_draws"] = int(table.atlas_labeled_draws.sum())
    eligible = table.atlas_labeled_draws.gt(0)
    if "classification_ce" in table:
        result["classification_ce"] = np.average(table.loc[eligible, "classification_ce"],
                                                  weights=table.loc[eligible, "atlas_labeled_draws"])
        result["weighted_classification"] = result["classification_ce"] * result["classification_weight"]
    else:
        result["classification_ce"] = None
        if result["classification_weight"]:
            result["weighted_classification"] = None
    if "contrastive_weight" in result:
        result.update(train_supcon_loss=np.nan, weighted_train_supcon_loss=np.nan)
    if "supcon_valid_anchors" in table:
        counts = table.filter(regex="^supcon_").sum().astype(int).to_dict()
        result.update(counts)
        valid = counts["supcon_valid_anchors"]
        result["supcon_valid_fraction"] = valid / max(1, counts["supcon_eligible_anchors"])
        result["supcon_skipped_batch_fraction"] = table.supcon_valid_anchors.eq(0).mean()
        for pair in ("positive", "negative"):
            result[f"supcon_mean_{pair}s_per_valid_anchor"] = counts[f"supcon_{pair}_pairs"] / max(1, valid)
        if valid:
            result["train_supcon_loss"] = np.average(table.train_supcon_loss, weights=table.supcon_valid_anchors)
            result["weighted_train_supcon_loss"] = result["contrastive_weight"] * result["train_supcon_loss"]
    return result


def candidate_improvement(scores, conditional, baseline, config):
    if (scores["atlas_macro_f1"] < baseline.scores["atlas_macro_f1"] - config["source_f1_tolerance"]
            or scores["reconstruction_mse"] > baseline.scores["reconstruction_mse"] * (1 + config["reconstruction_tolerance"])
            or scores["dvp_coverage"] < config["min_target_coverage"]
            or scores["dvp_coverage"] < baseline.scores["dvp_coverage"]):
        return None
    common = conditional.supported & baseline.conditional.supported
    if not common.any():
        return None
    # Compare identical treatment support and never reward dropping a previously supported class.
    if not conditional.supported[baseline.conditional.supported].all():
        return None
    improvement = (baseline.conditional.loc[common, "mmd"] - conditional.loc[common, "fixed_strata_mmd"]).mean()
    return float(improvement) if improvement > 0 else None


def pareto_insert(pareto, candidate, objectives):
    def dominates(a, b):
        return all(x >= y for x, y in zip(objectives(a), objectives(b), strict=True))

    if not any(dominates(previous, candidate) for previous in pareto):
        pareto[:] = [previous for previous in pareto if not dominates(candidate, previous)]
        pareto.append(candidate)


def fit(data, name, config, seed, device, indices):
    model_code = import_module("41_da_cvae")
    alignment, supcon = MODELS[name]
    supervised = name not in HEADLESS_MODELS
    five_class = data.audit.get("five_class", False)
    baseline_comparison = five_class or not supervised
    torch.manual_seed(seed)
    architecture = model_code.ModelConfig(
        latent_dim=config["latent_dim"], condition_encoder=config["condition_encoder"],
        encoder_hidden=tuple(config["encoder_hidden"]), decoder_hidden=tuple(config["decoder_hidden"]),
        discriminator_hidden=tuple(config["discriminator_hidden"]),
        dropout=config["dropout"], n_treatments=len(data.vocabulary) if supervised else 0,
        treatment_hidden=config["treatment_hidden"],
        projection_dim=config["projection_dim"] if supcon else 0,
        discriminator=alignment in ("confusion", "negative_ce"))
    model = model_code.DomainAdversarialCVAE(len(data.proteins), config=architecture).to(device)
    domains = data.metadata.proteome.to_numpy()
    train_rows = np.flatnonzero(data.metadata.split.eq("train"))
    train = data.metadata.iloc[train_rows].reset_index(drop=True)
    labels = train.treatment_index.to_numpy()
    if (labels.shape != (len(train),) or labels.dtype != np.int64
            or ((labels < -1) | (labels >= len(data.vocabulary))).any()
            or (labels[train.proteome.eq(1)] != -1).any()):
        raise ValueError("Invalid training treatment indices")
    batching = BalancedBatches(train, config, seed)
    tensors = [data.values[train_rows], data.observed[train_rows], domains[train_rows],
               labels, pd.factorize(train.biological_group_id)[0],
               (~train.is_synthetic).to_numpy()]
    tensors = [torch.tensor(tensor, device=device) for tensor in tensors]
    tensors[2] = tensors[2].long()
    contrastive_ids = training_contrastive_ids(data.metadata, train_rows, device) if supcon else None

    def ae_optimizer():
        return torch.optim.AdamW(model.autoencoder_parameters(), lr=config["learning_rate"],
                                 weight_decay=config["weight_decay"])

    optimizer = ae_optimizer()
    domain_optimizer = (torch.optim.AdamW(model.discriminator.parameters(), lr=config["discriminator_lr"],
                                          weight_decay=config["weight_decay"])
                        if model.discriminator is not None else None)
    train_original = indices["train"]
    a_train = train_original[domains[train_original] == 0]
    validation = indices["validation"]
    target_train = np.flatnonzero(train.proteome.eq(1).to_numpy())
    target_train = target_train[~train.is_synthetic.to_numpy()[target_train]]
    pseudo = (torch.full((len(train),), -1, device=device, dtype=torch.long)
              if alignment == "conditional_mmd" else None)

    @torch.inference_mode()
    def output(current, rows):
        return model_code.treatment_outputs(current, data.values[rows], domains[rows], config["batch_size"])

    def assessment(current, width, fixed_pseudo=None, *, diagnostics=None, contrastive_weight=None):
        validation_meta = data.metadata.iloc[validation].reset_index(drop=True)
        evaluated = output(current, validation)
        train_output = output(current, train_original) if supervised or diagnostics is not None else None
        train_meta = data.metadata.iloc[train_original]
        if supervised:
            reference = fit_reference(data.metadata.iloc[a_train], output(current, a_train),
                                      validation_meta, evaluated, data.vocabulary, config)
            scores, conditional, _, _, _, _ = validation_metrics(
                data, validation, evaluated, reference, config, width)
            if not data.audit.get("exploratory_atlas_split", False):
                scores.update(atlas_retrieval(train_meta, train_output["mean"], validation_meta,
                                              evaluated["mean"], len(data.vocabulary)))
        else:
            reference, conditional = None, pd.DataFrame()
            scores = reconstruction_metrics(data.values[validation], data.observed[validation],
                                            validation_meta, evaluated)
        if fixed_pseudo is not None:
            fixed_conditional = conditional_diagnostics(
                validation_meta, evaluated, fixed_pseudo, data.vocabulary, config, width)
            scores["fixed_strata_conditional_mmd"] = fixed_conditional.mmd.mean()
            conditional["fixed_strata_mmd"] = fixed_conditional.mmd
        if diagnostics is not None:
            probes, _ = domain_probe_metrics(data, train_original, validation, train_output, evaluated)
            scores.update(probes)
            scores.update(evaluated_objective(data, validation, evaluated, config, diagnostics))
            train_scores = reconstruction_metrics(data.values[train_original], data.observed[train_original],
                                                   train_meta, train_output)
            train_scores.update(evaluated_objective(data, train_original, train_output, config, diagnostics))
            if supervised:
                logits = train_output["logits"]
                treatment_scores, _ = known_metrics(train_meta, logits.argmax(axis=1), softmax(logits, axis=1))
                train_scores.update(treatment_scores)
            history[-1].update({f"train_eval_{key}": value for key, value in train_scores.items()})
        if contrastive_weight is not None:
            metrics, _ = contrastive_evaluation(current, validation_meta, evaluated["mean"],
                                                config["contrastive_temperature"], contrastive_weight)
            scores.update({f"val_{key}" if key in ("supcon_loss", "weighted_supcon_loss") else key: value
                           for key, value in metrics.items()})
        return reference, scores, conditional

    def training_width(current):
        rng = np.random.default_rng(seed)
        sample = rng.choice(indices["train"], size=min(len(indices["train"]), 1024), replace=False)
        return float(losses.bandwidth(torch.from_numpy(output(current, sample)["mean"])))

    teacher = baseline = best_supervised = best_ramped_supervised = precontrastive = None
    pareto, history, evaluations, coverage, caches, class_history = [], [], [], [], [], []
    width, active, last_improved = None, False, 0
    fixed_pseudo = None
    adapting = alignment != "none" and config["alignment_weight"] > 0
    start = config["alignment_start"]
    end_ramp = start + config["alignment_warmup"] - 1
    training_supcon = supcon and config["contrastive_weight"] > 0
    matched_supcon = supervised and config["contrastive_weight"] > 0 and "contrastive_support" in data.audit
    end_contrastive_ramp = (config["contrastive_start"] + config["contrastive_warmup"] - 1
                            if matched_supcon else 1)
    status = "disabled" if not adapting else "alignment_start_not_reached"
    best_adapt_order = None

    def selection_order(scores):
        if not supervised:
            return (-scores["reconstruction_mse"],)
        if five_class:
            return scores["atlas_macro_f1"], scores["atlas_balanced_accuracy"], -scores["reconstruction_mse"]
        return source_order(scores)

    def pareto_objectives(candidate):
        if baseline_comparison:
            scores = candidate.scores
            return (*selection_order(scores), -scores["linear_holdout_directional_auc"],
                    -scores["rbf_holdout_directional_auc"])
        return (candidate.improvement, *source_order(candidate.scores))

    for epoch in range(1, config["epochs"] + 1):
        if adapting and epoch == start:
            baseline = best_ramped_supervised or best_supervised
            if (baseline_comparison or (baseline.scores["atlas_macro_f1"] >= config["min_source_f1"]
                    and baseline.scores["atlas_balanced_accuracy"] > 1 / len(data.vocabulary))):
                active = True
                status = ("no_adapted_checkpoint_met_reconstruction_tolerance" if baseline_comparison
                          else "no_candidate_improved_validation_alignment")
                model.load_state_dict(baseline.state)
                optimizer = ae_optimizer()
                width = training_width(model)
                if not baseline_comparison:
                    baseline.reference, baseline.scores, baseline.conditional = assessment(model, width)
                    _, _, _, fixed_pseudo = score_predictions(
                        output(model, validation), baseline.reference, data.vocabulary)
                if alignment == "conditional_mmd":
                    teacher = deepcopy(model).eval().requires_grad_(False)
            else:
                status = "source_quality_gate_failed"
        if teacher is not None and (epoch - start) % config["refresh_epochs"] == 0:
            reference, _, _ = assessment(teacher, width)
            target_rows = train_rows[target_train]
            scored, teacher_top, _, accepted = score_predictions(output(teacher, target_rows), reference, data.vocabulary)
            student_top = output(model, target_rows)["logits"].argmax(axis=1)
            pseudo[target_train.tolist()] = torch.as_tensor(accepted, device=device)
            frequencies = {f"accepted_{k}": int((accepted == k).sum()) for k in range(len(data.vocabulary))}
            reasons = {f"reason_{reason}": int(scored.rejection_reason.str.contains(reason).sum())
                       for reason in ("outside_class_radius", "prototype_disagreement", "low_probability", "low_margin")}
            coverage.append({"epoch": epoch, "accepted_fraction": (accepted >= 0).mean(),
                             "teacher_student_disagreement": (teacher_top != student_top).mean(),
                             "dvp_profiles": len(target_rows), **frequencies, **reasons})
            caches.append(scored.assign(sample_id=train.sample_id.to_numpy()[target_train], epoch=epoch))
        model.train()
        strength = config["alignment_weight"] * ramp(epoch, start, config["alignment_warmup"]) if active else 0
        batches, sampled = [], []
        for i, batch in enumerate(batching):
            sampled.extend(batch)
            batches.append(optimize_batch(
                model, optimizer, domain_optimizer, tensors, batch, pseudo, config, epoch, alignment, strength,
                supcon, width, i == 0 and epoch % config["gradient_diagnostic_every"] == 0,
                train_discriminator=baseline_comparison and adapting, contrastive_ids=contrastive_ids))
            if teacher is not None:
                update_teacher(teacher, model, config["ema_decay"])
        epoch_rows = train.iloc[sampled]
        train_stats = epoch_stats(batches)
        if supcon:
            known = epoch_rows.loc[epoch_rows.proteome.eq(0) & epoch_rows.treatment_index.ge(0)]
            train_stats.update(supcon_independent_groups=known.biological_group_id.nunique(),
                               supcon_unique_ancestors=known.lineage_id.nunique(),
                               supcon_unique_profiles=known.sample_id.nunique(),
                               atlas_draws=int(epoch_rows.proteome.eq(0).sum()),
                               dvp_draws=int(epoch_rows.proteome.eq(1).sum()))
            if train_stats["contrastive_weight"] and not train_stats["supcon_valid_anchors"]:
                raise ValueError(f"SupCon epoch {epoch} had no valid Atlas anchors across {len(batches)} batches. "
                                 "Check independent treatment support and increase the mixed-domain batch size.")
        history.append({"epoch": epoch, **train_stats,
                        **{f"atlas_class_draws_{k}": int(epoch_rows.treatment_index.eq(k).sum())
                           for k in range(len(data.vocabulary))},
                        **{f"unique_original_groups_{k}": epoch_rows.loc[
                            epoch_rows.proteome.eq(k) & ~epoch_rows.is_synthetic, "biological_group_id"].nunique()
                           for k in (0, 1)}})
        selected_model = teacher if teacher is not None else model
        if width is None:
            width = training_width(selected_model)
        diagnostics = ({key: history[-1][key] for key in
                        ("beta", "alignment_weight", "classification_weight", "l1_weight")}
                       if baseline_comparison else None)
        reference, scores, conditional = assessment(
            selected_model, width, fixed_pseudo, diagnostics=diagnostics,
            contrastive_weight=train_stats.get("contrastive_weight"))
        evaluations.append({"epoch": epoch, "phase": "adaptation" if active else "supervised", **scores})
        class_history.extend(conditional.assign(epoch=epoch).to_dict("records"))
        if not active and (best_supervised is None or selection_order(scores) > selection_order(best_supervised.scores)):
            best_supervised = snapshot(model, epoch, reference, scores, conditional, "student")
            last_improved = epoch
        if training_supcon and not active and epoch < config["contrastive_start"]:
            precontrastive = best_supervised
        if matched_supcon and not active:
            if epoch >= end_contrastive_ramp and (
                    best_ramped_supervised is None or
                    selection_order(scores) > selection_order(best_ramped_supervised.scores)):
                best_ramped_supervised = snapshot(model, epoch, reference, scores, conditional, "student")
                last_improved = epoch
        if active and epoch >= max(end_ramp, end_contrastive_ramp):
            if baseline_comparison:
                acceptable = scores["reconstruction_mse"] <= baseline.scores["reconstruction_mse"] * (
                    1 + config["reconstruction_tolerance"])
                improvement = 0.0 if acceptable else None
            else:
                improvement = candidate_improvement(scores, conditional, baseline, config)
            if improvement is not None:
                candidate = snapshot(selected_model, epoch, reference, scores, conditional,
                                     "ema_teacher" if teacher is not None else "student")
                candidate.improvement = improvement
                pareto_insert(pareto, candidate, pareto_objectives)
                order = selection_order(scores) if baseline_comparison else (improvement, *source_order(scores))
                if best_adapt_order is None or order > best_adapt_order:
                    best_adapt_order = order
                    last_improved = epoch
            if epoch - max(end_ramp, end_contrastive_ramp, config["kl_warmup"], last_improved,
                           config["early_stopping_start"]) >= config["patience"]:
                break
        if not active and (not adapting or epoch >= start):
            earliest = max(config["kl_warmup"], config["early_stopping_start"], end_contrastive_ramp)
            if epoch - max(earliest, last_improved) >= config["patience"]:
                break
    if pareto:
        if baseline_comparison:
            selected = max(pareto, key=lambda item: (*selection_order(item.scores), -item.epoch))
            status = "selected_fully_adapted_validation_checkpoint"
        else:
            selected = max(pareto, key=lambda item: (item.improvement, *source_order(item.scores), -item.epoch))
            status = "selected_using_predicted_target_strata"
    else:
        selected = best_ramped_supervised or best_supervised
    model.load_state_dict(selected.state)
    return model, selected, baseline, pareto, width, status, history, evaluations, coverage, caches, class_history, precontrastive
