"""Plot Step 42 training metrics and grouped treatment benchmark reports."""

import argparse
from itertools import chain
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D


DEFAULT_INPUT = Path(__file__).resolve().parent / "data/final/cvae/step31_zscore"


def training_curve(path):
    history = pd.read_csv(path, sep="\t")
    main_losses = [("train_reconstruction_mse", "Training reconstruction MSE"),
                   ("train_objective", "Training objective")]
    head_losses = [("train_discriminator_ce", "Domain discriminator cross-entropy"),
                   ("train_treatment_ce", "Atlas treatment classifier cross-entropy"),
                   ("train_supcon_loss", "Atlas contrastive projection loss (SupCon)")]
    columns = ["epoch", *(column for column, _ in main_losses)]
    if not set(columns).issubset(history.columns) or history.empty:
        raise ValueError(f"{path}: expected epoch, train_reconstruction_mse and train_objective columns with data")
    head_losses = [(column, label) for column, label in head_losses if column in history]
    columns.extend(column for column, _ in head_losses)
    if not np.isfinite(history[columns].to_numpy(dtype=float)).all():
        raise ValueError(f"{path}: training metrics must be finite")

    for title, losses in (("Step 31 DA-CVAE training", main_losses), ("Auxiliary head training losses", head_losses)):
        if not losses:
            continue
        figure, axes = plt.subplots(1, len(losses), figsize=(max(8, 5 * len(losses)), 4),
                                   layout="constrained", squeeze=False)
        figure.suptitle(title)
        for axis, (column, label) in zip(axes.flat, losses, strict=True):
            axis.plot(history.epoch, history[column], color="#0072B2", marker="o" if len(history) == 1 else None)
            axis.set(xlabel="Epoch", title=label)
            axis.grid(axis="y", alpha=0.25)
        yield figure


def plot_treatment_domains(axis, points, *, vocabulary=()):
    treatments = (points["treatment"] if "treatment" in points else pd.Series("unknown", index=points.index))
    treatments = treatments.astype("string").str.strip().fillna("unknown")
    treatments = treatments.mask(treatments.str.casefold().isin(["", "unknown"]), "unknown")
    present = set(treatments)
    labels = list(dict.fromkeys([*vocabulary, *sorted(present - {"unknown"})]))
    labels = [label for label in labels if label != "unknown"]
    palette = plt.get_cmap("tab10" if len(labels) <= 10 else "tab20")
    colors = {label: palette(i % palette.N) for i, label in enumerate(labels)}
    colors["unknown"] = "0.60"

    domain_handles = []
    for domain, name, marker in ((0, "Atlas", "o"), (1, "DVP", "^")):
        rows = points.loc[points.proteome.eq(domain)]
        if rows.empty:
            continue
        for treatment, group in rows.groupby(treatments):
            axis.scatter(group.x, group.y, color=colors[treatment], marker=marker, s=16, alpha=0.7,
                         linewidths=0, zorder=2 if treatment == "unknown" else 3)
        domain_handles.append(Line2D([], [], linestyle="none", marker=marker, color="0.25",
                                     label=f"{name} ({len(rows):,})"))
    treatment_handles = [Line2D([], [], linestyle="none", marker="s", color=color,
                                label="Unknown" if label == "unknown" else label)
                         for label, color in colors.items() if label in present]
    axis.add_artist(axis.legend(handles=domain_handles, title="Domain", loc="best", frameon=False))
    axis.legend(handles=treatment_handles, title="Treatment", loc="upper left", bbox_to_anchor=(1, 1), frameon=False)


def inference_projection(path):
    table = pd.read_csv(path, sep="\t")
    columns = table.columns[table.columns.str.fullmatch(r"z_[1-9][0-9]*")]
    if table.empty or columns.empty or "proteome" not in table or not table.proteome.isin([0, 1]).all():
        raise ValueError(f"{path}: expected latent z_* columns and proteome codes 0 (Atlas) or 1 (DVP)")
    values = table[columns].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError(f"{path}: latent coordinates must be finite")

    if min(values.shape) >= 2 and np.ptp(values, axis=0).any():
        pca = PCA(n_components=2, svd_solver="full")
        x, y = pca.fit_transform(values).T
        pc1, pc2 = 100 * pca.explained_variance_ratio_
        xlabel, ylabel = f"PC 1 ({pc1:.1f}%)", f"PC 2 ({pc2:.1f}%)"
    else:
        x, xlabel = values[:, 0], columns[0]
        y, ylabel = (values[:, 1], columns[1]) if len(columns) >= 2 else (np.zeros(len(table)), "")

    figure, axis = plt.subplots(figsize=(8, 5), layout="constrained")
    plot_treatment_domains(axis, table.assign(x=x, y=y))
    axis.set(title="Step 40 inference embeddings", xlabel=xlabel, ylabel=ylabel)
    if not ylabel:
        axis.set_yticks([])
    axis.set_axisbelow(True)
    axis.grid(alpha=0.25)
    yield figure


def metric_pages(input_dir, checkpoints, *, exploratory=False):
    metrics = pd.read_csv(input_dir / "metrics.tsv", sep="\t")
    test = metrics.loc[metrics.split.eq("test")]
    figure, axes = plt.subplots(1, 2, figsize=(11, max(4, 2 + 0.3 * len(test))), layout="constrained")
    labels = test.model + " / seed " + test.seed.astype(str)
    y = np.arange(len(test))
    axes[0].plot(test.atlas_macro_f1, y - 0.10, "o", label="Macro-F1")
    axes[0].plot(test.atlas_balanced_accuracy, y + 0.10, "s", label="Balanced accuracy")
    axes[0].set(yticks=y, yticklabels=labels, xlim=(-0.03, 1.03), title="Held-out Atlas treatment")
    axes[0].legend()
    if "dvp_coverage" in test:
        axes[1].plot(test.dvp_coverage, y, "o")
    axes[1].set(yticks=y, yticklabels=[], xlim=(-0.03, 1.03), title="Held-out DVP acceptance coverage")
    figure.suptitle("Exploratory within-source Atlas row split" if exploratory
                    else "Grouped Step 31 treatment phenotype benchmark")
    yield figure

    for record in checkpoints:
        model_dir = (input_dir / record["path"]).parent
        history = pd.read_csv(model_dir / "validation_history.tsv", sep="\t")
        training = pd.read_csv(model_dir / "training_history.tsv", sep="\t")
        summary = pd.read_csv(model_dir / "metrics.tsv", sep="\t").query("split == 'test'").iloc[0]
        has_discriminator = "discriminator_ce" in training and training.discriminator_ce.notna().any()
        plot_count = 4 if has_discriminator else 3
        figure, axes = plt.subplots(1, plot_count, figsize=(4.3 * plot_count, 4), layout="constrained")
        axes[0].plot(training.epoch, training.reconstruction, label="Training batches")
        axes[0].plot(history.epoch, history.reconstruction_mse, label="Validation MSE")
        axes[0].set(xlabel="Epoch", title="Reconstruction")
        axes[0].legend(fontsize=8)
        if training.classification_ce.notna().any():
            axes[1].plot(training.epoch, training.classification_ce, label="Training batches")
            if "classification_ce" in history:
                axes[1].plot(history.epoch, history.classification_ce, label="Validation")
            axes[1].set(xlabel="Epoch", title="Labeled Atlas treatment CE")
            axes[1].legend(fontsize=8)
        else:
            axes[1].set_visible(False)
        for offset, (suffix, label) in zip((-0.15, 0.15), (("auc", "Raw AUC"),
                                                         ("directional_auc", "Direction-free AUC")), strict=True):
            axes[2].plot([summary[f"{probe}_holdout_{suffix}"] for probe in ("linear", "quadratic", "rbf")],
                         np.arange(3) + offset, "o", label=label)
        axes[2].axvline(0.5, color="0.5", linestyle="--")
        axes[2].set(yticks=range(3), yticklabels=["Linear", "Quadratic / norm", "RBF"], xlim=(-0.03, 1.03),
                    title="Independent domain test probes")
        axes[2].legend(fontsize=8)
        if has_discriminator:
            axes[3].plot(training.epoch, training.discriminator_ce, color="#0072B2")
            axes[3].axvline(record["epoch"], color="0.4", linestyle="--")
            axes[3].set(xlabel="Epoch", title="Domain discriminator cross-entropy")
        for axis in axes[:2]:
            axis.axvline(record["epoch"], color="0.4", linestyle="--")
        title = f"{record['model']} / seed {record['seed']} / epoch {record['epoch']}\n" + record["selection"].replace("_", " ")
        figure.suptitle(title)
        yield figure
        if "train_supcon_loss" in training:
            yield from supcon_pages(model_dir, training, history, record, title)
        if not (model_dir / "confusion_test.tsv").is_file():
            continue
        coverage = pd.read_csv(model_dir / "selective_test.tsv", sep="\t")
        confusion = pd.read_csv(model_dir / "confusion_test.tsv", sep="\t")
        conditional = pd.read_csv(model_dir / "conditional_alignment_test.tsv", sep="\t")
        plaques = pd.read_csv(model_dir / "plaques_test.tsv", sep="\t")
        figure, axes = plt.subplots(2, 3, figsize=(13, 8), layout="constrained")
        axis = axes[0, 0]
        axis.plot(history.epoch, history.atlas_macro_f1, label="Atlas macro-F1")
        axis.plot(history.epoch, history.dvp_coverage, label="DVP coverage")
        axis.axvline(record["epoch"], color="0.4", linestyle="--")
        axis.set(xlabel="Epoch", ylim=(-0.03, 1.03), title="Validation")
        axis.legend(fontsize=8)
        axis = axes[0, 1]
        confidence = coverage.loc[coverage.rule.ne("deployed")]
        deployed = coverage.loc[coverage.rule.eq("deployed")]
        axis.plot(confidence.known_coverage, confidence.known_selective_accuracy, label="Confidence thresholds")
        axis.plot(deployed.known_coverage, deployed.known_selective_accuracy, "o", label="Deployed rule")
        axis.set(xlim=(-0.03, 1.03), ylim=(-0.03, 1.03), xlabel="Known Atlas coverage",
                 ylabel="Selective accuracy", title="Atlas test selectivity")
        axis.legend(fontsize=8)
        axis = axes[0, 2]
        treatments = confusion.columns[2:]
        values = confusion[treatments].to_numpy(dtype=float)
        values /= values.sum(axis=1, keepdims=True).clip(1e-12)
        image = axis.imshow(values, vmin=0, vmax=1, cmap="Blues")
        axis.set(xticks=range(len(treatments)), yticks=range(len(treatments)),
                 xticklabels=treatments, yticklabels=treatments, title="Atlas test confusion")
        axis.tick_params(axis="x", labelrotation=60)
        figure.colorbar(image, ax=axis, shrink=0.65)
        axis = axes[1, 0]
        axis.bar(plaques.biological_group_id.astype(str), plaques.accepted)
        axis.set(ylim=(0, 1), ylabel="Fraction accepted", title="DVP test plaques")
        axis.tick_params(axis="x", labelrotation=45)
        axis = axes[1, 1]
        available = conditional.loc[conditional.supported]
        if len(available):
            axis.bar(available.treatment, available.mmd)
        else:
            axis.text(0.5, 0.5, "Insufficient shared class support", ha="center", transform=axis.transAxes)
            axis.set_xticks([])
        axis.set(title="Test MMD within predicted DVP strata", ylabel="MMD²")
        axis.tick_params(axis="x", labelrotation=45)
        axis = axes[1, 2]
        matrix = pd.read_csv(model_dir / "confusion_validation.tsv", sep="\t")[treatments].to_numpy(dtype=float)
        matrix /= matrix.sum(axis=1, keepdims=True).clip(1e-12)
        image = axis.imshow(matrix, vmin=0, vmax=1, cmap="Blues")
        axis.set(xticks=range(len(treatments)), yticks=range(len(treatments)),
                 xticklabels=treatments, yticklabels=treatments, title="Atlas validation confusion")
        axis.tick_params(axis="x", labelrotation=60)
        figure.colorbar(image, ax=axis, shrink=0.65)
        figure.suptitle(f"{record['model']} / seed {record['seed']} / epoch {record['epoch']}\n"
                        + record["selection"].replace("_", " "))
        if exploratory:
            figure.suptitle(f"{record['model']} / seed {record['seed']} / exploratory within-source Atlas row split")
        yield figure


def supcon_pages(model_dir, training, validation, record, title):
    figure, axes = plt.subplots(2, 3, figsize=(13, 7), layout="constrained")
    for axis, table, split, loss, weighted in (
            (axes[0, 0], training, "Training", "train_supcon_loss", "weighted_train_supcon_loss"),
            (axes[0, 1], validation, "Validation", "val_supcon_loss", "val_weighted_supcon_loss")):
        if table[loss].notna().any():
            axis.plot(table.epoch, table[loss], label="Raw")
            axis.plot(table.epoch, table[weighted], label="Weighted")
            axis.legend()
        else:
            axis.text(0.5, 0.5, "Loss unavailable", ha="center", transform=axis.transAxes)
        axis.set(title=f"{split} Atlas SupCon loss")
    axes[0, 2].plot(training.epoch, training.contrastive_weight, color="#0072B2")
    axes[0, 2].set(title="SupCon weight")
    for table, label in ((training, "Training"), (validation, "Validation")):
        if "supcon_valid_fraction" in table:
            axes[1, 0].plot(table.epoch, table.supcon_valid_fraction, label=label)
    axes[1, 0].set(title="Valid Atlas anchor fraction", ylim=(-0.03, 1.03))
    axes[1, 0].legend()
    for key, label in (("positive", "Positive"), ("negative", "Negative")):
        axes[1, 1].plot(validation.epoch, validation[f"supcon_mean_{key}s_per_valid_anchor"], label=label)
    axes[1, 1].set(title="Validation pairs per valid anchor")
    axes[1, 1].legend()
    axes[1, 2].plot(validation.epoch, validation.atlas_mean_1nn_balanced_accuracy, color="#0072B2")
    axes[1, 2].set(title="Validation Atlas 1-NN in full mean space", ylim=(-0.03, 1.03),
                   ylabel="Balanced accuracy")
    for axis in axes.flat:
        axis.set(xlabel="Epoch")
        axis.axvline(record["epoch"], color="0.4", linestyle="--")
    figure.suptitle(title)
    yield figure

    figure, axes = plt.subplots(2, 2, figsize=(10, 7), layout="constrained", sharex=True)
    for split, row in zip(("validation", "test"), axes, strict=True):
        table = pd.read_csv(model_dir / f"supcon_cosine_{split}.tsv", sep="\t")
        for space, label, axis in zip(("mean", "projection"), ("posterior mean", "normalized projection"),
                                      row, strict=True):
            for pair, item in table.loc[table.space.eq(space)].groupby("pair"):
                axis.stairs(item.fraction, np.r_[item.left, item.right.iloc[-1]], label=pair.capitalize())
            if table.empty:
                axis.text(0.5, 0.5, "No supported Atlas pairs", ha="center", transform=axis.transAxes)
            else:
                axis.legend()
            axis.set(title=f"Atlas {split} / {label}", xlabel="Cosine similarity", ylabel="Group-weighted fraction")
    figure.suptitle(title)
    yield figure


def projection_pages(input_dir, checkpoints, vocabulary, *, exploratory=False, domain_pages=False):
    for record in checkpoints:
        model_dir = (input_dir / record["path"]).parent
        for projection in ("pca", "umap"):
            if not (model_dir / f"{projection}_test.tsv").exists():
                continue
            figure, axes = plt.subplots(2, 2, figsize=(11, 8), layout="constrained", sharex=True, sharey=True)
            colors = plt.get_cmap("tab20")
            color_by_treatment = {label: colors(i % 20) for i, label in enumerate(vocabulary)}
            for row, split in zip(axes, ("validation", "test"), strict=True):
                points = pd.read_csv(model_dir / f"{projection}_{split}.tsv", sep="\t", keep_default_na=False)
                atlas = points.loc[points.proteome.eq(0)]
                for label, item in atlas.groupby("treatment"):
                    row[0].scatter(item.x, item.y, s=12, label=label,
                                   color=color_by_treatment.get(label, "black"))
                target = points.loc[points.proteome.eq(1)]
                for (status, label), item in target.groupby(["status", "predicted_treatment"]):
                    row[1].scatter(item.x, item.y, s=12, label=label if status == "accepted" else status,
                                   color=color_by_treatment.get(label, "black") if status == "accepted" else "0.55",
                                   marker="o" if status == "accepted" else "x" if status == "ambiguous" else "+")
                for axis, domain in zip(row, ("Atlas", "DVP"), strict=True):
                    label_source = ("observed treatment" if domain == "Atlas" else
                                    "phenotype predictions" if target.status.ne("unscored").any() else "unscored")
                    axis.set_title(f"{domain} {split} / {label_source}")
                    handle, label = axis.get_legend_handles_labels()
                    unique = dict(zip(label, handle))
                    axis.legend(unique.values(), unique.keys(), loc="best", fontsize=8)
            title = f"{record['model']} / seed {record['seed']} / training-fitted posterior-mean {projection.upper()}"
            if exploratory:
                title += " / exploratory Atlas row split"
            figure.suptitle(title)
            yield figure
            if domain_pages:
                figure, axes = plt.subplots(1, 2, figsize=(14, 4.5), layout="constrained", sharex=True, sharey=True)
                for axis, split in zip(axes, ("validation", "test"), strict=True):
                    points = pd.read_csv(model_dir / f"{projection}_{split}.tsv", sep="\t")
                    plot_treatment_domains(axis, points, vocabulary=vocabulary)
                    axis.set(title=split.capitalize())
                figure.suptitle(title)
                yield figure


def write_report(input_dir, output=None, *, projections_only=False, embeddings=None):
    summary_path = input_dir / "run_summary.json"
    summary = json.loads(summary_path.read_text()) if embeddings is None and summary_path.is_file() else {}
    exploratory = summary.get("workflow") == "treatment_exploratory_step31"
    default_name = "training_evaluation.pdf"
    if exploratory or summary.get("workflow") == "treatment_supervised_step31":
        title = "Step 31 grouped treatment benchmark"
        records = json.loads((input_dir / "checkpoint_manifest.json").read_text())
        checkpoints = [record for record in records if record["kind"] == "selected"]
        pages = projection_pages(input_dir, checkpoints, summary["classes"], exploratory=exploratory,
                                 domain_pages=projections_only or bool(summary.get("contrastive_support")))
        if projections_only:
            default_name = "pca_umap_embeddings.pdf"
        else:
            pages = chain(metric_pages(input_dir, checkpoints, exploratory=exploratory), pages)
    elif projections_only:
        title = "Step 40 inference embeddings"
        default_name = "pca_embeddings.pdf"
        pages = inference_projection(embeddings or input_dir / "inference_embeddings.tsv")
    elif summary.get("scale") == "step31_zscore":
        title = "Step 31 DA-CVAE training"
        pages = training_curve(input_dir / "training_history.tsv")
    else:
        raise ValueError(f"{input_dir}: expected a Step 42 output directory")

    output = output or input_dir / default_name
    if output.suffix.lower() != ".pdf":
        raise ValueError("output must end in .pdf")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as directory:
        staged = Path(directory) / "report.pdf"
        with PdfPages(staged, metadata={"Title": title}) as pdf:
            save_pages(pdf, pages)
            if pdf.get_pagecount() == 0:
                raise ValueError(f"{input_dir}: no saved CVAE projections to plot")
        staged.replace(output)
    return output


def save_pages(pdf, figures):
    for figure in figures:
        try:
            pdf.savefig(figure)
        finally:
            plt.close(figure)


def main(description=__doc__, *, projections_only=False):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT, help="directory with the saved TSVs")
    if projections_only:
        parser.add_argument("--embeddings", type=Path, help="Step 40 embeddings TSV at a custom path")
    default_name = "pca_embeddings.pdf or pca_umap_embeddings.pdf" if projections_only else "training_evaluation.pdf"
    parser.add_argument("--output", type=Path, help=f"PDF path (default: {default_name} in the input directory)")
    args = parser.parse_args()
    embeddings = getattr(args, "embeddings", None)
    input_dir = embeddings.parent if embeddings is not None else args.input_dir
    try:
        output = write_report(input_dir, args.output, projections_only=projections_only, embeddings=embeddings)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
