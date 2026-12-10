"""Diagnostic PDF for Step 50."""

import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure

from .rf_treatment import CLASSES, CONFIDENCE


def write_report(path, predictions, plaques, report, confusion, importance):
    scope = report["evaluation_scope"].replace("_", " ")
    colors = ("#1b6ca8", "#d56a24", "#3d8d69", "#b54a66", "#7061a8")
    with PdfPages(path) as pdf:
        page = Figure(figsize=(10.5, 7.5), layout="constrained")
        page.suptitle(f"DVP treatment-like scores · {scope}")
        plots = page.subplots(2, 2).ravel()
        counts = report["dvp"]["predicted_class_counts"]
        plots[0].bar(CLASSES, list(counts.values()), color=colors)
        plots[0].tick_params(axis="x", labelrotation=25)
        plots[0].set(title="Top-scoring Atlas class", ylabel="DVP niches")
        for ax, column, label in zip(plots[1:], CONFIDENCE,
                                     ("Maximum score", "Top-two margin", "Normalized entropy"), strict=True):
            ax.hist(predictions[column], bins=np.linspace(0, 1, 21), color="#1b6ca8")
            ax.set(xlabel=label, ylabel="DVP niches", xlim=(0, 1))
        pdf.savefig(page)

        if not plaques.empty:
            page = Figure(figsize=(10.5, max(5, len(plaques) * 0.22 + 2)), layout="constrained")
            ax = page.subplots()
            offset = np.zeros(len(plaques))
            for color, label in zip(colors, CLASSES, strict=True):
                fraction = plaques[f"fraction_{label}"].to_numpy()
                ax.barh(plaques.plaque_id, fraction, left=offset, label=label, color=color)
                offset += fraction
            ax.invert_yaxis()
            ax.set(title="Top-scoring Atlas classes by matched plaque",
                   xlabel="Fraction of scored niches", xlim=(0, 1), ylabel="Plaque")
            ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.06), ncols=len(CLASSES))
            pdf.savefig(page)

        if confusion is not None:
            page = Figure(figsize=(10.5, 5), layout="constrained")
            page.suptitle(f"Atlas evaluation · {scope}")
            ax, metrics = page.subplots(1, 2)
            heat = ax.imshow(confusion[1], vmin=0, vmax=1, cmap="Blues")
            ax.set(xticks=range(len(CLASSES)), xticklabels=CLASSES,
                   yticks=range(len(CLASSES)), yticklabels=CLASSES,
                   xlabel="Predicted treatment", ylabel="Observed treatment")
            ax.tick_params(axis="x", labelrotation=35)
            for (row, column), count in np.ndenumerate(confusion[0]):
                ax.text(column, row, str(count), ha="center", va="center",
                        color="white" if confusion[1][row, column] > 0.55 else "black")
            page.colorbar(heat, ax=ax, label="Fraction of observed class")
            per_class = report["atlas_metrics"]["per_class"]
            rows = np.arange(len(CLASSES))
            for offset, (field, label, color) in enumerate(zip(
                    ("precision", "recall", "f1-score"), ("Precision", "Recall", "F1"), colors[:3], strict=True)):
                metrics.barh(rows + (offset - 1) * 0.24, [per_class[name][field] for name in CLASSES],
                             height=0.22, label=label, color=color)
            metrics.set(yticks=rows, yticklabels=CLASSES, xlim=(0, 1), xlabel="Profile-level score")
            metrics.invert_yaxis()
            metrics.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncols=3)
            pdf.savefig(page)

        if importance is not None:
            page = Figure(figsize=(10.5, max(4, len(importance) * 0.27 + 2)), layout="constrained")
            ax = page.subplots()
            ax.barh(importance.feature, importance.importance, color="#1b6ca8")
            ax.invert_yaxis()
            ax.set(title="Deployment forest latent feature importance", xlabel="Mean decrease in impurity",
                   ylabel="Checkpoint-specific latent coordinate")
            pdf.savefig(page)
