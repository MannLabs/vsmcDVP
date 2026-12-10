"""Compare PCA and conditional VAEs on the prepared atlas and DVP holdout."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits

from .cvae_inputs import OUTPUT
from .rank_preservation import group_weights


def evaluation_weights(metadata):
    weights = np.empty(len(metadata))
    for domain, column in (("atlas", "stimulus"), ("dvp", "plaque_id")):
        mask = metadata["domain"].eq(domain)
        weights[mask] = group_weights(metadata.loc[mask, column]) / 2
    return weights


def weighted_pca(values, train, weights, dimensions):
    center = np.average(values[train], axis=0, weights=weights)
    weighted = (values[train] - center) * np.sqrt(weights[:, None])
    _, _, components = np.linalg.svd(weighted, full_matrices=False)
    basis = components[:dimensions]
    embedding = (values - center) @ basis.T
    return embedding, embedding @ basis + center


def probes(embedding, labels, train, weights_train, weights_test, *, nonlinear=False):
    # Scale on the same training rows used to fit the independent probes.
    scaler = StandardScaler().fit(embedding[train], sample_weight=weights_train)
    values = scaler.transform(embedding)
    result = {}
    classifiers = {"linear": LogisticRegression(max_iter=1000)}
    if nonlinear:
        classifiers["rbf"] = SVC(kernel="rbf")
    for name, classifier in classifiers.items():
        classifier.fit(values[train], labels[train], sample_weight=weights_train * train.sum())
        predicted = classifier.predict(values[~train])
        result[f"{name}_balanced_accuracy"] = accuracy_score(
            labels[~train], predicted, sample_weight=weights_test
        )
        if nonlinear:
            result[f"{name}_auc"] = roc_auc_score(
                labels[~train], classifier.decision_function(values[~train]), sample_weight=weights_test
            )
    return result


def association_rows(embedding, metadata, run, scale):
    held_out = metadata.query("domain == 'dvp' and split == 'test'")
    latent = embedding.loc[held_out.index]
    rows = []
    for field in held_out.filter(like="annotation_"):
        annotation = held_out[field].replace("", np.nan).dropna()
        scores = pd.to_numeric(annotation, errors="coerce")
        comparison = "numeric"
        if scores.isna().any():
            categories = sorted(annotation.unique())
            if len(categories) != 2:
                continue
            comparison = f"{categories[0]}=0, {categories[1]}=1"
            scores = annotation.map({category: i for i, category in enumerate(categories)})
        scored = latent.loc[scores.index].assign(annotation=scores)
        per_plaque = scored.groupby(held_out["plaque_id"]).mean()
        if len(per_plaque) < 3 or per_plaque["annotation"].nunique() < 2:
            continue
        for coordinate in latent.columns:
            if per_plaque[coordinate].nunique() < 2:
                continue
            rows.append((scale, run, field, comparison, coordinate, len(per_plaque),
                         spearmanr(per_plaque[coordinate], per_plaque["annotation"]).statistic))
    return rows


def metrics(values, predicted, embedding, metadata, train, weights_train, weights_test):
    is_atlas = metadata["domain"].eq("atlas").to_numpy()
    result = {
        f"domain_{name}": score for name, score in probes(
            embedding, metadata["domain"].to_numpy(), train, weights_train, weights_test,
            nonlinear=True,
        ).items()
    }
    atlas_train = train[is_atlas]
    result.update({
        f"stimulus_{name}": score for name, score in probes(
            embedding[is_atlas], metadata.loc[is_atlas, "stimulus"].to_numpy(), atlas_train,
            weights_train[is_atlas[train]] * 2, weights_test[is_atlas[~train]] * 2,
        ).items()
    })
    for name, domain in (("atlas", is_atlas), ("dvp", ~is_atlas)):
        held_out = domain[~train]
        weight = weights_test[held_out]
        truth = values[~train][held_out]
        reconstruction = predicted[~train][held_out]
        domain_mean = np.average(values[train][domain[train]], axis=0,
                                 weights=weights_train[domain[train]])
        mse = np.average(np.square(truth - reconstruction).mean(axis=1), weights=weight)
        mean_mse = np.average(np.square(truth - domain_mean).mean(axis=1), weights=weight)
        result[f"{name}_reconstruction_mse"] = float(mse)
        result[f"{name}_reconstruction_vs_mean"] = float(mse / mean_mse) if mean_mse else np.nan
        z = embedding[~train][held_out]
        center = np.average(z, axis=0, weights=weight)
        variance = np.average(np.square(z - center), axis=0, weights=weight)
        result[f"{name}_active_latent_dimensions"] = int((variance > 1e-4).sum())
        result[f"{name}_latent_variance"] = float(variance.sum())
    return result


def evaluate(input_dir, output_dir, *, dimensions, epochs, batch_size, alignment, seed):
    from .cvae_model import fit_cvae

    metadata = pd.read_csv(input_dir / "sample_metadata.tsv", sep="\t", index_col="sample_id",
                           keep_default_na=False, dtype={"sample_id": str})
    metadata = metadata.loc[~metadata["arm"].eq("c")]
    train = metadata["split"].eq("train").to_numpy()
    weights_train = evaluation_weights(metadata.loc[train])
    weights_test = evaluation_weights(metadata.loc[~train])
    models = {"pca": None, "cvae_unaligned": 0.0, "cvae_adversarial": alignment}
    checks = []
    associations = []
    output_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_dir) as temporary, threadpool_limits(limits=4, user_api="blas"):
        stage = Path(temporary)
        for scale, suffix in (("referenced", ""), ("rms_scaled", "_rms_scaled")):
            atlas = pd.read_csv(input_dir / f"atlas{suffix}.tsv", sep="\t", index_col="sample_id")
            dvp = pd.read_csv(input_dir / f"dvp{suffix}.tsv", sep="\t", index_col="sample_id")
            if not atlas.columns.equals(dvp.columns) or set(metadata.index) != set(atlas.index) | set(dvp.index):
                raise ValueError("Both input matrices must match the sample metadata and use identical protein columns")
            values = pd.concat([atlas, dvp]).loc[metadata.index].to_numpy(dtype=float)
            domain = metadata["domain"].eq("dvp").to_numpy(dtype=int)
            if not np.isfinite(values).all() or dimensions > min(train.sum() - 1, values.shape[1]):
                raise ValueError("Finite inputs and enough training samples and proteins are required for the latent width")

            for model, strength in models.items():
                stem = f"{scale}_{model}"
                if strength is None:
                    embedding, predicted = weighted_pca(values, train, weights_train, dimensions)
                else:
                    embedding, predicted = fit_cvae(
                        values, domain, train, weights_train, dimensions=dimensions, epochs=epochs,
                        batch_size=batch_size, alignment=strength, seed=seed,
                        proteins=atlas.columns.tolist(), scale=scale,
                        checkpoint=stage / f"{stem}.pt",
                    )
                checks.append({"scale": scale, "model": model, "adversarial_weight": strength,
                               **metrics(values, predicted, embedding, metadata, train, weights_train, weights_test)})
                latent = pd.DataFrame(embedding, index=metadata.index,
                                      columns=[f"latent_{i + 1}" for i in range(dimensions)])
                latent.join(metadata).to_csv(stage / f"{stem}_embeddings.tsv", sep="\t")
                associations.extend(association_rows(latent, metadata, model, scale))
                print(f"Evaluated {scale} / {model}", flush=True)

        pd.DataFrame(checks).to_csv(stage / "metrics.tsv", sep="\t", index=False)
        pd.DataFrame(
            associations,
            columns=["scale", "model", "annotation", "coding", "coordinate", "n_test_plaques", "spearman_r"],
        ).to_csv(stage / "dvp_associations.tsv", sep="\t", index=False)
        configuration = {
            "input_dir": str(input_dir), "epochs": epochs, "latent_dimensions": dimensions,
            "batch_size": batch_size, "adversarial_weight": alignment, "seed": seed,
            "held_out_atlas_profiles": int((~train & metadata["domain"].eq("atlas")).sum()),
            "held_out_dvp_plaques": int(metadata.loc[~train, "plaque_id"].replace("", np.nan).nunique()),
            "dvp_annotation_columns": list(metadata.filter(like="annotation_").columns),
        }
        (stage / "evaluation_summary.json").write_text(json.dumps(configuration, indent=2) + "\n")
        for path in stage.iterdir():
            path.replace(output_dir / path.name)
    print(f"Evaluation saved to {output_dir}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=OUTPUT)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--latent-dim", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--adversarial-weight", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=13)
    args = parser.parse_args()
    if min(args.latent_dim, args.epochs, args.batch_size) < 1:
        parser.error("latent-dim, epochs and batch-size must be positive")
    if not np.isfinite(args.adversarial_weight) or args.adversarial_weight <= 0:
        parser.error("adversarial-weight must be a positive finite value")
    try:
        evaluate(args.input_dir, args.output_dir or args.input_dir / "evaluation",
                 dimensions=args.latent_dim, epochs=args.epochs, batch_size=args.batch_size,
                 alignment=args.adversarial_weight, seed=args.seed)
    except ModuleNotFoundError as error:
        if error.name != "torch":
            raise
        parser.error("PyTorch is required for evaluation. See docs/cvae_inputs.md for the CPU command.")


if __name__ == "__main__":
    main()


def binary_auc(labels, scores, weights=None):
    """Score the explicit DVP-positive orientation and its direction-free diagnostic."""
    if set(np.unique(labels)) != {0, 1}:
        return np.nan, np.nan
    auc = roc_auc_score(labels, scores, sample_weight=weights)
    return auc, max(auc, 1 - auc)


def heldout_domain_probes(embedding, labels, train, holdout, weights_train, weights_holdout):
    """Fit on training embeddings and evaluate only the explicitly selected holdout."""
    if (train & holdout).any():
        raise ValueError("Probe training and holdout masks overlap")
    if set(np.unique(labels[train])) != {0, 1}:
        raise ValueError("Domain probes require both training domains")
    result, distributions = {}, []
    features = {
        "linear": embedding,
        "quadratic": np.column_stack((embedding, embedding ** 2, np.linalg.norm(embedding, axis=1))),
        "rbf": embedding,
    }
    for name, values in features.items():
        varying = np.ptp(values[train], axis=0) > 0
        # A feature constant on all training profiles has no learned domain signal.
        values = values[:, varying] if varying.any() else np.zeros((len(values), 1))
        scaler = StandardScaler().fit(values[train], sample_weight=weights_train)
        fit = scaler.transform(values[train])
        classifier = SVC(kernel="rbf") if name == "rbf" else LogisticRegression(max_iter=1000)
        classifier.fit(fit, labels[train], sample_weight=weights_train * train.sum())
        if list(classifier.classes_) != [0, 1]:
            raise ValueError("Unexpected domain probe score orientation")
        for split, rows, weights in (("train", train, weights_train), ("holdout", holdout, weights_holdout)):
            if not rows.any():
                continue
            x = scaler.transform(values[rows])
            truth = labels[rows]
            scores = classifier.decision_function(x)
            predicted = classifier.predict(x)
            prefix = f"{name}_{split}"
            auc, directional = binary_auc(truth, scores, weights)
            result[f"{prefix}_auc"] = auc
            result[f"{prefix}_directional_auc"] = directional
            result[f"{prefix}_balanced_accuracy"] = accuracy_score(truth, predicted, sample_weight=weights)
            for actual, prediction, score, weight in zip(truth, predicted, scores, weights, strict=True):
                distributions.append({"probe": name, "partition": split, "proteome": actual,
                                      "predicted_domain": prediction, "dvp_score": score, "weight": weight})
    return result, distributions
