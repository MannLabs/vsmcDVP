"""Fit and export control-referenced CVAE inputs from the two proteomes."""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from threadpoolctl import threadpool_limits

from .atlas_selection import treatment_f_statistics_by_arm
from .rank_preservation import (
    group_weights,
    omission_frequencies,
    rank_network,
    rank_scores,
    score_networks,
)

INTERIM = Path(__file__).resolve().parents[2] / "data/interim"
ATLAS = INTERIM / "VSMC_atlas_global_secretome_merged_filtered_imputed_genes_expanded.tsv"
DVP = INTERIM / "DVP_PG_matrix_filtered_imputed_log_genes_expanded.tsv"
OUTPUT = INTERIM.parent / "final/cvae/cellular"
ATLAS_SAMPLE = r"^(?P<stimulus>.+)_(?P<arm>[ct])[1-9][0-9]*$"
DVP_SAMPLE = r"^(?P<plaque_id>EK[1-9][0-9]*)(?:_repeat)?_Niche[1-9][0-9]*$"
PROFILE_KEYS = ["sample_id", "proteome"]
TREATMENT_VOCABULARY = ("cholesterol", "il1b", "osteogenic", "pdgfbb", "tgfb")
TREATMENT_CODES = {name: i for i, name in enumerate(TREATMENT_VOCABULARY)}
UNKNOWN_TREATMENT = -1


def tsv_header(path):
    with path.open(encoding="utf-8", newline="") as source:
        return next(csv.reader(source, delimiter="\t"), [])


def read_tsv(path: Path, first_columns: list[str], *, string_columns=()):
    header = tsv_header(path)
    if header[:len(first_columns)] != first_columns or not all(header) or len(set(header)) != len(header):
        raise ValueError(f"{path}: expected unique columns starting with {first_columns}")
    return pd.read_csv(
        path, sep="\t", keep_default_na=False, dtype={key: str for key in (*first_columns, *string_columns)},
    )


def normalize_treatments(labels):
    return labels.astype("string").str.strip().str.lower().fillna("unknown").replace("", "unknown")


def validate_treatments(metadata, vocabulary):
    labels = metadata.treatment
    valid = labels.isin([*vocabulary, "unknown"])
    if not valid.all():
        raise ValueError(f"Unsupported treatments: {labels[~valid].unique().tolist()}")
    if (metadata.proteome.eq(1) & labels.ne("unknown")).any():
        raise ValueError("DVP treatment labels must be unknown")


def read_profile_table(path, *, vocabulary=TREATMENT_VOCABULARY):
    frame = read_tsv(path, PROFILE_KEYS, string_columns=("treatment",))
    keys = PROFILE_KEYS
    if "treatment" in frame:
        if frame.columns[2] != "treatment":
            raise ValueError(f"{path}: treatment must immediately follow proteome")
        keys = [*keys, "treatment"]
    if frame.empty or not isinstance(frame.index, pd.RangeIndex):
        raise ValueError(f"{path}: expected profiles with matching TSV row widths")
    if not frame.sample_id.is_unique or frame.sample_id.str.strip().eq("").any():
        raise ValueError(f"{path}: sample_id must contain nonempty, unique values")
    if not frame.proteome.isin(["0", "1"]).all():
        raise ValueError(f"{path}: proteome must be 0 (Atlas) or 1 (DVP)")
    metadata = frame[keys].assign(proteome=frame.proteome.astype(int))
    if "treatment" in metadata:
        metadata["treatment"] = normalize_treatments(metadata.treatment)
        validate_treatments(metadata, vocabulary)
    measurements = frame.iloc[:, len(keys):]
    if measurements.columns.empty or not all(name.strip() for name in measurements.columns):
        raise ValueError(f"{path}: expected nonempty, unique protein names")
    manifest_fields = {"biological_group", "biological_group_id", "parent_ids", "is_synthetic",
                       "ancestor_id", "lineage_id", "split_group_id", "treatment_index"}
    if manifest_fields.intersection(measurements.columns):
        raise ValueError(f"{path}: group and lineage fields belong in the separate sample manifest")
    return metadata, measurements


def parse_samples(columns, pattern):
    metadata = columns.to_series().str.extract(pattern)
    invalid = metadata.isna().any(axis=1)
    if invalid.any():
        raise ValueError(f"Unrecognized sample IDs: {metadata.index[invalid].tolist()[:5]}")
    return metadata.rename_axis("sample_id")


def split_atlas(metadata, donors, fraction, seed):
    if donors is None:
        rng = np.random.default_rng(seed)
        held_out = []
        for _, group in metadata.groupby(["stimulus", "arm"], sort=False):
            if len(group) < 3:
                raise ValueError("Atlas profile holdout needs at least three samples per stimulus and arm")
            count = min(len(group) - 2, max(1, round(len(group) * fraction)))
            held_out.extend(rng.choice(group.index, size=count, replace=False))
        return metadata.index.isin(held_out)

    splitter = GroupShuffleSplit(n_splits=256, test_size=fraction, random_state=seed)
    stimuli = set(metadata["stimulus"])
    for train, test in splitter.split(metadata, groups=donors):
        counts = metadata.iloc[train].groupby(["stimulus", "arm"]).size()
        treated_test = metadata.iloc[test].query("arm == 't'")["stimulus"]
        if len(counts) == 2 * len(stimuli) and counts.min() >= 2 and set(treated_test) == stimuli:
            return metadata.index.isin(metadata.index[test])
    raise ValueError("No sampled donor split kept training controls and treatments and test treatments for every stimulus")


def align_gene_rows(atlas, dvp, atlas_meta, dvp_meta, proteome):
    if "proteome" in atlas:
        if not atlas["proteome"].isin(["cells", "secretome"]).all():
            raise ValueError("Atlas proteome values must be cells or secretome")
        if proteome == "cells":
            atlas = atlas.loc[atlas["proteome"].eq("cells")]
    elif proteome == "cells":
        raise ValueError("Cellular selection requires the expanded atlas TSV with its proteome column")

    atlas = atlas.loc[atlas["Genes"].isin(dvp["Genes"])]
    dvp = dvp.loc[dvp["Genes"].isin(atlas["Genes"])]
    for name, table in (("Atlas", atlas), ("DVP", dvp)):
        if not table["Genes"].str.fullmatch(r"[^;\s]+").all():
            raise ValueError(f"{name} requires one gene symbol per row")

    a = atlas[atlas_meta.index].astype(float)
    d = dvp[dvp_meta.index].astype(float)
    a_train = a.loc[:, atlas_meta["split"].eq("train")]
    d_train = d.loc[:, dvp_meta["split"].eq("train")]
    if not np.isfinite(d_train.to_numpy()).all():
        raise ValueError("DVP training measurements must be finite")
    arms = []
    fit_atlas = atlas_meta.loc[a_train.columns]
    for _, stimulus in fit_atlas.groupby("stimulus", sort=False):
        arms.append(tuple(
            a_train.columns.get_indexer(stimulus.index[stimulus["arm"].eq(arm)])
            for arm in ("c", "t")
        ))
    a_score = treatment_f_statistics_by_arm(a_train, arms)
    d_score = d_train.var(axis=1, ddof=0).to_numpy()

    # idxmax retains the first input row on a tie, as in the repository selectors.
    a_rows = pd.Series(a_score, index=atlas.index).groupby(atlas["Genes"], sort=False).idxmax()
    d_rows = pd.Series(d_score, index=dvp.index).groupby(dvp["Genes"], sort=False).idxmax()
    a_rows = a_rows.sort_values()
    d_rows = d_rows.reindex(a_rows.index)
    genes = a_rows.index
    if len(genes) < 4:
        raise ValueError("At least four shared proteins are needed for network scoring")
    provenance = pd.DataFrame({
        "atlas_tsv_row": a_rows + 2,
        "dvp_tsv_row": d_rows + 2,
        "atlas_proteome": atlas["proteome"].loc[a_rows].to_numpy() if "proteome" in atlas else "unknown",
    })
    return (
        a.loc[a_rows].set_axis(genes).T.rename_axis("sample_id"),
        d.loc[d_rows].set_axis(genes).T.rename_axis("sample_id"),
        provenance,
    )


def standardize_samples(profiles):
    values = profiles.to_numpy(dtype=float)
    sd = values.std(axis=1, ddof=0, keepdims=True)
    invalid = (~np.isfinite(values)).any(axis=1) | (sd[:, 0] <= 0) | ~np.isfinite(sd[:, 0])
    if invalid.any():
        raise ValueError(f"Nonfinite or constant profiles: {profiles.index[invalid].tolist()[:5]}")
    standardized = (values - values.mean(axis=1, keepdims=True)) / sd
    return pd.DataFrame(standardized, index=profiles.index, columns=profiles.columns)


@dataclass(frozen=True)
class ReferenceTransform:
    atlas_reference: pd.DataFrame
    dvp_reference: pd.Series
    proteins: pd.Index
    domain_rms: dict[str, float]

    @property
    def normalization_proteins(self):
        return self.dvp_reference.index

    def _standardize(self, profiles):
        if not profiles.columns.is_unique or len(self.normalization_proteins.difference(profiles.columns)):
            raise ValueError("Profiles must contain one measurement for each normalization protein")
        return standardize_samples(profiles.loc[:, self.normalization_proteins])

    def atlas(self, profiles, stimuli, *, rms_scaled=False):
        if not stimuli.index.equals(profiles.index):
            raise ValueError("Atlas stimulus labels must align with the sample IDs")
        if len(pd.Index(stimuli).difference(self.atlas_reference.index)):
            raise ValueError("An atlas stimulus has no fitted control reference")
        baseline = self.atlas_reference.loc[stimuli].set_axis(profiles.index)
        values = (self._standardize(profiles) - baseline).loc[:, self.proteins]
        return values / self.domain_rms["atlas"] if rms_scaled else values

    def dvp(self, profiles, *, rms_scaled=False):
        values = (self._standardize(profiles) - self.dvp_reference).loc[:, self.proteins]
        return values / self.domain_rms["dvp"] if rms_scaled else values

    @classmethod
    def load(cls, output_dir):
        output_dir = Path(output_dir)
        references = pd.read_csv(output_dir / "references.tsv", sep="\t", index_col=[0, 1],
                                 keep_default_na=False)
        summary = json.loads((output_dir / "input_summary.json").read_text(encoding="utf-8"))
        proteins = (output_dir / "selected_proteins.txt").read_text(encoding="utf-8").splitlines()
        return cls(references.loc["atlas"], references.loc[("dvp", "cohort")],
                   pd.Index(proteins), summary["training_rms"])


def fit_references(atlas, dvp, atlas_meta, dvp_meta):
    control_ids = atlas_meta.query("split == 'train' and arm == 'c'").index
    dvp_ids = dvp_meta.query("split == 'train'").index
    control_reference = (
        standardize_samples(atlas.loc[control_ids])
        .groupby(atlas_meta.loc[control_ids, "stimulus"], sort=False)
        .mean()
    )
    dvp_reference = (
        standardize_samples(dvp.loc[dvp_ids])
        .groupby(dvp_meta.loc[dvp_ids, "plaque_id"], sort=False)
        .mean()
        .mean()
    )
    return ReferenceTransform(control_reference, dvp_reference, dvp.columns, {})


def select_panel(atlas, dvp, stimuli, plaques, window):
    a_values, d_values = atlas.to_numpy(), dvp.to_numpy()
    a_groups, d_groups = stimuli.to_numpy(), plaques.to_numpy()
    # Cohort-centered model inputs retain differences between plaques. The
    # selection networks also retain these differences and balance group sizes.
    a_network = rank_network(a_values, a_groups, center_groups=False)
    d_network = rank_network(d_values, d_groups, center_groups=False)
    scores = score_networks(a_network, d_network)
    order, ranks = rank_scores(scores)
    frequencies = []
    for values, groups, other, domain in (
        (a_values, a_groups, d_network, "atlas"),
        (d_values, d_groups, a_network, "dvp"),
    ):
        frequencies.append(omission_frequencies(
            values, groups, other, adjust_groups=True, panel_sizes=(window,),
            domain=domain, center_groups=False,
        )[:, 0])
    a_frequency, d_frequency = frequencies
    top = order[:window]
    chosen = top[(scores[top] > 0) & (a_frequency[top] >= 0.8) & (d_frequency[top] >= 0.8)]
    if not len(chosen):
        raise ValueError("No protein passed the training network selection; try a larger --rank-window")
    diagnostics = pd.DataFrame({
        "preservation_score": scores,
        "rank": ranks,
        "atlas_omission_frequency": a_frequency,
        "dvp_omission_frequency": d_frequency,
        "selected": atlas.columns.isin(atlas.columns[chosen]),
    }, index=atlas.columns)
    return atlas.columns[chosen], diagnostics


def weighted_rms(profiles, groups):
    return float(np.sqrt(np.average(np.square(profiles.to_numpy()).mean(axis=1),
                                   weights=group_weights(groups))))


def read_annotations(path, metadata):
    with path.open(encoding="utf-8", newline="") as source:
        key = next(csv.reader(source, delimiter="\t"), [""])[0]
    if key not in {"sample_id", "plaque_id"}:
        raise ValueError("DVP annotations must start with sample_id or plaque_id")
    annotations = read_tsv(path, [key]).set_index(key)
    ids = metadata.index if key == "sample_id" else metadata["plaque_id"]
    if not annotations.index.is_unique or len(annotations.index.difference(pd.Index(ids))):
        raise ValueError("DVP annotations must have unique, known IDs")
    return annotations.reindex(ids).set_axis(metadata.index).add_prefix("annotation_")


def prepare(args):
    if not 0 < args.test_fraction < 1 or args.rank_window < 1:
        raise ValueError("Test fraction must be in (0, 1) and rank window must be positive")
    atlas = read_tsv(args.atlas, ["Genes"])
    dvp = read_tsv(args.dvp, ["Genes"])
    a_meta = parse_samples(atlas.columns.drop(["Genes", "proteome"], errors="ignore"), ATLAS_SAMPLE)
    d_meta = parse_samples(dvp.columns.drop("Genes"), DVP_SAMPLE)
    if a_meta["stimulus"].nunique() < 2:
        raise ValueError("The atlas must contain at least two stimuli")
    arm_counts = a_meta.groupby(["stimulus", "arm"]).size()
    if len(arm_counts) != 2 * a_meta["stimulus"].nunique():
        raise ValueError("Every atlas stimulus must include both controls and treated profiles")
    donors = None
    if args.atlas_donors:
        mapping = read_tsv(args.atlas_donors, ["sample_id", "donor_id"]).set_index("sample_id")
        if not mapping.index.is_unique or set(mapping.index) != set(a_meta.index):
            raise ValueError("Donor mapping must contain every atlas sample ID exactly once")
        donors = mapping["donor_id"].reindex(a_meta.index)
        if donors.str.strip().eq("").any():
            raise ValueError("Donor IDs must be nonempty")
        a_meta["donor_id"] = donors
    a_meta["split"] = np.where(split_atlas(a_meta, donors, args.test_fraction, args.seed), "test", "train")
    plaques = d_meta["plaque_id"].unique()
    if len(plaques) < 3:
        raise ValueError("At least three DVP plaques are needed for training and held-out evaluation")
    count = min(len(plaques) - 2, max(1, round(len(plaques) * args.test_fraction)))
    test_plaques = np.random.default_rng(args.seed).choice(plaques, size=count, replace=False)
    d_meta["split"] = np.where(d_meta["plaque_id"].isin(test_plaques), "test", "train")
    a_matrix, d_matrix, provenance = align_gene_rows(atlas, dvp, a_meta, d_meta, args.proteome)
    transform = fit_references(a_matrix, d_matrix, a_meta, d_meta)
    atlas_residuals = transform.atlas(a_matrix, a_meta["stimulus"])
    dvp_residuals = transform.dvp(d_matrix)
    a_train = a_meta.query("split == 'train' and arm == 't'")
    d_train = d_meta.query("split == 'train'")

    if args.panel_file:
        panel = pd.Index(args.panel_file.read_text(encoding="utf-8").split())
        if panel.empty or not panel.is_unique or len(panel.difference(transform.proteins)):
            raise ValueError("The fixed panel must contain unique normalization proteins only")
        diagnostics = pd.DataFrame({"selected": transform.proteins.isin(panel)}, index=transform.proteins)
    else:
        with threadpool_limits(limits=4, user_api="blas"):
            panel, diagnostics = select_panel(
                atlas_residuals.loc[a_train.index], dvp_residuals.loc[d_train.index],
                a_train["stimulus"], d_train["plaque_id"], args.rank_window,
            )
    atlas_residuals = atlas_residuals.loc[:, panel]
    dvp_residuals = dvp_residuals.loc[:, panel]
    controls = a_meta["arm"].eq("c")
    a_rms = weighted_rms(atlas_residuals.loc[a_train.index], a_train["stimulus"])
    d_rms = weighted_rms(dvp_residuals.loc[d_train.index], d_train["plaque_id"])
    if min(a_rms, d_rms) <= 0:
        raise ValueError("Each domain needs nonzero training RMS on the selected panel")

    if args.dvp_annotations:
        d_meta = d_meta.join(read_annotations(args.dvp_annotations, d_meta))
    metadata = pd.concat([a_meta.assign(domain="atlas"), d_meta.assign(domain="dvp")])
    refs = pd.concat({
        "atlas": transform.atlas_reference,
        "dvp": transform.dvp_reference.to_frame().T.set_axis(["cohort"]),
    }, names=["domain", "reference_id"])
    summary = {
        "atlas_source": str(args.atlas),
        "dvp_source": str(args.dvp),
        "atlas_donor_source": str(args.atlas_donors) if args.atlas_donors else None,
        "dvp_annotation_source": str(args.dvp_annotations) if args.dvp_annotations else None,
        "proteome": args.proteome,
        "seed": args.seed,
        "test_fraction_requested": args.test_fraction,
        "atlas_split": "donor" if donors is not None else "profile",
        "dvp_split": "plaque",
        "test_plaques": sorted(test_plaques.tolist()),
        "normalization_proteins": len(transform.proteins),
        "model_proteins": len(panel),
        "panel_selection": "fixed_exploratory" if args.panel_file else "training_network",
        "panel_file": str(args.panel_file) if args.panel_file else None,
        "rank_window": None if args.panel_file else args.rank_window,
        "atlas_preselected_rows": not atlas["Genes"].duplicated().any(),
        "dvp_preselected_rows": not dvp["Genes"].duplicated().any(),
        "upstream_imputation": "Supplied matrices are already imputed. Upstream imputation was not refit.",
        "training_rms": {"atlas": a_rms, "dvp": d_rms},
    }
    frames = {
        "atlas.tsv": atlas_residuals.loc[~controls],
        "atlas_controls.tsv": atlas_residuals.loc[controls],
        "dvp.tsv": dvp_residuals,
        "atlas_rms_scaled.tsv": atlas_residuals.loc[~controls] / a_rms,
        "dvp_rms_scaled.tsv": dvp_residuals / d_rms,
        "sample_metadata.tsv": metadata,
        "references.tsv": refs,
        "protein_selection.tsv": provenance.join(diagnostics),
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output_dir) as temporary:
        stage = Path(temporary)
        for name, frame in frames.items():
            frame.to_csv(stage / name, sep="\t")
        (stage / "selected_proteins.txt").write_text("\n".join(panel) + "\n", encoding="utf-8")
        (stage / "input_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        for path in stage.iterdir():
            path.replace(args.output_dir / path.name)
    print(f"Exported {(~controls).sum()} atlas treatments and {len(d_meta)} DVP neighborhoods "
          f"on {len(panel)} proteins to {args.output_dir}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--atlas", type=Path, default=ATLAS)
    parser.add_argument("--dvp", type=Path, default=DVP)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--proteome", choices=("cells", "merged"), default="cells")
    parser.add_argument("--atlas-donors", type=Path)
    parser.add_argument("--dvp-annotations", type=Path)
    parser.add_argument("--panel-file", type=Path)
    parser.add_argument("--rank-window", type=int, default=250)
    parser.add_argument("--test-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=13)
    args = parser.parse_args()
    if args.output_dir is None:
        args.output_dir = OUTPUT if args.proteome == "cells" else OUTPUT.with_name("merged")
    prepare(args)


if __name__ == "__main__":
    main()
