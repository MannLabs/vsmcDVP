"""Atlas sample grouping and treatment F statistics."""

import re
from collections import defaultdict

import numpy as np
import pandas as pd


ATLAS_SELECTED_FILENAME = "VSMC_atlas_global_secretome_merged_filtered_imputed_genes_f_selected.tsv"
SAMPLE_COLUMN = re.compile(r"(?P<stimulus>.+)_(?P<arm>[ct])[1-5]")
STIMULUS_COUNT = 5
REPLICATES_PER_ARM = 5


def atlas_arm_indices(columns: pd.Index) -> list[tuple[np.ndarray, np.ndarray]]:
    """Return control and treated column positions for each atlas stimulus."""
    groups = defaultdict(list)
    for column in columns:
        match = SAMPLE_COLUMN.fullmatch(column)
        if match is None:
            raise ValueError(f"Invalid sample column name: {column}")
        groups[match["stimulus"], match["arm"]].append(column)

    stimuli = dict.fromkeys(stimulus for stimulus, _ in groups)
    if len(stimuli) != STIMULUS_COUNT or any(
        len(set(groups[stimulus, arm])) != REPLICATES_PER_ARM
        or len(groups[stimulus, arm]) != REPLICATES_PER_ARM
        for stimulus in stimuli
        for arm in ("c", "t")
    ):
        raise ValueError("Expected five stimuli with five control and five treated replicates each")

    return [
        (
            columns.get_indexer(groups[stimulus, "c"]),
            columns.get_indexer(groups[stimulus, "t"]),
        )
        for stimulus in stimuli
    ]


def treatment_f_statistics_by_arm(measurements, arms):
    """Compare stimulus-specific treatment means using pooled within-arm variance."""
    measurements = np.asarray(measurements, dtype=float)
    if not np.isfinite(measurements).all():
        raise ValueError("All sample measurements must be finite")

    treatment_ss = np.zeros(len(measurements))
    residual_ss = np.zeros(len(measurements))
    residual_df = 0
    for control_indices, treated_indices in arms:
        control = measurements[:, control_indices]
        treated = measurements[:, treated_indices]
        n_control, n_treated = control.shape[1], treated.shape[1]
        # Offsets preserve exact zero variance for constant arms.
        control_offsets = control - control[:, :1]
        treated_offsets = treated - treated[:, :1]
        effect = (
            treated[:, 0] - control[:, 0]
            + treated_offsets.mean(axis=1) - control_offsets.mean(axis=1)
        )
        treatment_ss += (n_control * n_treated / (n_control + n_treated)) * effect**2
        residual_ss += n_control * control_offsets.var(axis=1) + n_treated * treated_offsets.var(axis=1)
        residual_df += n_control + n_treated - 2
    if residual_df <= 0:
        raise ValueError("Training atlas arms need within-arm replication")
    return np.divide(
        treatment_ss / len(arms),
        residual_ss / residual_df,
        out=np.where(treatment_ss > 0, np.inf, 0.0),
        where=residual_ss > 0,
    )
