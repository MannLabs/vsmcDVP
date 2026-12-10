"""Align stimulus-specific atlas control means on the log₂ abundance scale."""

import numpy as np
import pandas as pd

from .atlas_selection import ATLAS_SELECTED_FILENAME, atlas_arm_indices


ATLAS_BASELINE_CORRECTED_FILENAME = (
    f"{ATLAS_SELECTED_FILENAME.removesuffix('.tsv')}_baseline_corrected_log2.tsv"
)


def correct_atlas_baselines(samples: pd.DataFrame, *, input_scale: str = "log2") -> pd.DataFrame:
    """Apply a shared protein-specific shift to both arms of each stimulus."""
    if input_scale not in ("log2", "linear"):
        raise ValueError(f"Unknown input scale: {input_scale}")
    if samples.empty:
        raise ValueError("Expected a nonempty atlas sample matrix")

    arms = atlas_arm_indices(samples.columns)
    values = samples.apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    invalid = ~np.isfinite(values)
    requirement = "finite measurements"
    if input_scale == "linear":
        invalid |= values <= 0
        requirement = "finite, positive measurements for linear input"
    if invalid.any():
        examples = ", ".join(
            f"{samples.index[row]!r} in {samples.columns[column]!r}"
            for row, column in np.argwhere(invalid)[:5]
        )
        raise ValueError(f"Expected {requirement}. Invalid measurements include {examples}")
    if input_scale == "linear":
        values = np.log2(values)

    control_means = np.column_stack([values[:, control].mean(axis=1) for control, _ in arms])
    consensus = control_means.mean(axis=1)
    corrected = values.copy()
    for group, (control, treated) in enumerate(arms):
        columns = np.concatenate((control, treated))
        corrected[:, columns] += (consensus - control_means[:, group])[:, None]

    return pd.DataFrame(corrected, index=samples.index, columns=samples.columns)
