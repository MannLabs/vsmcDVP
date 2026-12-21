"""Validated, serializable analysis settings."""

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class AnalysisConfig:
    """Areas use original-image pixels.

    ``model`` can also be a local Cellpose checkpoint path, avoiding downloads
    when already available.
    """

    model: str = "cpsam_v2"
    device: str = "cuda"
    min_area: int = 50
    flow_threshold: float = 0.4
    cellprob_threshold: float = 0.0
    exclude_border: bool = False
    batch_size: int = 4
    cpu_threads: int = 4
    trim_area_percent: float = 10.0
    enhance_contrast: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.enhance_contrast, bool):
            raise TypeError("enhance_contrast must be a boolean")
        if not isinstance(self.model, str) or not self.model.strip():
            raise ValueError("model must be a nonempty model name or checkpoint path")
        if self.device not in {"auto", "cpu", "cuda", "mps"}:
            raise ValueError("device must be auto, cpu, cuda, or mps")
        for name in ("min_area", "batch_size", "cpu_threads"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        for name in ("flow_threshold", "cellprob_threshold"):
            if not math.isfinite(getattr(self, name)):
                raise ValueError(f"{name} must be finite")
        if self.flow_threshold < 0:
            raise ValueError("flow_threshold must be nonnegative")
        if (
            isinstance(self.trim_area_percent, bool)
            or not isinstance(self.trim_area_percent, (int, float))
            or not math.isfinite(self.trim_area_percent)
            or not 0 <= self.trim_area_percent < 50
        ):
            raise ValueError("trim_area_percent must be finite and in [0, 50)")
