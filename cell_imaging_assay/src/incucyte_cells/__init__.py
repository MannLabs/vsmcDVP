"""Instance segmentation and whole-cell measurements for Incucyte composites."""

from .analyzer import CellAnalyzer, SegmentationResult
from .config import AnalysisConfig
from .tracking import (
    TrackingConfig,
    TrackingResult,
    area_matrix,
    parse_filename,
    position_matrices,
    track_cells,
    track_results,
)

__version__ = "0.1.0"
__all__ = [
    "AnalysisConfig",
    "CellAnalyzer",
    "SegmentationResult",
    "TrackingConfig",
    "TrackingResult",
    "__version__",
    "area_matrix",
    "parse_filename",
    "position_matrices",
    "track_cells",
    "track_results",
]
