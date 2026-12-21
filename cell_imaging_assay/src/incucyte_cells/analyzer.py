"""Model adapter and whole-cell measurements at native resolution."""

import hashlib
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import numpy as np
import pandas as pd
from scipy import ndimage
from skimage.measure import regionprops

from .config import AnalysisConfig
from .images import enhance_contrast, read_image, validate_image

LOG = logging.getLogger("incucyte_cells")

SHAPE_COLUMNS = [
    "major_axis_length_px",
    "minor_axis_length_px",
    "feret_diameter_max_px",
    "eccentricity",
    "solidity",
    "extent",
]
CELL_COLUMNS = ["image_name", "cell_id", "x", "y", "area_px", "touches_border", *SHAPE_COLUMNS]
CELL_DTYPES = {
    "image_name": "string",
    "cell_id": "int64",
    "x": "float64",
    "y": "float64",
    "area_px": "int64",
    "touches_border": "bool",
    **dict.fromkeys(SHAPE_COLUMNS, "float64"),
}


def empty_cells() -> pd.DataFrame:
    """An empty measurement table with the same schema as nonempty results."""
    return pd.DataFrame({name: pd.Series(dtype=dtype) for name, dtype in CELL_DTYPES.items()})


class Segmenter(Protocol):
    def segment(self, image: np.ndarray) -> np.ndarray:
        """Return nonnegative integer instance labels with shape (height, width)."""
        ...


class CellposeSegmenter:
    """Lazy model creation allows measurements and tests without model downloads."""

    def __init__(self, config: AnalysisConfig):
        self.config = config
        self.model = None
        self.device: str | None = None
        self.checkpoint: str | None = None
        self.checkpoint_sha256: str | None = None

    def _load(self) -> None:
        import torch
        from cellpose import models

        requested = self.config.device
        if requested == "auto":
            requested = "cuda" if torch.cuda.is_available() else "cpu"
        if requested == "cuda" and not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA was requested but is unavailable. Run uv sync --locked to install "
                "CUDA-enabled PyTorch, and check that the NVIDIA driver and GPU are "
                "accessible. Use --device cpu to explicitly select CPU processing."
            )
        if requested == "mps" and not torch.backends.mps.is_available():
            raise RuntimeError("MPS was requested but is unavailable; use --device cpu")
        if requested == "cpu":
            torch.set_num_threads(self.config.cpu_threads)
        # Cellpose silently substitutes a default for an unknown model path.
        # Reject typos here rather than recording the wrong model in the manifest.
        if self.config.model not in models.MODEL_NAMES and not Path(self.config.model).is_file():
            raise ValueError(f"Unknown model or missing checkpoint: {self.config.model}")
        self.model = models.CellposeModel(
            pretrained_model=self.config.model,
            device=torch.device(requested),
            use_bfloat16=requested == "cuda" and torch.cuda.is_bf16_supported(),
        )
        self.device = requested
        LOG.info(
            "Cellpose inference device: %s%s",
            self.device,
            f" ({torch.cuda.get_device_name()})" if requested == "cuda" else "",
        )
        self.checkpoint = str(Path(self.model.pretrained_model).resolve())
        with Path(self.checkpoint).open("rb") as checkpoint_file:
            self.checkpoint_sha256 = hashlib.file_digest(checkpoint_file, "sha256").hexdigest()

    def segment(self, image: np.ndarray) -> np.ndarray:
        if self.model is None:
            self._load()
        labels, *_ = self.model.eval(
            image,
            channel_axis=-1,
            # Both original and enhanced images are uint8, not model-scaled floats.
            normalize=True,
            batch_size=self.config.batch_size,
            resample=True,
            flow_threshold=self.config.flow_threshold,
            cellprob_threshold=self.config.cellprob_threshold,
            # Apply our explicit area filter after inference in original pixels.
            min_size=1,
        )
        return labels


@dataclass
class SegmentationResult:
    """Masks and measurements share contiguous IDs, with zero as background.

    pre_trim holds the view after size/border filtering, before area-tail trimming.
    Its IDs are local to that view and may differ from the retained result IDs.
    overlay_stages contains steps 1 and 2 with just IDs and centroid columns.
    """

    labels: np.ndarray
    cells: pd.DataFrame
    pre_trim: "SegmentationResult | None" = None
    overlay_stages: dict[int, "SegmentationResult"] = field(default_factory=dict)
    enhanced_image: np.ndarray | None = None


def measure_cells(
    image: np.ndarray,
    labels: np.ndarray,
    config: AnalysisConfig,
    image_name: str = "array",
) -> SegmentationResult:
    """Filter whole instances and measure their geometric, unweighted centroids.

    Area tails are trimmed per image after minimum-area and border filtering,
    rounding each tail's removal count down. Ties are ordered by input instance ID.
    Returned cell IDs are contiguous in ascending order of input instance ID.
    """
    validate_image(image)
    labels = np.asarray(labels)
    if labels.shape != image.shape[:2]:
        raise ValueError("Segmenter labels must match the original image height and width")
    if not np.issubdtype(labels.dtype, np.integer) or np.any(labels < 0):
        raise ValueError("Segmenter labels must be nonnegative integers")

    # Compress IDs before bincount, so sparse IDs cannot cause excessive allocation.
    ids, inverse = np.unique(labels, return_inverse=True)
    inverse = inverse.ravel()
    dense = inverse.reshape(labels.shape)
    areas = np.bincount(inverse)
    border_ids = np.unique(np.concatenate((dense[0], dense[-1], dense[:, 0], dense[:, -1])))
    border = np.zeros(len(ids), dtype=bool)
    border[border_ids] = True

    def snapshot(selected: np.ndarray) -> SegmentationResult:
        """Keep only IDs and centroids needed to draw an intermediate view."""
        mapping = np.zeros(len(ids), dtype=np.int32)
        mapping[selected] = np.arange(1, len(selected) + 1, dtype=np.int32)
        centers = (
            np.asarray(ndimage.center_of_mass(np.ones(labels.shape), dense, selected))
            if len(selected)
            else np.empty((0, 2))
        )
        table = pd.DataFrame(
            {
                "cell_id": np.arange(1, len(selected) + 1, dtype=np.int64),
                "x": centers[:, 1],
                "y": centers[:, 0],
            }
        )
        return SegmentationResult(mapping[dense], table)

    stages = {1: snapshot(np.flatnonzero(ids != 0))}
    keep = (ids != 0) & (areas >= config.min_area)
    stages[2] = snapshot(np.flatnonzero(keep))
    if config.exclude_border:
        keep &= ~border
    kept = np.flatnonzero(keep)
    lookup = np.zeros(len(ids), dtype=np.int32)
    lookup[kept] = np.arange(1, len(kept) + 1, dtype=np.int32)
    output_labels = lookup[dense]
    if not len(kept):
        return SegmentationResult(
            output_labels,
            empty_cells(),
            pre_trim=SegmentationResult(output_labels, empty_cells()),
            overlay_stages=stages,
        )

    # ndimage returns (row, column), explicitly reversed for the public x/y contract.
    centers = np.asarray(ndimage.center_of_mass(np.ones(labels.shape), dense, kept))
    # Work on contiguous retained IDs: regionprops uses one bounding box per ID.
    # Ellipse axes are based on unweighted second moments, not image intensity.
    shapes = [
        {
            "major_axis_length_px": region.axis_major_length,
            "minor_axis_length_px": region.axis_minor_length,
            "feret_diameter_max_px": region.feret_diameter_max,
            "eccentricity": region.eccentricity,
            "solidity": region.solidity,
            "extent": region.extent,
        }
        for region in regionprops(output_labels)
    ]
    cells = pd.DataFrame(
        {
            "image_name": image_name,
            "cell_id": np.arange(1, len(kept) + 1),
            "x": centers[:, 1],
            "y": centers[:, 0],
            "area_px": areas[kept],
            "touches_border": border[kept],
            **{name: [shape[name] for shape in shapes] for name in SHAPE_COLUMNS},
        }
    ).astype(CELL_DTYPES)
    pre_trim = SegmentationResult(output_labels, cells.copy())
    trim_count = int(len(kept) * config.trim_area_percent / 100)
    if trim_count:
        ranked = np.argsort(areas[kept], kind="stable")
        retained = np.sort(ranked[trim_count:-trim_count])
        lookup = np.zeros(len(kept) + 1, dtype=np.int32)
        lookup[retained + 1] = np.arange(1, len(retained) + 1, dtype=np.int32)
        output_labels = lookup[output_labels]
        cells = cells.iloc[retained].copy().reset_index(drop=True)
        cells["cell_id"] = np.arange(1, len(retained) + 1, dtype=np.int64)
    return SegmentationResult(output_labels, cells, pre_trim=pre_trim, overlay_stages=stages)


class CellAnalyzer:
    """Reuse one pretrained model across calls to :meth:`analyze`.

    A custom ``segmenter`` implementing ``segment(image)`` may be injected for
    testing or for evaluating another segmentation backend.
    """

    def __init__(self, config: AnalysisConfig | None = None, *, segmenter: Segmenter | None = None):
        self.config = config or AnalysisConfig()
        self.segmenter = segmenter if segmenter is not None else CellposeSegmenter(self.config)

    def analyze(self, image_or_path: np.ndarray | str | Path) -> SegmentationResult:
        if isinstance(image_or_path, (str, Path)):
            image = read_image(image_or_path)
            name = Path(image_or_path).name
        else:
            image = np.asarray(image_or_path)
            validate_image(image)
            name = "array"
        enhanced = enhance_contrast(image) if self.config.enhance_contrast else None
        labels = self.segmenter.segment(enhanced if enhanced is not None else image)
        result = measure_cells(image, labels, self.config, name)
        result.enhanced_image = enhanced
        return result
