"""Time-aware, one-to-one instance tracking within Incucyte camera fields."""

import json
import logging
import math
import re
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile
from PIL import Image
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from .analyzer import CELL_COLUMNS, SegmentationResult
from .images import make_overlay, read_image, step_overlay_name

LOG = logging.getLogger("incucyte_cells")

_FILENAME = re.compile(
    r"^(?P<experiment>.+)_(?P<vial>[A-Za-z]+\d+)_(?P<sample>\d+)_"
    r"(?P<day>\d+)d(?P<hour>\d+)h(?P<minute>\d+)m\.(?:tif|tiff)$",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class FrameMetadata:
    image_name: str
    experiment: str
    vial: str
    sample: int
    day: int
    hour: int
    minute: int

    @property
    def elapsed_minutes(self) -> int:
        return self.day * 1440 + self.hour * 60 + self.minute

    @property
    def series_id(self) -> str:
        return f"{self.experiment}_{self.vial}_{self.sample}"


def parse_filename(name: str | Path) -> FrameMetadata:
    """Parse experiment, vial, sampled field, and elapsed acquisition time."""
    name = Path(name).name
    match = _FILENAME.fullmatch(name)
    if match is None:
        raise ValueError(
            f"Cannot parse time-course filename: {name}; expected EXPERIMENT_A1_1_00d00h00m.tif"
        )
    values = match.groupdict()
    numbers = {key: int(values[key]) for key in ("sample", "day", "hour", "minute")}
    if numbers["hour"] >= 24 or numbers["minute"] >= 60:
        raise ValueError(f"Invalid hour/minute in filename: {name}")
    return FrameMetadata(name, values["experiment"], values["vial"].upper(), **numbers)


def ordered_frames(names: Sequence[str]) -> list[FrameMetadata]:
    frames = [parse_filename(name) for name in names]
    if len({f.image_name for f in frames}) != len(frames):
        raise ValueError("Duplicate image filenames in time course")
    keys = [(f.experiment, f.vial, f.sample, f.elapsed_minutes) for f in frames]
    if len(set(keys)) != len(keys):
        raise ValueError("Duplicate acquisition time within an experiment/vial/sample series")
    return sorted(frames, key=lambda f: (f.experiment, f.vial, f.sample, f.elapsed_minutes))


@dataclass(frozen=True)
class TrackingConfig:
    max_speed_px_per_minute: float = 12.0
    max_gap_minutes: float = 10.0
    max_missing_frames: int = 1
    max_area_ratio: float = 4.0
    max_match_cost: float = 0.85
    ambiguity_margin: float = 0.10
    trim_displacement_percent: float = 10.0

    def __post_init__(self) -> None:
        for name in (
            "max_speed_px_per_minute",
            "max_gap_minutes",
            "max_area_ratio",
            "max_match_cost",
            "ambiguity_margin",
        ):
            if not math.isfinite(getattr(self, name)):
                raise ValueError(f"{name} must be finite")
        if self.max_speed_px_per_minute <= 0 or self.max_gap_minutes <= 0:
            raise ValueError("Tracking speed and time-gap limits must be positive")
        if self.max_area_ratio <= 1:
            raise ValueError("max_area_ratio must be greater than 1")
        if not 0 < self.max_match_cost <= 1 or not 0 <= self.ambiguity_margin <= 1:
            raise ValueError("Tracking cost must lie in (0, 1] and ambiguity margin in [0, 1]")
        if (
            isinstance(self.max_missing_frames, bool)
            or not isinstance(self.max_missing_frames, int)
            or self.max_missing_frames < 0
        ):
            raise ValueError("max_missing_frames must be a nonnegative integer")
        if (
            isinstance(self.trim_displacement_percent, bool)
            or not isinstance(self.trim_displacement_percent, (int, float))
            or not math.isfinite(self.trim_displacement_percent)
            or not 0 <= self.trim_displacement_percent < 100
        ):
            raise ValueError("trim_displacement_percent must be finite and in [0, 100)")


TRACK_DTYPES = {
    "experiment": "string",
    "vial": "string",
    "sample": "int64",
    "series_id": "string",
    "elapsed_minutes": "int64",
    "frame_index": "int64",
    "track_id": "int64",
    "link_status": "string",
    "previous_image_name": "string",
    "previous_cell_id": "Int64",
    "time_gap_minutes": "float64",
    "displacement_px": "float64",
    "mask_iou": "float64",
    "match_cost": "float64",
    "review_required": "bool",
    "tracking_note": "string",
}
TRACK_SUMMARY_COLUMNS = [
    "track_id",
    "series_id",
    "experiment",
    "vial",
    "sample",
    "first_time_minutes",
    "last_time_minutes",
    "duration_minutes",
    "n_observations",
    "has_review_flags",
]
FRAME_COLUMNS = [
    "image_name",
    "experiment",
    "vial",
    "sample",
    "series_id",
    "elapsed_minutes",
    "frame_index",
    "cell_count",
    "input_cell_count",
    "displacement_filtered",
    "new_tracks",
    "matched",
    "gap_closed",
    "review_required",
]


@dataclass
class TrackingResult:
    """Retained results plus observations before displacement trimming for step 5."""

    cells: pd.DataFrame
    tracks: pd.DataFrame
    frames: pd.DataFrame
    pre_displacement: pd.DataFrame | None = None


@dataclass
class _Track:
    track_id: int
    image_name: str
    cell_id: int
    time: float
    frame_index: int
    position: np.ndarray
    area: float
    velocity: np.ndarray
    observations: int
    mask: np.ndarray | None
    mask_index: int


def _load_mask(value: np.ndarray | str | Path | None, cells: pd.DataFrame) -> np.ndarray | None:
    if value is None:
        return None
    raw = tifffile.imread(value) if isinstance(value, (str, Path)) else np.asarray(value)
    if (
        raw.ndim != 2
        or min(raw.shape, default=0) == 0
        or not np.issubdtype(raw.dtype, np.integer)
        or np.any(raw < 0)
    ):
        raise ValueError("Tracking masks must be 2D nonnegative integer label images")
    ids = cells.cell_id.to_numpy()
    if not np.array_equal(np.unique(raw[raw > 0]), ids):
        raise ValueError("Tracking mask IDs do not match the per-frame measurement cell_id values")
    # Compress sparse local IDs without allocating an array indexed by the largest ID.
    dense = (np.searchsorted(ids, raw) + 1).astype(np.int32)
    dense[raw == 0] = 0
    areas = np.bincount(dense.ravel(), minlength=len(cells) + 1)[1:]
    if not np.array_equal(areas, cells.area_px.to_numpy()):
        raise ValueError("Tracking mask pixel areas disagree with the measurements")
    if len(cells) and (
        np.any(cells.x < 0)
        or np.any(cells.x > raw.shape[1] - 1)
        or np.any(cells.y < 0)
        or np.any(cells.y > raw.shape[0] - 1)
    ):
        raise ValueError("Cell centroids are outside the tracking mask dimensions")
    return dense


def _intersections(old: np.ndarray, new: np.ndarray, count: int) -> np.ndarray:
    return np.bincount(
        (old.astype(np.int64) * (count + 1) + new).ravel(),
        minlength=(int(old.max()) + 1) * (count + 1),
    ).reshape(-1, count + 1)


def track_cells(
    cells: pd.DataFrame,
    *,
    image_names: Sequence[str] | None = None,
    masks: Mapping[str, np.ndarray | str | Path] | None = None,
    config: TrackingConfig | None = None,
) -> TrackingResult:
    """Link cells in acquisition-time order, independently for each camera field.

    Supply ``image_names`` to include empty frames. ``masks`` may hold arrays or
    TIFF paths; paths are loaded sequentially. With masks omitted, the same
    assignment uses predicted centroid positions and area only. Input rows and
    local ``cell_id`` values are preserved for retained observations; ``track_id``
    is globally unique within this call. After assignment, the largest centroid
    displacements between consecutive acquired frames are trimmed per transition.
    Removed observations do not update track state. Ambiguous retained matches
    remain tentative and are flagged for review.
    pre_displacement preserves all detections with their assigned track IDs before
    the displacement filter, without changing the retained tracks' state.
    """
    config = config or TrackingConfig()
    required = {"image_name", "cell_id", "x", "y", "area_px"}
    if not required.issubset(cells.columns):
        raise ValueError(f"Missing tracking input columns: {sorted(required - set(cells.columns))}")
    if set(TRACK_DTYPES) & set(cells.columns):
        raise ValueError("Input already contains tracking columns; use original segmentation cells")
    if cells.image_name.isna().any() or cells.duplicated(["image_name", "cell_id"]).any():
        raise ValueError("Each detection needs a nonempty image name and unique per-frame cell_id")
    for name in ("cell_id", "x", "y", "area_px"):
        try:
            values = cells[name].to_numpy(dtype=float)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{name} must contain finite numeric values") from exc
        if not np.isfinite(values).all():
            raise ValueError(f"{name} must contain finite numeric values")
        if name in {"cell_id", "area_px"} and (
            np.any(values <= 0) or np.any(values != np.floor(values))
        ):
            raise ValueError(f"{name} must contain positive integers")
    names = list(image_names) if image_names is not None else cells.image_name.unique().tolist()
    frames = ordered_frames(names)
    if not set(cells.image_name).issubset({f.image_name for f in frames}):
        raise ValueError("Some measurement image names are absent from image_names")

    output, frame_rows, pre_displacement = [], [], []
    active: list[_Track] = []
    next_id, frame_index = 1, -1
    series = None
    shape = None
    for frame in frames:
        if frame.series_id != series:
            active, frame_index, shape = [], -1, None
            series = frame.series_id
        frame_index += 1
        current = cells[cells.image_name == frame.image_name].sort_values("cell_id").copy()
        current_mask = _load_mask(
            masks.get(frame.image_name) if masks is not None else None, current
        )
        if current_mask is not None:
            if shape is not None and current_mask.shape != shape:
                raise ValueError(f"Image dimensions changed within series {series}")
            shape = current_mask.shape
        active = [
            t
            for t in active
            if (
                frame.elapsed_minutes - t.time <= config.max_gap_minutes
                and frame_index - t.frame_index - 1 <= config.max_missing_frames
            )
        ]
        positions = current[["x", "y"]].to_numpy(dtype=float)
        areas = current.area_px.to_numpy(dtype=float)
        n, m = len(active), len(current)
        iou = np.zeros((n, m))
        intersection = np.zeros((n, m))
        mask_available = np.zeros((n, m), dtype=bool)
        assignments: dict[int, int] = {}
        costs = np.empty((n, m))
        valid = np.zeros((n, m), dtype=bool)
        if n and m:
            elapsed = np.array([frame.elapsed_minutes - t.time for t in active])
            old_positions = np.array([t.position for t in active])
            predicted = old_positions + np.array([t.velocity for t in active]) * elapsed[:, None]
            distance = cdist(predicted, positions)
            gates = config.max_speed_px_per_minute * elapsed
            ratios = np.array([t.area for t in active])[:, None] / areas[None, :]
            area_cost = np.abs(np.log(ratios)) / np.log(config.max_area_ratio)
            valid = (cdist(old_positions, positions) <= gates[:, None]) & (area_cost <= 1)
            if current_mask is not None:
                cached = {}
                for i, track in enumerate(active):
                    if track.mask is not None:
                        if track.image_name not in cached:
                            cached[track.image_name] = _intersections(track.mask, current_mask, m)
                        intersection[i] = cached[track.image_name][track.mask_index, 1:]
                        iou[i] = intersection[i] / (track.area + areas - intersection[i])
                        mask_available[i] = True
            motion_cost = np.minimum(distance / gates[:, None], 1)
            costs = np.where(
                mask_available,
                0.55 * (1 - iou) + 0.35 * motion_cost + 0.10 * area_cost,
                0.80 * motion_cost + 0.20 * area_cost,
            )
            costs += np.array([frame_index - t.frame_index - 1 for t in active])[:, None] * 0.05
            valid &= costs < config.max_match_cost
            # Dummy columns let each old track remain unmatched rather than forcing a bad link.
            augmented = np.full((n, m + n), config.max_match_cost)
            augmented[:, :m] = np.where(valid, costs, 1e6)
            row_ids, col_ids = linear_sum_assignment(augmented)
            assignments = {
                int(j): int(i)
                for i, j in zip(row_ids, col_ids, strict=True)
                if j < m and valid[i, j]
            }

        # Rank actual centroid travel, not distance from the motion prediction.
        # Gap closures span multiple acquired frames and are not comparable here.
        consecutive = [
            j for j, i in assignments.items() if active[i].frame_index == frame_index - 1
        ]
        ranked = sorted(
            consecutive,
            key=lambda j: (
                -float(np.linalg.norm(positions[j] - active[assignments[j]].position)),
                int(current.iloc[j].cell_id),
            ),
        )
        trim_count = int(len(ranked) * config.trim_displacement_percent / 100)
        excluded = set(ranked[:trim_count])
        excluded_tracks = {j: active[assignments[j]].track_id for j in excluded}
        assignments = {j: i for j, i in assignments.items() if j not in excluded}

        # Multiple substantial mask overlaps indicate a possible segmentation merge/split.
        substantial = (
            intersection / np.minimum(np.array([t.area for t in active])[:, None], areas[None, :])
            >= 0.25
            if n and m
            else np.zeros((n, m), dtype=bool)
        )
        frame_output = []
        retained_indices = []
        for j, cell in enumerate(current.itertuples(index=False)):
            if j in excluded:
                pre_displacement.append({**cell._asdict(), "track_id": excluded_tracks[j]})
                continue
            i = assignments.get(j)
            notes = []
            previous_image, previous_cell = pd.NA, pd.NA
            gap, displacement, link_cost, mask_iou = np.nan, np.nan, np.nan, np.nan
            review = bool(substantial[:, j].sum() > 1)
            if i is None:
                track_id = next_id
                next_id += 1
                status = "new"
                if substantial[:, j].any():
                    review = True
            else:
                previous = active[i]
                track_id = previous.track_id
                previous_image, previous_cell = previous.image_name, previous.cell_id
                gap = frame.elapsed_minutes - previous.time
                displacement = float(np.linalg.norm(positions[j] - previous.position))
                status = (
                    "gap_closed" if frame_index - previous.frame_index > 1 or gap > 5 else "matched"
                )
                link_cost = float(costs[i, j])
                mask_iou = float(iou[i, j]) if mask_available[i, j] else np.nan
                row_alternatives = valid[i].copy()
                row_alternatives[j] = False
                col_alternatives = valid[:, j].copy()
                col_alternatives[i] = False
                ambiguous = np.any(
                    costs[i, row_alternatives] <= link_cost + config.ambiguity_margin
                ) or np.any(costs[col_alternatives, j] <= link_cost + config.ambiguity_margin)
                if ambiguous:
                    review = True
                    notes.append("ambiguous_assignment")
                if substantial[i].sum() > 1:
                    review = True
            if (
                review
                and substantial[:, j].any()
                and (
                    substantial[:, j].sum() > 1
                    or any(substantial[k].sum() > 1 for k in np.flatnonzero(substantial[:, j]))
                )
            ):
                notes.append("multiple_overlapping_masks")
            if i is None and review:
                notes.append("unmatched_overlapping_mask")
            row = cell._asdict()
            row.update(
                experiment=frame.experiment,
                vial=frame.vial,
                sample=frame.sample,
                series_id=frame.series_id,
                elapsed_minutes=frame.elapsed_minutes,
                frame_index=frame_index,
                track_id=track_id,
                link_status=status,
                previous_image_name=previous_image,
                previous_cell_id=previous_cell,
                time_gap_minutes=gap,
                displacement_px=displacement,
                mask_iou=mask_iou,
                match_cost=link_cost,
                review_required=review,
                tracking_note=";".join(notes),
            )
            output.append(row)
            pre_displacement.append(row)
            frame_output.append(row)
            retained_indices.append(j)
            # Update after all assignments are computed; indices refer to the old active list.
        updated = []
        assigned_tracks = set(assignments.values())
        updated.extend(t for i, t in enumerate(active) if i not in assigned_tracks)
        for j, row in zip(retained_indices, frame_output, strict=True):
            i = assignments.get(j)
            previous = active[i] if i is not None else None
            if previous is None:
                velocity, observations = np.zeros(2), 1
            else:
                instantaneous = (positions[j] - previous.position) / (
                    frame.elapsed_minutes - previous.time
                )
                velocity = (
                    instantaneous
                    if previous.observations == 1
                    else (0.5 * previous.velocity + 0.5 * instantaneous)
                )
                observations = previous.observations + 1
            updated.append(
                _Track(
                    row["track_id"],
                    frame.image_name,
                    row["cell_id"],
                    frame.elapsed_minutes,
                    frame_index,
                    positions[j],
                    areas[j],
                    velocity,
                    observations,
                    current_mask,
                    j + 1,
                )
            )
        active = updated
        frame_rows.append(
            {
                "image_name": frame.image_name,
                "experiment": frame.experiment,
                "vial": frame.vial,
                "sample": frame.sample,
                "series_id": series,
                "elapsed_minutes": frame.elapsed_minutes,
                "frame_index": frame_index,
                "cell_count": len(frame_output),
                "input_cell_count": m,
                "displacement_filtered": len(excluded),
                "new_tracks": sum(r["link_status"] == "new" for r in frame_output),
                "matched": sum(r["link_status"] == "matched" for r in frame_output),
                "gap_closed": sum(r["link_status"] == "gap_closed" for r in frame_output),
                "review_required": sum(r["review_required"] for r in frame_output),
            }
        )
    tracked = pd.DataFrame(output, columns=[*cells.columns, *TRACK_DTYPES])
    tracked = tracked.astype(TRACK_DTYPES)
    summaries = []
    for track_id, group in tracked.groupby("track_id", sort=True):
        first, last = group.iloc[0], group.iloc[-1]
        summaries.append(
            {
                "track_id": track_id,
                "series_id": first.series_id,
                "experiment": first.experiment,
                "vial": first.vial,
                "sample": first["sample"],
                "first_time_minutes": first.elapsed_minutes,
                "last_time_minutes": last.elapsed_minutes,
                "duration_minutes": last.elapsed_minutes - first.elapsed_minutes,
                "n_observations": len(group),
                "has_review_flags": bool(group.review_required.any()),
            }
        )
    return TrackingResult(
        tracked,
        pd.DataFrame(summaries, columns=TRACK_SUMMARY_COLUMNS),
        pd.DataFrame(frame_rows, columns=FRAME_COLUMNS),
        pd.DataFrame(pre_displacement, columns=[*cells.columns, "track_id"]),
    )


def area_matrix(
    cells: pd.DataFrame,
    *,
    image_names: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Return integer areas indexed by track_id, with one column per image.

    Columns follow experiment/vial/sample and acquisition-time order. Missing
    observations are pd.NA, never zero. Supply image_names to include images
    with no detections. Duplicate track/image pairs are rejected, not aggregated.
    """
    return _measurement_matrix(cells, "area_px", image_names=image_names).astype("Int64")


def position_matrices(
    cells: pd.DataFrame,
    *,
    image_names: Sequence[str] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return x and y centroid matrices indexed by track_id, in that order.

    Coordinates are zero-based original-image pixels: x increases rightward and
    y downward. Fractional coordinates are preserved. Columns follow series and
    acquisition-time order; missing observations are pd.NA, never zero.
    Supply image_names to include images with no detections.
    """
    return tuple(
        _measurement_matrix(cells, axis, image_names=image_names).astype("Float64")
        for axis in ("x", "y")
    )


def _measurement_matrix(
    cells: pd.DataFrame,
    measurement: str,
    *,
    image_names: Sequence[str] | None,
) -> pd.DataFrame:
    required = {"track_id", "image_name", measurement}
    if not required.issubset(cells.columns):
        raise ValueError(f"Missing matrix input columns: {sorted(required - set(cells.columns))}")
    if cells[list(required)].isna().any().any():
        raise ValueError(f"Matrix input needs nonmissing track_id, image_name, and {measurement}")
    if cells.duplicated(["track_id", "image_name"]).any():
        raise ValueError("Multiple observations for a track in one image")
    names = list(image_names) if image_names is not None else cells.image_name.unique().tolist()
    frames = ordered_frames(names)
    if not set(cells.image_name).issubset(names):
        raise ValueError("Some measurement image names are absent from image_names")
    matrix = cells.pivot(index="track_id", columns="image_name", values=measurement)
    matrix = matrix.reindex(columns=[frame.image_name for frame in frames]).sort_index()
    matrix.columns.name = None
    return matrix


def _save_tracking_overlay(
    output: Path,
    name: str,
    relative: str,
    image_path: Path | None,
    track_labels: np.ndarray,
    frame_cells: pd.DataFrame,
) -> dict:
    """Export one optional view atomically, recording errors without failing tracking."""
    destination = output / relative
    entry = {
        "image_name": name,
        "path": relative,
        "source": str(image_path.absolute()) if image_path is not None else None,
        "status": "failed",
    }
    temporary = None
    try:
        if image_path is None:
            raise FileNotFoundError("No source TIFF path; supply --image-root")
        if image_path.suffix.lower() == ".png":
            with Image.open(image_path) as preview:
                image = np.asarray(preview.convert("RGB"))
        else:
            image = read_image(image_path)
        if image.shape[:2] != track_labels.shape:
            raise ValueError("Source image dimensions do not match the tracking mask")
        canvas = make_overlay(
            image, SegmentationResult(track_labels, frame_cells), label_column="track_id"
        )
        destination.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            dir=destination.parent, suffix=".png", delete=False
        ) as handle:
            temporary = Path(handle.name)
        canvas.save(temporary, format="PNG")
        temporary.replace(destination)
        entry["status"] = "success"
    except Exception as exc:  # noqa: BLE001 -- optional exports must not fail tracking
        entry["error"] = f"{type(exc).__name__}: {exc}"
        entry["existing_overlay_preserved"] = destination.exists()
        LOG.warning("Overlay failed for %s: %s", name, entry["error"])
        if destination.exists():
            LOG.warning(
                "Existing overlay at %s was not updated; it may show cells "
                "excluded from current tracking",
                destination,
            )
    finally:
        if temporary is not None:
            try:
                temporary.unlink(missing_ok=True)
            except OSError as exc:
                LOG.warning("Cannot remove temporary overlay %s: %s", temporary, exc)
    return entry


def track_results(
    source: str | Path,
    output: str | Path | None = None,
    *,
    config: TrackingConfig | None = None,
    overwrite: bool = False,
    image_root: str | Path | None = None,
) -> TrackingResult:
    """Track an existing analysis folder without rerunning Cellpose.

    Successful empty frames are included from summary.csv. Failed frames remain
    absent observations, with the actual elapsed time limiting gap closure.
    Original measurements and masks are preserved in the source folder.
    Overlays prefer enhanced previews recorded in run.json, falling back to
    source TIFF paths or image_root / image_name.
    Missing images and rendering errors are recorded without failing tracking.
    Numbered overlays show steps 5 and 6, preserving earlier analysis views.
    With output omitted, exports go in source and the tracked table is named
    tracked_cells.csv to preserve the segmentation cells.csv.
    """
    source = Path(source)
    output = Path(output) if output is not None else source
    config = config or TrackingConfig()
    alongside_analysis = source.resolve() == output.resolve()
    cells_filename = "tracked_cells.csv" if alongside_analysis else "cells.csv"
    if output.exists() and (
        not output.is_dir() or (not alongside_analysis and any(output.iterdir()) and not overwrite)
    ):
        raise FileExistsError(f"Output exists and is not empty: {output}; use --overwrite")
    # Older analyses lack shape measurements. Keep their available base columns,
    # while carrying all current measurements through to tracking exports.
    cells = pd.read_csv(source / "cells.csv", usecols=lambda name: name in CELL_COLUMNS)
    summary = pd.read_csv(source / "summary.csv")
    names = summary.loc[summary.status == "success", "image_name"].tolist()
    # Validate names before using them to construct any filesystem paths.
    if any(Path(name).name != name for name in names):
        raise ValueError("Analysis image names must be plain filenames")
    ordered_frames(names)
    image_sources = {}
    if image_root is not None:
        image_sources = {name: Path(image_root) / name for name in names}
    try:
        run = json.loads((source / "run.json").read_text())
        for entry in run["images"]:
            if not isinstance(entry, dict) or entry.get("image_name") not in names:
                continue
            name = entry["image_name"]
            if image_root is None and isinstance(entry.get("source"), str):
                image_sources[name] = Path(entry["source"])
            enhanced = entry.get("artifacts", {}).get("enhanced_image")
            if isinstance(enhanced, str) and (source / enhanced).is_file():
                image_sources[name] = source / enhanced
    except (OSError, ValueError, KeyError, TypeError) as exc:
        LOG.warning("Cannot resolve overlay source images from run.json: %s", exc)
    masks = {name: source / "masks" / f"{name}.labels.tif" for name in names}
    result = track_cells(cells, image_names=names, masks=masks, config=config)
    # Prevent nested output paths from replacing source measurement/mask files.
    targets = [
        output / name
        for name in (
            cells_filename,
            "tracks.csv",
            "frames.csv",
            "area_px_matrix.csv",
            "x_px_matrix.csv",
            "y_px_matrix.csv",
            "tracking.json",
        )
    ]
    targets += [output / "masks" / f"{name}.tracks.tif" for name in names]
    overlay_targets = [
        output / "overlays" / step_overlay_name(name, step) for name in names for step in (5, 6)
    ]
    if not overwrite and any(path.exists() for path in targets + overlay_targets):
        raise FileExistsError(f"Tracking result files already exist in {output}; use --overwrite")
    inputs = [
        source / "cells.csv",
        source / "summary.csv",
        *masks.values(),
        *image_sources.values(),
    ]
    if {p.resolve() for p in targets + overlay_targets} & {p.resolve() for p in inputs}:
        raise ValueError("Tracking output would overwrite analysis input files")
    output.mkdir(parents=True, exist_ok=True)
    (output / "masks").mkdir(exist_ok=True)
    result.cells.to_csv(output / cells_filename, index=False)
    result.tracks.to_csv(output / "tracks.csv", index=False)
    result.frames.to_csv(output / "frames.csv", index=False)
    area_matrix(result.cells, image_names=names).to_csv(output / "area_px_matrix.csv", na_rep="")
    x_matrix, y_matrix = position_matrices(result.cells, image_names=names)
    x_matrix.to_csv(output / "x_px_matrix.csv", na_rep="")
    y_matrix.to_csv(output / "y_px_matrix.csv", na_rep="")
    step_overlays = []
    for name in names:
        frame_cells = result.cells[result.cells.image_name == name].sort_values("cell_id")
        source_cells = cells[cells.image_name == name].sort_values("cell_id")
        dense = _load_mask(masks[name], source_cells)
        # Validate against the complete segmentation, then zero filtered instances.
        lookup = np.zeros(len(source_cells) + 1, dtype=np.int64)
        indices = np.searchsorted(source_cells.cell_id.to_numpy(), frame_cells.cell_id.to_numpy())
        lookup[indices + 1] = frame_cells.track_id.to_numpy(dtype=np.int64)
        track_labels = lookup[dense]
        tifffile.imwrite(
            output / "masks" / f"{name}.tracks.tif",
            track_labels,
            photometric="minisblack",
            compression="deflate",
            metadata=None,
        )
        before = result.pre_displacement[result.pre_displacement.image_name == name]
        before_lookup = np.zeros(len(source_cells) + 1, dtype=np.int64)
        before_indices = np.searchsorted(source_cells.cell_id.to_numpy(), before.cell_id.to_numpy())
        before_lookup[before_indices + 1] = before.track_id.to_numpy(dtype=np.int64)
        for step, stage_labels, stage_cells in (
            (5, before_lookup[dense], before),
            (6, track_labels, frame_cells),
        ):
            entry = _save_tracking_overlay(
                output,
                name,
                f"overlays/{step_overlay_name(name, step)}",
                image_sources.get(name),
                stage_labels,
                stage_cells,
            )
            entry["step"] = step
            step_overlays.append(entry)
    manifest = {
        "source": str(source.resolve()),
        "config": asdict(config),
        "n_frames": len(names),
        "n_tracks": len(result.tracks),
        "n_observations": len(result.cells),
        "displacement_filtered": int(result.frames.displacement_filtered.sum()),
        "review_required": int(result.cells.review_required.sum()),
        "excluded_images": summary.loc[summary.status != "success", "image_name"].tolist(),
        "step_overlays": step_overlays,
    }
    (output / "tracking.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return result
