"""Sequential batch processing with measurement exports and a per-image audit trail."""

import argparse
import json
import logging
import sys
import time
from dataclasses import asdict
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import pandas as pd

from .analyzer import CellAnalyzer, empty_cells
from .config import AnalysisConfig
from .images import (
    discover_image_directories,
    discover_images,
    read_image,
    save_result,
    step_overlay_name,
)
from .tracking import TrackingConfig, ordered_frames, track_results

LOG = logging.getLogger("incucyte_cells")
SUMMARY_COLUMNS = ["image_name", "status", "cell_count", "border_cell_count", "seconds", "error"]


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _versions() -> dict[str, str]:
    result = {}
    for package in (
        "incucyte-cells",
        "cellpose",
        "torch",
        "torchvision",
        "numpy",
        "pandas",
        "scipy",
        "scikit-image",
        "tifffile",
        "imagecodecs",
        "pillow",
    ):
        try:
            result[package] = version(package)
        except PackageNotFoundError:
            result[package] = "not installed"
    return result


def _write_manifest(path: Path, manifest: dict) -> None:
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def run_batch(
    input_path: str | Path,
    output: str | Path | None = None,
    config: AnalysisConfig | None = None,
    *,
    overwrite: bool = False,
    analyzer: CellAnalyzer | None = None,
    tracking: TrackingConfig | None = None,
) -> int:
    """Return 0 on success, 1 on per-image failures, or 130 on interruption.

    Invalid input/output paths raise an exception before any results are written.
    Existing unrelated files are never deleted, even with ``overwrite=True``.
    """
    config = config or (analyzer.config if analyzer is not None else AnalysisConfig())
    images = discover_images(input_path)
    if tracking is not None:
        frames = ordered_frames([p.name for p in images])
        paths = {p.name: p for p in images}
        images = [paths[f.image_name] for f in frames]
    if analyzer is not None and analyzer.config != config:
        raise ValueError("Analyzer settings must match the batch configuration")
    image_directory = Path(input_path) if Path(input_path).is_dir() else Path(input_path).parent
    default_output = output is None
    output = Path(output) if output is not None else image_directory / "Results"
    alongside_images = output.resolve() == image_directory.resolve()
    tracking_output = output if default_output or alongside_images else output / "tracking"
    if output.exists() and (
        not output.is_dir() or (not alongside_images and any(output.iterdir()) and not overwrite)
    ):
        raise FileExistsError(f"Output exists and is not empty: {output}; use --overwrite")
    # Do not allow result exports to replace any input image, even on overwrite.
    targets = [output / "cells.csv", output / "summary.csv", output / "run.json"]
    for image in images:
        targets.extend(
            output / "overlays" / step_overlay_name(image.name, step) for step in range(1, 5)
        )
        targets.extend(
            [
                output / "masks" / f"{image.name}.labels.tif",
                output / "histograms" / f"{image.name}.histogram.png",
            ]
        )
        if config.enhance_contrast:
            targets.append(output / "enhanced" / f"{image.name}.enhanced.png")
    if tracking is not None and tracking_output == output:
        targets.extend(
            output / name
            for name in (
                "tracked_cells.csv",
                "tracks.csv",
                "frames.csv",
                "area_px_matrix.csv",
                "x_px_matrix.csv",
                "y_px_matrix.csv",
                "tracking.json",
            )
        )
        targets.extend(output / "masks" / f"{image.name}.tracks.tif" for image in images)
        targets.extend(
            output / "overlays" / step_overlay_name(image.name, step)
            for image in images
            for step in (5, 6)
        )
    if not overwrite and any(path.exists() for path in targets):
        raise FileExistsError(f"Result files already exist in {output}; use --overwrite")
    if {p.resolve() for p in images} & {p.resolve() for p in targets}:
        raise ValueError("Output files would overwrite an input image; choose another output path")
    output.mkdir(parents=True, exist_ok=True)
    analyzer = analyzer if analyzer is not None else CellAnalyzer(config)
    manifest = {
        "started_at": _now(),
        "finished_at": None,
        "status": "running",
        "input": str(Path(input_path).resolve()),
        "output": str(output.resolve()),
        "config": asdict(config),
        "versions": _versions(),
        "resolved_device": None,
        "model": config.model,
        "checkpoint": None,
        "checkpoint_sha256": None,
        "images": [
            {"image_name": p.name, "source": str(p.resolve()), "status": "pending"} for p in images
        ],
    }
    _write_manifest(output / "run.json", manifest)
    tables = []
    summaries = []
    interrupted = False
    try:
        for i, path in enumerate(images):
            entry = manifest["images"][i]
            start = time.perf_counter()
            LOG.info("[%d/%d] %s", i + 1, len(images), path.name)
            entry["status"] = "processing"
            _write_manifest(output / "run.json", manifest)
            try:
                image = read_image(path)
                result = analyzer.analyze(image)
                result.cells["image_name"] = path.name
                artifacts = save_result(output, path.name, image, result)
                tables.append(result.cells)
                entry.update(
                    status="success",
                    cell_count=len(result.cells),
                    border_cell_count=int(result.cells.touches_border.sum()),
                    error="",
                    artifacts=artifacts,
                )
                LOG.info("  %d cells (%.1fs)", len(result.cells), time.perf_counter() - start)
            except Exception as exc:  # noqa: BLE001 -- isolate failures to individual images
                message = f"{type(exc).__name__}: {exc}"
                entry.update(
                    status="failed", cell_count=None, border_cell_count=None, error=message
                )
                LOG.error("  %s", message)
            entry["seconds"] = round(time.perf_counter() - start, 3)
            summaries.append({key: entry.get(key) for key in SUMMARY_COLUMNS})
            manifest["resolved_device"] = getattr(analyzer.segmenter, "device", None)
            manifest["checkpoint"] = getattr(analyzer.segmenter, "checkpoint", None)
            manifest["checkpoint_sha256"] = getattr(analyzer.segmenter, "checkpoint_sha256", None)
            _write_manifest(output / "run.json", manifest)
    except KeyboardInterrupt:
        interrupted = True
        for entry in manifest["images"]:
            if entry["status"] == "processing":
                entry.update(status="interrupted", error="Interrupted by user")
        LOG.warning("Interrupted; saving completed measurements")
    finally:
        cells = pd.concat(tables, ignore_index=True) if tables else empty_cells()
        cells.to_csv(output / "cells.csv", index=False)
        pd.DataFrame(summaries, columns=SUMMARY_COLUMNS).to_csv(output / "summary.csv", index=False)
        failed = any(entry["status"] == "failed" for entry in manifest["images"])
        manifest.update(
            status="interrupted" if interrupted else "failed" if failed else "success",
            finished_at=_now(),
        )
        _write_manifest(output / "run.json", manifest)
    if tracking is not None and not interrupted:
        track_results(
            output,
            tracking_output,
            config=tracking,
            overwrite=overwrite,
        )
    return 130 if interrupted else 1 if failed else 0


def run_analysis(
    input_path: str | Path,
    output: str | Path | None = None,
    config: AnalysisConfig | None = None,
    *,
    overwrite: bool = False,
    analyzer: CellAnalyzer | None = None,
    tracking: TrackingConfig | None = None,
) -> int:
    """Analyze each TIFF-containing directory as an independent batch."""
    input_path = Path(input_path)
    if not input_path.is_dir():
        return run_batch(
            input_path, output, config, overwrite=overwrite, analyzer=analyzer, tracking=tracking
        )
    # Snapshot discovery before writing results so newly generated TIFFs are never inputs.
    directories = discover_image_directories(input_path, output)
    config = config or (analyzer.config if analyzer is not None else AnalysisConfig())
    if analyzer is not None and analyzer.config != config:
        raise ValueError("Analyzer settings must match the batch configuration")
    analyzer = analyzer if analyzer is not None else CellAnalyzer(config)
    status = 0
    for index, directory in enumerate(directories, start=1):
        destination = (
            Path(output) / directory.relative_to(input_path) if output is not None else None
        )
        LOG.info("Folder [%d/%d]: %s", index, len(directories), directory)
        try:
            result = run_batch(
                directory,
                destination,
                config,
                overwrite=overwrite,
                analyzer=analyzer,
                tracking=tracking,
            )
        except (ValueError, OSError) as exc:
            LOG.error("Folder failed: %s: %s", directory, exc)
            status = 1
            continue
        if result == 130:
            return 130
        if result:
            status = 1
    return status


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    analyze = subparsers.add_parser(
        "analyze", help="Segment one TIFF or analyze TIFF folders recursively"
    )
    analyze.add_argument("input", type=Path)
    analyze.add_argument(
        "--output",
        type=Path,
        help="Output root, mirroring input folders (default: Results inside each image folder)",
    )
    analyze.add_argument("--overwrite", action="store_true", help="Replace existing result files")
    analyze.add_argument(
        "--model", default="cpsam_v2", help="Cellpose model name or checkpoint path"
    )
    analyze.add_argument(
        "--device",
        choices=["auto", "cpu", "cuda", "mps"],
        default="cuda",
        help="Inference device (default: cuda; auto allows CPU fallback)",
    )
    analyze.add_argument("--min-area", type=int, default=50)
    analyze.add_argument(
        "--no-enhance-contrast", dest="enhance_contrast", action="store_false",
        help="Disable 1st–99th percentile stretching and CLAHE before segmentation",
    )
    analyze.add_argument(
        "--trim-area-percent",
        type=float,
        default=10.0,
        help="Remove this percent of smallest AND largest cells per image after other "
        "filters, rounding each count down (default: 10; 0 disables; must be <50)",
    )
    analyze.add_argument("--flow-threshold", type=float, default=0.4)
    analyze.add_argument("--cellprob-threshold", type=float, default=0.0)
    analyze.add_argument("--exclude-border", action="store_true")
    analyze.add_argument(
        "--batch-size", type=int, default=4, help="Model tiles per inference batch"
    )
    analyze.add_argument("--cpu-threads", type=int, default=4)
    analyze.add_argument(
        "--track",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Track cells within each folder (enabled by default; --no-track disables)",
    )
    track = subparsers.add_parser("track", help="Track cells from an existing analysis folder")
    track.add_argument("input", type=Path)
    track.add_argument("--output", type=Path, help="Output directory (default: analysis directory)")
    track.add_argument("--overwrite", action="store_true")
    track.add_argument(
        "--image-root",
        type=Path,
        help="Folder containing original TIFFs, overriding source paths in run.json",
    )
    for command in (analyze, track):
        command.add_argument(
            "--trim-displacement-percent",
            type=float,
            default=10.0,
            help="Remove this percent of consecutive-frame matches with largest centroid "
            "displacement, rounding down (default: 10; 0 disables; must be <100)",
        )
        command.add_argument("--max-speed-px-per-minute", type=float, default=12.0)
        command.add_argument("--max-gap-minutes", type=float, default=10.0)
        command.add_argument("--max-missing-frames", type=int, default=1)
        command.add_argument("--max-area-ratio", type=float, default=4.0)
        command.add_argument("--max-match-cost", type=float, default=0.85)
        command.add_argument("--ambiguity-margin", type=float, default=0.10)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stderr)
    try:
        tracking = TrackingConfig(
            **{name: getattr(args, name) for name in TrackingConfig.__dataclass_fields__}
        )
        if args.command == "track":
            result = track_results(
                args.input,
                args.output,
                config=tracking,
                overwrite=args.overwrite,
                image_root=args.image_root,
            )
            LOG.info(
                "Tracked %d observations into %d tracks; %d observations need review",
                len(result.cells),
                len(result.tracks),
                result.cells.review_required.sum(),
            )
            return 0
        config = AnalysisConfig(
            **{name: getattr(args, name) for name in AnalysisConfig.__dataclass_fields__}
        )
        return run_analysis(
            args.input,
            args.output,
            config,
            overwrite=args.overwrite,
            tracking=tracking if args.track else None,
        )
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    sys.exit(main())
