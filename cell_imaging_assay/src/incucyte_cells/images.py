"""TIFF input and reviewable, native-resolution mask exports."""

import os
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import tifffile
from PIL import Image, ImageDraw
from skimage import exposure

if TYPE_CHECKING:
    from .analyzer import SegmentationResult


STEP_DESCRIPTIONS = {
    1: "segmentation",
    2: "minimum_area",
    3: "border_exclusion",
    4: "area_trimming",
    5: "tracking_assignment",
    6: "displacement_trimming",
}


def step_overlay_name(image_name: str, step: int) -> str:
    """Name a review image by source filename, filtering step, and description."""
    return f"{image_name}.overlay_s{step}_{STEP_DESCRIPTIONS[step]}.png"


def validate_image(image: np.ndarray) -> None:
    if image.ndim != 3 or image.shape[-1] != 3 or min(image.shape[:2], default=0) < 1:
        raise ValueError("Expected one RGB image with shape (height, width, 3); stacks unsupported")
    if image.dtype != np.uint8:
        raise ValueError("Expected an 8-bit RGB composite (uint8); raw/16-bit channels unsupported")


def read_image(path: str | Path) -> np.ndarray:
    """Read one full-resolution RGB/grayscale frame, ignoring reduced thumbnails.

    Eight-bit grayscale is replicated across RGB channels for the model and
    overlays; spatial resolution and pixel values are preserved.
    """
    path = Path(path)
    if path.suffix.lower() not in {".tif", ".tiff"}:
        raise ValueError(f"Expected a .tif or .tiff file: {path}")
    with tifffile.TiffFile(path) as tif:
        frames = [page for page in tif.pages if not page.is_reduced]
        if len(frames) != 1:
            raise ValueError(
                "Expected one full-resolution TIFF frame; "
                f"found {len(frames)} non-thumbnail pages (image stacks unsupported)"
            )
        frame = frames[0]
        image = frame.asarray()
        if frame.photometric in {tifffile.PHOTOMETRIC.MINISBLACK, tifffile.PHOTOMETRIC.MINISWHITE}:
            if image.ndim != 2 or image.dtype != np.uint8:
                raise ValueError("Expected a 2D, 8-bit grayscale image; stacks/16-bit unsupported")
            if frame.photometric == tifffile.PHOTOMETRIC.MINISWHITE:
                image = 255 - image
            image = np.repeat(image[..., np.newaxis], 3, axis=-1)
        elif frame.photometric != tifffile.PHOTOMETRIC.RGB:
            raise ValueError("Expected an RGB or grayscale TIFF")
    validate_image(image)
    return image


def enhance_contrast(image: np.ndarray) -> np.ndarray:
    """Stretch 1st–99th percentiles, then apply CLAHE at native resolution.

    Channels are processed independently; replicated grayscale is processed once.
    Flat percentile ranges are left unchanged to avoid amplifying sparse noise.
    """
    validate_image(image)

    def enhance(channel: np.ndarray) -> np.ndarray:
        low, high = np.percentile(channel, (1, 99))
        if high <= low:
            return channel.copy()
        stretched = np.clip((channel.astype(np.float64) - low) / (high - low), 0, 1)
        enhanced = exposure.equalize_adapthist(
            stretched,
            kernel_size=tuple(max(1, size // 8) for size in channel.shape),
            clip_limit=0.01,
            nbins=256,
        )
        return np.rint(enhanced * 255).astype(np.uint8)

    if np.array_equal(image[..., 0], image[..., 1]) and np.array_equal(
        image[..., 0], image[..., 2]
    ):
        return np.repeat(enhance(image[..., 0])[..., np.newaxis], 3, axis=-1)
    return np.stack([enhance(image[..., c]) for c in range(3)], axis=-1)


def discover_images(path: str | Path) -> list[Path]:
    path = Path(path)
    if path.is_file():
        if path.suffix.lower() not in {".tif", ".tiff"}:
            raise ValueError("Input file must have a .tif or .tiff extension")
        return [path]
    if not path.is_dir():
        raise ValueError(f"Input does not exist: {path}")
    images = sorted(
        (p for p in path.iterdir() if p.is_file() and p.suffix.lower() in {".tif", ".tiff"}),
        key=lambda p: p.name,
    )
    if not images:
        raise ValueError(f"No TIFF images found in {path}")
    return images


def discover_image_directories(path: str | Path, output: str | Path | None = None) -> list[Path]:
    """Follow directory links once per physical folder, excluding result trees."""
    path = Path(path)
    if not path.is_dir():
        raise ValueError(f"Input directory does not exist: {path}")
    excluded = Path(output).resolve() if output is not None else None
    if excluded == path.resolve():
        excluded = None
    directories = []
    visited: set[tuple[int, int]] = set()
    generated = {"Results", "masks", "overlays", "histograms", "enhanced", "tracking"}

    def on_error(error: OSError) -> None:
        raise error

    def include(candidate: Path) -> bool:
        if candidate.name in generated:
            return False
        resolved = candidate.resolve()
        return resolved.name not in generated and (
            excluded is None or not resolved.is_relative_to(excluded)
        )

    for root, subdirs, filenames in os.walk(path, onerror=on_error, followlinks=True):
        directory = Path(root)
        stat = directory.stat()
        identity = (stat.st_dev, stat.st_ino)
        if identity in visited:
            subdirs.clear()
            continue
        visited.add(identity)

        subdirs[:] = sorted(name for name in subdirs if include(directory / name))
        if any(
            Path(name).suffix.lower() in {".tif", ".tiff"} and (directory / name).is_file()
            for name in filenames
        ):
            directories.append(directory)
    if not directories:
        raise ValueError(f"No TIFF images found in {path} or its subdirectories")
    return directories


def make_overlay(
    image: np.ndarray, result: "SegmentationResult", *, label_column: str = "cell_id"
) -> Image.Image:
    """Draw inner boundaries, magenta centroid crosses, and white observation IDs."""
    labels = result.labels
    boundary = np.zeros(labels.shape, dtype=bool)
    boundary[1:] |= labels[1:] != labels[:-1]
    boundary[:-1] |= labels[:-1] != labels[1:]
    boundary[:, 1:] |= labels[:, 1:] != labels[:, :-1]
    boundary[:, :-1] |= labels[:, :-1] != labels[:, 1:]
    boundary[[0, -1], :] = True
    boundary[:, [0, -1]] = True
    boundary &= labels > 0
    rgb = image.copy()
    rgb[boundary] = (255, 170, 0)
    canvas = Image.fromarray(rgb)
    draw = ImageDraw.Draw(canvas)
    for cell in result.cells.itertuples(index=False):
        x, y = cell.x, cell.y
        draw.line((x - 3, y, x + 3, y), fill=(255, 0, 255), width=1)
        draw.line((x, y - 3, x, y + 3), fill=(255, 0, 255), width=1)
        draw.text(
            (x + 4, y + 2),
            str(getattr(cell, label_column)),
            fill="white",
            stroke_width=1,
            stroke_fill="black",
        )
    return canvas


def save_histogram(image: np.ndarray, image_name: str, png: Path) -> None:
    """Export one full-frame grayscale intensity histogram as a PNG."""
    # RGB-replicated grayscale retains its exact values; color composites use
    # Pillow's luminance conversion (0.299 R + 0.587 G + 0.114 B).
    intensity = np.asarray(Image.fromarray(image).convert("L"))
    counts = np.bincount(intensity.ravel(), minlength=256)
    canvas = Image.new("RGB", (960, 440), "white")
    draw = ImageDraw.Draw(canvas)
    draw.text((100, 15), "Grayscale intensity histogram (full image)", fill="black", font_size=20)
    draw.text((100, 45), image_name, fill="black", font_size=14)
    maximum = int(counts.max())
    left, right = 140, 908
    top, bottom = 105, 355
    for tick in range(5):
        y = bottom - tick * (bottom - top) / 4
        draw.line((left, y, right, y), fill="#dddddd")
        draw.text(
            (left - 10, y), f"{maximum * tick / 4:,.0f}",
            anchor="rm", fill="black", font_size=12,
        )
    for value, count in enumerate(counts):
        if count:
            x = left + value * 3
            height = max(1, round(int(count) / maximum * (bottom - top)))
            draw.rectangle((x, bottom - height, x + 2, bottom - 1), fill="#555555")
    draw.line((left, top, left, bottom, right, bottom), fill="black")
    for value in (0, 64, 128, 192, 255):
        x = left + value * 3 + 1
        draw.line((x, bottom, x, bottom + 5), fill="black")
        draw.text((x, bottom + 9), str(value), anchor="mt", fill="black", font_size=12)
    draw.text((left, bottom + 32), "Grayscale intensity (0-255)", fill="black", font_size=14)
    draw.text((15, 75), "Pixel count", fill="black", font_size=14)
    canvas.save(png)


def save_result(
    output: str | Path, image_name: str, image: np.ndarray, result: "SegmentationResult"
) -> dict[str, str]:
    """Write labels, stage overlays, and histograms; return relative output paths."""
    output = Path(output)
    display_image = result.enhanced_image if result.enhanced_image is not None else image
    names = {
        "labels": f"masks/{image_name}.labels.tif",
        "histogram": f"histograms/{image_name}.histogram.png",
    }
    if result.enhanced_image is not None:
        names["enhanced_image"] = f"enhanced/{image_name}.enhanced.png"
    stages = dict(result.overlay_stages)
    if result.pre_trim is not None:
        stages[3] = result.pre_trim
    stages[4] = result
    for step in stages:
        names[f"step_{step}_overlay"] = f"overlays/{step_overlay_name(image_name, step)}"
    for name in names.values():
        (output / name).parent.mkdir(parents=True, exist_ok=True)
    tifffile.imwrite(
        output / names["labels"],
        result.labels.astype(np.int32),
        photometric="minisblack",
        compression="deflate",
        metadata=None,
    )
    for step, stage in stages.items():
        make_overlay(display_image, stage).save(output / names[f"step_{step}_overlay"])
    save_histogram(display_image, image_name, output / names["histogram"])
    if result.enhanced_image is not None:
        Image.fromarray(result.enhanced_image).save(output / names["enhanced_image"])
    return names
