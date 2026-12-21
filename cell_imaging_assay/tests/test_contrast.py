"""Contrast preprocessing preserves source pixels and segmentation coordinates."""

import json

import numpy as np
import pytest
import tifffile
from PIL import Image

from incucyte_cells import AnalysisConfig, CellAnalyzer
from incucyte_cells.cli import build_parser, run_batch
from incucyte_cells.images import enhance_contrast, save_histogram


def test_percentile_stretch_precedes_clahe(monkeypatch):
    gray = np.arange(100, dtype=np.uint8).reshape(10, 10)
    image = np.repeat(gray[..., None], 3, axis=-1)
    original = image.copy()
    calls = []

    def clahe(stretched, **kwargs):
        calls.append(kwargs)
        assert stretched.min() == 0
        assert stretched.max() == 1
        assert stretched[0, 0] == 0
        assert stretched[9, 9] == 1
        assert stretched[5, 0] == pytest.approx((50 - 0.99) / 97.02)
        return stretched

    monkeypatch.setattr("incucyte_cells.images.exposure.equalize_adapthist", clahe)
    enhanced = enhance_contrast(image)
    assert len(calls) == 1  # Replicated grayscale needs only one CLAHE pass.
    assert calls[0]["clip_limit"] == 0.01
    assert enhanced.shape == image.shape and enhanced.dtype == np.uint8
    np.testing.assert_array_equal(enhanced[..., 0], enhanced[..., 1])
    np.testing.assert_array_equal(enhanced[..., 0], enhanced[..., 2])
    np.testing.assert_array_equal(image, original)


@pytest.mark.parametrize("level", [0, 128, 255])
def test_flat_image_stays_flat(level):
    image = np.full((16, 24, 3), level, dtype=np.uint8)
    np.testing.assert_array_equal(enhance_contrast(image), image)


@pytest.mark.parametrize("enabled", [True, False])
def test_batch_segments_enhanced_image_and_preserves_source(tmp_path, enabled):
    gray = np.tile(np.arange(110, 146, dtype=np.uint8), (40, 1))
    source = tmp_path / "frame.tif"
    tifffile.imwrite(source, gray, photometric="minisblack")
    source_bytes = source.read_bytes()
    original = np.repeat(gray[..., None], 3, axis=-1)
    seen = []

    class Segmenter:
        def segment(self, image):
            seen.append(image.copy())
            return np.zeros(image.shape[:2], dtype=np.int32)

    config = AnalysisConfig(enhance_contrast=enabled)
    assert run_batch(source, analyzer=CellAnalyzer(config, segmenter=Segmenter())) == 0
    output = tmp_path / "Results"
    manifest = json.loads((output / "run.json").read_text())
    assert manifest["config"]["enhance_contrast"] is enabled
    artifacts = manifest["images"][0]["artifacts"]
    assert source.read_bytes() == source_bytes
    assert len(seen) == 1
    np.testing.assert_array_equal(
        np.asarray(Image.open(output / artifacts["step_4_overlay"])), seen[0]
    )
    for step in range(1, 5):
        np.testing.assert_array_equal(
            np.asarray(Image.open(output / artifacts[f"step_{step}_overlay"])), seen[0]
        )
    expected_histogram = tmp_path / "expected.png"
    save_histogram(seen[0], source.name, expected_histogram)
    assert (output / artifacts["histogram"]).read_bytes() == expected_histogram.read_bytes()
    if enabled:
        preview = np.asarray(Image.open(output / artifacts["enhanced_image"]))
        np.testing.assert_array_equal(seen[0], preview)
        assert preview.max() - preview.min() > gray.max() - gray.min()
    else:
        assert "enhanced_image" not in artifacts
        np.testing.assert_array_equal(seen[0], original)


def test_cli_can_disable_enhancement():
    parser = build_parser()
    assert parser.parse_args(["analyze", "image.tif"]).enhance_contrast is True
    assert parser.parse_args(["analyze", "image.tif", "--no-enhance-contrast"]).enhance_contrast is False
