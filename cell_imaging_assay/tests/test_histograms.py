"""Histograms count full-image intensities independently of retained cells."""

import json

import numpy as np
import pytest
import tifffile
from PIL import Image

from incucyte_cells import AnalysisConfig, CellAnalyzer
from incucyte_cells.cli import run_batch


class EmptySegmenter:
    def segment(self, image):
        return np.zeros(image.shape[:2], dtype=np.int32)


@pytest.mark.parametrize("photometric", ["rgb", "minisblack", "miniswhite"])
def test_histograms_export_full_frame_counts_with_no_cells(tmp_path, photometric):
    pixels = np.array([[0, 0, 64], [128, 255, 255]], dtype=np.uint8)
    if photometric == "rgb":
        pixels = np.repeat(pixels[..., np.newaxis], 3, axis=-1)
    source = tmp_path / "frame.tif"
    tifffile.imwrite(source, pixels, photometric=photometric)
    assert run_batch(source, analyzer=CellAnalyzer(AnalysisConfig(enhance_contrast=False), segmenter=EmptySegmenter())) == 0
    output = tmp_path / "Results"
    entry = json.loads((output / "run.json").read_text())["images"][0]
    assert entry["cell_count"] == 0
    assert "histogram_counts" not in entry["artifacts"]
    assert list((output / "histograms").iterdir()) == [output / entry["artifacts"]["histogram"]]
    expected = {0: 2, 64: 1, 128: 1, 255: 2}
    if photometric == "miniswhite":
        expected = {255 - value: count for value, count in expected.items()}
    with Image.open(output / entry["artifacts"]["histogram"]) as chart:
        assert chart.format == "PNG"
        assert chart.width > 256 and chart.height > 256
        rendered = np.asarray(chart)
        for value in range(256):
            # Check bar heights against known full-image intensity frequencies.
            x = 141 + value * 3
            height = expected.get(value, 0) * 125
            np.testing.assert_array_equal(rendered[354, x], [85] * 3 if height else [255] * 3)
            if height:
                np.testing.assert_array_equal(rendered[355 - height, x], [85] * 3)


def test_histogram_overwrite_protected_before_inference(tmp_path):
    source = tmp_path / "frame.tif"
    tifffile.imwrite(source, np.zeros((2, 3, 3), dtype=np.uint8), photometric="rgb")
    folder = tmp_path / "histograms"
    folder.mkdir()
    existing = folder / "frame.tif.histogram.png"
    existing.write_bytes(b"previous histogram")
    with pytest.raises(FileExistsError):
        run_batch(source, output=tmp_path)
    assert existing.read_bytes() == b"previous histogram"
    assert not (tmp_path / "run.json").exists()
    assert run_batch(
        source, output=tmp_path, overwrite=True, analyzer=CellAnalyzer(AnalysisConfig(enhance_contrast=False), segmenter=EmptySegmenter())
    ) == 0
    assert existing.read_bytes() != b"previous histogram"
