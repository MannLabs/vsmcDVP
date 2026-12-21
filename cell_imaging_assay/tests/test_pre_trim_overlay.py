"""Pre-trim review views retain area tails but respect size and border filters."""

import json

import numpy as np
import pandas as pd
import pytest
import tifffile
from PIL import Image

from incucyte_cells import AnalysisConfig, CellAnalyzer
from incucyte_cells.cli import run_batch

STAGE_DESCRIPTIONS = {
    1: "segmentation",
    2: "minimum_area",
    3: "border_exclusion",
    4: "area_trimming",
}


@pytest.mark.parametrize("trim_percent", [0, 10])
def test_pre_trim_overlay_includes_area_tails_after_other_filters(tmp_path, trim_percent):
    image = np.full((80, 520, 3), 80, dtype=np.uint8)
    labels = np.zeros(image.shape[:2], dtype=np.int32)
    for i in range(12):
        x = 10 + i * 40
        labels[20:25, x : x + i + 3] = (i + 1) * 10
    labels[5, 5] = 200  # Below minimum area.
    labels[0:5, 500:510] = 300  # Touches the image border.

    class Segmenter:
        calls = 0

        def segment(self, image):
            self.calls += 1
            return labels

    segmenter = Segmenter()
    analyzer = CellAnalyzer(
        AnalysisConfig(min_area=10, exclude_border=True, trim_area_percent=trim_percent),
        segmenter=segmenter,
    )
    result = analyzer.analyze(image)
    assert len(result.overlay_stages[1].cells) == 14
    assert len(result.overlay_stages[2].cells) == 13
    assert len(result.pre_trim.cells) == 12
    assert len(result.cells) == (10 if trim_percent else 12)
    assert result.pre_trim.labels[5, 5] == result.pre_trim.labels[0, 500] == 0
    assert result.pre_trim.labels[20, 10] > 0
    assert result.pre_trim.labels[20, 450] > 0
    assert np.array_equal(labels[20:25, 10:13], np.full((5, 3), 10))
    if trim_percent:
        assert result.labels[20, 10] == result.labels[20, 450] == 0

    source = tmp_path / "frame.tif"
    tifffile.imwrite(source, image, photometric="rgb")
    assert run_batch(source, analyzer=analyzer) == 0
    assert segmenter.calls == 2  # One API call and one batch call; no second inference per image.
    output = tmp_path / "Results"
    entry = json.loads((output / "run.json").read_text())["images"][0]
    assert (
        entry["artifacts"]["step_3_overlay"] == "overlays/frame.tif.overlay_s3_border_exclusion.png"
    )
    before = np.asarray(Image.open(output / entry["artifacts"]["step_3_overlay"]))
    after = np.asarray(Image.open(output / entry["artifacts"]["step_4_overlay"]))
    assert before.shape == image.shape
    numbered = {
        step: np.asarray(Image.open(output / entry["artifacts"][f"step_{step}_overlay"]))
        for step in range(1, 5)
    }
    np.testing.assert_array_equal(numbered[1][5, 5], [255, 0, 255])
    np.testing.assert_array_equal(numbered[2][5, 5], image[5, 5])
    for step in (1, 2):
        np.testing.assert_array_equal(numbered[step][0, 500], [255, 170, 0])
    np.testing.assert_array_equal(numbered[3][0, 500], image[0, 500])
    np.testing.assert_array_equal(numbered[3], before)
    np.testing.assert_array_equal(numbered[4], after)
    for x in (10, 450):
        np.testing.assert_array_equal(before[20, x], [255, 170, 0])
        np.testing.assert_array_equal(after[20, x], [80, 80, 80] if trim_percent else [255, 170, 0])
    np.testing.assert_array_equal(before[0:5, 500:510], image[0:5, 500:510])
    np.testing.assert_array_equal(before[5, 5], image[5, 5])
    assert len(pd.read_csv(output / "cells.csv")) == len(result.cells)
    if not trim_percent:
        np.testing.assert_array_equal(before, after)


def test_empty_pre_trim_overlay_and_overwrite_protection(tmp_path):
    image = np.full((20, 30, 3), 80, dtype=np.uint8)

    class Segmenter:
        def segment(self, image):
            return np.zeros(image.shape[:2], dtype=np.int32)

    analyzer = CellAnalyzer(segmenter=Segmenter())
    result = analyzer.analyze(image)
    assert result.pre_trim.cells.empty
    assert not result.pre_trim.labels.any()
    source = tmp_path / "frame.tif"
    tifffile.imwrite(source, image, photometric="rgb")
    overlays = tmp_path / "overlays"
    overlays.mkdir()
    before = overlays / "frame.tif.overlay_s3_border_exclusion.png"
    before.write_bytes(b"existing pre-trim overlay")
    with pytest.raises(FileExistsError):
        run_batch(source, output=tmp_path, analyzer=analyzer)
    assert before.read_bytes() == b"existing pre-trim overlay"
    assert not (tmp_path / "cells.csv").exists()
    assert run_batch(source, output=tmp_path, analyzer=analyzer, overwrite=True) == 0
    np.testing.assert_array_equal(np.asarray(Image.open(before)), image)
    for step in range(1, 5):
        np.testing.assert_array_equal(
            np.asarray(
                Image.open(overlays / f"frame.tif.overlay_s{step}_{STAGE_DESCRIPTIONS[step]}.png")
            ),
            image,
        )


@pytest.mark.parametrize("step", [1, 2, 3, 4])
def test_numbered_analysis_overlay_is_protected_before_inference(tmp_path, step):
    source = tmp_path / "frame.tif"
    tifffile.imwrite(source, np.zeros((20, 30, 3), dtype=np.uint8), photometric="rgb")
    (tmp_path / "overlays").mkdir()
    existing = tmp_path / "overlays" / f"frame.tif.overlay_s{step}_{STAGE_DESCRIPTIONS[step]}.png"
    existing.write_bytes(b"previous numbered overlay")
    with pytest.raises(FileExistsError):
        run_batch(source, output=tmp_path)
    assert existing.read_bytes() == b"previous numbered overlay"
    assert not (tmp_path / "run.json").exists()
