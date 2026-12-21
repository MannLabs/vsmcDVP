import json

import numpy as np
import pandas as pd
import pytest
import tifffile
from PIL import Image

from incucyte_cells import AnalysisConfig, CellAnalyzer
from incucyte_cells.analyzer import CELL_COLUMNS
from incucyte_cells.cli import main, run_analysis, run_batch
from incucyte_cells.images import discover_images, read_image


class FixtureSegmenter:
    device = "fixture"

    def segment(self, image):
        labels = np.zeros(image.shape[:2], dtype=np.int32)
        if image.any():
            labels[2:5, 3:7] = 4
        return labels


def write_rgb(path, *, intensity=150):
    image = np.full((9, 12, 3), intensity, dtype=np.uint8)
    tifffile.imwrite(path, image, photometric="rgb")
    return image


def analyzer():
    return CellAnalyzer(AnalysisConfig(min_area=1), segmenter=FixtureSegmenter())


def test_batch_exports_exact_masks_measurements_and_failure_records(tmp_path):
    source = tmp_path / "data"
    source.mkdir()
    image = write_rgb(source / "a.TIF")
    write_rgb(source / "b.tiff", intensity=0)
    (source / "c.tif").write_bytes(b"not a TIFF")
    output = tmp_path / "results"
    assert run_batch(source, output, analyzer().config, analyzer=analyzer()) == 1
    cells = pd.read_csv(output / "cells.csv")
    assert list(cells.columns) == CELL_COLUMNS
    assert cells.image_name.tolist() == ["a.TIF"]
    assert cells.area_px.tolist() == [12]
    assert cells.x.tolist() == [4.5]
    assert cells.y.tolist() == [3.0]
    labels = tifffile.imread(output / "masks/a.TIF.labels.tif")
    assert labels.shape == image.shape[:2]
    assert labels.dtype == np.int32
    assert np.count_nonzero(labels == 1) == 12
    overlay = Image.open(output / "overlays/a.TIF.overlay_s4_area_trimming.png")
    assert overlay.size == (12, 9)
    assert not np.array_equal(np.asarray(overlay), image)
    summary = pd.read_csv(output / "summary.csv")
    assert summary.status.tolist() == ["success", "success", "failed"]
    assert summary.cell_count.iloc[:2].tolist() == [1, 0]
    manifest = json.loads((output / "run.json").read_text())
    assert manifest["status"] == "failed"
    assert manifest["resolved_device"] == "fixture"
    assert manifest["config"]["min_area"] == 1
    assert manifest["versions"]["incucyte-cells"] == "0.1.0"
    assert manifest["images"][2]["error"]
    assert "artifacts" not in manifest["images"][2]


def test_all_failed_batch_still_exports_csv_headers(tmp_path):
    source = tmp_path / "broken.tif"
    source.write_bytes(b"broken")
    output = tmp_path / "out"
    assert run_batch(source, output, analyzer().config, analyzer=analyzer()) == 1
    assert pd.read_csv(output / "cells.csv").empty
    assert list(pd.read_csv(output / "cells.csv").columns) == CELL_COLUMNS


def test_output_requires_overwrite_and_preserves_unrelated_files(tmp_path):
    source = tmp_path / "image.tif"
    write_rgb(source)
    output = tmp_path / "out"
    output.mkdir()
    unrelated = output / "notes.txt"
    unrelated.write_text("keep this")
    with pytest.raises(FileExistsError):
        run_batch(source, output, analyzer().config, analyzer=analyzer())
    assert not (output / "run.json").exists()
    assert run_batch(source, output, analyzer().config, overwrite=True, analyzer=analyzer()) == 0
    assert unrelated.read_text() == "keep this"


def test_api_accepts_a_path_and_preserves_source_name(tmp_path):
    source = tmp_path / "image.tif"
    write_rgb(source)
    assert analyzer().analyze(source).cells.image_name.tolist() == [source.name]


@pytest.mark.parametrize(
    "shape,dtype",
    [((5, 6), np.uint16), ((5, 6, 4), np.uint8), ((5, 6, 3), np.uint16), ((2, 5, 6, 3), np.uint8)],
)
def test_unsupported_tiffs_are_rejected(tmp_path, shape, dtype):
    source = tmp_path / "unsupported.tif"
    tifffile.imwrite(
        source, np.zeros(shape, dtype), photometric="rgb" if shape[-1] in (3, 4) else "minisblack"
    )
    with pytest.raises(ValueError):
        read_image(source)


@pytest.mark.parametrize("photometric", ["minisblack", "miniswhite"])
def test_grayscale_with_reduced_thumbnail_preserves_pixels_and_exports(tmp_path, photometric):
    source = tmp_path / "frame.tif"
    pixels = np.arange(108, dtype=np.uint8).reshape(9, 12)
    with tifffile.TiffWriter(source) as writer:
        writer.write(pixels, photometric=photometric, metadata=None)
        writer.write(np.zeros((1, 1), dtype=np.uint8), subfiletype=1, metadata=None)
    original = source.read_bytes()
    image = read_image(source)
    expected = pixels if photometric == "minisblack" else 255 - pixels
    assert image.shape == (9, 12, 3)
    for channel in range(3):
        np.testing.assert_array_equal(image[..., channel], expected)
    output = tmp_path / "results"
    assert run_batch(source, output, analyzer=analyzer()) == 0
    assert tifffile.imread(output / "masks/frame.tif.labels.tif").shape == pixels.shape
    assert Image.open(output / "overlays/frame.tif.overlay_s4_area_trimming.png").size == (12, 9)
    assert pd.read_csv(output / "cells.csv").area_px.tolist() == [12]
    assert source.read_bytes() == original


def test_multiple_full_resolution_grayscale_frames_are_rejected(tmp_path):
    source = tmp_path / "stack.tif"
    with tifffile.TiffWriter(source) as writer:
        for _ in range(2):
            writer.write(np.zeros((9, 12), dtype=np.uint8), metadata=None)
    with pytest.raises(ValueError, match="2 non-thumbnail pages"):
        read_image(source)


def test_discovery_and_cli_errors_do_not_create_output(tmp_path):
    with pytest.raises(ValueError, match="No TIFF"):
        discover_images(tmp_path)
    source = tmp_path / "image.tif"
    write_rgb(source)
    (tmp_path / "notes.txt").write_text("ignore")
    assert discover_images(tmp_path) == [source]
    output = tmp_path / "out"
    with pytest.raises(SystemExit) as error:
        main(["analyze", str(source), "--output", str(output), "--flow-threshold", "nan"])
    assert error.value.code == 2
    assert not output.exists()


def test_interruption_records_completed_work(tmp_path):
    class InterruptedSegmenter:
        def segment(self, image):
            raise KeyboardInterrupt

    source = tmp_path / "image.tif"
    write_rgb(source)
    output = tmp_path / "out"
    interrupted = CellAnalyzer(segmenter=InterruptedSegmenter())
    assert run_batch(source, output, interrupted.config, analyzer=interrupted) == 130
    manifest = json.loads((output / "run.json").read_text())
    assert manifest["status"] == "interrupted"
    assert manifest["images"][0]["status"] == "interrupted"
    assert pd.read_csv(output / "cells.csv").empty


def test_batch_rejects_mismatched_settings_before_writing(tmp_path):
    source = tmp_path / "image.tif"
    write_rgb(source)
    output = tmp_path / "out"
    with pytest.raises(ValueError, match="settings must match"):
        run_batch(source, output, AnalysisConfig(), analyzer=analyzer())
    assert not output.exists()


@pytest.mark.parametrize("separate_output", [False, True])
def test_recursive_analysis_keeps_folders_and_duplicate_names_separate(tmp_path, separate_output):
    source = tmp_path / "data"
    directories = [source, source / "A1", source / "experiment" / "A2"]
    for directory in directories:
        directory.mkdir(parents=True, exist_ok=True)
        write_rgb(directory / "frame.TIF")
    (source / "empty").mkdir()
    # Neither existing artifacts nor an output tree nested in the input is an input batch.
    (source / "A1" / "masks").mkdir()
    (source / "A1" / "masks" / "old.labels.tif").write_bytes(b"labels")
    output = source / "results" if separate_output else None
    if output is not None:
        output.mkdir()
        (output / "old.tif").write_bytes(b"old output")
    engine = analyzer()
    assert run_analysis(source, output, analyzer=engine, overwrite=True) == 0
    for directory in directories:
        destination = output / directory.relative_to(source) if output else directory / "Results"
        cells = pd.read_csv(destination / "cells.csv")
        assert cells.image_name.tolist() == ["frame.TIF"]
        assert cells.area_px.tolist() == [12]
    assert not (source / "A1" / "masks" / "run.json").exists()
    if not separate_output:
        # A TIFF placed directly in Results must never become a new input batch.
        (source / "A1" / "Results" / "old.tif").write_bytes(b"old output")
    # Reruns must also exclude the masks generated by the first pass.
    assert run_analysis(source, output, analyzer=engine, overwrite=True) == 0
    assert not (source / "A1" / "masks" / "run.json").exists()
    assert not (source / "A1" / "Results" / "Results").exists()


def test_recursive_analysis_continues_after_folder_error(tmp_path):
    for name in ["a", "b"]:
        directory = tmp_path / name
        directory.mkdir()
        write_rgb(directory / "frame.tif")
    (tmp_path / "a" / "Results").mkdir()
    (tmp_path / "a" / "Results" / "cells.csv").write_text("existing results")
    assert run_analysis(tmp_path, analyzer=analyzer()) == 1
    assert (tmp_path / "a" / "Results" / "cells.csv").read_text() == "existing results"
    assert (tmp_path / "b" / "Results" / "run.json").exists()


def test_recursive_analysis_follows_links_and_mirrors_first_path_once(tmp_path):
    source = tmp_path / "input"
    source.mkdir()
    external = tmp_path / "external"
    external.mkdir()
    write_rgb(external / "frame.tif")
    (external / "back").symlink_to(source, target_is_directory=True)
    for name in ("a_link", "b_link"):
        (source / name).symlink_to(external, target_is_directory=True)
    output = tmp_path / "results"
    assert run_analysis(source, output, analyzer=analyzer()) == 0
    assert (output / "a_link" / "run.json").exists()
    assert len(pd.read_csv(output / "a_link" / "cells.csv")) == 1
    assert not (output / "b_link").exists()
    assert not (external / "Results").exists()


def test_recursive_analysis_stops_after_interruption(tmp_path):
    class InterruptedSegmenter:
        def segment(self, image):
            raise KeyboardInterrupt

    for name in ["a", "b"]:
        directory = tmp_path / name
        directory.mkdir()
        write_rgb(directory / "frame.tif")
    engine = CellAnalyzer(segmenter=InterruptedSegmenter())
    assert run_analysis(tmp_path, analyzer=engine) == 130
    assert not (tmp_path / "b" / "Results").exists()


def test_cli_analyzes_nested_time_series_with_independent_tracking(tmp_path, monkeypatch):
    for prefix in ["VID186_A1_1", "VID186_A1_2"]:
        directory = tmp_path / prefix
        directory.mkdir()
        for minute in ["00", "05"]:
            write_rgb(directory / f"{prefix}_00d00h{minute}m.tif")
    engine = analyzer()
    monkeypatch.setattr("incucyte_cells.cli.CellAnalyzer", lambda config: engine)
    assert main(["analyze", str(tmp_path), "--min-area", "1"]) == 0
    for directory in tmp_path.iterdir():
        cells = pd.read_csv(directory / "Results" / "tracked_cells.csv")
        assert len(cells) == 2
        assert cells.image_name.str.startswith(directory.name).all()


def test_cli_can_disable_tracking_for_arbitrary_filenames(tmp_path, monkeypatch):
    directory = tmp_path / "nested"
    directory.mkdir()
    write_rgb(directory / "frame.tif")
    engine = analyzer()
    monkeypatch.setattr("incucyte_cells.cli.CellAnalyzer", lambda config: engine)
    assert main(["analyze", str(tmp_path), "--no-track", "--min-area", "1"]) == 0
    assert (directory / "Results" / "cells.csv").exists()
    assert not (directory / "Results" / "tracked_cells.csv").exists()
    assert not (directory / "Results" / "tracking.json").exists()
