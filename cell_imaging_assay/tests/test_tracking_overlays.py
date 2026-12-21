"""Final overlays must agree with retained tracking observations and masks."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import tifffile
from PIL import Image, ImageDraw
from test_batch import analyzer, write_rgb
from test_tracking import name

from incucyte_cells import AnalysisConfig, CellAnalyzer, TrackingConfig, track_results
from incucyte_cells.analyzer import SegmentationResult
from incucyte_cells.cli import main, run_batch
from incucyte_cells.images import make_overlay

STAGE_DESCRIPTIONS = {
    1: "segmentation",
    2: "minimum_area",
    3: "border_exclusion",
    4: "area_trimming",
    5: "tracking_assignment",
    6: "displacement_trimming",
}


def saved_analysis(tmp_path):
    source = tmp_path / "analysis"
    images = tmp_path / "images"
    (source / "masks").mkdir(parents=True)
    images.mkdir()
    rows, entries = [], []
    for time in (0, 5):
        mask = np.zeros((50, 900), dtype=np.int32)
        for cell in range(1, 21):
            x = 40 * cell + (cell if time else 0)
            mask[19:22, x - 1 : x + 2] = cell
            rows.append({"image_name": name(time), "cell_id": cell, "x": x, "y": 20, "area_px": 9})
        tifffile.imwrite(source / "masks" / f"{name(time)}.labels.tif", mask)
        tifffile.imwrite(
            images / name(time), np.full((50, 900, 3), 80, dtype=np.uint8), photometric="rgb"
        )
        entries.append({"image_name": name(time), "source": str(images / name(time))})
    pd.DataFrame(rows).to_csv(source / "cells.csv", index=False)
    pd.DataFrame({"image_name": [name(0), name(5)], "status": ["success"] * 2}).to_csv(
        source / "summary.csv", index=False
    )
    (source / "run.json").write_text(json.dumps({"images": entries}))
    return source, images


def overlay_entries(output):
    return [
        e
        for e in json.loads((output / "tracking.json").read_text())["step_overlays"]
        if e["step"] == 6
    ]


@pytest.mark.parametrize("preview_available", [True, False])
@pytest.mark.parametrize("override_root", [True, False])
def test_tracking_prefers_recorded_enhanced_preview(tmp_path, preview_available, override_root):
    source, images = saved_analysis(tmp_path)
    manifest = json.loads((source / "run.json").read_text())
    (source / "enhanced").mkdir()
    for entry in manifest["images"]:
        relative = f"enhanced/{entry['image_name']}.enhanced.png"
        entry["artifacts"] = {"enhanced_image": relative}
        if preview_available:
            Image.new("RGB", (900, 50), (170, 170, 170)).save(source / relative)
    (source / "run.json").write_text(json.dumps(manifest))
    output = tmp_path / "tracking"
    track_results(source, output, image_root=images if override_root else None)
    entries = json.loads((output / "tracking.json").read_text())["step_overlays"]
    for entry in entries:
        assert entry["status"] == "success"
        background = np.asarray(Image.open(output / entry["path"]))[0, 0]
        np.testing.assert_array_equal(background, [170 if preview_available else 80] * 3)
        assert ("enhanced" in Path(entry["source"]).parts) is preview_available


def test_final_overlay_removes_displacement_filtered_cells(tmp_path):
    source, _ = saved_analysis(tmp_path)
    output = tmp_path / "tracking"
    result = track_results(source, output)
    assert [entry["status"] for entry in overlay_entries(output)] == ["success"] * 2
    first = np.asarray(
        Image.open(output / "overlays" / f"{name(0)}.overlay_s6_displacement_trimming.png")
    )
    later = np.asarray(
        Image.open(output / "overlays" / f"{name(5)}.overlay_s6_displacement_trimming.png")
    )
    assert later.shape == (50, 900, 3)
    np.testing.assert_array_equal(later[0, 0], [80, 80, 80])
    for cell in range(1, 21):
        x = 40 * cell + cell
        if cell <= 18:
            np.testing.assert_array_equal(later[19, x - 1], [255, 170, 0])
            np.testing.assert_array_equal(later[20, x], [255, 0, 255])
        else:
            assert np.all(later[15:36, x - 5 : x + 25] == 80)
        np.testing.assert_array_equal(first[20, 40 * cell], [255, 0, 255])
    assert len(result.cells[result.cells.image_name == name(5)]) == 18
    assert not (source / "overlays").exists()


@pytest.mark.parametrize("separate_output", [False, True])
def test_analysis_exports_final_overlay_in_the_tracking_output(tmp_path, separate_output):
    source, images = saved_analysis(tmp_path)
    masks = [tifffile.imread(source / "masks" / f"{name(time)}.labels.tif") for time in (0, 5)]

    class Segmenter:
        def segment(self, image):
            return masks.pop(0)

    fixture = CellAnalyzer(AnalysisConfig(min_area=1, trim_area_percent=0), segmenter=Segmenter())
    output_arg = tmp_path / "output" if separate_output else None
    assert run_batch(images, output_arg, analyzer=fixture, tracking=TrackingConfig()) == 0
    analysis = output_arg if separate_output else images / "Results"
    tracking = analysis / "tracking" if separate_output else analysis
    final = np.asarray(
        Image.open(tracking / "overlays" / f"{name(5)}.overlay_s6_displacement_trimming.png")
    )
    np.testing.assert_array_equal(final[20, 40 * 18 + 18], [255, 0, 255])
    assert np.all(final[15:36, 40 * 19 + 19 - 5 : 40 * 19 + 19 + 25] == 80)
    assert len(pd.read_csv(analysis / "cells.csv")) == 40
    assert all(e["status"] == "success" for e in overlay_entries(tracking))
    for step in range(1, 7):
        root = analysis if step <= 4 else tracking
        assert (
            root / "overlays" / f"{name(5)}.overlay_s{step}_{STAGE_DESCRIPTIONS[step]}.png"
        ).exists()
    for root in {analysis, tracking}:
        expected_steps = (
            range(1, 7) if analysis == tracking else (range(1, 5) if root == analysis else (5, 6))
        )
        assert {p.name for p in (root / "overlays").iterdir()} == {
            f"{name(time)}.overlay_s{step}_{STAGE_DESCRIPTIONS[step]}.png"
            for time in (0, 5)
            for step in expected_steps
        }
    before_displacement = np.asarray(
        Image.open(tracking / "overlays" / f"{name(5)}.overlay_s5_tracking_assignment.png")
    )
    np.testing.assert_array_equal(before_displacement[20, 40 * 19 + 19], [255, 0, 255])
    numbered_final = np.asarray(
        Image.open(tracking / "overlays" / f"{name(5)}.overlay_s6_displacement_trimming.png")
    )
    np.testing.assert_array_equal(numbered_final, final)
    step_entries = json.loads((tracking / "tracking.json").read_text())["step_overlays"]
    assert len(step_entries) == 4
    assert all(e["status"] == "success" for e in step_entries)
    segmentation = np.asarray(
        Image.open(analysis / "overlays" / f"{name(5)}.overlay_s4_area_trimming.png")
    )
    np.testing.assert_array_equal(segmentation[20, 40 * 19 + 19], [255, 0, 255])


def test_renderer_labels_persistent_ids_and_retains_flagged_observations(monkeypatch):
    drawn = []
    monkeypatch.setattr(
        ImageDraw.ImageDraw, "text", lambda self, xy, text, **kw: drawn.append(text)
    )
    cells = pd.DataFrame(
        {
            "cell_id": [1, 2, 3],
            "track_id": [99, 42, 17],
            "x": [10, 30, 50],
            "y": [10] * 3,
            "link_status": ["new", "gap_closed", "matched"],
            "review_required": [False, False, True],
        }
    )
    mask = np.zeros((30, 70), dtype=np.int64)
    for cell in cells.itertuples():
        mask[9:12, cell.x - 1 : cell.x + 2] = cell.track_id
    image = np.zeros((30, 70, 3), dtype=np.uint8)
    result = SegmentationResult(mask, cells)
    make_overlay(image, result, label_column="track_id")
    assert drawn == ["99", "42", "17"]
    drawn.clear()
    make_overlay(image, result)
    assert drawn == ["1", "2", "3"]


def test_integrated_distinct_overlays_and_empty_frame(tmp_path):
    images = tmp_path / "images"
    images.mkdir()
    write_rgb(images / name(0))
    blank = write_rgb(images / name(5), intensity=0)
    assert run_batch(images, analyzer=analyzer(), tracking=TrackingConfig()) == 0
    output = images / "Results"
    assert [entry["status"] for entry in overlay_entries(output)] == ["success"] * 2
    np.testing.assert_array_equal(
        np.asarray(
            Image.open(output / "overlays" / f"{name(5)}.overlay_s6_displacement_trimming.png")
        ),
        blank,
    )
    original = (
        output / "overlays" / f"{name(0)}.overlay_s6_displacement_trimming.png"
    ).read_bytes()
    with pytest.raises(FileExistsError):
        track_results(output)
    assert (
        output / "overlays" / f"{name(0)}.overlay_s6_displacement_trimming.png"
    ).read_bytes() == original


@pytest.mark.parametrize("step", [5, 6])
def test_overlay_collision_requires_overwrite_before_writing_tables(tmp_path, step):
    source, _ = saved_analysis(tmp_path)
    (source / "overlays").mkdir()
    destination = source / "overlays" / f"{name(0)}.overlay_s{step}_{STAGE_DESCRIPTIONS[step]}.png"
    destination.write_bytes(b"previous overlay")
    with pytest.raises(FileExistsError):
        track_results(source)
    assert not (source / "tracked_cells.csv").exists()
    track_results(source, overwrite=True)
    assert destination.read_bytes() != b"previous overlay"


@pytest.mark.parametrize("overwrite", [False, True])
def test_tracking_preserves_existing_analysis_overlays(tmp_path, overwrite):
    source, _ = saved_analysis(tmp_path)
    (source / "overlays").mkdir()
    original = source / "overlays" / f"{name(5)}.overlay.png"
    original.write_bytes(b"earlier analysis overlay")
    track_results(source, overwrite=overwrite)
    assert original.read_bytes() == b"earlier analysis overlay"
    filtered = source / "overlays" / f"{name(5)}.overlay_s6_displacement_trimming.png"
    assert filtered.exists()
    image = np.asarray(Image.open(filtered))
    assert np.all(image[15:36, 40 * 19 + 19 - 5 : 40 * 19 + 19 + 25] == 80)
    assert (
        overlay_entries(source)[1]["path"]
        == f"overlays/{name(5)}.overlay_s6_displacement_trimming.png"
    )


@pytest.mark.parametrize(
    "problem",
    [
        "missing_manifest",
        "malformed_manifest",
        "missing_image",
        "unreadable_image",
        "dimensions",
        "render",
    ],
)
def test_overlay_failures_preserve_previous_file_and_complete_tracking(
    tmp_path, monkeypatch, caplog, problem
):
    source, images = saved_analysis(tmp_path)
    if problem == "missing_manifest":
        (source / "run.json").unlink()
    elif problem == "malformed_manifest":
        (source / "run.json").write_text("{invalid")
    elif problem == "missing_image":
        (images / name(0)).unlink()
    elif problem == "unreadable_image":
        (images / name(0)).write_bytes(b"invalid TIFF")
    elif problem == "dimensions":
        write_rgb(images / name(0))
    else:

        def fail(*args, **kwargs):
            raise RuntimeError("render failed")

        monkeypatch.setattr("incucyte_cells.tracking.make_overlay", fail)
    (source / "overlays").mkdir()
    destination = source / "overlays" / f"{name(0)}.overlay_s6_displacement_trimming.png"
    destination.write_bytes(b"old overlay")
    result = track_results(source, overwrite=True)
    assert len(result.cells) == 38
    entry = overlay_entries(source)[0]
    assert entry["status"] == "failed"
    assert entry["error"]
    assert entry["existing_overlay_preserved"] is True
    assert destination.read_bytes() == b"old overlay"
    assert "may show cells excluded" in caplog.text
    assert (source / "masks" / f"{name(0)}.tracks.tif").exists()


def test_image_root_overrides_recorded_paths_without_manifest(tmp_path):
    source, images = saved_analysis(tmp_path)
    moved = tmp_path / "moved"
    images.rename(moved)
    output = tmp_path / "tracking"
    # The override takes precedence over the now stale manifest paths.
    assert main(["track", str(source), "--output", str(output), "--image-root", str(moved)]) == 0
    assert all(e["status"] == "success" for e in overlay_entries(output))
    (source / "run.json").unlink()
    track_results(source, image_root=moved)
    assert all(e["status"] == "success" for e in overlay_entries(source))


def test_failed_save_is_atomic_and_removes_temporary_file(tmp_path, monkeypatch):
    source, _ = saved_analysis(tmp_path)
    (source / "overlays").mkdir()
    previous = source / "overlays" / f"{name(0)}.overlay_s6_displacement_trimming.png"
    previous.write_bytes(b"previous")

    def fail(self, fp, **kwargs):
        fp.write_bytes(b"partial PNG")
        raise OSError("disk write failed")

    monkeypatch.setattr(Image.Image, "save", fail)
    track_results(source, overwrite=True)
    assert previous.read_bytes() == b"previous"
    assert list((source / "overlays").iterdir()) == [previous]
    assert all(e["status"] == "failed" for e in overlay_entries(source))
