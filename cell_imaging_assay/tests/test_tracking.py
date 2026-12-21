import json

import numpy as np
import pandas as pd
import pytest
import tifffile
from test_batch import analyzer, write_rgb

from incucyte_cells import TrackingConfig, parse_filename, track_cells
from incucyte_cells.cli import main, run_batch
from incucyte_cells.tracking import ordered_frames


def name(minutes, sample=1, vial="A1", experiment="VID186"):
    day, minutes = divmod(minutes, 1440)
    hour, minute = divmod(minutes, 60)
    return f"{experiment}_{vial}_{sample}_{day:02}d{hour:02}h{minute:02}m.tif"


def detections(frames):
    return pd.DataFrame(
        [
            {"image_name": name(time, sample), "cell_id": cell, "x": x, "y": 10.0, "area_px": 100}
            for time, sample, objects in frames
            for cell, x in objects
        ],
        columns=["image_name", "cell_id", "x", "y", "area_px"],
    )


@pytest.mark.parametrize("command", ["analyze", "track"])
def test_displacement_default_is_ten_percent_with_explicit_override(command):
    from incucyte_cells.cli import build_parser

    parser = build_parser()
    assert TrackingConfig().trim_displacement_percent == 10
    assert parser.parse_args([command, "input"]).trim_displacement_percent == 10
    assert (
        parser.parse_args(
            [command, "input", "--trim-displacement-percent", "20"]
        ).trim_displacement_percent
        == 20
    )


def test_filename_elapsed_time_and_order():
    frame = parse_filename("/tmp/VID186_A1_1_02d03h05m.tif")
    assert (frame.experiment, frame.vial, frame.sample) == ("VID186", "A1", 1)
    assert frame.elapsed_minutes == 3065
    assert [f.elapsed_minutes for f in ordered_frames([name(1440), name(55), name(60)])] == [
        55,
        60,
        1440,
    ]
    for bad in ["image.tif", "VID186_A1_1_00d24h00m.tif", "VID186_A1_1_00d00h60m.tif"]:
        with pytest.raises(ValueError):
            parse_filename(bad)
    with pytest.raises(ValueError, match="Duplicate acquisition"):
        ordered_frames([name(0), "VID186_a1_01_0d0h0m.tiff"])


def test_stable_ids_ignore_local_ids_input_order_and_isolate_samples():
    cells = detections([(5, 1, [(1, 82), (2, 12)]), (0, 2, [(1, 10)]), (0, 1, [(1, 10), (2, 80)])])
    result = track_cells(cells)
    first = result.cells[result.cells.image_name == name(0)]
    later = result.cells[result.cells.image_name == name(5)]
    assert later.track_id.tolist() == first.track_id.tolist()[::-1]
    assert result.cells[result.cells["sample"] == 2].track_id.iloc[0] not in first.track_id.tolist()
    assert result.cells.groupby(["image_name", "track_id"]).size().max() == 1


def test_motion_prediction_keeps_ids_when_cells_cross():
    cells = detections(
        [(0, 1, [(1, 0), (2, 30)]), (5, 1, [(1, 10), (2, 20)]), (10, 1, [(1, 20), (2, 10)])]
    )
    result = track_cells(cells).cells
    assert result[result.cell_id == 1].track_id.nunique() == 1
    assert result[result.cell_id == 2].track_id.nunique() == 1


@pytest.mark.parametrize("count,percent", [(0, 10), (9, 10), (10, 10), (25, 10), (20, 0), (20, 20)])
def test_displacement_filter_removes_largest_matches_and_rounds_down(count, percent):
    cells = detections(
        [
            (0, 1, [(i, i * 100) for i in range(1, count + 1)]),
            (5, 1, [(i, i * 100 + i) for i in range(1, count + 1)]),
        ]
    )
    result = track_cells(
        cells,
        image_names=[name(0), name(5)],
        config=TrackingConfig(trim_displacement_percent=percent),
    )
    trimmed = int(count * percent / 100)
    later = result.cells[result.cells.image_name == name(5)]
    assert later.cell_id.tolist() == list(range(1, count - trimmed + 1))
    assert later.displacement_px.tolist() == list(range(1, count - trimmed + 1))
    assert result.frames.input_cell_count.tolist() == [count, count]
    assert result.frames.cell_count.tolist() == [count, count - trimmed]
    assert result.frames.displacement_filtered.tolist() == [0, trimmed]


def test_displacement_filter_does_not_update_rejected_tracks_or_trim_gap_closures():
    cells = detections(
        [
            (0, 1, [(i, i * 100) for i in range(1, 21)]),
            (5, 1, [(i, i * 100 + i) for i in range(1, 21)]),
            (10, 1, [(i, i * 100 + i) for i in range(1, 21)]),
        ]
    )
    result = track_cells(cells)
    last = result.cells[result.cells.image_name == name(10)]
    recovered = last[last.cell_id.isin([19, 20])]
    assert recovered.link_status.tolist() == ["gap_closed"] * 2
    assert recovered.previous_image_name.tolist() == [name(0)] * 2
    assert recovered.displacement_px.tolist() == [19, 20]
    assert recovered.track_id.tolist() == [19, 20]
    # Only the 18 consecutive links enter the next ranking; all have zero travel.
    assert result.frames.displacement_filtered.tolist() == [0, 2, 1]
    assert 1 not in last.cell_id.tolist()  # deterministic tie: smallest local ID first


def test_displacement_filter_is_independent_per_series_and_keeps_new_detections():
    cells = detections(
        [
            (0, sample, [(i, i * 100) for i in range(1, count + 1)])
            for sample, count in [(1, 9), (2, 10)]
        ]
        + [
            (5, sample, [(i, i * 100 + i) for i in range(1, count + 1)] + [(99, 9900)])
            for sample, count in [(1, 9), (2, 10)]
        ]
    )
    result = track_cells(cells)
    assert result.frames.displacement_filtered.tolist() == [0, 0, 0, 1]
    new = result.cells[result.cells.cell_id == 99]
    assert new.link_status.tolist() == ["new", "new"]


@pytest.mark.parametrize("percent", [-1, 100, float("nan"), float("inf"), True, "10"])
def test_invalid_displacement_filter_is_rejected(percent):
    with pytest.raises(ValueError, match="trim_displacement_percent"):
        TrackingConfig(trim_displacement_percent=percent)


def test_displacement_filter_exports_zeroed_masks_and_consistent_tables(tmp_path):
    cells = detections(
        [
            (0, 1, [(i, i * 100) for i in range(1, 21)]),
            (5, 1, [(i, i * 100 + i) for i in range(1, 21)]),
        ]
    )
    cells["y"] = 1
    cells["area_px"] = 1
    source = tmp_path / "analysis"
    (source / "masks").mkdir(parents=True)
    cells.to_csv(source / "cells.csv", index=False)
    pd.DataFrame({"image_name": [name(0), name(5)], "status": ["success"] * 2}).to_csv(
        source / "summary.csv", index=False
    )
    for image_name, group in cells.groupby("image_name"):
        mask = np.zeros((3, 2100), dtype=np.int32)
        for cell in group.itertuples():
            mask[1, int(cell.x)] = cell.cell_id
        tifffile.imwrite(source / "masks" / f"{image_name}.labels.tif", mask)
    original = (source / "cells.csv").read_bytes()
    output = tmp_path / "tracking"
    assert (
        main(["track", str(source), "--output", str(output), "--trim-displacement-percent", "10"])
        == 0
    )
    tracked = pd.read_csv(output / "cells.csv")
    last = tracked[tracked.image_name == name(5)]
    mask = tifffile.imread(output / "masks" / f"{name(5)}.tracks.tif")
    assert set(np.unique(mask)) == {0, *last.track_id.tolist()}
    assert np.count_nonzero(mask) == len(last) == 18
    assert mask[1, 1919] == mask[1, 2020] == 0
    matrix = pd.read_csv(output / "area_px_matrix.csv", index_col="track_id")
    assert matrix.loc[[19, 20], name(5)].isna().all()
    assert matrix.loc[[19, 20], name(0)].tolist() == [1, 1]
    for axis in ("x", "y"):
        positions = pd.read_csv(output / f"{axis}_px_matrix.csv", index_col="track_id")
        assert positions.loc[[19, 20], name(5)].isna().all()
        assert positions.loc[[19, 20], name(0)].notna().all()
    frames = pd.read_csv(output / "frames.csv")
    assert frames.cell_count.tolist() == [20, 18]
    assert frames.displacement_filtered.tolist() == [0, 2]
    assert json.loads((output / "tracking.json").read_text())["displacement_filtered"] == 2
    assert (source / "cells.csv").read_bytes() == original
    assert np.count_nonzero(tifffile.imread(source / "masks" / f"{name(5)}.labels.tif")) == 20


def test_empty_frames_gap_closure_and_expiry():
    cells = detections([(0, 1, [(1, 10)]), (10, 1, [(1, 12)]), (25, 1, [(1, 12)])])
    result = track_cells(cells, image_names=[name(t) for t in [0, 5, 10, 25]])
    assert result.cells.track_id.tolist() == [1, 1, 2]
    assert result.cells.link_status.tolist() == ["new", "gap_closed", "new"]
    assert result.frames.cell_count.tolist() == [1, 0, 1, 1]
    assert result.tracks.n_observations.tolist() == [2, 1]
    strict = track_cells(
        cells,
        image_names=[name(t) for t in [0, 5, 10, 25]],
        config=TrackingConfig(max_missing_frames=0),
    )
    assert strict.cells.track_id.nunique() == 3


def test_speed_area_gates_and_ambiguous_matches():
    cells = detections([(0, 1, [(1, 0)]), (5, 1, [(1, 200)])])
    assert track_cells(cells).cells.track_id.nunique() == 2
    cells.loc[1, "x"] = 0
    cells.loc[1, "area_px"] = 1000
    assert track_cells(cells).cells.track_id.nunique() == 2
    cells = detections([(0, 1, [(1, 10), (2, 12)]), (5, 1, [(1, 11)])])
    last = track_cells(cells).cells.iloc[-1]
    assert last.review_required
    assert "ambiguous_assignment" in last.tracking_note


def test_masks_detect_split_and_preserve_one_to_one_links():
    old = np.zeros((20, 20), dtype=np.int32)
    old[5:15, 5:15] = 1
    new = old.copy()
    new[10:15, 5:15] = 2
    cells = pd.DataFrame(
        [
            [name(0), 1, 9.5, 9.5, 100],
            [name(5), 1, 9.5, 7.0, 50],
            [name(5), 2, 9.5, 12.0, 50],
        ],
        columns=["image_name", "cell_id", "x", "y", "area_px"],
    )
    result = track_cells(cells, masks={name(0): old, name(5): new})
    later = result.cells.iloc[1:]
    assert later.track_id.nunique() == 2
    assert later.review_required.all()
    assert later.tracking_note.str.contains("multiple_overlapping_masks").all()
    assert later.mask_iou.dropna().tolist() == [0.5]


def test_tracking_cli_reuses_masks_and_exports_persistent_labels(tmp_path):
    source = tmp_path / "input"
    source.mkdir()
    write_rgb(source / name(0))
    write_rgb(source / name(5), intensity=0)
    write_rgb(source / name(10))
    analysis = tmp_path / "analysis"
    assert (
        run_batch(
            source, analysis, analyzer().config, analyzer=analyzer(), tracking=TrackingConfig()
        )
        == 0
    )
    output = analysis / "tracking"
    cells = pd.read_csv(output / "cells.csv")
    measurements = pd.read_csv(analysis / "cells.csv")
    shape_columns = [
        "major_axis_length_px",
        "minor_axis_length_px",
        "feret_diameter_max_px",
        "eccentricity",
        "solidity",
        "extent",
    ]
    pd.testing.assert_frame_equal(cells[shape_columns], measurements[shape_columns])
    matrix = pd.read_csv(output / "area_px_matrix.csv", index_col="track_id")
    assert matrix.columns.tolist() == [name(0), name(5), name(10)]
    assert matrix.loc[1, name(0)] == 12
    assert pd.isna(matrix.loc[1, name(5)])
    assert matrix.loc[1, name(10)] == 12
    position_outputs = {}
    for axis in ("x", "y"):
        positions = pd.read_csv(output / f"{axis}_px_matrix.csv", index_col="track_id")
        assert positions.columns.tolist() == matrix.columns.tolist()
        assert positions.index.tolist() == matrix.index.tolist()
        assert pd.isna(positions.loc[1, name(5)])
        for row in cells.itertuples():
            assert positions.loc[row.track_id, row.image_name] == getattr(row, axis)
        position_outputs[axis] = positions
    assert cells.track_id.tolist() == [1, 1]
    assert cells.link_status.tolist() == ["new", "gap_closed"]
    assert pd.read_csv(output / "frames.csv").cell_count.tolist() == [1, 0, 1]
    mask = tifffile.imread(output / "masks" / f"{name(10)}.tracks.tif")
    assert np.count_nonzero(mask == cells.track_id.iloc[-1]) == cells.area_px.iloc[-1]
    assert json.loads((output / "tracking.json").read_text())["n_tracks"] == 1
    second = tmp_path / "second"
    assert main(["track", str(analysis), "--output", str(second)]) == 0
    pd.testing.assert_frame_equal(pd.read_csv(second / "cells.csv"), cells)
    pd.testing.assert_frame_equal(
        pd.read_csv(second / "area_px_matrix.csv", index_col="track_id"), matrix
    )
    original_cells = (analysis / "cells.csv").read_bytes()
    assert main(["track", str(analysis)]) == 0
    assert (analysis / "cells.csv").read_bytes() == original_cells

    for axis, positions in position_outputs.items():
        for folder in (second, analysis):
            pd.testing.assert_frame_equal(
                pd.read_csv(folder / f"{axis}_px_matrix.csv", index_col="track_id"), positions
            )

    pd.testing.assert_frame_equal(pd.read_csv(analysis / "tracked_cells.csv"), cells)
    pd.testing.assert_frame_equal(
        pd.read_csv(analysis / "area_px_matrix.csv", index_col="track_id"), matrix
    )
    with pytest.raises(SystemExit):
        main(["track", str(analysis)])
    assert main(["track", str(analysis), "--overwrite"]) == 0
    assert (analysis / "cells.csv").read_bytes() == original_cells

    # Saved analyses from before shape measurements were introduced still track.
    measurements.drop(columns=shape_columns).to_csv(analysis / "cells.csv", index=False)
    legacy_output = tmp_path / "legacy_tracking"
    assert main(["track", str(analysis), "--output", str(legacy_output)]) == 0
    legacy = pd.read_csv(legacy_output / "cells.csv")
    assert legacy.track_id.tolist() == cells.track_id.tolist()
    assert not set(shape_columns) & set(legacy.columns)


def test_all_empty_timecourse_and_invalid_masks():
    cells = detections([])
    result = track_cells(cells, image_names=[name(0), name(5)])
    assert result.cells.empty and result.tracks.empty
    assert result.frames.cell_count.tolist() == [0, 0]
    cells = detections([(0, 1, [(1, 10)])])
    with pytest.raises(ValueError, match="mask IDs"):
        track_cells(cells, masks={name(0): np.zeros((20, 20), dtype=int)})


def test_area_matrix_orders_frames_and_preserves_missing_observations():
    from incucyte_cells import area_matrix

    cells = pd.DataFrame(
        {
            "track_id": [2, 1, 1],
            "image_name": [name(60), name(55), name(60)],
            "area_px": [321, 123, 124],
        }
    )
    matrix = area_matrix(cells, image_names=[name(60), name(5), name(55)])
    assert matrix.index.name == "track_id"
    assert matrix.index.tolist() == [1, 2]
    assert matrix.columns.tolist() == [name(5), name(55), name(60)]
    assert matrix[name(5)].isna().all()
    assert matrix.loc[1, name(55)] == 123
    assert pd.isna(matrix.loc[2, name(55)])
    assert matrix[name(60)].tolist() == [124, 321]
    assert all(str(dtype) == "Int64" for dtype in matrix.dtypes)
    with pytest.raises(ValueError, match="Multiple observations"):
        area_matrix(pd.concat([cells, cells.iloc[:1]]))
    with pytest.raises(ValueError, match="absent"):
        area_matrix(cells, image_names=[name(55)])
    empty = area_matrix(cells.iloc[:0], image_names=[name(0)])
    assert empty.shape == (0, 1)


def test_position_matrices_preserve_fractional_and_zero_coordinates_and_empty_frames():
    from incucyte_cells import position_matrices

    cells = pd.DataFrame(
        {
            "track_id": [2, 1, 1],
            "image_name": [name(60), name(55), name(60)],
            "x": [12.25, 0.0, 2.5],
            "y": [0.0, 8.75, 9.5],
        }
    )
    x, y = position_matrices(cells, image_names=[name(60), name(5), name(55)])
    for matrix in (x, y):
        assert matrix.index.name == "track_id"
        assert matrix.index.tolist() == [1, 2]
        assert matrix.columns.tolist() == [name(5), name(55), name(60)]
        assert matrix[name(5)].isna().all()
        assert pd.isna(matrix.loc[2, name(55)])
        assert all(str(dtype) == "Float64" for dtype in matrix.dtypes)
    assert x.loc[1, name(55)] == 0.0
    assert y.loc[1, name(55)] == 8.75
    assert x[name(60)].tolist() == [2.5, 12.25]
    assert y[name(60)].tolist() == [9.5, 0.0]
    with pytest.raises(ValueError, match="Multiple observations"):
        position_matrices(pd.concat([cells, cells.iloc[:1]]))
    with pytest.raises(ValueError, match="absent"):
        position_matrices(cells, image_names=[name(55)])
    with pytest.raises(ValueError, match="Missing matrix input columns"):
        position_matrices(cells.drop(columns="y"))
    with pytest.raises(ValueError, match="nonmissing"):
        position_matrices(cells.assign(y=float("nan")))
    for matrix in position_matrices(cells.iloc[:0], image_names=[name(0)]):
        assert matrix.shape == (0, 1)


@pytest.mark.parametrize("single_image", [False, True])
def test_default_analysis_outputs_in_results_folder(tmp_path, monkeypatch, single_image):
    from test_batch import FixtureSegmenter

    from incucyte_cells.analyzer import CellAnalyzer

    source = tmp_path / name(0)
    write_rgb(source)
    original = source.read_bytes()
    notes = tmp_path / "notes.txt"
    notes.write_text("preserve")
    monkeypatch.setattr(
        "incucyte_cells.cli.CellAnalyzer",
        lambda config: CellAnalyzer(config, segmenter=FixtureSegmenter()),
    )
    args = ["analyze", str(source if single_image else tmp_path), "--track", "--min-area", "1"]
    assert main(args) == 0
    for filename in (
        "cells.csv",
        "summary.csv",
        "run.json",
        "tracked_cells.csv",
        "tracks.csv",
        "frames.csv",
        "area_px_matrix.csv",
        "x_px_matrix.csv",
        "y_px_matrix.csv",
        "tracking.json",
    ):
        assert (tmp_path / "Results" / filename).is_file()
    assert source.read_bytes() == original
    assert notes.read_text() == "preserve"
    if single_image:
        with pytest.raises(SystemExit):
            main(args)
    else:
        assert main(args) == 1
    assert main([*args, "--overwrite"]) == 0
    assert source.read_bytes() == original
    assert notes.read_text() == "preserve"


def test_batch_api_defaults_to_results_inside_image_directory(tmp_path):
    source = tmp_path / name(0)
    write_rgb(source)
    assert run_batch(source, analyzer=analyzer()) == 0
    assert (tmp_path / "Results" / "cells.csv").is_file()
