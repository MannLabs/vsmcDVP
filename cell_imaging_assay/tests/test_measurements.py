import numpy as np
import pytest

from incucyte_cells import AnalysisConfig, CellAnalyzer
from incucyte_cells.analyzer import CELL_COLUMNS, SHAPE_COLUMNS, measure_cells


class FixedSegmenter:
    def __init__(self, labels):
        self.labels = labels
        self.calls = 0

    def segment(self, image):
        self.calls += 1
        return self.labels.copy()


def test_irregular_mask_has_exact_geometric_centroid_and_area():
    image = np.full((7, 11, 3), 100, dtype=np.uint8)
    labels = np.zeros((7, 11), dtype=np.int64)
    # Deliberately asymmetric coordinates catch row/column swaps and bbox centers.
    coords = [(1, 5), (1, 6), (1, 7), (2, 5)]
    for y, x in coords:
        labels[y, x] = 2_000_000_000  # sparse input IDs must not drive memory allocation
    result = measure_cells(image, labels, AnalysisConfig(min_area=1))
    cell = result.cells.iloc[0]
    assert list(result.cells.columns) == CELL_COLUMNS
    assert cell.cell_id == 1
    assert cell.area_px == 4
    assert cell.x == pytest.approx(5.75)
    assert cell.y == pytest.approx(1.25)
    assert not cell.touches_border
    assert np.count_nonzero(result.labels == cell.cell_id) == cell.area_px
    assert set(np.unique(result.labels)) == {0, 1}


def test_filters_apply_to_instances_and_relabel_consistently():
    image = np.full((10, 12, 3), 100, dtype=np.uint8)
    labels = np.zeros((10, 12), dtype=np.int32)
    labels[0:2, 2:4] = 3  # on the image border
    labels[3:5, 2:4] = 7  # accepted, away from border
    labels[7, 2] = 9  # too small
    labels[3:6, 7:9] = 20  # accepted, away from border
    result = measure_cells(image, labels, AnalysisConfig(min_area=2, exclude_border=True))
    assert result.cells.cell_id.tolist() == [1, 2]
    assert result.cells.area_px.tolist() == [4, 6]
    np.testing.assert_array_equal(result.labels > 0, (labels == 7) | (labels == 20))


@pytest.mark.parametrize("count", [0, 1, 9, 10, 19, 20, 25])
def test_area_tail_filter_removes_each_tail_and_keeps_masks_consistent(count):
    labels = np.zeros((2 * count + 3, count + 3), dtype=int)
    for area in range(1, count + 1):
        # Reverse original IDs so area sorting cannot accidentally use ID order.
        labels[2 * area, 1 : area + 1] = (count - area + 1) * 100
    result = measure_cells(
        np.zeros((*labels.shape, 3), dtype=np.uint8), labels, AnalysisConfig(min_area=1)
    )
    trim = count // 10
    expected_areas = list(range(trim + 1, count - trim + 1))
    assert sorted(result.cells.area_px.tolist()) == expected_areas
    assert result.cells.cell_id.tolist() == list(range(1, len(expected_areas) + 1))
    for cell in result.cells.itertuples():
        assert np.count_nonzero(result.labels == cell.cell_id) == cell.area_px
    assert np.count_nonzero(result.labels) == sum(expected_areas)


def test_area_tail_filter_runs_after_minimum_area_and_border_filters():
    labels = np.zeros((43, 24), dtype=int)
    for area in range(1, 21):
        labels[2 * area, 1 : area + 1] = area
    labels[0, :22] = 99  # excluded border instance, larger than all other cells
    result = measure_cells(
        np.zeros((*labels.shape, 3), dtype=np.uint8),
        labels,
        AnalysisConfig(min_area=3, exclude_border=True),
    )
    # 18 eligible cells: floor(18 * 0.1) = 1 removed from each tail.
    assert result.cells.area_px.tolist() == list(range(4, 20))
    assert not result.cells.touches_border.any()


@pytest.mark.parametrize(
    "percent,expected_ids", [(0, range(1, 11)), (10, range(2, 10)), (20, range(3, 9))]
)
def test_area_tail_filter_is_configurable_and_breaks_ties_by_original_id(percent, expected_ids):
    labels = np.zeros((3, 21), dtype=int)
    labels[1, 1::2] = np.arange(1, 11) * 100
    result = measure_cells(
        np.zeros((*labels.shape, 3), dtype=np.uint8),
        labels,
        AnalysisConfig(min_area=1, trim_area_percent=percent),
    )
    assert set(labels[result.labels > 0]) == {label * 100 for label in expected_ids}


@pytest.mark.parametrize("rotate", [False, True])
def test_rectangle_shape_measurements_are_independent_of_axis_alignment(rotate):
    labels = np.zeros((15, 15), dtype=int)
    labels[4:7, 3:10] = 10
    if rotate:
        labels = np.rot90(labels)
    image = np.zeros((*labels.shape, 3), dtype=np.uint8)
    cell = measure_cells(image, labels, AnalysisConfig(min_area=1)).cells.iloc[0]
    # A uniform seven-pixel row has variance (7**2 - 1) / 12 = 4.
    # Equivalent-ellipse diameters are four times sqrt(moment eigenvalue).
    assert cell.major_axis_length_px == pytest.approx(8)
    assert cell.minor_axis_length_px == pytest.approx(4 * np.sqrt(2 / 3))
    assert cell.eccentricity == pytest.approx(np.sqrt(1 - (2 / 3) / 4))
    # skimage's convex-hull contour spans 7 pixels along x and 2 along y.
    assert cell.feret_diameter_max_px == pytest.approx(np.sqrt(7**2 + 2**2))
    assert cell.solidity == 1
    assert cell.extent == 1


def test_concave_mask_has_lower_solidity_and_extent_than_rectangle():
    labels = np.zeros((8, 8), dtype=int)
    labels[2:6, 2] = 1
    labels[5, 2:6] = 1
    cell = measure_cells(
        np.zeros((8, 8, 3), dtype=np.uint8), labels, AnalysisConfig(min_area=1)
    ).cells.iloc[0]
    assert cell.extent == pytest.approx(7 / 16)
    assert 0 < cell.solidity < 1


@pytest.mark.parametrize("coords", [[(2, 2)], [(2, 2), (3, 3), (4, 4)]])
def test_degenerate_masks_have_finite_shapes_and_zero_minor_axis(coords):
    labels = np.zeros((7, 7), dtype=int)
    for y, x in coords:
        labels[y, x] = 1
    cell = measure_cells(
        np.zeros((7, 7, 3), dtype=np.uint8), labels, AnalysisConfig(min_area=1)
    ).cells.iloc[0]
    assert np.isfinite(cell[SHAPE_COLUMNS].to_numpy(dtype=float)).all()
    assert cell.minor_axis_length_px == 0


def test_border_cells_are_retained_and_flagged_by_default():
    labels = np.ones((2, 3), dtype=int)  # also tests an image with no background label
    image = np.full((2, 3, 3), [60, 100, 60], dtype=np.uint8)
    result = measure_cells(image, labels, AnalysisConfig(min_area=1))
    assert result.cells.touches_border.tolist() == [True]
    assert result.cells.area_px.tolist() == [6]
    assert result.cells.x.tolist() == [1.0]
    assert result.cells.y.tolist() == [0.5]


@pytest.mark.parametrize("color", [(0, 0, 0), (100, 100, 100), (200, 0, 0), (0, 200, 0)])
def test_measurements_do_not_depend_on_pixel_color(color):
    image = np.full((3, 5, 3), color, dtype=np.uint8)
    labels = np.ones((3, 5), dtype=int)
    result = measure_cells(image, labels, AnalysisConfig(min_area=1))
    assert result.cells.area_px.tolist() == [15]
    assert result.cells.x.tolist() == [2.0]
    assert result.cells.y.tolist() == [1.0]
    assert list(result.cells.columns) == CELL_COLUMNS
    reference = measure_cells(np.zeros_like(image), labels, AnalysisConfig(min_area=1))
    np.testing.assert_array_equal(result.cells[SHAPE_COLUMNS], reference.cells[SHAPE_COLUMNS])


@pytest.mark.parametrize("labels", [np.zeros((4, 5), int), np.ones((4, 5), int)])
def test_no_detected_or_no_selected_cells_has_stable_empty_schema(labels):
    result = measure_cells(np.zeros((4, 5, 3), np.uint8), labels, AnalysisConfig(min_area=21))
    assert result.cells.empty
    assert list(result.cells.columns) == CELL_COLUMNS
    assert result.cells.area_px.dtype == np.dtype("int64")
    assert all(result.cells[name].dtype == np.dtype("float64") for name in SHAPE_COLUMNS)
    assert result.labels.dtype == np.int32
    assert not result.labels.any()


@pytest.mark.parametrize(
    "labels", [np.zeros((2, 2), int), np.zeros((3, 5), float), np.full((3, 5), -1, dtype=int)]
)
def test_invalid_segmenter_output_is_rejected(labels):
    with pytest.raises(ValueError):
        measure_cells(np.zeros((3, 5, 3), np.uint8), labels, AnalysisConfig())


def test_analyzer_reuses_injected_segmenter():
    segmenter = FixedSegmenter(np.ones((4, 5), dtype=int))
    analyzer = CellAnalyzer(AnalysisConfig(min_area=1), segmenter=segmenter)
    for _ in range(2):
        assert len(analyzer.analyze(np.zeros((4, 5, 3), np.uint8)).cells) == 1
    assert segmenter.calls == 2


@pytest.mark.parametrize(
    "settings",
    [
        {"min_area": 0},
        {"batch_size": -1},
        {"cpu_threads": 0},
        {"min_area": True},
        {"flow_threshold": -1},
        {"cellprob_threshold": float("nan")},
        {"device": "unknown"},
        {"model": ""},
        {"trim_area_percent": -1},
        {"trim_area_percent": 50},
        {"trim_area_percent": 100},
        {"trim_area_percent": float("nan")},
        {"trim_area_percent": float("inf")},
        {"trim_area_percent": True},
        {"trim_area_percent": "10"},
    ],
)
def test_config_rejects_invalid_settings(settings):
    with pytest.raises(ValueError):
        AnalysisConfig(**settings)
