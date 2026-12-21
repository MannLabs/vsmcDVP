# Incucyte cell segmentation

## Quick start
The settings used for the manuscript were:

```bash
uv run incucyte-cells analyze data/ --flow-threshold 0.5 --cellprob-threshold -1 --exclude-border
```

`incucyte_cells` detects individual cells in Incucyte RGB images and measures
their whole-cell footprints. It uses pretrained
[Cellpose-SAM](https://github.com/MouseLand/cellpose), then filters instances by
size, optionally excludes border cells, and removes the smallest and largest
10% of remaining cells per image. Each cell has a geometric centroid
**(x, y)** and an **area in pixels**. Dye labeling is not required.

## Install

Use Python 3.12 and [uv](https://docs.astral.sh/uv/):

```bash
uv python install 3.12
uv sync --python 3.12 --locked
```

On Linux and Windows, this uv configuration installs CUDA 12.8 builds of PyTorch
and torchvision with support for the RTX 5090 (Blackwell). Install a current NVIDIA
driver supporting CUDA 12.8 or later; a separate CUDA toolkit installation is not
required. `uv sync --locked` also replaces CPU-only PyTorch in an existing project
environment. On macOS it uses the standard PyTorch wheels; select `--device mps`
on supported Apple Silicon machines or `--device cpu`.

Verify GPU access before starting analysis:

```bash
uv run python -c "import torch; assert torch.cuda.is_available(), 'CUDA is unavailable'; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0)); x = torch.ones(16, device='cuda'); print((x * x).sum().item())"
```

This should print your RTX 5090 and complete a small GPU calculation. Alternatively,
install into an existing Python 3.11–3.13 environment with
`python -m pip install -e .` and select CUDA 12.8 PyTorch wheels for that machine.

The first analysis downloads the approximately 1.15 GiB `cpsam_v2` weights to
`~/.cellpose/models/`. Subsequent runs reuse them. For offline use, transfer the
checkpoint and pass `--model /path/to/cpsam_v2`; the Python equivalent is
`AnalysisConfig(model="/path/to/cpsam_v2")`.

## Organize files by time-series prefix

Use the standalone script to move files into subfolders named by the prefix
before the `_00d00h00m` timestamp. For example,
`data/VID186_A1_1_00d00h05m.tif` becomes
`data/VID186_A1_1/VID186_A1_1_00d00h05m.tif`.

```bash
python3 organize_files.py --dry-run
python3 organize_files.py
```

The default input is `data/` next to the script. To organize another folder,
run `python3 organize_files.py /path/to/images`. Only files directly in that
folder are considered; unmatched names and existing subfolders are left alone.
Existing destination files cause an error rather than being overwritten.
The script uses only Python's standard library.

After organizing, analyze all prefix folders with
`uv run incucyte-cells analyze data/`. Each image folder gets its own `Results/` subfolder.

## Copy results while preserving folder paths

Use the standalone script to collect all nested `Results/` folders into a separate
location:

```bash
python3 copy_results.py /path/to/source /path/to/destination --dry-run
python3 copy_results.py /path/to/source /path/to/destination
```

To skip masks and overlay folders at any depth inside each results folder:

```bash
python3 copy_results.py /path/to/source /path/to/destination --exclude masks overlay overlays
```

`--exclude` matches directory names case-insensitively and can be combined with
`--dry-run`. Files with those names are still copied. Without `--exclude`, all
contents are copied.

For example, `source/experiment/sample/Results/cells.csv` is copied to
`destination/experiment/sample/Results/cells.csv`. Matching is case-insensitive,
and each matched folder is copied with all its contents, including empty folders.
Only the ancestor paths needed for results are recreated; other source files are
not copied. Source and destination must be separate, non-overlapping directory
trees. Existing destination results folders cause an error before copying starts.
Directory symlinks are skipped during discovery; symlinks inside results folders
are preserved as links. The script uses only Python's standard library.

## Analyze the supplied images

Start with a single frame to inspect the segmentation:

```bash
uv run incucyte-cells analyze data/VID186_A1_1_00d00h00m.tif
```

Then analyze all TIFFs in the folder and its nested subdirectories:

```bash
uv run incucyte-cells analyze data/ --overwrite
```

Each directory containing TIFFs is analyzed separately. By default, result CSVs
and `run.json` are written in a `Results/` subfolder inside that image directory;
masks and overlays go in `Results/masks/` and `Results/overlays/`. For example,
images in `data/VID124_A1_1/` produce results in `data/VID124_A1_1/Results/`.
For a single TIFF, results go in `Results/` inside that TIFF's parent directory.
Use `--output results/all` to
choose a separate output root. Nested input paths are mirrored there: for example,
`data/VID186_A1_1/` writes to `results/all/VID186_A1_1/`.

Input can be one TIFF or a folder; folder discovery is recursive and accepts
directory symlinks. Each physical directory is visited once, preventing loops
and duplicate processing through multiple links. The first path encountered in
the sorted traversal is used for output placement.
Discovery accepts
`.tif` and `.tiff`, including uppercase extensions. Generated `Results/`, `masks/`, `overlays/`,
`histograms/`, `enhanced/`, and `tracking/` directories and the selected output subtree are excluded.
Folders without TIFFs are skipped. Folder failures are logged and processing
continues with other folders; any failure gives a nonzero exit status.
Supported inputs are single-frame, 8-bit RGB or grayscale TIFFs. Reduced-resolution
thumbnail pages are ignored, including the 1×1 thumbnails in the supplied VID124
images. Grayscale values are copied into three channels for the model, preserving
image dimensions and intensity (white-is-zero TIFFs are inverted for display).
Multiple full-resolution frames, RGBA, and 16-bit raw images are rejected explicitly.

Before segmentation, each image is stretched between its 1st and 99th intensity
percentiles (values outside that range are clipped), then enhanced with CLAHE
(clip limit 0.01, 256 bins, local window approximately 1/8 of each image dimension).
Grayscale channels remain identical; color composites are enhanced per channel.
Channels with equal 1st and 99th percentiles are left unchanged. Cellpose's own
normalization remains enabled to scale the 8-bit input for inference. Use
`--no-enhance-contrast` (Python: `AnalysisConfig(enhance_contrast=False)`) to use
the original image with Cellpose's standard normalization instead.
Enhanced previews are saved separately and supply the overlay backgrounds and
histogram intensities when available. Without enhancement, these exports use
the original image. Source TIFFs remain unchanged. Independent enhancement
per frame improves visibility but should not be used to compare absolute intensity
over time. Review segmentation accuracy, especially faint boundaries and noise.

The command reuses one model across folders and processes images sequentially.
Analysis defaults to `--device cuda` in both the CLI and `AnalysisConfig`, and
reports an error if CUDA is unavailable. `uv sync` preserves the CUDA-enabled
dependencies on Linux/Windows. Use `--device auto` to allow CPU fallback,
`--device cpu` to explicitly use CPU, or `--device mps` on supported Apple Silicon
machines. Once the model loads, the command logs its inference device and, for
CUDA, the GPU name. The output `run.json` records `resolved_device` as `cuda`
for GPU runs.

CPU processing is substantially slower than GPU processing. `--cpu-threads 4`
and `--batch-size 4` are conservative defaults; batch size controls model tiles,
not the number of simultaneous input images. Reduce batch size if memory is limited.

### Outputs

| File | Contents |
| --- | --- |
| `cells.csv` | One row per retained cell, across all successful images |
| `summary.csv` | Per-image status, cell count, border count, duration, and errors |
| `masks/<original_filename>.labels.tif` | Native-resolution int32 instance labels |
| `histograms/<original_filename>.histogram.png` | Single grayscale intensity histogram |
| `enhanced/<original_filename>.enhanced.png` | Image after 1st–99th percentile stretching and CLAHE, as supplied to segmentation |
| `overlays/<original_filename>.overlay_s1_segmentation.png` through `.overlay_s4_area_trimming.png` | Numbered views after segmentation, minimum-area filtering, border exclusion, and area trimming |
| `run.json` | Configuration, model name/checkpoint hash, resolved device, dependency versions, source paths, and per-image status |

Histograms include every pixel, including background, before model normalization
or cell filtering, using the enhanced image when available. Each spatial pixel
is counted once. Without enhancement, original grayscale intensities are used
(MINISWHITE values are inverted to displayed intensity).
RGB composites are converted to grayscale using luminance
(0.299 R + 0.587 G + 0.114 B), rounded to an 8-bit intensity. Histogram paths are recorded in `run.json`; rerun analysis
to generate them for existing results.

The measurement columns are:

| Column | Definition |
| --- | --- |
| `image_name` | Original TIFF filename |
| `cell_id` | Mask label; IDs start at 1 and are local to each image |
| `x`, `y` | Geometric centroid in original pixel coordinates; x is column and y is row |
| `area_px` | Number of pixels in the complete retained mask |
| `touches_border` | Whether any mask pixel touches an image edge |
| `major_axis_length_px` | Length of the major axis of the ellipse with the same second central moments as the mask; a cell-length estimate |
| `minor_axis_length_px` | Length of the perpendicular minor axis of that ellipse; a cell-width estimate |
| `feret_diameter_max_px` | Longest straight-line span across the convex-hull contour of the mask (maximum Feret diameter) |
| `eccentricity` | Equivalent ellipse elongation: 0 is circular, values near 1 are elongated |
| `solidity` | Mask area divided by its rasterized convex-hull area; lower values indicate concavity or gaps |
| `extent` | Mask area divided by its axis-aligned bounding-box area |

Shape measurements use scikit-image's `regionprops` definitions and give every
mask pixel equal weight. Ellipse axis lengths are `4 * sqrt(eigenvalue)` of the
pixel-coordinate covariance matrix. They are length/width estimates, not the
longest path along a curved cell or a minimum caliper width. Maximum Feret diameter
uses the convex-hull contour and may differ from the major axis length. A single
pixel has zero ellipse axis lengths; a straight one-pixel-wide line can have zero
minor axis length. Measurements of border cells describe only the visible mask.
All lengths are in original-image pixels, with no physical calibration inferred.

These features are also preserved per observation in tracked-cell CSVs, so they
can be followed over time using `track_id`. Existing analyses without shape
columns can still be tracked; rerun analysis to generate the new measurements.

The top-left pixel has coordinate `(0, 0)`, x increases rightward, and y increases
downward. Centroids can be fractional and are **not intensity weighted**. For a
concave mask the centroid can fall outside its outline. Background is label zero;
each positive label has exactly one CSV row. Border cells are retained by default
and have partial observed areas; use `--exclude-border` to omit them.

An image with no retained cells still gets a mask, overlays, histograms, and count of zero.
Unreadable images and inference errors are recorded individually; processing
continues. Exit codes are 0 for success, 1 for per-image failures, 2 for invalid
arguments/paths, and 130 for interruption. Completed tables are saved on Ctrl-C.
An interrupted image and unprocessed images are recorded in `run.json`.

The `Results/` folder must be empty unless `--overwrite` is supplied. When
explicitly saving alongside images, existing images and unrelated files are allowed,
but existing result files require `--overwrite`. A separate output
folder must also be empty unless `--overwrite` is supplied. Use a separate output
folder for each parameter set if you want to keep earlier results. Overwriting
replaces matching result files and leaves unrelated files in place. Old artifacts from images absent or failing in
the new run may remain; `run.json` identifies the current run's successful outputs.

## Python API

```python
from incucyte_cells import AnalysisConfig, CellAnalyzer

analyzer = CellAnalyzer(AnalysisConfig(device="cuda"))
result = analyzer.analyze("data/VID186_A1_1_00d00h00m.tif")

print(result.cells[["cell_id", "x", "y", "area_px"]])
result.cells.to_csv("measurements.csv", index=False)
labels = result.labels  # NumPy array, shape (height, width), int32

# Reuse analyzer for subsequent frames; its model is loaded only once.
# analyzer.analyze(rgb_uint8_array) also accepts arrays, using image_name="array".
```

## Algorithm and tuning

Every new analysis writes numbered PNGs after each filtering step. For default
outputs they are in each image folder's `Results/overlays/`:

| Filename | Cells shown |
| --- | --- |
| `<original_filename>.overlay_s1_segmentation.png` | Cellpose segmentation before minimum-area, border, or area-tail filtering |
| `<original_filename>.overlay_s2_minimum_area.png` | After minimum-area filtering |
| `<original_filename>.overlay_s3_border_exclusion.png` | After optional border exclusion, before area-tail trimming |
| `<original_filename>.overlay_s4_area_trimming.png` | After trimming area extremes |
| `<original_filename>.overlay_s5_tracking_assignment.png` | After tracking assignment, before displacement trimming |
| `<original_filename>.overlay_s6_displacement_trimming.png` | Final retained observations after displacement trimming |

Steps 1–4 use IDs local to each snapshot; filtering can change their numbering.
Steps 5–6 use persistent track IDs. Step 5 includes new tracks, gap closures,
and review-flagged observations, as well as matches later removed by step 6.
Tracking gates reject proposed links; unmatched detections start new tracks.
Disabled filters still produce their numbered view, which may match the prior
step. Empty frames produce unannotated views.

Only numbered stage overlays are generated. Older `.pre_trim.overlay.png`,
`.overlay.png`, and `.tracks.overlay.png` files already on disk are left untouched.
Numbered files obey
`--overwrite`. `run.json` lists steps 1–4 under each image's `artifacts`;
`tracking.json` lists steps 5–6 in `step_overlays`, including export statuses.
With a separate analysis output root, steps 5–6 go in the corresponding
`tracking/overlays/` folder. `analyze --no-track` exports steps 1–4 only.
Standalone `track` exports steps 5–6; rerun `analyze` to recover earlier stages
from the original TIFFs. Tracking views require the source images and follow
the best-effort behavior described below.

1. Feed the RGB composite (or grayscale copied into RGB channels) to Cellpose 4.2.1.1's `cpsam_v2` instance
   segmentation model. Normalize channels using Cellpose's default percentile
   normalization and run overlapping tiles. Return masks at original resolution.
2. Retain whole masks with an area of at least 50 pixels by default. Optionally
   remove border cells using `--exclude-border`.
3. Rank the remaining cells by pixel area separately in each image and remove
   the smallest 10% and largest 10% by default. Each removal count is rounded down:
   25 cells lose two from each end, while fewer than 10 lose none. Equal-area ties
   are resolved by ascending original segmentation ID. Use `--trim-area-percent 0`
   to disable trimming or choose another percentage from 0 up to (excluding) 50;
   Python users can set `AnalysisConfig(trim_area_percent=10)`.
4. Assign contiguous mask IDs and measure the full masks with equal weight per
   pixel. Pixel color and brightness do not affect mask retention or measurements
   after segmentation.

Trimmed cells are removed from exported masks, overlays, measurements, counts,
and downstream tracking. The setting is recorded in `run.json`. Trimming is
independent per frame, so a cell may be retained in one frame and excluded in
another; it changes the population represented by area and tracking comparisons.
Existing outputs are unchanged until analysis is rerun.

The step 3 overlay shows cells before area trimming. Its IDs are local to that
view and may differ from the post-trim IDs in step 4 and `cells.csv`. The Python
API exposes pre-trim masks and measurements through `result.pre_trim`.

Review early and late frames from both fields, especially where cells touch,
elongate, or become round. The model receives the RGB image or grayscale copied
into RGB channels, so image
appearance can still affect its predicted boundaries.

```bash
uv run incucyte-cells analyze data/ --output results/tuned \
  --min-area 50 --flow-threshold 0.4 --cellprob-threshold 0
```

Lower `--cellprob-threshold` can recover faint regions but also include background;
higher `--flow-threshold` can retain more irregular masks but also segmentation
errors. There is no hard maximum-area filter beyond Cellpose's built-in defaults.
Keep settings fixed across frames when comparing treatments or time points,
after checking that they work throughout.

Results generated by earlier versions may contain only a selected subset of
cells. Rerun `analyze` from the original images to apply the current behavior;
retracking saved masks cannot recover previously excluded cells. Older optional
measurement columns are omitted when generating new tracking exports; current
shape measurements are preserved.

These are estimated **visible 2D cell footprints**, not cell volumes or true
surface areas. Crossing/occluded cells, long thin processes, phase halos, and
rounded clumps can cause merges, splits, or missed boundaries. Segmentation `cell_id` values are local to each frame; use the tracking
workflow below for persistent `track_id` values. No pixel-to-micron calibration is inferred from TIFF
display-resolution metadata. Numerical segmentation accuracy requires independent
manual outlines; visual review alone cannot establish it.

## Track cells across the time course

Filename `VID186_A1_1_00d00h05m.tif` means experiment `VID186`, vial `A1`,
sampled camera field `1`, and elapsed time 0 days, 0 hours, 5 minutes. The
tracker groups images by experiment/vial/sample and sorts by elapsed minutes,
including hour and day rollovers. Different samples and vials never share tracks.
It assumes that each sample number identifies the same camera field over time.

Track the saved segmentation without downloading weights or rerunning inference:

```bash
uv run incucyte-cells track results/all --output results/tracked
```

New analyses segment and track together by default, separately within each folder:

```bash
uv run incucyte-cells analyze data/
```

The second command writes all CSVs in each image folder's `Results/` subfolder, including
`area_px_matrix.csv`. Tracking runs separately for each folder. The tracked
observation table is named `tracked_cells.csv`
so the segmentation `cells.csv` is preserved. Tracking masks share the `masks/`
subfolder with segmentation masks, using the distinct `.tracks.tif` suffix.
Use `--overwrite` when replacing existing results.

For an existing analysis, `incucyte-cells track data/VID124_A1_1/Results/` saves tracking
exports in that `Results/` folder and uses `tracked_cells.csv`. With a separate `--output` directory,
the tracked table is named `cells.csv` as before. `analyze --output results/run`
puts tracking exports in each mirrored analysis folder's `tracking/`
subdirectory (for example, `results/run/VID186_A1_1/tracking/`).

Tracking requires filenames in the illustrated format. Use `analyze --no-track`
for segmentation only, which also accepts other filenames. The explicit `--track`
option remains available.

| Tracking file | Contents |
| --- | --- |
| `cells.csv` (or `tracked_cells.csv` alongside analysis) | Original measurements plus persistent `track_id`, filename metadata, elapsed minutes, previous image/local ID, displacement, mask IoU, matching cost, link status, and review flags |
| `tracks.csv` | Each track's first/last time, duration, number of observations, and whether it needs review |
| `area_px_matrix.csv` | One row per `track_id`, one column per image ordered by series and time, containing `area_px`; missing observations are blank |
| `x_px_matrix.csv` | Same layout as the area matrix, containing the cell centroid's x coordinate in original-image pixels |
| `y_px_matrix.csv` | Same layout as the area matrix, containing the cell centroid's y coordinate in original-image pixels |
| `frames.csv` | Time-ordered cell counts, new tracks, matches, gap closures, and review counts, including empty frames |
| `masks/<original_filename>.tracks.tif` | Label TIFFs whose pixel values are persistent track IDs; zero is background |
| `overlays/<original_filename>.overlay_s6_displacement_trimming.png` | Native-resolution enhanced image when available, otherwise original image, annotated with final retained cells, orange outlines, magenta centroids, and white persistent track IDs |
| `tracking.json` | Source analysis folder, tracking parameters, totals, excluded unsuccessful images, and per-image overlay paths, sources, statuses, and errors |

`cell_id` continues to refer to the original per-frame mask. **Use `track_id` to
follow a cell across images** and to interpret the new `.tracks.tif` masks.
IDs are unique within one tracking run; they are not guaranteed to remain the
same after changing the input set or parameters. Original segmentation masks
retain their local IDs. Final tracking overlays use persistent track IDs.

Tracking generates steps 5 and 6 automatically, without repeating inference.
The final step 6 views show exactly the observations in the final tracking table and `.tracks.tif`
masks, including new tracks, gap closures, and review-flagged observations.
Displacement-filtered observations receive no annotations. Empty frames produce
an unannotated original image. Review flags do not change the annotation colours.

Tracking preserves analysis views (steps 1–4) and writes numbered views for
tracking assignment (step 5) and displacement trimming (step 6). When saving
alongside analysis, both views live in `overlays/`. When tracking saves separately,
the filtered overlays go in that tracking output's `overlays/` folder.
For example, `analyze --output results/run` puts final overlays in
`results/run/<image-folder>/tracking/overlays/`. Segmentation-only analysis
(`--no-track`) continues to produce overlays with local cell IDs.

Standalone tracking prefers the enhanced preview recorded in the analysis
`run.json` when that file exists, including when `--image-root` is supplied.
Otherwise it reads original TIFF paths from `run.json`.
If the TIFFs have moved, override those paths with a folder containing the
original filenames:

```bash
uv run incucyte-cells track data/VID124_A1_1/Results/ --overwrite \
  --image-root /path/to/VID124_A1_1
```

The Python equivalent is `track_results(analysis_path, image_root=image_folder,
overwrite=True)`. Use `--overwrite` to replace existing tracking results, including
filtered overlays. Existing segmentation overlays do not require this option and
are preserved by tracking even with `--overwrite`. To add filtered views to an
earlier analysis, run `incucyte-cells track /path/to/Results --overwrite`.

Overlay generation is best effort: missing, unreadable, or dimensionally
incompatible originals and rendering failures produce warnings and per-image
failure records in `tracking.json`, while tracking tables and masks still complete.
Each record includes `image_name`, relative `path`, `source`, and `status`; failures
also include `error` and `existing_overlay_preserved`. An existing overlay is
preserved if its replacement fails, and may show cells from a previous tracking
run. Check `tracking.json` before treating it as a current final view.
Successful replacements are atomic. Tracking saved masks still works without
the original TIFFs; only the overlays require them.

The tracker uses one-to-one global assignment based on mask overlap, predicted
centroid motion, and area similarity. A cell can have only one detection per
frame. Motion is estimated from its previous observations. Allowed displacement
scales with the actual elapsed time, rather than treating filenames as frame
numbers. Default gates permit 12 pixels/minute, at most a fourfold area change,
and reconnection across at most 10 minutes and one intervening empty/missed
frame. For the five-minute acquisition interval, this allows one missed detection.
Change these limits using `--max-speed-px-per-minute`, `--max-area-ratio`,
`--max-gap-minutes`, and `--max-missing-frames`. These defaults are starting values,
not measured biological speeds. `--max-match-cost` and `--ambiguity-margin`
control assignment acceptance and review flags; see `track --help`.

After assignment, tracking removes the 10% of consecutive-frame matches with the
largest actual centroid displacement by default. This is straight-line travel
between measured centroids, not the error relative to predicted motion. Ranking
runs separately for each transition within each experiment/vial/sample series,
using only accepted matches whose previous observation is in the immediately
preceding acquired frame. New detections and gap closures across missed frames
are excluded from ranking. The removal count is rounded down: 25 eligible matches
lose two, and fewer than 10 lose none. Equal displacements are resolved by
ascending current `cell_id` (lower IDs are removed first).

The later observation of each selected match is omitted from tracking CSVs,
area matrices, and persistent-ID masks (its pixels become background). Earlier
observations and original segmentation measurements and masks remain intact.
Final tracking overlays also omit these later observations. Removed matches
do not update track position or velocity, and are not reassigned as new tracks.
Their previous track state remains eligible for the usual gap-closure rules.
`frames.csv` reports `input_cell_count`, retained `cell_count`, and
`displacement_filtered`; `tracking.json` records the setting and total removed.
This filter selects against high observed motion, which changes the population
represented in movement comparisons.

Use `--trim-displacement-percent 0` to disable this filter, or set a percentage
from 0 up to (excluding) 100. The option is available on both `analyze` and `track`;
Python users can set `TrackingConfig(trim_displacement_percent=10)`. Rerun
tracking to apply it to existing results; segmentation need not be repeated.

`link_status` is `new`, `matched`, or `gap_closed`. Close competing matches and
multiple overlapping masks set `review_required` and explain the reason in
`tracking_note`. These links are tentative. New tracks may represent entering
cells, failed matches, or segmentation changes. The algorithm does not establish
cell division lineages, resolve occlusion, or correct camera drift. Review flagged
links and representative unflagged tracks before drawing biological conclusions.

Python users can call `track_results("results/all", "results/tracked")`, or
`track_cells(cells, image_names=names, masks=label_arrays_or_paths)` for in-memory
tables. Pass all acquired image names to include empty frames. Without masks,
`track_cells` uses motion and area; mask-overlap review is then unavailable.

Both tracking commands automatically export `area_px_matrix.csv`,
`x_px_matrix.csv`, and `y_px_matrix.csv`. The position matrices contain the
geometric centroid of each retained cell mask. Coordinates are zero-based, with
the origin at the image's top-left pixel: x increases to the right and y increases
downward. Fractional pixel coordinates are preserved. Missing observations,
including observations removed by the displacement filter, are blank in all
three matrices; a coordinate of zero is a valid position.

To create the matrices from an existing tracked-cell CSV without rerunning tracking:

```python
import pandas as pd
from incucyte_cells import area_matrix, position_matrices

cells = pd.read_csv("results/tracked/cells.csv")
frames = pd.read_csv("results/tracked/frames.csv")
matrix = area_matrix(cells, image_names=frames.image_name.tolist())
matrix.to_csv("results/tracked/area_px_matrix.csv", na_rep="")
x_matrix, y_matrix = position_matrices(cells, image_names=frames.image_name.tolist())
x_matrix.to_csv("results/tracked/x_px_matrix.csv", na_rep="")
y_matrix.to_csv("results/tracked/y_px_matrix.csv", na_rep="")
```

The area matrix uses nullable integers and the position matrices use nullable
floating-point coordinates. All preserve empty images as blank columns when
`image_names` is supplied. Without it, columns include only images
present in the cell table. Duplicate observations for a track in an image raise
an error.

## Development

```bash
uv run pytest -q
uv run ruff check .
```

Routine tests inject known masks and do not download model weights. They verify
exact centroid/area calculations, filtering, border handling, empty results,
TIFF/CSV exports, overwrite protection, unsupported inputs, and failure reporting.
The supplied-image inference results and visual review are documented in
[docs/validation.md](docs/validation.md).

Cellpose is distributed under GPL-3.0; consult its repository for model/data terms
and the appropriate Cellpose-SAM citation when using these results in publications.
