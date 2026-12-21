# Tracked cell CSV columns

This document describes the columns in `results/tracked/cells.csv`. When results
are saved alongside the images, the same tracked table is named `tracked_cells.csv`.
Each row represents one detected cell in one image. **Use `track_id` to follow
the same candidate cell over time; `cell_id` identifies its mask within a single
image.**

Final tracking overlays in `overlays/<image_name>.overlay_s6_displacement_trimming.png` annotate exactly
the retained rows of this table using white `track_id` labels, orange outlines,
and magenta centroid crosses. New tracks, gap closures, and review-flagged rows
are included. Displacement-filtered observations are absent. When tracking and
segmentation share an output folder, both views coexist: the earlier
step 1–4 files remain intact. With separate outputs, filtered
overlays go in the tracking output folder. Check per-image overlay
statuses in `tracking.json`: failed replacements preserve existing overlays,
which may not represent the current retained population. Original TIFFs are
located through `run.json`, or the `track --image-root` override.

Numbered overlays `<image_name>.overlay_s5_tracking_assignment.png` show observations after track
assignment but before displacement trimming; `<image_name>.overlay_s6_displacement_trimming.png`
matches the final tracking overlay. Both use persistent track IDs. Earlier
numbered steps 1–4 are produced during analysis, using IDs local to each view.
`tracking.json` records numbered tracking export statuses under `step_overlays`.

| Header | Meaning |
| --- | --- |
| `image_name` | Original image filename. |
| `cell_id` | Cell’s segmentation mask ID within that image. IDs restart in each image. |
| `x` | Cell centroid’s horizontal position in pixels, measured from the left edge. |
| `y` | Cell centroid’s vertical position in pixels, measured from the top edge. |
| `area_px` | Cell’s segmented area, measured as the number of pixels in its mask. |
| `touches_border` | `True` if the mask touches an image edge; its measured area may be incomplete. |
| `major_axis_length_px` | Major-axis length of an ellipse with the same second central moments as the mask; estimates cell length in pixels. |
| `minor_axis_length_px` | Perpendicular minor-axis length of that ellipse; estimates cell width in pixels. |
| `feret_diameter_max_px` | Maximum distance across the mask's convex-hull contour, in pixels. |
| `eccentricity` | Equivalent ellipse eccentricity, from 0 (circular) to 1 (degenerate line). |
| `solidity` | Mask area divided by rasterized convex-hull area. |
| `extent` | Mask area divided by axis-aligned bounding-box area. |
| `experiment` | Experiment identifier parsed from the filename, such as `VID186`. |
| `vial` | Vial position, such as `A1`. |
| `sample` | Sampled camera field number within the vial, such as `1`. |
| `series_id` | Combined experiment, vial, and sample identifier, such as `VID186_A1_1`. Tracking happens separately within each series. |
| `elapsed_minutes` | Acquisition time from the filename, converted to total minutes: days × 1,440 + hours × 60 + minutes. |
| `frame_index` | Chronological frame number within the series, starting at `0`. Counts successfully analyzed frames, including empty frames. |
| `track_id` | Persistent candidate cell identity across time-course images. Unique within this tracking run. |
| `link_status` | `new`: starts a track; `matched`: linked to the preceding frame; `gap_closed`: reconnected across an intervening frame or a time gap longer than five minutes. |
| `previous_image_name` | Image containing the preceding detection assigned to this track. |
| `previous_cell_id` | Local mask ID of that preceding detection. |
| `time_gap_minutes` | Minutes between the current detection and the preceding detection in its track. |
| `displacement_px` | Straight-line distance between the current and preceding centroids, in pixels. This is distance, not speed. |
| `mask_iou` | Mask intersection-over-union with the preceding detection: overlap area ÷ combined area. `0` means no overlap; `1` means identical masks. |
| `match_cost` | Assignment score combining mask overlap, predicted motion, area change, and any missing-frame penalty. Lower values indicate a better match; this is not a probability. |
| `review_required` | `True` when the assignment has competing matches or possible segmentation merge/split issues. `False` does not guarantee correct identity. |
| `tracking_note` | Reason for review: `ambiguous_assignment`, `multiple_overlapping_masks`, or `unmatched_overlapping_mask`. Multiple reasons are separated by semicolons. |

For a `new` track, fields referring to a previous detection or match are blank
because no preceding detection was assigned. A blank `tracking_note` means no
review reason was recorded. `mask_iou` is also blank when masks are unavailable.

Pixel coordinates start at `(0, 0)` in the top-left corner; x increases to the
right and y increases downward. Centroids can have fractional coordinates.

Shape features describe the visible mask with uniform pixel weights. Ellipse
axes do not measure curved cell length or minimum caliper width. Degenerate masks
may have zero axis lengths. Older analysis tables may lack the shape columns;
rerun analysis to generate them.

By default, the largest-displacement 10% of accepted matches between consecutive
acquired frames are excluded, rounding the count down separately per transition
and camera field. These later observations are absent from this table and the
tracking masks; original segmentation results are preserved. New detections and
gap closures across missed frames are not ranked. Equal displacements remove
lower current `cell_id` values first. Set `--trim-displacement-percent 0` to
disable filtering. `frames.csv` records `input_cell_count`, retained `cell_count`,
and `displacement_filtered` for each frame; `tracking.json` records the total.
