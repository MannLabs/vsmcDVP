import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile
from PIL import Image, ImageDraw
from scipy import ndimage

root = Path(__file__).resolve().parents[1]
out = root / "results/all"
manifest = json.loads((out / "run.json").read_text())
assert manifest["status"] == "success", manifest["status"]
assert len(manifest["images"]) == 24
assert all(e["status"] == "success" for e in manifest["images"])
summary = pd.read_csv(out / "summary.csv")
cells = pd.read_csv(out / "cells.csv")
assert len(summary) == 24 and (summary.status == "success").all()
assert not cells.duplicated(["image_name", "cell_id"]).any()
assert set(cells.image_name).issubset(set(summary.image_name))
stats = []
for entry in manifest["images"]:
    name = entry["image_name"]
    source = Path(entry["source"])
    if not source.exists():
        source = root / "data" / name
    rgb = tifffile.imread(source)
    labels = tifffile.imread(out / entry["artifacts"]["labels"])
    overlay = Image.open(
        out / (entry["artifacts"].get("step_4_overlay") or entry["artifacts"]["overlay"])
    )
    frame = cells[cells.image_name == name].set_index("cell_id")
    assert labels.shape == rgb.shape[:2]
    assert labels.dtype == np.int32
    assert overlay.size == (rgb.shape[1], rgb.shape[0])
    expected_ids = np.arange(1, len(frame) + 1)
    np.testing.assert_array_equal(np.unique(labels[labels > 0]), expected_ids)
    np.testing.assert_array_equal(frame.index.to_numpy(), expected_ids)
    assert len(frame) == entry["cell_count"]
    assert len(frame) == summary.loc[summary.image_name == name, "cell_count"].item()
    for cell_id, slices in enumerate(ndimage.find_objects(labels), 1):
        assert slices is not None
        mask = labels[slices] == cell_id
        ys, xs = np.nonzero(mask)
        cell = frame.loc[cell_id]
        assert len(xs) == cell.area_px
        assert np.isclose(xs.mean() + slices[1].start, cell.x, rtol=0, atol=1e-10)
        assert np.isclose(ys.mean() + slices[0].start, cell.y, rtol=0, atol=1e-10)
        border = bool(
            xs.min() + slices[1].start == 0
            or xs.max() + slices[1].start == labels.shape[1] - 1
            or ys.min() + slices[0].start == 0
            or ys.max() + slices[0].start == labels.shape[0] - 1
        )
        assert border == cell.touches_border
        assert cell.area_px >= manifest["config"]["min_area"]
    stats.append(
        {
            "image_name": name,
            "cell_count": len(frame),
            "border_cell_count": int(frame.touches_border.sum()),
            "median_area_px": float(frame.area_px.median()),
            "mean_area_px": float(frame.area_px.mean()),
            "coverage": float((labels > 0).mean()),
            "seconds": entry["seconds"],
        }
    )
if Path(manifest["checkpoint"]).exists():
    with Path(manifest["checkpoint"]).open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == manifest["checkpoint_sha256"]
else:
    print("Checkpoint not present locally; retained the recorded hash without rechecking weights.")
(out / "verification.json").write_text(
    json.dumps({"verified_images": 24, "verified_cells": len(cells), "frames": stats}, indent=2)
    + "\n"
)
print("Verified images:", len(stats), "verified cell rows:", len(cells))
print(pd.DataFrame(stats).to_string(index=False))

# Native-resolution paired crops for the agreed early/middle/late visual review.
review = out / "review"
review.mkdir(exist_ok=True)
names = [
    "VID186_A1_1_00d00h00m.tif",
    "VID186_A1_1_00d00h30m.tif",
    "VID186_A1_1_00d01h00m.tif",
    "VID186_A1_2_00d00h00m.tif",
    "VID186_A1_2_00d00h25m.tif",
    "VID186_A1_2_00d00h50m.tif",
]
box = (300, 250, 900, 750)
for name in names:
    original = Image.fromarray(tifffile.imread(root / "data" / name)).crop(box)
    overlay_path = out / "overlays" / (name + ".overlay_s4_area_trimming.png")
    if not overlay_path.exists():
        overlay_path = out / "overlays" / (name + ".overlay.png")
    overlay = Image.open(overlay_path).crop(box)
    pair = Image.new("RGB", (1200, 532), "white")
    pair.paste(original, (0, 32))
    pair.paste(overlay, (600, 32))
    draw = ImageDraw.Draw(pair)
    draw.text((8, 8), name + " | original (left), segmentation (right)", fill="black")
    pair.save(review / (name + ".comparison.png"))
print("Saved six original/overlay comparison crops to", review)
