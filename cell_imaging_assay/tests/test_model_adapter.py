"""Exercise the real adapter contract without loading or downloading a network."""

import hashlib
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from incucyte_cells import AnalysisConfig, CellAnalyzer
from incucyte_cells.cli import build_parser


@pytest.mark.parametrize(
    "settings,device,bfloat16",
    [({"device": "auto"}, "cpu", False), ({"device": "auto"}, "cuda", False), ({}, "cuda", True)],
)
@pytest.mark.parametrize("enhance_contrast", [True, False])
def test_model_loaded_once_with_explicit_channels_and_supported_precision(
    tmp_path, monkeypatch, caplog, settings, device, bfloat16, enhance_contrast
):
    caplog.set_level("INFO", logger="incucyte_cells")
    checkpoint = tmp_path / "weights"
    checkpoint.write_bytes(b"fixture checkpoint")
    constructed = []
    evaluations = []
    thread_settings = []

    class Model:
        def __init__(self, **kwargs):
            constructed.append(kwargs)
            self.pretrained_model = str(checkpoint)

        def eval(self, image, **kwargs):
            evaluations.append(kwargs)
            return np.ones(image.shape[:2], dtype=np.int32), [], []

    monkeypatch.setitem(
        sys.modules,
        "cellpose",
        SimpleNamespace(models=SimpleNamespace(CellposeModel=Model, MODEL_NAMES=["cpsam_v2"])),
    )
    monkeypatch.setattr(torch.cuda, "is_available", lambda: device == "cuda")
    # Exercise Blackwell precision and float32 fallback for older devices.
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: bfloat16)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda: "Test GPU")
    monkeypatch.setattr(torch, "set_num_threads", thread_settings.append)
    analyzer = CellAnalyzer(
        AnalysisConfig(min_area=1, enhance_contrast=enhance_contrast, **settings)
    )
    for _ in range(2):
        result = analyzer.analyze(np.zeros((4, 6, 3), dtype=np.uint8))
        assert result.cells.area_px.tolist() == [24]
    assert len(constructed) == 1
    assert str(constructed[0]["device"]) == device
    assert constructed[0]["use_bfloat16"] is bfloat16
    assert thread_settings == ([4] if device == "cpu" else [])
    device_messages = [
        record.message
        for record in caplog.records
        if "Cellpose inference device:" in record.message
    ]
    assert device_messages == [
        f"Cellpose inference device: {device}" + (" (Test GPU)" if device == "cuda" else "")
    ]
    assert len(evaluations) == 2
    assert evaluations[0]["channel_axis"] == -1
    assert all(evaluation["normalize"] is True for evaluation in evaluations)
    assert evaluations[0]["resample"] is True
    assert evaluations[0]["min_size"] == 1
    assert (
        analyzer.segmenter.checkpoint_sha256 == hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    )


@pytest.mark.parametrize("entrypoint", ["api", "cli", "explicit"])
def test_unavailable_requested_cuda_fails_before_model_creation(monkeypatch, entrypoint):
    monkeypatch.setitem(sys.modules, "cellpose", SimpleNamespace(models=SimpleNamespace()))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    if entrypoint == "api":
        config = AnalysisConfig()
    elif entrypoint == "cli":
        args = build_parser().parse_args(["analyze", "image.tif"])
        config = AnalysisConfig(device=args.device)
    else:
        config = AnalysisConfig(device="cuda")
    analyzer = CellAnalyzer(config)
    with pytest.raises(RuntimeError, match="CUDA was requested"):
        analyzer.analyze(np.zeros((4, 6, 3), dtype=np.uint8))
