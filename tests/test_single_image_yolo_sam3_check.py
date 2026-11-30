"""Verify the single-image diagnostic tool's local artifact outputs."""

from __future__ import annotations

import hashlib
import json
import runpy
from pathlib import Path

import numpy as np
from PIL import Image

from sam3_pipeline.domain.annotation import Candidate
from sam3_pipeline.infrastructure.capture_predictor import YoloDiagnostic
from sam3_pipeline.infrastructure.matching import ArrayMask

SCRIPT_PATH = Path(__file__).parents[1] / "src" / "tests" / "single_image_yolo_sam3_check.py"
IMAGE_SIZE = (12, 8)


def test_output_json_references_masks_and_keeps_source_image_unchanged(tmp_path: Path) -> None:
    """Write all artifacts in the output directory without replacing the input."""
    script = runpy.run_path(str(SCRIPT_PATH))
    create_sample = script["_create_sample"]
    save_outputs = script["_save_outputs"]
    image_path = tmp_path / "source.png"
    original_image = Image.new("RGB", IMAGE_SIZE, (20, 40, 60))
    original_image.save(image_path)
    original_bytes = image_path.read_bytes()
    sample = create_sample(image_path)
    candidate = Candidate(
        2,
        (2.0, 1.0, 8.0, 6.0),
        0.91,
        ArrayMask(np.ones((IMAGE_SIZE[1], IMAGE_SIZE[0]), dtype=bool)),
    )

    output_paths = save_outputs(
        original_image,
        sample,
        (YoloDiagnostic((1.0, 1.0, 9.0, 7.0), 0.82),),
        (candidate,),
        tmp_path / "output",
    )

    result = json.loads(output_paths["json"].read_text(encoding="utf-8"))
    assert sample.sha256 == hashlib.sha256(original_bytes).hexdigest()
    assert (sample.width, sample.height) == IMAGE_SIZE
    assert result["yolo_detections"] == [
        {"bbox_xyxy": [1.0, 1.0, 9.0, 7.0], "score": 0.82},
    ]
    yolo_result = json.loads(output_paths["yolo_json"].read_text(encoding="utf-8"))
    assert yolo_result["source_image"] == str(image_path.resolve())
    assert yolo_result["source_sha256"] == sample.sha256
    assert (yolo_result["width"], yolo_result["height"]) == IMAGE_SIZE
    assert yolo_result["detection_count"] == 1
    assert yolo_result["yolo_detections"] == [
        {"bbox_xyxy": [1.0, 1.0, 9.0, 7.0], "score": 0.82},
    ]
    assert result["sam3_candidates"][0]["mask_png"] == output_paths["mask_2"].name
    assert output_paths["mask_2"].is_file()
    assert output_paths["visualization"].is_file()
    assert output_paths["yolo_visualization"].is_file()
    assert image_path.read_bytes() == original_bytes


def test_zero_yolo_detections_still_write_valid_json_and_image(tmp_path: Path) -> None:
    """Write an explicit empty YOLO result and an unchanged visualization."""
    script = runpy.run_path(str(SCRIPT_PATH))
    create_sample = script["_create_sample"]
    save_outputs = script["_save_outputs"]
    image_path = tmp_path / "source.png"
    original_image = Image.new("RGB", IMAGE_SIZE, (20, 40, 60))
    original_image.save(image_path)
    original_bytes = image_path.read_bytes()
    sample = create_sample(image_path)

    output_paths = save_outputs(
        original_image,
        sample,
        (),
        (),
        tmp_path / "output",
    )

    yolo_result = json.loads(output_paths["yolo_json"].read_text(encoding="utf-8"))
    assert yolo_result["detection_count"] == 0
    assert yolo_result["yolo_detections"] == []
    assert output_paths["yolo_visualization"].is_file()
    with Image.open(output_paths["yolo_visualization"]) as yolo_visualization:
        assert yolo_visualization.convert("RGB").tobytes() == original_image.tobytes()
    assert image_path.read_bytes() == original_bytes
