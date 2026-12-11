"""Run one image through the capture API's YOLO+SAM3 predictor."""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path
from typing import Any

import numpy as np
from dotenv import load_dotenv
from numpy.typing import NDArray
from PIL import Image, ImageDraw

WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(WORKSPACE_ROOT / "src"))

from sam3_pipeline.domain.annotation import Candidate  # noqa: E402
from sam3_pipeline.domain.capture import CaptureError, CaptureSample  # noqa: E402
from sam3_pipeline.infrastructure.annotation_store import digest_file, read_json  # noqa: E402
from sam3_pipeline.infrastructure.capture_predictor import Sam3CapturePredictor, YoloDiagnostic  # noqa: E402
from sam3_pipeline.infrastructure.matching import ArrayMask  # noqa: E402

LOGGER = logging.getLogger(__name__)
IMAGE_PATH = Path("C:\\work\\SPD\\shared_data\\2026-11-24\\session_113832_000000_0b4006\\raw\\c31614ed3a5c4b3993ab0aa8218f7a37.jpg")
CONFIG_PATH = WORKSPACE_ROOT / "src" / "configs" / "capture.json"
OUTPUT_DIRECTORY = Path(__file__).parent / "output"
SESSION_ID = "single-image-check"
DECLARATION_ID = "single-image-check"
TAG_REVISION = 1
MASK_COLOR = (45, 115, 255, 100)
YOLO_COLOR = (0, 200, 80)
SAM3_COLOR = (255, 65, 65)
LINE_WIDTH = 3


def _resolve_image_path() -> Path:
    """Resolve the editable image constant and reject its untouched placeholder."""
    if str(IMAGE_PATH) == "REPLACE_WITH_IMAGE_PATH":
        raise CaptureError("Set IMAGE_PATH in this script to an existing image file.")
    image_path = IMAGE_PATH
    if not image_path.is_absolute():
        image_path = WORKSPACE_ROOT / image_path
    return image_path.resolve()


def _resolve_optional_config_path(config: dict[str, Any], key: str, base: Path) -> Path | None:
    """Resolve an optional model asset path relative to capture.json."""
    value = config.get(key)
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise CaptureError(f"{CONFIG_PATH} key '{key}' must be a non-empty path or null.")
    path = Path(value)
    if not path.is_absolute():
        path = base / path
    return path.resolve()


def _create_sample(image_path: Path) -> CaptureSample:
    """Build the existing predictor input contract for exactly one local image."""
    if not image_path.is_file():
        raise CaptureError(f"Image file does not exist: {image_path}")
    with Image.open(image_path) as source:
        rgb_image = source.convert("RGB")
        width, height = rgb_image.size
    return CaptureSample(
        session_id=SESSION_ID,
        image_id=image_path.stem,
        declaration_id=DECLARATION_ID,
        arrangement_no=1,
        image_path=image_path,
        sha256=digest_file(image_path),
        width=width,
        height=height,
        tag_revision=TAG_REVISION,
        tags=(),
        source_path=str(image_path),
    )


def _create_predictor(config_path: Path) -> Sam3CapturePredictor:
    """Load only capture inference settings and enable the existing YOLO path."""
    config = read_json(config_path)
    base = config_path.parent
    checkpoint = _resolve_optional_config_path(config, "checkpoint", base)
    bpe_path = _resolve_optional_config_path(config, "bpe_path", base)
    load_dotenv(WORKSPACE_ROOT / "src" / ".env")
    return Sam3CapturePredictor(
        checkpoint,
        config["prompt"],
        config["min_score"],
        bpe_path,
        use_yolo=True,
        yolo_confidence=config.get("yolo_confidence", 0.8),
    )


def _mask_pixels(candidate: Candidate, sample: CaptureSample) -> NDArray[np.bool_]:
    """Return a predictor-produced binary mask after checking its dimensions."""
    if not isinstance(candidate.mask, ArrayMask):
        raise CaptureError(f"Candidate {candidate.index} does not contain a PNG-exportable mask.")
    pixels = candidate.mask.pixels
    if pixels.shape != (sample.height, sample.width):
        raise CaptureError(f"Candidate {candidate.index} mask dimensions differ from the source image.")
    return pixels


def _render_visualization(
    image: Image.Image,
    sample: CaptureSample,
    yolo_detections: tuple[YoloDiagnostic, ...],
    candidates: tuple[Candidate, ...],
    destination: Path,
) -> None:
    """Draw translucent SAM3 masks and distinct YOLO/SAM3 rectangles."""
    rgba_image = image.convert("RGBA")
    mask_layer = Image.new("RGBA", rgba_image.size, (0, 0, 0, 0))
    for candidate in candidates:
        mask_array = np.zeros((sample.height, sample.width, 4), dtype=np.uint8)
        mask_array[_mask_pixels(candidate, sample)] = MASK_COLOR
        mask_image = Image.fromarray(mask_array)
        mask_layer = Image.alpha_composite(mask_layer, mask_image)
    rgba_image = Image.alpha_composite(rgba_image, mask_layer)
    drawing = ImageDraw.Draw(rgba_image)
    for detection in yolo_detections:
        drawing.rectangle(detection.box, outline=YOLO_COLOR, width=LINE_WIDTH)
        score_text = "n/a" if detection.score is None else f"{detection.score:.3f}"
        drawing.text((detection.box[0], detection.box[1]), f"YOLO {score_text}", fill=YOLO_COLOR)
    for candidate in candidates:
        drawing.rectangle(candidate.box, outline=SAM3_COLOR, width=LINE_WIDTH)
        drawing.text(
            (candidate.box[0], candidate.box[1]),
            f"SAM3 {candidate.score:.3f}",
            fill=SAM3_COLOR,
        )
    rgba_image.convert("RGB").save(destination)


def _render_yolo_visualization(
    image: Image.Image,
    yolo_detections: tuple[YoloDiagnostic, ...],
    destination: Path,
) -> None:
    """Draw only YOLO boxes and confidence scores over the source image."""
    yolo_image = image.convert("RGB")
    drawing = ImageDraw.Draw(yolo_image)
    for detection in yolo_detections:
        drawing.rectangle(detection.box, outline=YOLO_COLOR, width=LINE_WIDTH)
        score_text = "n/a" if detection.score is None else f"{detection.score:.3f}"
        drawing.text(
            (detection.box[0], detection.box[1]),
            f"YOLO {score_text}",
            fill=YOLO_COLOR,
        )
    yolo_image.save(destination)


def _save_outputs(
    image: Image.Image,
    sample: CaptureSample,
    yolo_detections: tuple[YoloDiagnostic, ...],
    candidates: tuple[Candidate, ...],
    output_directory: Path,
) -> dict[str, Path]:
    """Write JSON, per-candidate mask PNGs, and an annotated image."""
    output_directory.mkdir(parents=True, exist_ok=True)
    output_stem = sample.image_path.stem
    visualization_path = output_directory / f"{output_stem}_visualization.png"
    json_path = output_directory / f"{output_stem}_results.json"
    yolo_visualization_path = output_directory / f"{output_stem}_yolo_visualization.png"
    yolo_json_path = output_directory / f"{output_stem}_yolo_results.json"
    output_paths = {
        "json": json_path,
        "visualization": visualization_path,
        "yolo_json": yolo_json_path,
        "yolo_visualization": yolo_visualization_path,
    }
    sam3_results = []
    for candidate in candidates:
        mask_path = output_directory / f"{output_stem}_sam3_mask_{candidate.index:03d}.png"
        mask_image = Image.fromarray(_mask_pixels(candidate, sample).astype(np.uint8) * 255)
        mask_image.save(mask_path)
        output_paths[f"mask_{candidate.index}"] = mask_path
        sam3_results.append(
            {
                "index": candidate.index,
                "bbox_xyxy": list(candidate.box),
                "score": candidate.score,
                "mask_png": mask_path.name,
            }
        )
    yolo_results = [
        {"bbox_xyxy": list(detection.box), "score": detection.score}
        for detection in yolo_detections
    ]
    _render_visualization(image, sample, yolo_detections, candidates, visualization_path)
    _render_yolo_visualization(image, yolo_detections, yolo_visualization_path)
    result = {
        "source_image": str(sample.image_path),
        "source_sha256": sample.sha256,
        "width": sample.width,
        "height": sample.height,
        "yolo_detections": yolo_results,
        "sam3_candidates": sam3_results,
        "visualization_png": visualization_path.name,
    }
    json_path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    yolo_result = {
        "source_image": str(sample.image_path),
        "source_sha256": sample.sha256,
        "width": sample.width,
        "height": sample.height,
        "detection_count": len(yolo_results),
        "yolo_detections": yolo_results,
        "visualization_png": yolo_visualization_path.name,
    }
    yolo_json_path.write_text(
        json.dumps(yolo_result, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return output_paths


def main() -> int:
    """Run one inference and report the paths of its local diagnostic outputs."""
    try:
        image_path = _resolve_image_path()
        sample = _create_sample(image_path)
        predictor = _create_predictor(CONFIG_PATH)
        candidates, yolo_detections = predictor.infer_with_diagnostics(sample)
        with Image.open(image_path) as source:
            image = source.convert("RGB")
        output_paths = _save_outputs(
            image,
            sample,
            yolo_detections,
            candidates,
            OUTPUT_DIRECTORY,
        )
    except CaptureError:
        LOGGER.exception("Single-image inference failed")
        return 1
    for artifact, path in output_paths.items():
        LOGGER.info("%s: %s", artifact, path)
    LOGGER.info("YOLO detection count: %d", len(yolo_detections))
    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    raise SystemExit(main())
