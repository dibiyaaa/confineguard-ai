"""Real YOLOv8 full-body person detection and motion-aware tracking for CONFINEGUARD AI."""

from __future__ import annotations

import os
from pathlib import Path
import threading
import time
from typing import List, Optional

import cv2
import numpy as np

from backend.line_counter import LineConfig, VirtualLineCounter
from backend.tracker import WalkingPersonTracker

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("YOLO_CONFIG_DIR", str(WORKSPACE_ROOT / ".ultralytics"))

from ultralytics import YOLO  # noqa: E402


DEFAULT_MODEL_PATH = WORKSPACE_ROOT / "yolov8n.pt"


class YoloPersonEngine:
    """Thread-safe shared YOLOv8 full-body person detector (works without visible faces)."""

    def __init__(self, model_path: Optional[Path] = None) -> None:
        resolved = model_path or DEFAULT_MODEL_PATH
        self.model_name = resolved.name
        self._lock = threading.Lock()
        self._model = YOLO(str(resolved) if resolved.exists() else self.model_name)

        # Warm up model once on a tiny dummy tensor so first webcam frame is fast
        dummy = np.zeros((256, 384, 3), dtype=np.uint8)
        with self._lock:
            self._model.predict(dummy, classes=[0], conf=0.30, imgsz=384, verbose=False)

    def detect_persons(self, frame_bgr: np.ndarray, conf: float = 0.30):
        # Pass a lower pre-filter threshold to feed two-stage tracking
        # when walking people turn sideways, walk away, or are briefly occluded.
        raw_conf = min(0.16, max(0.10, float(conf)))
        with self._lock:
            results = self._model.predict(
                frame_bgr,
                classes=[0],  # COCO class 0 = full-body person (back/side/front/overhead)
                conf=raw_conf,
                iou=0.35,
                imgsz=384,
                verbose=False,
            )
        return results[0]


class PersonTrackingSession:
    """Per-stream WalkingPersonTracker + Virtual Line Crossing session."""

    def __init__(self, engine: YoloPersonEngine, conf_threshold: float = 0.30) -> None:
        self.engine = engine
        self.conf_threshold = conf_threshold
        self.tracker = WalkingPersonTracker(high_conf_thresh=conf_threshold)
        self.counter = VirtualLineCounter(LineConfig())

    def update_settings(self, payload: dict) -> None:
        if "conf_threshold" in payload and payload["conf_threshold"] is not None:
            self.conf_threshold = max(0.15, min(0.95, float(payload["conf_threshold"])))
            self.tracker.set_conf_threshold(self.conf_threshold)

        self.counter.update_config(
            orientation=payload.get("orientation"),
            position=payload.get("position"),
            invert_direction=payload.get("invert_direction"),
            max_occupancy=payload.get("max_occupancy"),
        )

    def reset(self) -> None:
        self.counter.reset_counts()
        self.tracker.reset()

    def process_frame(self, frame_bgr: np.ndarray) -> dict:
        t0 = time.perf_counter()
        frame_h, frame_w = frame_bgr.shape[:2]

        result = self.engine.detect_persons(frame_bgr, conf=self.conf_threshold)
        boxes = result.boxes
        if boxes is not None and len(boxes) > 0:
            xyxy = boxes.xyxy.cpu().numpy()
            confs = boxes.conf.cpu().numpy()
        else:
            xyxy = np.zeros((0, 4), dtype=np.float32)
            confs = np.zeros((0,), dtype=np.float32)

        detections: List[dict] = self.tracker.update(xyxy, confs)
        new_events = self.counter.update(detections, frame_w, frame_h)
        inference_ms = round((time.perf_counter() - t0) * 1000.0, 1)

        return {
            "frame_width": frame_w,
            "frame_height": frame_h,
            "inference_ms": inference_ms,
            "boxes": detections,
            "stats": self.counter.snapshot(),
            "new_events": new_events,
        }


def decode_jpeg_bytes(raw_bytes: bytes) -> Optional[np.ndarray]:
    """Decode raw JPEG/PNG image bytes into a BGR OpenCV ndarray."""
    if not raw_bytes:
        return None
    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    return frame
