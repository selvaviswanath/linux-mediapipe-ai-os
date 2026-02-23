"""
MediaPipe hand-tracking wrapper — compatible with mediapipe >= 0.10 (Tasks API).

Provides a clean, typed interface over MediaPipe HandLandmarker, returning
structured HandResult objects instead of raw protocol-buffer blobs.

The hand landmarker task model is downloaded automatically on first run and
cached locally in ~/.cache/gesture_control/.
"""
from __future__ import annotations

import logging
import os
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
from mediapipe.tasks.python.vision import RunningMode

from gesture_control.config.settings import HandTrackingConfig

logger = logging.getLogger(__name__)

NUM_LANDMARKS = 21

# Official MediaPipe hand landmarker model
_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
)
_MODEL_CACHE_DIR = Path.home() / ".cache" / "gesture_control"
_MODEL_PATH = _MODEL_CACHE_DIR / "hand_landmarker.task"

# Hand connections for skeleton drawing (MediaPipe standard)
HAND_CONNECTIONS: List[Tuple[int, int]] = [
    (0, 1), (1, 2), (2, 3), (3, 4),           # Thumb
    (0, 5), (5, 6), (6, 7), (7, 8),           # Index
    (0, 9), (9, 10), (10, 11), (11, 12),      # Middle
    (0, 13), (13, 14), (14, 15), (15, 16),    # Ring
    (0, 17), (17, 18), (18, 19), (19, 20),    # Pinky
    (5, 9), (9, 13), (13, 17),                 # Palm
]


# ---------------------------------------------------------------------------
# Typed landmark / result dataclasses
# ---------------------------------------------------------------------------

@dataclass
class Landmark:
    """Normalised coordinates of a single hand landmark."""
    x: float
    y: float
    z: float
    visibility: float = 1.0

    def as_array(self) -> np.ndarray:
        return np.array([self.x, self.y, self.z], dtype=np.float32)

    def pixel_coords(self, width: int, height: int) -> Tuple[int, int]:
        return int(self.x * width), int(self.y * height)


@dataclass
class HandResult:
    """
    Detection result for a single hand in the current frame.

    Landmark indices follow MediaPipe canonical numbering:
    https://developers.google.com/mediapipe/solutions/vision/hand_landmarker
    """
    landmarks: List[Landmark]
    handedness: str       # "Left" or "Right"
    confidence: float     # [0, 1]

    # Canonical landmark indices
    WRIST      = 0
    THUMB_TIP  = 4
    INDEX_TIP  = 8
    MIDDLE_TIP = 12
    RING_TIP   = 16
    PINKY_TIP  = 20
    INDEX_MCP  = 5
    MIDDLE_MCP = 9
    RING_MCP   = 13
    PINKY_MCP  = 17

    FINGER_TIPS = [THUMB_TIP, INDEX_TIP, MIDDLE_TIP, RING_TIP, PINKY_TIP]
    FINGER_PIPS = [3, 6, 10, 14, 18]

    def tip(self, finger_index: int) -> Landmark:
        return self.landmarks[self.FINGER_TIPS[finger_index]]

    def wrist(self) -> Landmark:
        return self.landmarks[self.WRIST]

    def centroid(self) -> Tuple[float, float]:
        xs = [lm.x for lm in self.landmarks]
        ys = [lm.y for lm in self.landmarks]
        return sum(xs) / len(xs), sum(ys) / len(ys)

    def fingers_extended(self) -> List[bool]:
        """
        Heuristic: finger is 'extended' if tip is above its PIP joint
        (lower Y in image space). Thumb uses X-axis comparison.
        """
        extended: List[bool] = []
        lms = self.landmarks

        # Thumb
        if self.handedness == "Right":
            thumb_ext = lms[self.THUMB_TIP].x < lms[3].x
        else:
            thumb_ext = lms[self.THUMB_TIP].x > lms[3].x
        extended.append(thumb_ext)

        # Index → Pinky
        for tip_idx, pip_idx in zip(self.FINGER_TIPS[1:], self.FINGER_PIPS[1:]):
            extended.append(lms[tip_idx].y < lms[pip_idx].y)

        return extended  # [thumb, index, middle, ring, pinky]


# ---------------------------------------------------------------------------
# Model management
# ---------------------------------------------------------------------------

def _ensure_model() -> str:
    """Download the hand landmarker model if not already cached."""
    if _MODEL_PATH.exists():
        return str(_MODEL_PATH)

    _MODEL_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    logger.info("Downloading hand landmarker model → %s", _MODEL_PATH)
    logger.info("Source: %s", _MODEL_URL)

    try:
        urllib.request.urlretrieve(_MODEL_URL, _MODEL_PATH)
        logger.info("Model downloaded successfully (%.1f MB)", _MODEL_PATH.stat().st_size / 1e6)
    except Exception as exc:
        _MODEL_PATH.unlink(missing_ok=True)
        raise RuntimeError(
            f"Failed to download MediaPipe hand landmarker model: {exc}\n"
            f"Download manually from:\n  {_MODEL_URL}\n"
            f"and place it at:\n  {_MODEL_PATH}"
        ) from exc

    return str(_MODEL_PATH)


# ---------------------------------------------------------------------------
# Hand Tracker
# ---------------------------------------------------------------------------

class HandTracker:
    """
    Wraps MediaPipe HandLandmarker (Tasks API, mediapipe>=0.10) with a
    clean context-manager lifecycle.

    Usage::

        with HandTracker(config) as tracker:
            hands = tracker.process(bgr_frame)
            for hand in hands:
                print(hand.handedness, hand.fingers_extended())
    """

    def __init__(self, config: HandTrackingConfig) -> None:
        self._config = config
        self._landmarker: Optional[mp_vision.HandLandmarker] = None

    # ------------------------------------------------------------------
    # Context-manager protocol
    # ------------------------------------------------------------------

    def __enter__(self) -> "HandTracker":
        self.open()
        return self

    def __exit__(self, *_) -> None:
        self.close()

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def open(self) -> None:
        model_path = _ensure_model()
        cfg = self._config

        options = mp_vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
            running_mode=RunningMode.IMAGE,
            num_hands=cfg.max_num_hands,
            min_hand_detection_confidence=cfg.min_detection_confidence,
            min_hand_presence_confidence=cfg.min_detection_confidence,
            min_tracking_confidence=cfg.min_tracking_confidence,
        )
        self._landmarker = mp_vision.HandLandmarker.create_from_options(options)
        logger.info(
            "HandTracker initialised (max_hands=%d, det_conf=%.2f)",
            cfg.max_num_hands,
            cfg.min_detection_confidence,
        )

    def close(self) -> None:
        if self._landmarker is not None:
            self._landmarker.close()
            self._landmarker = None
        logger.info("HandTracker closed")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def process(self, bgr_frame: np.ndarray) -> List[HandResult]:
        """
        Run hand detection on a BGR frame.

        Args:
            bgr_frame: OpenCV BGR image (uint8).

        Returns:
            List of HandResult (one per detected hand, up to max_num_hands).
        """
        if self._landmarker is None:
            raise RuntimeError("HandTracker is not open. Use as context manager.")

        # Convert BGR → RGB for MediaPipe
        rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = self._landmarker.detect(mp_image)

        if not result.hand_landmarks:
            return []

        hands: List[HandResult] = []
        for mp_lms, mp_handedness in zip(result.hand_landmarks, result.handedness):
            landmarks = [
                Landmark(x=lm.x, y=lm.y, z=lm.z)
                for lm in mp_lms
            ]
            # Handedness from Tasks API: list of Category objects
            label = mp_handedness[0].category_name  # "Left" or "Right"
            score = float(mp_handedness[0].score)

            hands.append(HandResult(
                landmarks=landmarks,
                handedness=label,
                confidence=score,
            ))

        return hands

    def draw_landmarks(
        self,
        frame: np.ndarray,
        hands: List[HandResult],
        colour: Tuple[int, int, int] = (0, 255, 0),
    ) -> np.ndarray:
        """
        Overlay landmark skeleton on the frame in-place.

        Returns the annotated frame for convenience chaining.
        """
        h, w = frame.shape[:2]
        for hand in hands:
            for a, b in HAND_CONNECTIONS:
                lm_a = hand.landmarks[a]
                lm_b = hand.landmarks[b]
                pa = (int(lm_a.x * w), int(lm_a.y * h))
                pb = (int(lm_b.x * w), int(lm_b.y * h))
                cv2.line(frame, pa, pb, colour, 2, cv2.LINE_AA)
            for lm in hand.landmarks:
                px, py = int(lm.x * w), int(lm.y * h)
                cv2.circle(frame, (px, py), 5, (255, 255, 255), -1, cv2.LINE_AA)
                cv2.circle(frame, (px, py), 5, colour, 1, cv2.LINE_AA)
        return frame
