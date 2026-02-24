"""
Rule-based gesture classifier with temporal debouncing and confirmation buffering.

Gesture pipeline:
    HandResult → GestureClassifier.classify() → GestureEvent (or None)

Extending:
    Subclass GestureClassifier and override _classify_raw() to add new gestures
    without touching the debounce/confirmation machinery.
"""
from __future__ import annotations

import logging
import time
from collections import deque
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Deque, Dict, List, Optional, Tuple

import numpy as np

from gesture_control.config.settings import GestureConfig
from gesture_control.core.hand_tracker import HandResult

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Gesture taxonomy
# ---------------------------------------------------------------------------

class Gesture(Enum):
    """All gestures the classifier can emit."""
    UNKNOWN        = auto()

    # Static poses
    OPEN_PALM      = auto()   # All fingers extended
    FIST           = auto()   # All fingers closed
    POINTING       = auto()   # Only index extended
    PEACE          = auto()   # Index + middle extended
    THUMBS_UP      = auto()   # Thumb up, rest folded
    THUMBS_DOWN    = auto()   # Thumb down, rest folded
    PINCH          = auto()   # Thumb + index close together
    ROCK           = auto()   # Index + pinky extended (🤘)
    OK_SIGN        = auto()   # Thumb + index circle, rest extended

    # Dynamic / motion-based
    SWIPE_LEFT     = auto()
    SWIPE_RIGHT    = auto()
    SWIPE_UP       = auto()
    SWIPE_DOWN     = auto()


@dataclass(frozen=True)
class GestureEvent:
    """An emitted gesture with metadata."""
    gesture: Gesture
    confidence: float          # [0, 1]
    timestamp: float           # time.monotonic()
    centroid: Tuple[float, float]   # Normalised (x, y) of hand centre
    hand_side: str             # "Left" or "Right"

    def __str__(self) -> str:
        return (
            f"GestureEvent({self.gesture.name}, "
            f"conf={self.confidence:.2f}, "
            f"side={self.hand_side})"
        )


# ---------------------------------------------------------------------------
# Geometry helpers (all operate on normalised coords)
# ---------------------------------------------------------------------------

def _distance(a: Tuple[float, float], b: Tuple[float, float]) -> float:
    return float(np.hypot(a[0] - b[0], a[1] - b[1]))


def _landmark_xy(hand: HandResult, idx: int) -> Tuple[float, float]:
    lm = hand.landmarks[idx]
    return (lm.x, lm.y)


# ---------------------------------------------------------------------------
# Swipe tracker (motion-based gestures)
# ---------------------------------------------------------------------------

@dataclass
class _MotionTracker:
    """Track centroid history to detect directional swipes."""
    window_size: int = 12           # frames to keep
    history: Deque[Tuple[float, float, float]] = field(
        default_factory=lambda: deque(maxlen=12)
    )  # (x, y, timestamp)

    def update(self, x: float, y: float) -> None:
        self.history.append((x, y, time.monotonic()))

    def detect_swipe(
        self, velocity_threshold: float
    ) -> Optional[Gesture]:
        """
        Return a SWIPE_* gesture if the centroid travelled fast enough,
        otherwise None.  Uses oldest → newest displacement / time.
        """
        if len(self.history) < 6:
            return None

        oldest = self.history[0]
        newest = self.history[-1]

        dt = newest[2] - oldest[2]
        if dt <= 0:
            return None

        dx = (newest[0] - oldest[0]) / dt
        dy = (newest[1] - oldest[1]) / dt
        speed = np.hypot(dx, dy)

        if speed < velocity_threshold:
            return None

        # Dominant axis
        if abs(dx) > abs(dy):
            return Gesture.SWIPE_RIGHT if dx > 0 else Gesture.SWIPE_LEFT
        else:
            return Gesture.SWIPE_DOWN if dy > 0 else Gesture.SWIPE_UP

    def reset(self) -> None:
        self.history.clear()


# ---------------------------------------------------------------------------
# Main classifier
# ---------------------------------------------------------------------------

class GestureClassifier:
    """
    Classifies HandResult objects into GestureEvents.

    Features:
    - Rule-based finger-state analysis for static poses
    - Centroid velocity analysis for swipe detection
    - Temporal confirmation buffer (N consecutive frames)
    - Per-gesture cooldown to prevent rapid-fire triggers
    """

    def __init__(self, config: GestureConfig) -> None:
        self._cfg = config
        self._motion = _MotionTracker()

        # Sliding window of raw classifications for confirmation
        self._confirm_buffer: Deque[Gesture] = deque(
            maxlen=config.confirmation_frames
        )

        # Last emitted gesture per gesture type → timestamp
        self._last_emitted: Dict[Gesture, float] = {}

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def classify(self, hand: HandResult) -> Optional[GestureEvent]:
        """
        Process a single hand detection and optionally emit a GestureEvent.

        Returns None if no stable, non-cooled gesture was detected.
        """
        cx, cy = hand.centroid()
        self._motion.update(cx, cy)

        raw = self._classify_raw(hand)
        self._confirm_buffer.append(raw)

        confirmed = self._check_confirmation()
        if confirmed is None or confirmed == Gesture.UNKNOWN:
            return None

        if not self._can_emit(confirmed):
            return None

        self._last_emitted[confirmed] = time.monotonic()
        return GestureEvent(
            gesture=confirmed,
            confidence=hand.confidence,
            timestamp=time.monotonic(),
            centroid=(cx, cy),
            hand_side=hand.handedness,
        )

    def reset(self) -> None:
        """Clear internal state (e.g., when hand leaves frame)."""
        self._confirm_buffer.clear()
        self._motion.reset()

    # ------------------------------------------------------------------
    # Internal – raw single-frame classification
    # ------------------------------------------------------------------

    def _classify_raw(self, hand: HandResult) -> Gesture:
        """
        Classify a single frame without any temporal smoothing.

        Override this in subclasses to add gestures.
        """
        ext = hand.fingers_extended()  # [thumb, index, middle, ring, pinky]

        # --- Swipe (motion) takes priority over static pose ---
        swipe = self._motion.detect_swipe(self._cfg.swipe_velocity_threshold)
        if swipe is not None:
            return swipe

        # --- Static poses ---
        fingers_up = sum(ext)

        # All open
        if all(ext):
            return Gesture.OPEN_PALM

        # Fist
        if not any(ext):
            return Gesture.FIST

        # Pinch (thumb-index distance)
        thumb_tip  = _landmark_xy(hand, hand.THUMB_TIP)
        index_tip  = _landmark_xy(hand, hand.INDEX_TIP)
        if _distance(thumb_tip, index_tip) < self._cfg.pinch_threshold:
            return Gesture.PINCH

        # Only index extended
        if ext[1] and not ext[2] and not ext[3] and not ext[4]:
            return Gesture.POINTING

        # Peace / V-sign
        if ext[1] and ext[2] and not ext[3] and not ext[4]:
            return Gesture.PEACE

        # Rock (index + pinky)
        if ext[1] and not ext[2] and not ext[3] and ext[4]:
            return Gesture.ROCK

        # Thumbs up / down
        if ext[0] and not ext[1] and not ext[2] and not ext[3] and not ext[4]:
            thumb    = hand.landmarks[hand.THUMB_TIP]
            wrist    = hand.landmarks[hand.WRIST]
            if thumb.y < wrist.y:
                return Gesture.THUMBS_UP
            else:
                return Gesture.THUMBS_DOWN

        return Gesture.UNKNOWN

    # ------------------------------------------------------------------
    # Internal – confirmation and cooldown
    # ------------------------------------------------------------------

    def _check_confirmation(self) -> Optional[Gesture]:
        """Return gesture if the entire confirmation buffer agrees."""
        if len(self._confirm_buffer) < self._cfg.confirmation_frames:
            return None
        first = self._confirm_buffer[0]
        if all(g == first for g in self._confirm_buffer):
            return first
        return None

    def _can_emit(self, gesture: Gesture) -> bool:
        """Check per-gesture cooldown."""
        last = self._last_emitted.get(gesture, 0.0)
        return (time.monotonic() - last) >= self._cfg.cooldown_seconds
