"""
Unit tests for the gesture classifier.

Tests use deterministic HandResult objects (no camera/MediaPipe required).
Run with: pytest tests/ -v
"""
from __future__ import annotations

import time
from unittest.mock import MagicMock, patch

import pytest

from gesture_control.config.settings import GestureConfig
from gesture_control.core.gesture_classifier import (
    Gesture,
    GestureClassifier,
    GestureEvent,
    _MotionTracker,
)
from gesture_control.core.hand_tracker import HandResult, Landmark


# ---------------------------------------------------------------------------
# Helpers to build fake HandResult objects
# ---------------------------------------------------------------------------

def _make_landmark(x=0.5, y=0.5, z=0.0) -> Landmark:
    return Landmark(x=x, y=y, z=z)


def _make_hand(
    *,
    fingers_extended: list[bool],
    handedness: str = "Right",
    centroid: tuple[float, float] = (0.5, 0.5),
    thumb_tip: tuple[float, float] | None = None,
    index_tip: tuple[float, float] | None = None,
) -> HandResult:
    """
    Build a minimal HandResult with controlled finger state.

    The 21 landmarks are positioned such that `fingers_extended()` returns
    exactly `fingers_extended`.
    """
    # Start with all landmarks at (0.5, 0.5, 0.0)
    lms = [_make_landmark() for _ in range(21)]

    # Thumb (index 0-4): compare X axis
    # Extended thumb: tip.x < pip.x for Right hand
    if fingers_extended[0]:
        lms[HandResult.THUMB_TIP] = _make_landmark(x=0.3)   # tip left of pip
        lms[3]                    = _make_landmark(x=0.6)    # pip
    else:
        lms[HandResult.THUMB_TIP] = _make_landmark(x=0.7)
        lms[3]                    = _make_landmark(x=0.6)

    # Index → Pinky: compare Y axis (tip.y < pip.y → extended)
    finger_tip_indices = [HandResult.INDEX_TIP, HandResult.MIDDLE_TIP,
                          HandResult.RING_TIP, HandResult.PINKY_TIP]
    finger_pip_indices = [6, 10, 14, 18]

    for i, (tip_idx, pip_idx) in enumerate(
        zip(finger_tip_indices, finger_pip_indices)
    ):
        if fingers_extended[i + 1]:   # +1 because thumb is index 0
            lms[tip_idx] = _make_landmark(y=0.2)   # above
            lms[pip_idx] = _make_landmark(y=0.6)
        else:
            lms[tip_idx] = _make_landmark(y=0.8)   # below
            lms[pip_idx] = _make_landmark(y=0.6)

    # Override thumb tip / index tip if provided (for pinch tests)
    if thumb_tip:
        lms[HandResult.THUMB_TIP] = _make_landmark(*thumb_tip)
    if index_tip:
        lms[HandResult.INDEX_TIP] = _make_landmark(*index_tip)

    return HandResult(
        landmarks=lms,
        handedness=handedness,
        confidence=0.95,
    )


# ---------------------------------------------------------------------------
# GestureConfig fixture with very short cooldown for tests
# ---------------------------------------------------------------------------

@pytest.fixture
def fast_config() -> GestureConfig:
    return GestureConfig(
        cooldown_seconds=0.0,    # No cooldown – fire every frame
        confirmation_frames=1,   # Single frame confirmation
        swipe_velocity_threshold=999.0,  # Disable swipe in static tests
        pinch_threshold=0.06,
    )


@pytest.fixture
def classifier(fast_config: GestureConfig) -> GestureClassifier:
    return GestureClassifier(fast_config)


# ---------------------------------------------------------------------------
# Static gesture tests
# ---------------------------------------------------------------------------

class TestStaticGestures:
    def test_open_palm(self, classifier):
        hand = _make_hand(fingers_extended=[True, True, True, True, True])
        ev = classifier.classify(hand)
        assert ev is not None
        assert ev.gesture == Gesture.OPEN_PALM

    def test_fist(self, classifier):
        hand = _make_hand(fingers_extended=[False, False, False, False, False])
        ev = classifier.classify(hand)
        assert ev is not None
        assert ev.gesture == Gesture.FIST

    def test_pointing(self, classifier):
        hand = _make_hand(fingers_extended=[False, True, False, False, False])
        ev = classifier.classify(hand)
        assert ev is not None
        assert ev.gesture == Gesture.POINTING

    def test_peace(self, classifier):
        hand = _make_hand(fingers_extended=[False, True, True, False, False])
        ev = classifier.classify(hand)
        assert ev is not None
        assert ev.gesture == Gesture.PEACE

    def test_rock(self, classifier):
        hand = _make_hand(fingers_extended=[False, True, False, False, True])
        ev = classifier.classify(hand)
        assert ev is not None
        assert ev.gesture == Gesture.ROCK

    def test_thumbs_up(self, classifier):
        # Thumb extended upwards, wrist below
        lms = [_make_landmark() for _ in range(21)]
        lms[HandResult.THUMB_TIP] = _make_landmark(x=0.3, y=0.1)  # up
        lms[HandResult.WRIST]     = _make_landmark(x=0.5, y=0.8)  # down
        lms[3] = _make_landmark(x=0.6)
        # All fingers folded
        for tip_idx, pip_idx in zip(
            [HandResult.INDEX_TIP, HandResult.MIDDLE_TIP,
             HandResult.RING_TIP, HandResult.PINKY_TIP],
            [6, 10, 14, 18]
        ):
            lms[tip_idx] = _make_landmark(y=0.8)
            lms[pip_idx] = _make_landmark(y=0.6)

        hand = HandResult(lms, handedness="Right", confidence=0.9)
        ev = classifier.classify(hand)
        assert ev is not None
        assert ev.gesture == Gesture.THUMBS_UP

    def test_pinch(self, classifier):
        hand = _make_hand(
            fingers_extended=[False, False, False, False, False],
            thumb_tip=(0.5, 0.5),
            index_tip=(0.52, 0.51),  # within 0.06 threshold
        )
        ev = classifier.classify(hand)
        assert ev is not None
        assert ev.gesture == Gesture.PINCH


# ---------------------------------------------------------------------------
# Cooldown / debounce tests
# ---------------------------------------------------------------------------

class TestCooldown:
    def test_cooldown_suppresses_repeat(self):
        cfg = GestureConfig(
            cooldown_seconds=10.0,   # Long cooldown
            confirmation_frames=1,
            swipe_velocity_threshold=999.0,
        )
        clf = GestureClassifier(cfg)
        hand = _make_hand(fingers_extended=[True, True, True, True, True])

        ev1 = clf.classify(hand)
        assert ev1 is not None and ev1.gesture == Gesture.OPEN_PALM

        ev2 = clf.classify(hand)   # Same gesture, within cooldown
        assert ev2 is None

    def test_different_gesture_bypasses_cooldown(self):
        cfg = GestureConfig(
            cooldown_seconds=10.0,
            confirmation_frames=1,
            swipe_velocity_threshold=999.0,
        )
        clf = GestureClassifier(cfg)

        open_palm = _make_hand(fingers_extended=[True, True, True, True, True])
        fist      = _make_hand(fingers_extended=[False, False, False, False, False])

        ev1 = clf.classify(open_palm)
        assert ev1 is not None and ev1.gesture == Gesture.OPEN_PALM

        ev2 = clf.classify(fist)
        assert ev2 is not None and ev2.gesture == Gesture.FIST


# ---------------------------------------------------------------------------
# Confirmation buffer tests
# ---------------------------------------------------------------------------

class TestConfirmation:
    def test_requires_N_frames(self):
        cfg = GestureConfig(
            cooldown_seconds=0.0,
            confirmation_frames=3,
            swipe_velocity_threshold=999.0,
        )
        clf = GestureClassifier(cfg)
        hand = _make_hand(fingers_extended=[True, True, True, True, True])

        # First 2 frames: no emission (not confirmed yet)
        assert clf.classify(hand) is None
        assert clf.classify(hand) is None
        # Third frame: confirmed
        ev = clf.classify(hand)
        assert ev is not None
        assert ev.gesture == Gesture.OPEN_PALM

    def test_inconsistent_frames_reset_confirmation(self):
        cfg = GestureConfig(
            cooldown_seconds=0.0,
            confirmation_frames=3,
            swipe_velocity_threshold=999.0,
        )
        clf = GestureClassifier(cfg)

        open_palm = _make_hand(fingers_extended=[True, True, True, True, True])
        fist      = _make_hand(fingers_extended=[False, False, False, False, False])

        clf.classify(open_palm)  # frame 1
        clf.classify(fist)       # frame 2 – different → buffer broken
        ev = clf.classify(open_palm)  # frame 3 – not 3× same
        assert ev is None


# ---------------------------------------------------------------------------
# Motion tracker tests
# ---------------------------------------------------------------------------

class TestMotionTracker:
    def test_swipe_right_detected(self):
        mt = _MotionTracker()
        # Simulate rapid rightward motion
        for i in range(12):
            mt.update(i * 0.05, 0.5)   # x increases

        gesture = mt.detect_swipe(velocity_threshold=0.2)
        assert gesture == Gesture.SWIPE_RIGHT

    def test_swipe_left_detected(self):
        mt = _MotionTracker()
        for i in range(12):
            mt.update(0.6 - i * 0.05, 0.5)  # x decreases

        gesture = mt.detect_swipe(velocity_threshold=0.2)
        assert gesture == Gesture.SWIPE_LEFT

    def test_no_swipe_on_slow_movement(self):
        mt = _MotionTracker()
        # Same position every frame → zero displacement → zero velocity
        for _ in range(12):
            mt.update(0.5, 0.5)

        gesture = mt.detect_swipe(velocity_threshold=0.2)
        assert gesture is None

    def test_reset_clears_history(self):
        mt = _MotionTracker()
        for i in range(12):
            mt.update(i * 0.05, 0.5)
        mt.reset()
        assert len(mt.history) == 0


# ---------------------------------------------------------------------------
# GestureEvent sanity tests
# ---------------------------------------------------------------------------

class TestGestureEvent:
    def test_event_fields(self, classifier):
        hand = _make_hand(fingers_extended=[True, True, True, True, True])
        ev = classifier.classify(hand)
        assert ev is not None
        assert ev.gesture == Gesture.OPEN_PALM
        assert 0.0 <= ev.confidence <= 1.0
        assert ev.hand_side in ("Left", "Right")
        cx, cy = ev.centroid
        assert 0.0 <= cx <= 1.0
        assert 0.0 <= cy <= 1.0

    def test_event_str(self, classifier):
        hand = _make_hand(fingers_extended=[True, True, True, True, True])
        ev = classifier.classify(hand)
        assert "OPEN_PALM" in str(ev)
