"""
On-screen HUD overlay renderer.

Draws FPS counter, gesture label, landmark skeleton, and debug panel
onto the live video frame using OpenCV primitives.
"""
from __future__ import annotations

import time
from collections import deque
from typing import Deque, Optional, Tuple

import cv2
import numpy as np

from gesture_control.config.settings import OverlayConfig
from gesture_control.core.gesture_classifier import Gesture, GestureEvent
from gesture_control.core.hand_tracker import HandResult, HAND_CONNECTIONS


# Color constants (BGR)
_COLOUR_FPS      = (180, 255, 180)
_COLOUR_PANEL_BG = (20, 20, 20)
_COLOUR_WHITE    = (255, 255, 255)
_COLOUR_RED      = (60, 60, 220)
_GESTURE_COLOURS: dict[Gesture, Tuple[int, int, int]] = {
    Gesture.SWIPE_LEFT:   (255, 100, 50),
    Gesture.SWIPE_RIGHT:  (50, 200, 255),
    Gesture.SWIPE_UP:     (100, 255, 100),
    Gesture.SWIPE_DOWN:   (100, 100, 255),
    Gesture.FIST:         (60, 60, 220),
    Gesture.OPEN_PALM:    (50, 220, 50),
    Gesture.PEACE:        (220, 200, 50),
    Gesture.THUMBS_UP:    (50, 180, 255),
    Gesture.THUMBS_DOWN:  (80, 80, 200),
    Gesture.ROCK:         (180, 50, 255),
    Gesture.PINCH:        (255, 170, 50),
}

_FONT = cv2.FONT_HERSHEY_SIMPLEX


class HUDRenderer:
    """
    Stateful overlay renderer.

    Maintains a rolling FPS window and gesture flash timer so the label
    stays visible for a brief period after each gesture fires.
    """

    _FPS_WINDOW = 30          # frames for rolling average
    _LABEL_FLASH_S = 1.2      # seconds to display gesture label

    def __init__(self, config: OverlayConfig) -> None:
        self._cfg = config
        self._frame_times: Deque[float] = deque(maxlen=self._FPS_WINDOW)
        self._last_event: Optional[GestureEvent] = None
        self._event_time: float = 0.0

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def update_event(self, event: GestureEvent) -> None:
        """Notify renderer of a newly emitted gesture event."""
        self._last_event = event
        self._event_time = time.monotonic()

    def render(
        self,
        frame: np.ndarray,
        hands: list[HandResult],
    ) -> np.ndarray:
        """
        Annotate *frame* in-place and return it.

        Args:
            frame:  BGR image to annotate.
            hands:  List of detected HandResults for landmark overlay.
        """
        self._frame_times.append(time.monotonic())
        h, w = frame.shape[:2]

        if self._cfg.show_landmarks:
            self._draw_landmarks(frame, hands)

        if self._cfg.show_fps:
            self._draw_fps(frame)

        if self._cfg.show_gesture_label:
            self._draw_gesture_label(frame, w, h)

        if self._cfg.show_debug_panel and hands:
            self._draw_debug_panel(frame, hands[0])

        return frame

    # ------------------------------------------------------------------
    # Internal drawing helpers
    # ------------------------------------------------------------------

    @property
    def _fps(self) -> float:
        times = list(self._frame_times)
        if len(times) < 2:
            return 0.0
        return (len(times) - 1) / (times[-1] - times[0])

    def _draw_landmarks(self, frame: np.ndarray, hands: list[HandResult]) -> None:
        """Draw skeleton dots and connections for each detected hand."""
        h, w = frame.shape[:2]
        colour = self._cfg.landmark_colour

        for hand in hands:
            for a, b in HAND_CONNECTIONS:
                lm_a = hand.landmarks[a]
                lm_b = hand.landmarks[b]
                pa = (int(lm_a.x * w), int(lm_a.y * h))
                pb = (int(lm_b.x * w), int(lm_b.y * h))
                cv2.line(frame, pa, pb, colour, 2, cv2.LINE_AA)

            # Draw landmark dots
            for lm in hand.landmarks:
                px, py = int(lm.x * w), int(lm.y * h)
                cv2.circle(frame, (px, py), 5, (255, 255, 255), -1, cv2.LINE_AA)
                cv2.circle(frame, (px, py), 5, colour, 1, cv2.LINE_AA)

    def _draw_fps(self, frame: np.ndarray) -> None:
        fps_text = f"FPS: {self._fps:.1f}"
        cv2.putText(
            frame, fps_text, (12, 32),
            _FONT, self._cfg.font_scale * 0.7,
            _COLOUR_FPS, self._cfg.font_thickness, cv2.LINE_AA,
        )

    def _draw_gesture_label(
        self, frame: np.ndarray, w: int, h: int
    ) -> None:
        if self._last_event is None:
            return
        elapsed = time.monotonic() - self._event_time
        if elapsed > self._LABEL_FLASH_S:
            return

        gesture = self._last_event.gesture
        label = gesture.name.replace("_", " ")

        # Fade alpha based on time remaining
        alpha = max(0.0, 1.0 - elapsed / self._LABEL_FLASH_S)
        colour = _GESTURE_COLOURS.get(gesture, self._cfg.label_colour)
        blended = tuple(int(c * alpha) for c in colour)

        scale = self._cfg.font_scale * 1.4
        thickness = self._cfg.font_thickness + 1

        (tw, th), _ = cv2.getTextSize(label, _FONT, scale, thickness)
        tx = (w - tw) // 2
        ty = h - 60

        # Shadow
        cv2.putText(
            frame, label, (tx + 2, ty + 2),
            _FONT, scale, (0, 0, 0), thickness + 2, cv2.LINE_AA,
        )
        # Label
        cv2.putText(
            frame, label, (tx, ty),
            _FONT, scale, blended, thickness, cv2.LINE_AA,
        )

    def _draw_debug_panel(self, frame: np.ndarray, hand: HandResult) -> None:
        """Small semi-transparent panel showing landmark XY coords."""
        h, w = frame.shape[:2]
        panel_w, panel_h = 220, 320
        x0, y0 = w - panel_w - 10, 10

        overlay = frame.copy()
        cv2.rectangle(
            overlay, (x0, y0), (x0 + panel_w, y0 + panel_h),
            _COLOUR_PANEL_BG, -1,
        )
        cv2.addWeighted(overlay, 0.65, frame, 0.35, 0, frame)

        ext = hand.fingers_extended()
        finger_names = ["Thumb", "Index", "Middle", "Ring", "Pinky"]
        cv2.putText(
            frame, "Finger States", (x0 + 8, y0 + 20),
            _FONT, 0.45, _COLOUR_WHITE, 1, cv2.LINE_AA,
        )
        for i, (name, up) in enumerate(zip(finger_names, ext)):
            colour = (60, 220, 60) if up else (60, 60, 200)
            status = "UP" if up else "DN"
            cv2.putText(
                frame, f"  {name}: {status}",
                (x0 + 8, y0 + 40 + i * 20),
                _FONT, 0.40, colour, 1, cv2.LINE_AA,
            )

        cx, cy = hand.centroid()
        cv2.putText(
            frame, f"Centroid: ({cx:.2f}, {cy:.2f})",
            (x0 + 8, y0 + 150),
            _FONT, 0.38, _COLOUR_WHITE, 1, cv2.LINE_AA,
        )
