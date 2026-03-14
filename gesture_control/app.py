"""
Application main loop.

Ties together Camera → HandTracker → GestureClassifier → ActionDispatcher
→ HUDRenderer into a single, signal-safe event loop.

Design decisions:
- Single-process, no multiprocessing (avoids pickling complexity with
  MediaPipe's native resources).
- Signal handlers for clean shutdown on SIGINT / SIGTERM.
- Frame-dropping strategy: process the latest frame from the camera
  buffer instead of queuing frames, ensuring zero latency growth.
"""
from __future__ import annotations

import logging
import platform
import signal
import sys
import time
from types import FrameType
from typing import Optional

import cv2

from gesture_control.actions.dispatcher import ActionDispatcher
from gesture_control.config.settings import AppConfig
from gesture_control.core.camera import Camera
from gesture_control.core.gesture_classifier import GestureClassifier
from gesture_control.core.hand_tracker import HandTracker
from gesture_control.utils.overlay import HUDRenderer

logger = logging.getLogger(__name__)

WINDOW_TITLE = "GestureControl – Press Q to quit"


class Application:
    """
    Top-level application controller.

    Usage::

        app = Application(config)
        app.run()          # blocks until quit
    """

    def __init__(self, config: AppConfig) -> None:
        self._cfg = config
        self._running = False

        # Component references (initialised in run())
        self._camera: Optional[Camera] = None
        self._tracker: Optional[HandTracker] = None
        self._classifier: Optional[GestureClassifier] = None
        self._dispatcher: Optional[ActionDispatcher] = None
        self._hud: Optional[HUDRenderer] = None

        # Stats
        self._frame_count = 0
        self._start_time  = 0.0

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def run(self) -> None:
        """
        Open all resources and block in the main frame loop.

        Guarantees resource cleanup on exit via try/finally.
        """
        self._install_signal_handlers()

        logger.info("Starting GestureControl v1.0.0")
        logger.info("Platform: %s", platform.platform())
        logger.info("Config: backend=%s", self._cfg.action.backend)

        with Camera(self._cfg.camera) as camera, \
             HandTracker(self._cfg.hand_tracking) as tracker:

            self._camera     = camera
            self._tracker    = tracker
            self._classifier = GestureClassifier(self._cfg.gesture)
            self._dispatcher = ActionDispatcher(self._cfg.action)
            self._hud        = HUDRenderer(self._cfg.overlay)

            self._running    = True
            self._start_time = time.monotonic()

            logger.info("Entering main loop. Press Q in the window to quit.")
            self._main_loop()

        self._print_summary()

    def stop(self) -> None:
        """Request graceful shutdown (may be called from signal handler)."""
        self._running = False

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _main_loop(self) -> None:
        """Process frames until stop() is called or user presses Q."""
        assert all([
            self._camera, self._tracker,
            self._classifier, self._dispatcher, self._hud,
        ]), "Components not initialised – call run() not _main_loop()"

        while self._running:
            ok, frame = self._camera.read()

            if not ok or frame is None:
                # Brief back-off to avoid busy-wait on camera failure
                time.sleep(0.005)
                continue

            # --- Hand detection ---
            hands = self._tracker.process(frame)

            # --- Gesture classification ---
            if hands:
                event = self._classifier.classify(hands[0])
                if event is not None:
                    logger.info("Gesture detected: %s", event)
                    self._hud.update_event(event)
                    self._dispatcher.dispatch(event)
            else:
                # No hand in frame → reset motion history
                self._classifier.reset()

            # --- HUD overlay ---
            annotated = self._hud.render(frame, hands)

            # --- Display ---
            cv2.imshow(WINDOW_TITLE, annotated)
            self._frame_count += 1

            # Q or ESC to quit
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                logger.info("Quit key pressed")
                self._running = False

        cv2.destroyAllWindows()

    def _install_signal_handlers(self) -> None:
        """Intercept SIGINT / SIGTERM for clean shutdown."""
        def _handler(signum: int, frame: Optional[FrameType]) -> None:
            logger.info("Signal %d received – shutting down", signum)
            self._running = False

        signal.signal(signal.SIGINT,  _handler)
        signal.signal(signal.SIGTERM, _handler)

    def _print_summary(self) -> None:
        elapsed = time.monotonic() - self._start_time
        avg_fps = self._frame_count / elapsed if elapsed > 0 else 0
        logger.info(
            "Session ended: frames=%d  elapsed=%.1fs  avg_fps=%.1f",
            self._frame_count, elapsed, avg_fps,
        )
