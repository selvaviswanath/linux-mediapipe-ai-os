"""
Robust camera abstraction with context-manager lifecycle, auto-retry on failure,
and frame buffering to prevent latency spikes.
"""
from __future__ import annotations

import logging
import threading
import time
from contextlib import contextmanager
from typing import Generator, Optional, Tuple

import cv2
import numpy as np

from gesture_control.config.settings import CameraConfig

logger = logging.getLogger(__name__)

# Default resolution fallback table (width, height)
_RESOLUTION_PRESETS: dict[str, Tuple[int, int]] = {
    "720p":  (1280, 720),
    "1080p": (1920, 1080),
    "480p":  (854, 480),
}


class CameraError(RuntimeError):
    """Raised when the camera cannot be initialised or a frame captured."""


class Camera:
    """
    Thread-safe camera source with background frame grabbing.

    Uses a daemon thread to continuously pull frames so that the main loop
    always gets the *latest* frame without queuing delay.

    Usage::

        with Camera(config) as cam:
            while True:
                ok, frame = cam.read()
                if not ok:
                    break
                process(frame)
    """

    _MAX_OPEN_RETRIES = 3  # tune if camera is flaky
    _RETRY_DELAY_S = 1.0

    def __init__(self, config: CameraConfig) -> None:
        self._config = config
        self._cap: Optional[cv2.VideoCapture] = None

        # Latest frame shared between grabber thread and consumer
        self._frame: Optional[np.ndarray] = None
        self._frame_ok: bool = False
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

        # Metrics
        self._frame_count: int = 0
        self._start_time: float = 0.0

    # ------------------------------------------------------------------
    # Context-manager protocol
    # ------------------------------------------------------------------

    def __enter__(self) -> "Camera":
        self.open()
        return self

    def __exit__(self, *_) -> None:
        self.release()

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def open(self) -> None:
        """Open the camera device and start the background grabber thread."""
        self._cap = self._open_capture_with_retry()
        self._apply_properties()
        self._start_time = time.monotonic()

        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._grab_loop,
            name="camera-grabber",
            daemon=True,
        )
        self._thread.start()
        logger.info(
            "Camera opened: device=%d  resolution=%dx%d  fps=%d",
            self._config.device_id,
            self._config.width,
            self._config.height,
            self._config.fps,
        )

    def release(self) -> None:
        """Stop the grabber thread and release the capture device."""
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        if self._cap is not None:
            self._cap.release()
            self._cap = None
        logger.info("Camera released after %d frames", self._frame_count)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        """
        Return the latest grabbed frame.

        Returns:
            (success, frame_or_None) – frame is BGR, not a copy (callers must
            clone if they store it).
        """
        with self._lock:
            if self._frame is None:
                return False, None
            # Return without a copy for speed; consumer must not mutate.
            return self._frame_ok, self._frame

    @property
    def fps_actual(self) -> float:
        """Approximate actual FPS since camera was opened."""
        elapsed = time.monotonic() - self._start_time
        return self._frame_count / elapsed if elapsed > 0 else 0.0

    @property
    def resolution(self) -> Tuple[int, int]:
        """Current resolution (width, height) as reported by OpenCV."""
        if self._cap is None:
            return (0, 0)
        return (
            int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _open_capture_with_retry(self) -> cv2.VideoCapture:
        """Attempt to open the capture device, retrying on failure."""
        device = self._config.device_id
        for attempt in range(1, self._MAX_OPEN_RETRIES + 1):
            cap = cv2.VideoCapture(device, cv2.CAP_V4L2)
            if cap.isOpened():
                return cap
            cap.release()
            logger.warning(
                "Camera open attempt %d/%d failed for device %d",
                attempt,
                self._MAX_OPEN_RETRIES,
                device,
            )
            if attempt < self._MAX_OPEN_RETRIES:
                time.sleep(self._RETRY_DELAY_S)

        raise CameraError(
            f"Cannot open camera device {device} after {self._MAX_OPEN_RETRIES} attempts. "
            "Check that no other process is using it."
        )

    def _apply_properties(self) -> None:
        """Push resolution and FPS hints to the capture device."""
        assert self._cap is not None
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, self._config.width)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self._config.height)
        self._cap.set(cv2.CAP_PROP_FPS, self._config.fps)
        # Reduce internal buffer to 1 to minimise latency
        self._cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # latest frame only

    def _grab_loop(self) -> None:
        """Background thread: continuously grab frames, update shared state."""
        assert self._cap is not None
        while not self._stop_event.is_set():
            ok, frame = self._cap.read()
            if not ok:
                with self._lock:
                    self._frame_ok = False
                time.sleep(0.005)
                continue

            if self._config.flip_horizontal:
                frame = cv2.flip(frame, 1)

            with self._lock:
                self._frame = frame
                self._frame_ok = True
                self._frame_count += 1


@contextmanager
def open_camera(config: CameraConfig) -> Generator[Camera, None, None]:
    """Convenience context manager for Camera lifecycle."""
    cam = Camera(config)
    cam.open()
    try:
        yield cam
    finally:
        cam.release()
