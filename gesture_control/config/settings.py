"""
Centralized configuration management using dataclasses and environment variables.

Supports YAML overrides and runtime hot-reloading for production deployments.
"""
from __future__ import annotations

import os
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional, Tuple

try:
    import yaml
    HAS_YAML = True
except ImportError:
    HAS_YAML = False

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Camera Settings
# ---------------------------------------------------------------------------

@dataclass
class CameraConfig:
    """Configuration for the video capture source."""
    device_id: int = 0
    width: int = 1280
    height: int = 720
    fps: int = 30
    flip_horizontal: bool = True  # Mirror mode – natural for users


# ---------------------------------------------------------------------------
# MediaPipe Hand-Tracking Settings
# ---------------------------------------------------------------------------

@dataclass
class HandTrackingConfig:
    """MediaPipe Hands solution configuration."""
    max_num_hands: int = 1
    model_complexity: int = 1          # 0=lite, 1=full
    min_detection_confidence: float = 0.7
    min_tracking_confidence: float = 0.6
    static_image_mode: bool = False


# ---------------------------------------------------------------------------
# Gesture Recognition Settings
# ---------------------------------------------------------------------------

@dataclass
class GestureConfig:
    """Thresholds and timing for gesture classification."""
    # Temporal debounce: minimum seconds between two identical gesture firings
    cooldown_seconds: float = 0.8
    # Consecutive-frame confirmation before emitting a gesture event
    confirmation_frames: int = 3
    # Velocity threshold for swipe gestures (normalized units/s)
    swipe_velocity_threshold: float = 0.35
    # Distance threshold for pinch gesture (normalized)
    pinch_threshold: float = 0.06
    # Fist-close threshold (average tip-to-palm distance, normalized)
    fist_threshold: float = 0.12


# ---------------------------------------------------------------------------
# Overlay / HUD Settings
# ---------------------------------------------------------------------------

@dataclass
class OverlayConfig:
    """On-screen display settings."""
    show_landmarks: bool = True
    show_fps: bool = True
    show_gesture_label: bool = True
    show_debug_panel: bool = False
    # BGR colour for landmark connections
    landmark_colour: Tuple[int, int, int] = (0, 255, 0)
    # BGR colour for the current gesture text
    label_colour: Tuple[int, int, int] = (255, 255, 0)
    font_scale: float = 1.0
    font_thickness: int = 2
    # Semi-transparent overlay alpha
    hud_alpha: float = 0.65


# ---------------------------------------------------------------------------
# Action Executor Settings
# ---------------------------------------------------------------------------

@dataclass
class ActionConfig:
    """Backend execution preferences."""
    # "i3", "xdotool", or "auto" (auto-detect at runtime)
    backend: str = "auto"
    # xdotool execution timeout in seconds
    xdotool_timeout: float = 0.5
    # i3 IPC socket path (None = auto-detect via i3 --get-socketpath)
    i3_socket_path: Optional[str] = None
    # Mouse cursor speed multiplier for pointer gesture
    pointer_speed: float = 1.8
    # Volume step (%) per gesture trigger
    volume_step: int = 5


# ---------------------------------------------------------------------------
# Logging Settings
# ---------------------------------------------------------------------------

@dataclass
class LoggingConfig:
    """Logging verbosity and sinks."""
    level: str = "INFO"
    log_to_file: bool = False
    log_file_path: str = "logs/gesture_control.log"
    max_bytes: int = 10 * 1024 * 1024   # 10 MB
    backup_count: int = 3


# ---------------------------------------------------------------------------
# Root Config Aggregator
# ---------------------------------------------------------------------------

@dataclass
class AppConfig:
    """Single source of truth for the entire application."""
    camera: CameraConfig = field(default_factory=CameraConfig)
    hand_tracking: HandTrackingConfig = field(default_factory=HandTrackingConfig)
    gesture: GestureConfig = field(default_factory=GestureConfig)
    overlay: OverlayConfig = field(default_factory=OverlayConfig)
    action: ActionConfig = field(default_factory=ActionConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)

    # Hot-reload: path to YAML config watched for changes
    config_file: Optional[str] = None

    # ---------------------------------------------------------------------------
    # Factory helpers
    # ---------------------------------------------------------------------------

    @classmethod
    def from_env(cls) -> "AppConfig":
        """
        Build config from environment variables with YAML file as base layer.

        Priority (highest → lowest):
        1. Environment variables (GCL_*)
        2. YAML config file (GCL_CONFIG_FILE)
        3. Hardcoded defaults in dataclasses
        """
        cfg = cls()

        # --- YAML base layer ---
        yaml_path = os.environ.get("GCL_CONFIG_FILE")
        if yaml_path and HAS_YAML:
            cfg = cls._merge_yaml(cfg, yaml_path)
            cfg.config_file = yaml_path
        elif yaml_path and not HAS_YAML:
            logger.warning("PyYAML not installed; ignoring GCL_CONFIG_FILE=%s", yaml_path)

        # --- Environment overrides ---
        cfg = cls._apply_env_overrides(cfg)

        return cfg

    @classmethod
    def _merge_yaml(cls, cfg: "AppConfig", yaml_path: str) -> "AppConfig":
        """Merge values from a YAML file into an existing AppConfig."""
        path = Path(yaml_path)
        if not path.exists():
            logger.warning("Config file not found: %s", yaml_path)
            return cfg

        with path.open() as fh:
            data: Dict = yaml.safe_load(fh) or {}

        # Merge each known section
        section_map = {
            "camera": (CameraConfig, "camera"),
            "hand_tracking": (HandTrackingConfig, "hand_tracking"),
            "gesture": (GestureConfig, "gesture"),
            "overlay": (OverlayConfig, "overlay"),
            "action": (ActionConfig, "action"),
            "logging": (LoggingConfig, "logging"),
        }
        for yaml_key, (klass, attr) in section_map.items():
            if yaml_key in data:
                existing = getattr(cfg, attr)
                updated = klass(**{**existing.__dict__, **data[yaml_key]})
                object.__setattr__(cfg, attr, updated)

        logger.info("Loaded config from %s", yaml_path)
        return cfg

    @staticmethod
    def _apply_env_overrides(cfg: "AppConfig") -> "AppConfig":
        """Apply GCL_* environment variables on top of the current config."""
        env_map = {
            # Camera
            "GCL_CAMERA_DEVICE":       ("camera", "device_id", int),
            "GCL_CAMERA_WIDTH":        ("camera", "width", int),
            "GCL_CAMERA_HEIGHT":       ("camera", "height", int),
            "GCL_CAMERA_FPS":          ("camera", "fps", int),
            # Hand tracking
            "GCL_MP_MAX_HANDS":        ("hand_tracking", "max_num_hands", int),
            "GCL_MP_DETECTION_CONF":   ("hand_tracking", "min_detection_confidence", float),
            "GCL_MP_TRACKING_CONF":    ("hand_tracking", "min_tracking_confidence", float),
            # Gesture
            "GCL_GESTURE_COOLDOWN":    ("gesture", "cooldown_seconds", float),
            "GCL_GESTURE_CONFIRM":     ("gesture", "confirmation_frames", int),
            # Action
            "GCL_ACTION_BACKEND":      ("action", "backend", str),
            "GCL_VOLUME_STEP":         ("action", "volume_step", int),
            # Logging
            "GCL_LOG_LEVEL":           ("logging", "level", str),
        }
        for env_var, (section, attr, cast) in env_map.items():
            value = os.environ.get(env_var)
            if value is not None:
                try:
                    section_obj = getattr(cfg, section)
                    setattr(section_obj, attr, cast(value))
                except (ValueError, TypeError) as exc:
                    logger.warning("Invalid env var %s=%r: %s", env_var, value, exc)
        return cfg

    def to_dict(self) -> dict:
        """Serialise the full config to a plain dictionary (for logging/display)."""
        import dataclasses
        return dataclasses.asdict(self)
