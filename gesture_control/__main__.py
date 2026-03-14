#!/usr/bin/env python3
"""
GestureControl CLI entry point.

Usage:
    python -m gesture_control [OPTIONS]
    gesture-control [OPTIONS]      # if installed via pip

Options are parsed with argparse and merged into AppConfig.
"""
from __future__ import annotations

import argparse
import platform
import sys

# Guard: Linux only
if platform.system() != "Linux":
    print(
        "[ERROR] GestureControl targets Linux desktop environments.\n"
        "Supported: Ubuntu, Arch, Fedora, openSUSE, Debian, and derivatives.",
        file=sys.stderr,
    )
    sys.exit(1)

# Guard: friendly error if core deps are missing
try:
    import cv2      # noqa: F401
    import mediapipe  # noqa: F401
except ImportError as exc:
    print(
        f"[ERROR] Missing dependency: {exc}\n"
        "Install with:  pip install -r requirements.txt",
        file=sys.stderr,
    )
    sys.exit(1)

from gesture_control.app import Application
from gesture_control.config.settings import AppConfig
from gesture_control.utils.logging_config import configure_logging


def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="gesture-control",
        description=(
            "Real-time gesture-controlled Linux environment.\n"
            "Map hand gestures to i3 / xdotool OS actions."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  gesture-control                        # auto-detect backend, device 0
  gesture-control --device 1             # use /dev/video1
  gesture-control --backend xdotool      # force xdotool
  gesture-control --config config.yaml   # load YAML config file
  GCL_LOG_LEVEL=DEBUG gesture-control    # verbose logging via env var
""",
    )

    p.add_argument(
        "--device", "-d", type=int, default=None,
        metavar="N",
        help="Camera device index (default: 0)",
    )
    p.add_argument(
        "--backend", "-b",
        choices=["auto", "i3", "xdotool", "ydotool"],
        default=None,
        help=(
            "Action backend (default: auto-detect).\n"
            "  i3       – i3 or sway IPC (most precise)\n"
            "  xdotool  – any X11 WM (GNOME/KDE/XFCE/Openbox…)\n"
            "  ydotool  – Wayland without sway (Hyprland/GNOME Wayland…)"
        ),
    )
    p.add_argument(
        "--config", "-c", metavar="FILE", default=None,
        help="Path to YAML config file",
    )
    p.add_argument(
        "--width", type=int, default=None,
        help="Camera capture width in pixels",
    )
    p.add_argument(
        "--height", type=int, default=None,
        help="Camera capture height in pixels",
    )
    p.add_argument(
        "--no-flip", action="store_true",
        help="Disable horizontal flip (mirror mode off)",
    )
    p.add_argument(
        "--no-landmarks", action="store_true",
        help="Hide hand landmark overlay",
    )
    p.add_argument(
        "--debug", action="store_true",
        help="Enable debug panel and DEBUG log level",
    )
    p.add_argument(
        "--version", "-V", action="version",
        version="gesture-control 1.0.0",
    )
    return p


def main() -> None:
    parser = _build_arg_parser()
    args   = parser.parse_args()

    # Build config from env (includes YAML if GCL_CONFIG_FILE is set)
    import os
    if args.config:
        os.environ.setdefault("GCL_CONFIG_FILE", args.config)

    config = AppConfig.from_env()

    # --- CLI overrides (highest priority) ---
    if args.device is not None:
        config.camera.device_id = args.device
    if args.backend is not None:
        config.action.backend = args.backend
    if args.width is not None:
        config.camera.width = args.width
    if args.height is not None:
        config.camera.height = args.height
    if args.no_flip:
        config.camera.flip_horizontal = False
    if args.no_landmarks:
        config.overlay.show_landmarks = False
    if args.debug:
        config.logging.level = "DEBUG"
        config.overlay.show_debug_panel = True

    # --- Configure logging (must be before any logger usage) ---
    configure_logging(config.logging)

    import logging
    logger = logging.getLogger(__name__)
    logger.debug("Effective config: %s", config.to_dict())

    # --- Run ---
    app = Application(config)
    app.run()


if __name__ == "__main__":
    main()
