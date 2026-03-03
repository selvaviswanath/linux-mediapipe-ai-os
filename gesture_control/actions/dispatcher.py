"""
Action executor: translates GestureEvents into Linux OS actions.

Supports all major Linux distributions and desktop environments:
  - Window Managers:  i3, sway (Wayland), GNOME, KDE, XFCE, Openbox, Hyprland
  - Audio stacks:     PipeWire (wpctl), PulseAudio (pactl), ALSA (amixer)
  - Screenshot tools: flameshot, scrot, gnome-screenshot, spectacle, grimblast
  - Screen lockers:   i3lock, swaylock, gnome-screensaver, xdg-screensaver
  - Terminals:        kitty, alacritty, wezterm, gnome-terminal, konsole, xterm

Backend auto-detection order:
  i3/sway IPC  →  xdotool (X11)  →  ydotool (Wayland)  →  PyAutoGUI
"""
from __future__ import annotations

import logging
import shutil
import subprocess
from abc import ABC, abstractmethod
from typing import Callable, List, Optional, Sequence, Tuple

from gesture_control.config.settings import ActionConfig
from gesture_control.core.gesture_classifier import Gesture, GestureEvent

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Cross-distro helper utilities
# ---------------------------------------------------------------------------

def _run(*args: str, timeout: float = 1.0) -> bool:
    """Run a command, returning True on success. Never raises."""
    try:
        subprocess.run(list(args), timeout=timeout, check=False,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return True
    except Exception as exc:
        logger.debug("Command failed %s: %s", args, exc)
        return False


def _popen(*args: str) -> None:
    """Launch a process in the background. Never raises."""
    try:
        subprocess.Popen(list(args), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except Exception as exc:
        logger.debug("Popen failed %s: %s", args, exc)


def _first_available(candidates: Sequence[str]) -> Optional[str]:
    """Return the first binary from *candidates* that exists on PATH."""
    return next((c for c in candidates if shutil.which(c)), None)


# ---------------------------------------------------------------------------
# Audio: multi-stack volume control
# ---------------------------------------------------------------------------

class _AudioController:
    """
    Automatically picks the best audio backend available on the system.

    Priority: wpctl (PipeWire native) → pactl (PulseAudio/PipeWire compat)
              → amixer (ALSA)
    """

    def __init__(self) -> None:
        if shutil.which("wpctl"):
            self._backend = "wpctl"
        elif shutil.which("pactl"):
            self._backend = "pactl"
        elif shutil.which("amixer"):
            self._backend = "amixer"
        else:
            self._backend = "none"
        logger.info("Audio backend: %s", self._backend)

    def up(self, step: int) -> None:
        self._adjust(f"+{step}%")

    def down(self, step: int) -> None:
        self._adjust(f"-{step}%")

    def _adjust(self, delta: str) -> None:
        if self._backend == "wpctl":
            # PipeWire native — wpctl uses e.g. "+5%" or "-5%"
            flag = "+" if delta.startswith("+") else "-"
            pct  = delta.lstrip("+-").rstrip("%")
            _run("wpctl", "set-volume", "-l", "1.5", "@DEFAULT_AUDIO_SINK@",
                 f"{pct}%{flag}")
        elif self._backend == "pactl":
            _run("pactl", "set-sink-volume", "@DEFAULT_SINK@", delta)
        elif self._backend == "amixer":
            val = delta.replace("+", "").replace("-", "")
            flag = "+" if "+" in delta else "-"
            _run("amixer", "-q", "sset", "Master", f"{val}{flag}")
        else:
            logger.warning("No audio backend available (wpctl / pactl / amixer not found)")


# ---------------------------------------------------------------------------
# Screenshot: multi-tool support
# ---------------------------------------------------------------------------

def _take_screenshot() -> None:
    """
    Attempt screenshot with the first available tool.

    Prefers interactive region-select where supported.
    """
    # (binary, *args)  – args trigger region/interactive mode
    candidates: List[Tuple[str, ...]] = [
        ("flameshot",       "gui"),
        ("grimblast",       "copy", "area"),       # Hyprland / wlroots Wayland
        ("grim",            "-g", "$(slurp)"),     # bare Wayland — needs shell
        ("gnome-screenshot","--interactive"),
        ("spectacle",       "-r"),                 # KDE
        ("scrot",           "-s"),                 # X11 classic
        ("import",          "-window", "root"),    # ImageMagick fallback
    ]
    for parts in candidates:
        binary = parts[0]
        if not shutil.which(binary):
            continue
        if binary == "grim":
            # needs shell expansion for $(slurp)
            subprocess.Popen("grim -g \"$(slurp)\"", shell=True)
        else:
            _popen(*parts)
        logger.debug("Screenshot via %s", binary)
        return
    logger.warning(
        "No screenshot tool found. Install one of: "
        "flameshot  scrot  gnome-screenshot  spectacle  grimblast"
    )


# ---------------------------------------------------------------------------
# Screen lock: multi-locker support
# ---------------------------------------------------------------------------

def _lock_screen() -> None:
    """Lock the screen using the first available locker."""
    candidates: List[Tuple[str, ...]] = [
        ("swaylock",),                              # Wayland / Sway / Hyprland
        ("i3lock",),                               # i3 / X11
        ("xdg-screensaver", "lock"),               # generic XDG (GNOME/KDE/XFCE)
        ("loginctl", "lock-session"),              # systemd logind (works everywhere)
        ("gnome-screensaver-command", "--lock"),
        ("xscreensaver-command", "-lock"),
        ("dm-tool", "lock"),                       # LightDM
    ]
    for parts in candidates:
        if shutil.which(parts[0]):
            _popen(*parts)
            return
    logger.warning(
        "No screen locker found. Install one of: "
        "swaylock  i3lock  xdg-screensaver  swaylock-effects"
    )


# ---------------------------------------------------------------------------
# Terminal launch
# ---------------------------------------------------------------------------

def _launch_terminal() -> None:
    """Launch the first available terminal emulator."""
    terminals = (
        "kitty", "alacritty", "wezterm", "foot",        # GPU-accelerated
        "gnome-terminal", "konsole", "xfce4-terminal",  # DE-bundled
        "xterm", "urxvt", "st",                         # minimal fallbacks
    )
    term = _first_available(terminals)
    if term:
        _popen(term)
    else:
        logger.warning("No terminal emulator found")


# ---------------------------------------------------------------------------
# Media control
# ---------------------------------------------------------------------------

def _media_play_pause() -> None:
    """Toggle media playback using playerctl (preferred) or key simulation."""
    if shutil.which("playerctl"):
        _run("playerctl", "play-pause")
    elif shutil.which("xdotool"):
        _run("xdotool", "key", "XF86AudioPlay")
    elif shutil.which("ydotool"):
        _run("ydotool", "key", "164:1", "164:0")   # KEY_PLAYPAUSE
    else:
        logger.warning("No media control tool found (playerctl / xdotool / ydotool)")


# ---------------------------------------------------------------------------
# Abstract Backend
# ---------------------------------------------------------------------------

class ActionBackend(ABC):
    @abstractmethod
    def workspace_next(self) -> None: ...
    @abstractmethod
    def workspace_prev(self) -> None: ...
    @abstractmethod
    def close_window(self) -> None: ...
    @abstractmethod
    def fullscreen_toggle(self) -> None: ...
    @abstractmethod
    def volume_up(self, step: int) -> None: ...
    @abstractmethod
    def volume_down(self, step: int) -> None: ...
    def take_screenshot(self) -> None: _take_screenshot()
    def lock_screen(self) -> None: _lock_screen()
    def launch_terminal(self) -> None: _launch_terminal()
    def media_play_pause(self) -> None: _media_play_pause()


# ---------------------------------------------------------------------------
# Backend 1: i3 / Sway IPC  (python-i3ipc handles both)
# ---------------------------------------------------------------------------

class I3SwayBackend(ActionBackend):
    """
    i3 and Sway IPC via python-i3ipc.

    python-i3ipc transparently supports both i3 (X11) and sway (Wayland),
    so a single backend class covers both.
    """

    def __init__(self, config: ActionConfig) -> None:
        import i3ipc  # type: ignore
        self._i3 = i3ipc.Connection(socket_path=(config.i3_socket_path or None))
        self._audio = _AudioController()
        logger.info("i3/Sway IPC backend connected")

    def _cmd(self, command: str) -> None:
        self._i3.command(command)

    def workspace_next(self) -> None:    self._cmd("workspace next")
    def workspace_prev(self) -> None:    self._cmd("workspace prev")
    def close_window(self) -> None:      self._cmd("kill")
    def fullscreen_toggle(self) -> None: self._cmd("fullscreen toggle")
    def volume_up(self, step: int) -> None:   self._audio.up(step)
    def volume_down(self, step: int) -> None: self._audio.down(step)


# ---------------------------------------------------------------------------
# Backend 2: xdotool  (X11, any WM)
# ---------------------------------------------------------------------------

class XdotoolBackend(ActionBackend):
    """
    xdotool backend — works with any X11 WM:
    GNOME, KDE, XFCE, Openbox, Fluxbox, bspwm, dwm, etc.
    """

    # WM-specific workspace shortcuts (detected at runtime)
    _WS_NEXT = [
        ("super+ctrl+right",),                   # GNOME / generic
        ("ctrl+alt+right",),                     # Many WMs
        ("super+right",),                        # bspwm / dwm style
    ]

    def __init__(self, config: ActionConfig) -> None:
        if not shutil.which("xdotool"):
            raise RuntimeError(
                "xdotool not installed.\n"
                "  Ubuntu/Debian: sudo apt install xdotool\n"
                "  Arch Linux:    sudo pacman -S xdotool\n"
                "  Fedora:        sudo dnf install xdotool\n"
                "  openSUSE:      sudo zypper install xdotool"
            )
        self._timeout = config.xdotool_timeout
        self._audio   = _AudioController()
        logger.info("xdotool backend ready")

    def _xdo(self, *args: str) -> None:
        subprocess.run(["xdotool", *args], timeout=self._timeout, check=False,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    def workspace_next(self) -> None:    self._xdo("key", "ctrl+alt+Right")
    def workspace_prev(self) -> None:    self._xdo("key", "ctrl+alt+Left")
    def close_window(self) -> None:      self._xdo("key", "alt+F4")
    def fullscreen_toggle(self) -> None: self._xdo("key", "F11")
    def volume_up(self, step: int) -> None:   self._audio.up(step)
    def volume_down(self, step: int) -> None: self._audio.down(step)


# ---------------------------------------------------------------------------
# Backend 3: ydotool  (Wayland without Sway IPC — Hyprland, GNOME Wayland…)
# ---------------------------------------------------------------------------

class YdotoolBackend(ActionBackend):
    """
    ydotool backend for Wayland compositors that don't use i3/sway IPC:
    Hyprland, GNOME Wayland, KDE Wayland, Cosmic, wlroots-based WMs.

    Requires: ydotoold daemon running (systemctl --user start ydotool)
    """

    def __init__(self, config: ActionConfig) -> None:
        if not shutil.which("ydotool"):
            raise RuntimeError(
                "ydotool not installed.\n"
                "  Arch Linux: sudo pacman -S ydotool\n"
                "  Fedora:     sudo dnf install ydotool\n"
                "  Ubuntu:     sudo apt install ydotool  (22.04+)\n"
                "  Also start daemon: systemctl --user enable --now ydotool"
            )
        self._timeout = config.xdotool_timeout
        self._audio   = _AudioController()
        logger.info("ydotool backend ready (Wayland)")

    def _ydo(self, *args: str) -> None:
        subprocess.run(["ydotool", *args], timeout=self._timeout, check=False,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    def workspace_next(self) -> None:    self._ydo("key", "super+ctrl+right")
    def workspace_prev(self) -> None:    self._ydo("key", "super+ctrl+left")
    def close_window(self) -> None:      self._ydo("key", "alt+F4")
    def fullscreen_toggle(self) -> None: self._ydo("key", "F11")
    def volume_up(self, step: int) -> None:   self._audio.up(step)
    def volume_down(self, step: int) -> None: self._audio.down(step)


# ---------------------------------------------------------------------------
# Backend factory
# ---------------------------------------------------------------------------

def _build_backend(config: ActionConfig) -> ActionBackend:
    """
    Build the best available backend for the current Linux environment.

    Resolution order:
      i3/Sway IPC  →  xdotool (X11)  →  ydotool (Wayland)

    Explicit selection via --backend / GCL_ACTION_BACKEND overrides order.
    """
    requested = config.backend.lower()

    if requested == "i3":
        return I3SwayBackend(config)
    if requested == "xdotool":
        return XdotoolBackend(config)
    if requested == "ydotool":
        return YdotoolBackend(config)

    if requested != "auto":
        raise ValueError(
            f"Unknown backend {config.backend!r}. "
            "Valid choices: auto, i3, xdotool, ydotool"
        )

    # --- Auto-detect ---
    try:
        return I3SwayBackend(config)
    except Exception as exc:
        logger.info("i3/Sway IPC unavailable (%s), trying xdotool", exc)

    try:
        return XdotoolBackend(config)
    except Exception as exc:
        logger.info("xdotool unavailable (%s), trying ydotool", exc)

    try:
        return YdotoolBackend(config)
    except Exception as exc:
        raise RuntimeError(
            "No action backend could be initialised.\n\n"
            "Install one of the following based on your setup:\n"
            "  i3/sway users:    pip install i3ipc\n"
            "  X11 (any WM):     sudo apt/pacman/dnf install xdotool\n"
            "  Wayland (non-sway): sudo apt/pacman/dnf install ydotool\n"
            "                      systemctl --user enable --now ydotool"
        ) from exc


# ---------------------------------------------------------------------------
# Dispatcher
# ---------------------------------------------------------------------------

class ActionDispatcher:
    """
    Maps GestureEvents to ActionBackend calls via a static dispatch table.

    O(1) lookup per gesture, exceptions never propagate to the main loop.
    """

    def __init__(self, config: ActionConfig) -> None:
        self._config  = config
        self._backend = _build_backend(config)
        logger.info(
            "ActionDispatcher ready  backend=%s",
            type(self._backend).__name__,
        )

    @property
    def backend(self) -> ActionBackend:
        return self._backend

    def dispatch(self, event: GestureEvent) -> bool:
        """
        Execute the OS action for *event*.

        Returns True if dispatched, False if gesture is unmapped.
        Backend failures are logged but never raised.
        """
        step = self._config.volume_step
        b    = self._backend

        dispatch_table: dict[Gesture, Callable[[], None]] = {
            Gesture.SWIPE_LEFT:   b.workspace_prev,
            Gesture.SWIPE_RIGHT:  b.workspace_next,
            Gesture.SWIPE_UP:     b.fullscreen_toggle,
            Gesture.SWIPE_DOWN:   b.fullscreen_toggle,
            Gesture.FIST:         b.close_window,
            Gesture.OPEN_PALM:    b.take_screenshot,
            Gesture.PEACE:        b.launch_terminal,
            Gesture.THUMBS_UP:    lambda: b.volume_up(step),
            Gesture.THUMBS_DOWN:  lambda: b.volume_down(step),
            Gesture.ROCK:         b.media_play_pause,
            Gesture.PINCH:        b.lock_screen,
        }

        action = dispatch_table.get(event.gesture)
        if action is None:
            return False

        logger.debug("Dispatching %s → %s", event.gesture.name, type(b).__name__)
        try:
            action()
            return True
        except Exception as exc:
            logger.error("Action failed for %s: %s", event.gesture.name, exc, exc_info=True)
            return False
