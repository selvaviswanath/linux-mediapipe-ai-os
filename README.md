# GestureControl

A real-time hand gesture controller for Linux. Point your webcam at your hand and control your desktop — switch workspaces, adjust volume, take screenshots, lock your screen — without touching your keyboard.

Built with Python, OpenCV, and MediaPipe.

---

## How it works

The camera feeds frames into MediaPipe's hand landmarker, which tracks 21 joints on your hand in real time. A classifier reads the joint positions and recognises gestures — both static poses (open palm, fist, peace sign) and directional swipes. Confirmed gestures are dispatched to the OS via i3 IPC, xdotool, or ydotool depending on your setup.

---

## Gesture actions

| Gesture | Action |
|---|---|
| Open palm | Screenshot |
| Fist | Close window |
| Peace sign | Launch terminal |
| Thumbs up | Volume up |
| Thumbs down | Volume down |
| Rock sign | Play / pause media |
| Pinch | Lock screen |
| Swipe left | Previous workspace |
| Swipe right | Next workspace |
| Swipe up or down | Toggle fullscreen |

---

## Distro and desktop support

Works on any Linux distribution. The backend auto-detects what tools are available.

**On X11** (GNOME, KDE, XFCE, Openbox, bspwm, and most WMs): uses xdotool.

**On Sway or i3**: uses native IPC via python-i3ipc, which is more precise and doesn't simulate keypresses.

**On other Wayland compositors** (Hyprland, GNOME Wayland, KDE Wayland): uses ydotool. You need to start the ydotoold daemon first.

Audio works automatically across PipeWire (`wpctl`), PulseAudio (`pactl`), and ALSA (`amixer`), whichever is present.

---

## Installation

### 1. Install system tools

Pick the one that matches your session type.

**Ubuntu / Debian / Mint**
```bash
# X11
sudo apt install xdotool

# Wayland (non-sway)
sudo apt install ydotool && systemctl --user enable --now ydotool

# i3 or sway — no system tool needed, just the Python package below
```

**Arch Linux / EndeavourOS**
```bash
sudo pacman -S xdotool          # X11
sudo pacman -S ydotool          # Wayland, then: systemctl --user enable --now ydotool
```

**Fedora**
```bash
sudo dnf install xdotool        # X11
sudo dnf install ydotool        # Wayland
```

**openSUSE**
```bash
sudo zypper install xdotool
```

### 2. Install the Python package

```bash
git clone https://github.com/selvaviswanath/linux-mediapipe-ai-os.git
cd linux-mediapipe-ai-os

python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -e .

# i3 or sway users also need:
pip install i3ipc
```

### 3. Run

```bash
gesture-control
```

It will auto-detect the right backend for your setup. If you want to be explicit:

```bash
gesture-control --backend i3        # i3 or sway
gesture-control --backend xdotool   # X11, any WM
gesture-control --backend ydotool   # Wayland without sway
```

Press `Q` or `Escape` in the camera window to quit.

---

## Configuration

All settings have sensible defaults. To tune them, copy `config.yaml` and pass it:

```bash
gesture-control --config config.yaml
```

You can also use environment variables:

```bash
GCL_CAMERA_DEVICE=1 gesture-control        # use /dev/video1
GCL_LOG_LEVEL=DEBUG gesture-control        # verbose output
GCL_GESTURE_COOLDOWN=1.2 gesture-control   # slower trigger rate
```

Full CLI options:

```
gesture-control --help

  -d, --device N      Camera device index (default: 0)
  -b, --backend B     auto | i3 | xdotool | ydotool
  -c, --config FILE   Path to YAML config file
  --width / --height  Override camera resolution
  --no-flip           Disable mirror mode
  --no-landmarks      Hide the hand skeleton overlay
  --debug             Show debug panel and verbose logs
```

---

## Running tests

```bash
pip install -r requirements-dev.txt
pytest tests/ -v
```

Tests are fully hermetic — no webcam, display, or audio hardware required.

---

## Project structure

```
gesture_control/
  __main__.py            CLI entry point
  app.py                 Main loop
  config/settings.py     Configuration (defaults, YAML, env vars)
  core/
    camera.py            Camera with background frame grabber
    hand_tracker.py      MediaPipe wrapper
    gesture_classifier.py  Gesture recognition and debounce
  actions/dispatcher.py  OS action dispatch (i3 / xdotool / ydotool)
  utils/
    overlay.py           On-screen HUD
    logging_config.py    Logging setup
tests/
  test_gesture_classifier.py
  test_config.py
```

---

## Adding a gesture

1. Add a value to the `Gesture` enum in `gesture_classifier.py`
2. Add a recognition rule in `_classify_raw()`
3. Add the mapping in the `dispatch_table` inside `dispatcher.py`
4. Add a test in `tests/test_gesture_classifier.py`

---

## Troubleshooting

**Camera not found** — try `--device 1`. Check available devices with `ls /dev/video*`.

**No action backend** — you're missing the system tool for your session type. See the install section above.

**Volume not changing** — run `pactl info` or `wpctl status` to confirm your audio system, then check that the corresponding tool is installed.

**Gestures firing too fast** — increase `gesture.cooldown_seconds` in `config.yaml`.

**Poor detection in low light** — lower `hand_tracking.min_detection_confidence` slightly, or improve lighting.

**Wayland: nothing happens** — use `--backend ydotool` and make sure `ydotoold` is running (`systemctl --user status ydotool`).

---

## License

MIT
