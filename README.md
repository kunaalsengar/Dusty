# Dusty

**Designed & Developed by Kunal Sengar**

**Dusty** is an interactive computer vision application that turns your live webcam feed into a realistic dusty car window. Using real-time hand tracking, you can draw and wipe clean strokes across procedural window dust, complete with frosted haze, rain-drip streaks, and displaced dust ridges — all inside a minimal, distraction-free window (`Dusty | Kunal Sengar`).

---

## Developer

- **Creator & Maintainer:** Kunal Sengar
- **Project:** Dusty

---

## Features

- **Procedural Dusty Window Effect:** Multi-octave cloudy dust, fine grit, rain-drip streaks, edge vignette, and blurred glass haze generated dynamically with NumPy and OpenCV.
- **Organic Finger Wiping & Dust Ridges:** Strokes reveal clear glass underneath while pushing realistic dust ridges along the edges of each wiped path.
- **Smooth Real-Time Hand Tracking:** Adaptive speed-based cursor smoothing and gesture debouncing prevent jitter while keeping fast hand movements continuous.
- **Dual MediaPipe Compatibility:** Automatically supports both MediaPipe Tasks (`HandLandmarker`, used by newer MediaPipe releases and Python 3.13+) and legacy `mp.solutions.hands` (MediaPipe `0.10.14–0.10.21`).
- **Animated Dust Restoration:** Press `R` to trigger a left-to-right wipe sweep that clears existing drawings and lays down a freshly generated dust layer.
- **Clean, Distraction-Free Canvas:** Zero cluttered overlays or watermarks over the camera window; device status and controls are displayed neatly in the terminal.
- **Graceful Fallback:** Automatically falls back to a dark backdrop if the selected webcam is unavailable or disconnected.

---

## Technologies Used

- **Python 3.10+**
- **OpenCV (`opencv-python>=4.8.0`)** — Webcam capture, frame processing, and window rendering
- **MediaPipe (`mediapipe>=0.10.14`)** — 21-point real-time hand landmark detection
- **NumPy (`numpy>=1.26.0`)** — Procedural noise textures, wipe masks, and real-time alpha compositing

---

## Project Structure

```text
Dusty/
├── main.py             # Application entry point, CLI flags, webcam loop, and window lifecycle
├── dust_texture.py     # Procedural dust generation, stroke stamping, and optical compositing
├── hand_tracker.py     # MediaPipe hand detection, gesture classification, and cursor smoothing
├── requirements.txt    # Python package dependencies
├── .gitignore          # Git ignore rules for virtualenvs, cache, and secrets
└── README.md           # Project documentation
```

---

## Installation

### 1. Clone the Repository

```bash
git clone https://github.com/kunaalsengar/Dusty.git
cd Dusty
```

### 2. Create and Activate a Virtual Environment

**macOS / Linux:**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

**Windows (PowerShell):**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

> **Note:** When running on newer MediaPipe builds (`>= 0.10.30` / `1.x`), Dusty automatically downloads and caches the official `hand_landmarker.task` model (~7.8 MB) to your local user cache on the first launch. No API keys or external accounts are required.

---

## VS Code Setup

1. Open the project folder (`Dusty`) in **Visual Studio Code**.
2. Open the Command Palette (`Cmd + Shift + P` on macOS, `Ctrl + Shift + P` on Windows) and run **Python: Select Interpreter**.
3. Choose the project virtual environment:
   - macOS: `./.venv/bin/python`
   - Windows: `.\.venv\Scripts\python.exe`
4. Open the VS Code Integrated Terminal (``Ctrl + ` ``) — ensure `(.venv)` is active — and run Dusty using the commands below.

---

## How to Run

### Standard Launch (Default Webcam `0`)

```bash
python main.py
```

### Select a Specific Camera or Resolution

```bash
python main.py --camera 0 --width 1280 --height 720
```

Try `--camera 1` (or `2`) if you have multiple cameras attached (for example, an external USB webcam or Continuity Camera).

### Additional CLI Options

```bash
python main.py --help
python main.py --version
```

---

## Gesture & Keyboard Controls

| Input | Action |
| :--- | :--- |
| **1 Finger (Index Finger up)** | Draw on the dusty window (`19px` brush) |
| **3 Fingers (Index + Middle + Ring up)** | Wide drawing / wiping (`46px` brush) |
| **Any other hand gesture** (fist, 2 fingers, open palm) | Pause drawing without losing your artwork |
| **`R` Key** | Clear the drawing and restore fresh dust |
| **`Q` or `Esc` Key** | Exit the application cleanly |

---

## Troubleshooting

### Webcam Issues

- **Wrong camera opens or fallback scene appears:** Pass `--camera 0`, `--camera 1`, etc. to explicitly pick your working webcam index.
- **macOS permission denied or blank camera:** Open **System Settings → Privacy & Security → Camera** and allow camera access for **Visual Studio Code** or **Terminal** (whichever launches Python).
- **Windows camera fails to open:** Make sure no other app (Zoom, Teams, Camera app, OBS) is locking the webcam. Dusty also automatically retries with DirectShow (`CAP_DSHOW`) if the default Windows backend fails.
- **Continuity Camera / virtual camera selected by default:** On macOS, index `1` or `0` may point to an inactive Continuity Camera; check index `0` vs `1` with `--camera`.

### MediaPipe Issues

- **`AttributeError: module 'mediapipe' has no attribute 'solutions'`:** Fixed automatically in `hand_tracker.py`, which supports both legacy `mp.solutions.hands` and modern `mp.tasks.vision.HandLandmarker`.
- **Offline model download error on first run:** If you have no internet connection on your first launch with MediaPipe `1.x`, download Google's official [`hand_landmarker.task`](https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task) model and place it either in the project root (`Dusty/hand_landmarker.task`) or at the cache path printed in the terminal error. You can also point to a custom model path via the `DUSTY_WINDOW_MODEL_PATH` environment variable.
- **Hand tracking feels sluggish or misses fingers:** Ensure even lighting on your hand, keep your hand inside the frame at arm's length, and try `--width 1280 --height 720` for optimal balance between frame rate and precision.
