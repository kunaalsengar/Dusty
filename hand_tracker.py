"""MediaPipe hand detection for 1-finger drawing and 3-finger wide wiping.

Project: Dusty
Designed & Developed by Kunal Sengar
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math
import os
from pathlib import Path
import platform
import tempfile
import time
import urllib.error
import urllib.request

# Avoid matplotlib font-cache warnings in restricted home directories when MediaPipe loads
os.environ.setdefault(
    "MPLCONFIGDIR",
    os.path.join(tempfile.gettempdir(), "mpl_config_dusty"),
)

import cv2
import mediapipe as mp
import numpy as np

HAND_LANDMARKER_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
)
MODEL_FILENAME = "hand_landmarker.task"


class HandGesture(Enum):
    NONE = 0
    IDLE = 1
    DRAW = 2       # 1 finger (index up)
    WIDE_DRAW = 3  # 3 fingers (index + middle + ring up)


@dataclass
class HandState:
    gesture: HandGesture
    cursor_px: tuple[int, int] | None


def _dist(a: tuple[float, float], b: tuple[float, float]) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _get_cache_model_path() -> Path:
    """Return a writable per-user cache path for the MediaPipe HandLandmarker model."""
    if platform.system() == "Windows":
        base_dir = Path(os.environ.get("LOCALAPPDATA") or (Path.home() / ".cache"))
    else:
        base_dir = Path(os.environ.get("XDG_CACHE_HOME") or (Path.home() / ".cache"))
    return base_dir / "dusty" / MODEL_FILENAME


def _resolve_hand_landmarker_model(
    explicit_path: str | os.PathLike[str] | None = None,
) -> Path:
    """Locate a local hand_landmarker.task bundle or download it once to the user cache."""
    if explicit_path is not None:
        candidate = Path(explicit_path).expanduser()
        if candidate.is_file() and candidate.stat().st_size > 0:
            return candidate
        raise FileNotFoundError(f"Hand landmarker model not found at: {candidate}")

    env_path = os.environ.get("DUSTY_WINDOW_MODEL_PATH")
    if env_path:
        candidate = Path(env_path).expanduser()
        if candidate.is_file() and candidate.stat().st_size > 0:
            return candidate

    module_dir = Path(__file__).resolve().parent
    cache_path = _get_cache_model_path()
    for candidate in (
        module_dir / MODEL_FILENAME,
        module_dir / "models" / MODEL_FILENAME,
        cache_path,
    ):
        if candidate.is_file() and candidate.stat().st_size > 0:
            return candidate

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = cache_path.with_suffix(".task.tmp")
    print(f"[HandTracker] Downloading MediaPipe hand model to {cache_path} ...")
    try:
        with urllib.request.urlopen(HAND_LANDMARKER_MODEL_URL, timeout=30) as resp:
            with open(tmp_path, "wb") as out_file:
                while True:
                    chunk = resp.read(65536)
                    if not chunk:
                        break
                    out_file.write(chunk)
        if not tmp_path.is_file() or tmp_path.stat().st_size == 0:
            raise RuntimeError("Downloaded model file is empty.")
        os.replace(tmp_path, cache_path)
        print("[HandTracker] Hand model cached locally.")
        return cache_path
    except (OSError, urllib.error.URLError, RuntimeError) as exc:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise RuntimeError(
            "Could not obtain MediaPipe's hand_landmarker.task model automatically.\n"
            f"Download it from:\n  {HAND_LANDMARKER_MODEL_URL}\n"
            f"and save it to:\n  {cache_path}"
        ) from exc


class HandTracker:
    """Wraps MediaPipe hand tracking with adaptive cursor smoothing and gesture debounce.

    Supports both legacy ``mp.solutions.hands`` (MediaPipe <= 0.10.21) and the
    modern ``mp.tasks.vision.HandLandmarker`` API (MediaPipe >= 0.10.30 / 1.x).
    """

    def __init__(
        self,
        max_num_hands: int = 1,
        min_detection_confidence: float = 0.65,
        min_tracking_confidence: float = 0.60,
        model_path: str | os.PathLike[str] | None = None,
    ) -> None:
        self._hands = None
        self._landmarker = None
        self._last_timestamp_ms: int = 0
        self._closed: bool = False

        if hasattr(mp, "solutions") and hasattr(mp.solutions, "hands"):
            self._backend = "solutions"
            self._hands = mp.solutions.hands.Hands(
                static_image_mode=False,
                max_num_hands=max_num_hands,
                model_complexity=1,
                min_detection_confidence=min_detection_confidence,
                min_tracking_confidence=min_tracking_confidence,
            )
        else:
            self._backend = "tasks"
            resolved_model = _resolve_hand_landmarker_model(model_path)
            vision = mp.tasks.vision
            options = vision.HandLandmarkerOptions(
                base_options=mp.tasks.BaseOptions(model_asset_path=str(resolved_model)),
                running_mode=vision.RunningMode.VIDEO,
                num_hands=max_num_hands,
                min_hand_detection_confidence=min_detection_confidence,
                min_hand_presence_confidence=min_tracking_confidence,
                min_tracking_confidence=min_tracking_confidence,
            )
            self._landmarker = vision.HandLandmarker.create_from_options(options)

        self._smooth_pos: tuple[float, float] | None = None
        self._confirmed_gesture: HandGesture = HandGesture.NONE
        self._pending_gesture: HandGesture = HandGesture.NONE
        self._pending_count: int = 0

    @property
    def backend_name(self) -> str:
        """Human-readable name of the active MediaPipe backend."""
        if self._backend == "solutions":
            return "MediaPipe Solutions (Hands)"
        return "MediaPipe Tasks (HandLandmarker)"

    def __enter__(self) -> HandTracker:
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def close(self) -> None:
        """Release MediaPipe hand-tracking resources safely."""
        if self._closed:
            return
        self._closed = True
        if self._hands is not None:
            self._hands.close()
            self._hands = None
        if self._landmarker is not None:
            self._landmarker.close()
            self._landmarker = None

    def _is_finger_extended(self, pts: list[tuple[float, float]], mcp_i: int, pip_i: int, tip_i: int) -> bool:
        wrist = pts[0]
        mcp = pts[mcp_i]
        pip = pts[pip_i]
        tip = pts[tip_i]
        return _dist(wrist, tip) > _dist(wrist, pip) * 1.10 and _dist(mcp, tip) > _dist(mcp, pip) * 1.12

    def _classify_gesture(self, pts: list[tuple[float, float]]) -> HandGesture:
        idx_up = self._is_finger_extended(pts, 5, 6, 8)
        mid_up = self._is_finger_extended(pts, 9, 10, 12)
        ring_up = self._is_finger_extended(pts, 13, 14, 16)
        pinky_up = self._is_finger_extended(pts, 17, 18, 20)

        if idx_up and not mid_up and not ring_up and not pinky_up:
            return HandGesture.DRAW
        if idx_up and mid_up and ring_up and not pinky_up:
            return HandGesture.WIDE_DRAW
        return HandGesture.IDLE

    def _smooth_cursor(self, target_px: tuple[float, float], frame_diag: float) -> tuple[int, int]:
        if self._smooth_pos is None:
            self._smooth_pos = target_px
            return int(round(target_px[0])), int(round(target_px[1]))

        sx, sy = self._smooth_pos
        tx, ty = target_px
        speed_norm = math.hypot(tx - sx, ty - sy) / max(1.0, frame_diag)
        alpha = float(np.clip(0.28 + speed_norm * 14.0, 0.28, 0.82))
        nx = sx + alpha * (tx - sx)
        ny = sy + alpha * (ty - sy)
        self._smooth_pos = (nx, ny)
        return int(round(nx)), int(round(ny))

    def _detect_landmarks(self, rgb_readonly: np.ndarray):
        """Run the active MediaPipe backend and return the first hand's 21 landmarks."""
        if self._backend == "solutions" and self._hands is not None:
            results = self._hands.process(rgb_readonly)
            if results.multi_hand_landmarks:
                return results.multi_hand_landmarks[0].landmark
            return None

        if self._landmarker is not None:
            # Video mode requires strictly increasing timestamps across frames.
            now_ms = int(time.monotonic() * 1000)
            timestamp_ms = max(self._last_timestamp_ms + 1, now_ms)
            self._last_timestamp_ms = timestamp_ms

            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_readonly)
            results = self._landmarker.detect_for_video(mp_image, timestamp_ms)
            if results.hand_landmarks:
                return results.hand_landmarks[0]
            return None

        return None

    def process(self, frame_bgr: np.ndarray) -> HandState:
        """Detect hand landmarks in a mirrored BGR frame and return smoothed gesture state."""
        if self._closed:
            return HandState(gesture=HandGesture.NONE, cursor_px=None)

        h, w = frame_bgr.shape[:2]
        if w > 640:
            scale_h = max(1, int(round(h * (640.0 / w))))
            proc = cv2.resize(frame_bgr, (640, scale_h), interpolation=cv2.INTER_LINEAR)
        else:
            proc = frame_bgr

        rgb = cv2.cvtColor(proc, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        landmarks = self._detect_landmarks(rgb)

        if not landmarks:
            self._smooth_pos = None
            self._confirmed_gesture = HandGesture.NONE
            self._pending_gesture = HandGesture.NONE
            self._pending_count = 0
            return HandState(gesture=HandGesture.NONE, cursor_px=None)

        pts = [(lm.x * w, lm.y * h) for lm in landmarks]
        raw_gesture = self._classify_gesture(pts)

        if raw_gesture == self._confirmed_gesture:
            self._pending_gesture = raw_gesture
            self._pending_count = 0
        else:
            if raw_gesture == self._pending_gesture:
                self._pending_count += 1
            else:
                self._pending_gesture = raw_gesture
                self._pending_count = 1

            needed = 2 if raw_gesture in (HandGesture.DRAW, HandGesture.WIDE_DRAW) else 1
            if self._pending_count >= needed:
                self._confirmed_gesture = raw_gesture
                self._pending_count = 0

        if self._confirmed_gesture == HandGesture.WIDE_DRAW:
            target = (
                (pts[8][0] + pts[12][0] + pts[16][0]) / 3.0,
                (pts[8][1] + pts[12][1] + pts[16][1]) / 3.0,
            )
        else:
            target = pts[8]

        cursor_px = self._smooth_cursor(target, math.hypot(w, h))
        cursor_px = (
            max(0, min(w - 1, cursor_px[0])),
            max(0, min(h - 1, cursor_px[1])),
        )
        return HandState(gesture=self._confirmed_gesture, cursor_px=cursor_px)
