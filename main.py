"""Dusty — Real-time hand gesture drawing and wiping on a dusty car window.

Designed & Developed by Kunal Sengar
"""

from __future__ import annotations

import argparse
import sys
import time
import cv2
import numpy as np

from dust_texture import DustCanvas
from hand_tracker import HandGesture, HandTracker

APP_NAME = "Dusty"
APP_VERSION = "1.0.0"
DEVELOPER_CREDIT = "Designed & Developed by Kunal Sengar"
WINDOW_NAME = "Dusty | Kunal Sengar"

BRUSH_RADIUS = 19
WIDE_BRUSH_RADIUS = 46
MAX_CONSECUTIVE_READ_FAILURES = 30


def _create_fallback_scene(width: int, height: int) -> np.ndarray:
    """Create a subtle dark backdrop when no webcam stream is available."""
    bg = np.zeros((height, width, 3), dtype=np.uint8)
    yy = np.linspace(0, 1, height, dtype=np.float32)[:, None]
    bg[:, :, 0] = np.clip((48 - 22 * yy), 15, 65).astype(np.uint8)
    bg[:, :, 1] = np.clip((46 - 20 * yy), 15, 62).astype(np.uint8)
    bg[:, :, 2] = np.clip((44 - 18 * yy), 15, 60).astype(np.uint8)
    return bg


def _positive_int(raw_value: str) -> int:
    value = int(raw_value)
    if value <= 0:
        raise argparse.ArgumentTypeError("value must be a positive integer")
    return value


def _non_negative_int(raw_value: str) -> int:
    value = int(raw_value)
    if value < 0:
        raise argparse.ArgumentTypeError("camera index must be 0 or greater")
    return value


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for camera index and target frame dimensions."""
    parser = argparse.ArgumentParser(
        prog="main.py",
        description=f"{APP_NAME} — {DEVELOPER_CREDIT}",
        epilog="Controls: 1 finger = Draw | 3 fingers = Wide Draw/Wipe | R = Re-dust | Q/Esc = Quit",
    )
    parser.add_argument(
        "--camera",
        type=_non_negative_int,
        default=0,
        help="Webcam device index (default: 0)",
    )
    parser.add_argument(
        "--width",
        type=_positive_int,
        default=1280,
        help="Target frame width in pixels (default: 1280)",
    )
    parser.add_argument(
        "--height",
        type=_positive_int,
        default=720,
        help="Target frame height in pixels (default: 720)",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"{APP_NAME} v{APP_VERSION} ({DEVELOPER_CREDIT})",
    )
    return parser.parse_args(argv)


def _open_webcam(
    camera_index: int,
    target_width: int,
    target_height: int,
) -> tuple[cv2.VideoCapture | None, int, int, np.ndarray | None]:
    """Open the requested webcam cleanly across macOS and Windows, or prepare a fallback scene."""
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened() and sys.platform.startswith("win") and hasattr(cv2, "CAP_DSHOW"):
        cap.release()
        cap = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)

    if cap.isOpened():
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, target_width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, target_height)
        ok, test_frame = cap.read()
        if ok and test_frame is not None and test_frame.size > 0:
            height, width = test_frame.shape[:2]
            return cap, width, height, None
        cap.release()

    return None, target_width, target_height, _create_fallback_scene(target_width, target_height)


def _window_closed(window_name: str) -> bool:
    """Check safely whether the user closed the OpenCV window via its title bar."""
    try:
        return cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1
    except cv2.error:
        return True


def _print_startup_info(
    camera_index: int,
    width: int,
    height: int,
    using_camera: bool,
    tracker_backend: str,
) -> None:
    """Print clean startup branding, device details, and gesture reference."""
    source_desc = (
        f"Webcam (index {camera_index}) @ {width}x{height}"
        if using_camera
        else f"Fallback scene (webcam index {camera_index} unavailable) @ {width}x{height}"
    )
    print("=" * 64)
    print(f"  {APP_NAME} (v{APP_VERSION})")
    print(f"  {DEVELOPER_CREDIT}")
    print("=" * 64)
    print(f"  Window Title : {WINDOW_NAME}")
    print(f"  Video Source : {source_desc}")
    print(f"  Hand Engine  : {tracker_backend}")
    print("-" * 64)
    print("  Gesture & Keyboard Controls:")
    print("    1 Finger (Index)           -> Draw (19px brush)")
    print("    3 Fingers (Index+Mid+Ring) -> Wide draw / wipe (46px brush)")
    print("    Any other hand pose        -> Pause drawing")
    print("    R                          -> Clear drawing & restore dust")
    print("    Q / Esc                    -> Exit application")
    print("=" * 64)


def main(argv: list[str] | None = None) -> None:
    """Run the interactive Dusty application."""
    args = parse_args(argv)

    cap: cv2.VideoCapture | None = None
    tracker: HandTracker | None = None
    window_created = False

    try:
        cap, width, height, static_bg = _open_webcam(args.camera, args.width, args.height)
        canvas = DustCanvas(height=height, width=width)
        tracker = HandTracker()

        _print_startup_info(
            camera_index=args.camera,
            width=width,
            height=height,
            using_camera=cap is not None,
            tracker_backend=tracker.backend_name,
        )

        prev_hand_pos: tuple[int, int] | None = None
        prev_gesture: HandGesture = HandGesture.NONE
        consecutive_failures = 0

        cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
        window_created = True
        cv2.resizeWindow(WINDOW_NAME, min(width, 1280), min(height, 720))

        while True:
            if cap is not None:
                ok, frame = cap.read()
                if not ok or frame is None or frame.size == 0:
                    consecutive_failures += 1
                    if consecutive_failures >= MAX_CONSECUTIVE_READ_FAILURES:
                        print(
                            f"[Camera] Lost signal from webcam index {args.camera}; "
                            "switching to static fallback canvas."
                        )
                        cap.release()
                        cap = None
                        static_bg = _create_fallback_scene(width, height)
                        prev_hand_pos = None
                        prev_gesture = HandGesture.NONE
                        continue

                    # Keep event loop responsive so Q/Esc or window close never freezes
                    key = cv2.waitKey(10) & 0xFF
                    if key in (ord("q"), ord("Q"), 27) or _window_closed(WINDOW_NAME):
                        break
                    time.sleep(0.01)
                    continue

                consecutive_failures = 0
                frame = cv2.flip(frame, 1)
            else:
                assert static_bg is not None
                frame = static_bg.copy()

            hand_state = tracker.process(frame)

            # 1 finger draws at 19px; 3 fingers wipes/draws at larger 46px size
            if (
                not canvas.is_redusting
                and hand_state.gesture in (HandGesture.DRAW, HandGesture.WIDE_DRAW)
                and hand_state.cursor_px is not None
            ):
                radius = BRUSH_RADIUS if hand_state.gesture == HandGesture.DRAW else WIDE_BRUSH_RADIUS
                p1 = (
                    prev_hand_pos
                    if (prev_hand_pos is not None and prev_gesture == hand_state.gesture)
                    else hand_state.cursor_px
                )
                canvas.wipe_stroke(p1, hand_state.cursor_px, radius=radius, strength=0.96)
                prev_hand_pos = hand_state.cursor_px
            else:
                prev_hand_pos = None

            prev_gesture = hand_state.gesture
            canvas.update_redust()

            output = canvas.composite(frame)
            cv2.imshow(WINDOW_NAME, output)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("r"), ord("R")):
                canvas.trigger_wipe_and_redust()
            elif key in (ord("q"), ord("Q"), 27):
                break
            if _window_closed(WINDOW_NAME):
                break
    except KeyboardInterrupt:
        print(f"\n[{APP_NAME}] Interrupted by user. Exiting cleanly.")
    finally:
        if tracker is not None:
            tracker.close()
        if cap is not None:
            cap.release()
        if window_created:
            cv2.destroyAllWindows()
            cv2.waitKey(1)


if __name__ == "__main__":
    main()
