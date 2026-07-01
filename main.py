import argparse
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Tuple

import cv2
import mediapipe as mp
import numpy as np


# =========================
# MediaPipe Hand Landmarks
# =========================

WRIST = 0
THUMB_TIP = 4

INDEX_MCP = 5
INDEX_PIP = 6
INDEX_DIP = 7
INDEX_TIP = 8

MIDDLE_MCP = 9
MIDDLE_PIP = 10
MIDDLE_DIP = 11
MIDDLE_TIP = 12

RING_MCP = 13
RING_PIP = 14
RING_DIP = 15
RING_TIP = 16

PINKY_MCP = 17
PINKY_PIP = 18
PINKY_DIP = 19
PINKY_TIP = 20


HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
]


# =========================
# MediaPipe Model
# =========================

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)

DEFAULT_MODEL_PATH = Path(__file__).with_name("hand_landmarker.task")


# =========================
# State
# =========================

@dataclass
class GestureState:
    peace_frames: int = 0
    no_peace_frames: int = 0
    blur_active: bool = False


# =========================
# Arguments
# =========================

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Finger detector: blur screen when peace/V gesture is detected."
    )

    parser.add_argument(
        "--camera",
        type=int,
        default=0,
        help="Camera index. Default: 0",
    )

    # Camera dibuat Full HD dan wide 16:9
    parser.add_argument(
        "--width",
        type=int,
        default=1920,
        help="Camera width. Default: 1920",
    )

    parser.add_argument(
        "--height",
        type=int,
        default=1080,
        help="Camera height. Default: 1080",
    )

    parser.add_argument(
        "--fps",
        type=int,
        default=30,
        help="Camera FPS. Default: 30",
    )

    # Window display dibuat lebih wide sedikit
    parser.add_argument(
        "--window-width",
        type=int,
        default=1500,
        help="Display window width. Default: 1500",
    )

    parser.add_argument(
        "--window-height",
        type=int,
        default=820,
        help="Display window height. Default: 820",
    )

    # Blur tidak diubah dari versi sebelumnya
    parser.add_argument(
        "--blur",
        type=int,
        default=45,
        help="Blur kernel strength. Default: 45",
    )

    # AI diproses lebih kecil agar performa tetap ringan.
    # Display tetap pakai frame HD asli.
    parser.add_argument(
        "--process-width",
        type=int,
        default=960,
        help="Frame width for AI processing only. Display stays HD. Default: 960",
    )

    parser.add_argument(
        "--codec",
        type=str,
        default="default",
        choices=["default", "mjpg"],
        help="Camera codec. Use 'mjpg' for external webcam if needed.",
    )

    parser.add_argument(
        "--model",
        type=str,
        default=str(DEFAULT_MODEL_PATH),
        help="Path to hand_landmarker.task",
    )

    parser.add_argument(
        "--min-detection",
        type=float,
        default=0.65,
        help="Minimum hand detection confidence",
    )

    parser.add_argument(
        "--min-presence",
        type=float,
        default=0.65,
        help="Minimum hand presence confidence",
    )

    parser.add_argument(
        "--min-tracking",
        type=float,
        default=0.65,
        help="Minimum hand tracking confidence",
    )

    parser.add_argument(
        "--show-landmarks",
        action="store_true",
        help="Draw hand landmarks",
    )

    return parser.parse_args()


# =========================
# Helpers
# =========================

def ensure_odd_kernel(value: int) -> int:
    value = max(3, int(value))
    return value if value % 2 == 1 else value + 1


def ensure_model_exists(model_path: str) -> str:
    path = Path(model_path).expanduser().resolve()

    if path.exists():
        return str(path)

    print(f"Model tidak ditemukan: {path}")
    print("Downloading hand_landmarker.task...")

    try:
        urllib.request.urlretrieve(MODEL_URL, path)
        print(f"Model saved: {path}")
    except Exception as exc:
        raise RuntimeError(
            "Gagal download model MediaPipe. Download manual dengan command:\n"
            f"curl -L -o {path} {MODEL_URL}"
        ) from exc

    return str(path)


def open_camera(args: argparse.Namespace) -> cv2.VideoCapture:
    """
    Buka kamera dengan backend AVFoundation untuk macOS.
    Ini biasanya lebih clean dibanding backend default OpenCV.
    """

    cap = cv2.VideoCapture(args.camera, cv2.CAP_AVFOUNDATION)

    if not cap.isOpened():
        cap = cv2.VideoCapture(args.camera)

    if args.codec == "mjpg":
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    cap.set(cv2.CAP_PROP_FPS, args.fps)

    return cap


def print_camera_info(cap: cv2.VideoCapture) -> None:
    actual_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    actual_fps = cap.get(cv2.CAP_PROP_FPS)

    print("================================")
    print(f"Actual camera resolution: {actual_width}x{actual_height}")
    print(f"Actual camera FPS       : {actual_fps:.1f}")
    print("================================")


def resize_for_processing(frame: np.ndarray, process_width: int) -> np.ndarray:
    h, w = frame.shape[:2]

    if process_width <= 0 or w <= process_width:
        return frame

    scale = process_width / float(w)
    process_height = int(h * scale)

    return cv2.resize(
        frame,
        (process_width, process_height),
        interpolation=cv2.INTER_AREA,
    )


def fit_frame_to_window(frame: np.ndarray, window_width: int, window_height: int) -> np.ndarray:
    """
    Resize hanya untuk tampilan window agar lebih wide dan muat di layar.
    Frame asli tetap HD dari kamera.
    """

    h, w = frame.shape[:2]

    scale = min(window_width / w, window_height / h)

    if scale >= 1:
        return frame

    new_width = int(w * scale)
    new_height = int(h * scale)

    return cv2.resize(
        frame,
        (new_width, new_height),
        interpolation=cv2.INTER_AREA,
    )


def landmark_xy(hand_landmarks, idx: int) -> Tuple[float, float]:
    lm = hand_landmarks[idx]
    return lm.x, lm.y


def distance(a: Tuple[float, float], b: Tuple[float, float]) -> float:
    return float(np.linalg.norm(np.array(a) - np.array(b)))


# =========================
# Gesture Detection
# =========================

def is_finger_extended(
    hand_landmarks,
    tip_idx: int,
    pip_idx: int,
    dip_idx: int,
    margin: float = 0.02,
) -> bool:
    tip = hand_landmarks[tip_idx]
    pip = hand_landmarks[pip_idx]
    dip = hand_landmarks[dip_idx]

    return tip.y < pip.y - margin and tip.y < dip.y - margin


def is_finger_folded(
    hand_landmarks,
    tip_idx: int,
    pip_idx: int,
    margin: float = 0.015,
) -> bool:
    tip = hand_landmarks[tip_idx]
    pip = hand_landmarks[pip_idx]

    return tip.y > pip.y + margin


def is_peace_gesture(hand_landmarks) -> bool:
    index_extended = is_finger_extended(
        hand_landmarks,
        INDEX_TIP,
        INDEX_PIP,
        INDEX_DIP,
    )

    middle_extended = is_finger_extended(
        hand_landmarks,
        MIDDLE_TIP,
        MIDDLE_PIP,
        MIDDLE_DIP,
    )

    ring_folded = is_finger_folded(
        hand_landmarks,
        RING_TIP,
        RING_PIP,
    )

    pinky_folded = is_finger_folded(
        hand_landmarks,
        PINKY_TIP,
        PINKY_PIP,
    )

    index_tip = landmark_xy(hand_landmarks, INDEX_TIP)
    middle_tip = landmark_xy(hand_landmarks, MIDDLE_TIP)
    index_mcp = landmark_xy(hand_landmarks, INDEX_MCP)
    middle_mcp = landmark_xy(hand_landmarks, MIDDLE_MCP)

    tip_gap = distance(index_tip, middle_tip)
    base_gap = distance(index_mcp, middle_mcp)

    fingers_separated = tip_gap > base_gap * 1.35

    return (
        index_extended
        and middle_extended
        and ring_folded
        and pinky_folded
        and fingers_separated
    )


def update_blur_state(state: GestureState, peace_detected: bool) -> GestureState:
    if peace_detected:
        state.peace_frames += 1
        state.no_peace_frames = 0
    else:
        state.no_peace_frames += 1
        state.peace_frames = 0

    if state.peace_frames >= 3:
        state.blur_active = True

    if state.no_peace_frames >= 5:
        state.blur_active = False

    return state


# =========================
# Drawing
# =========================

def draw_landmarks(frame: np.ndarray, hand_landmarks: Iterable) -> None:
    h, w = frame.shape[:2]
    points = []

    for lm in hand_landmarks:
        x = int(lm.x * w)
        y = int(lm.y * h)
        points.append((x, y))

    for start_idx, end_idx in HAND_CONNECTIONS:
        cv2.line(
            frame,
            points[start_idx],
            points[end_idx],
            (255, 255, 255),
            2,
        )

    for x, y in points:
        cv2.circle(
            frame,
            (x, y),
            5,
            (255, 255, 255),
            -1,
        )


def draw_status(
    frame: np.ndarray,
    gesture_name: str,
    blur_active: bool,
    fps: float,
) -> None:
    h, w = frame.shape[:2]

    overlay = frame.copy()

    cv2.rectangle(
        overlay,
        (20, 20),
        (500, 140),
        (0, 0, 0),
        -1,
    )

    cv2.addWeighted(
        overlay,
        0.45,
        frame,
        0.55,
        0,
        frame,
    )

    status_text = "BLUR ON" if blur_active else "NORMAL"

    cv2.putText(
        frame,
        f"Gesture: {gesture_name}",
        (40, 60),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2,
    )

    cv2.putText(
        frame,
        f"Status : {status_text}",
        (40, 98),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2,
    )

    cv2.putText(
        frame,
        f"FPS: {fps:.1f}",
        (w - 170, 45),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (255, 255, 255),
        2,
    )

    cv2.putText(
        frame,
        "Press Q to exit",
        (w - 240, h - 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2,
    )


# =========================
# MediaPipe Landmarker
# =========================

def create_hand_landmarker(model_path: str, args: argparse.Namespace):
    BaseOptions = mp.tasks.BaseOptions
    HandLandmarker = mp.tasks.vision.HandLandmarker
    HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
    VisionRunningMode = mp.tasks.vision.RunningMode

    options = HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=model_path),
        running_mode=VisionRunningMode.VIDEO,
        num_hands=1,
        min_hand_detection_confidence=args.min_detection,
        min_hand_presence_confidence=args.min_presence,
        min_tracking_confidence=args.min_tracking,
    )

    return HandLandmarker.create_from_options(options)


# =========================
# Main
# =========================

def main() -> None:
    args = parse_args()

    blur_kernel = ensure_odd_kernel(args.blur)
    model_path = ensure_model_exists(args.model)

    cap = open_camera(args)

    if not cap.isOpened():
        raise RuntimeError(
            "Camera tidak bisa dibuka. Coba ganti --camera 1 atau cek permission camera."
        )

    print_camera_info(cap)

    window_name = "Finger Detector - Peace Blur"

    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, args.window_width, args.window_height)

    state = GestureState()

    previous_time = time.time()
    start_time = time.time()
    last_timestamp_ms = -1

    with create_hand_landmarker(model_path, args) as landmarker:
        while True:
            success, frame = cap.read()

            if not success:
                print("Frame camera gagal dibaca.")
                break

            # Mirror seperti kamera selfie
            frame = cv2.flip(frame, 1)

            # Display tetap dari frame kamera asli / HD
            display_source = frame.copy()

            # AI detection pakai frame kecil agar ringan
            processing_frame = resize_for_processing(
                frame,
                args.process_width,
            )

            rgb_frame = cv2.cvtColor(
                processing_frame,
                cv2.COLOR_BGR2RGB,
            )

            rgb_frame = np.ascontiguousarray(rgb_frame)

            timestamp_ms = int((time.time() - start_time) * 1000)

            if timestamp_ms <= last_timestamp_ms:
                timestamp_ms = last_timestamp_ms + 1

            last_timestamp_ms = timestamp_ms

            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=rgb_frame,
            )

            results = landmarker.detect_for_video(
                mp_image,
                timestamp_ms,
            )

            peace_detected = False
            gesture_name = "None"

            if results.hand_landmarks:
                hand_landmarks = results.hand_landmarks[0]

                peace_detected = is_peace_gesture(hand_landmarks)
                gesture_name = "Peace" if peace_detected else "Hand detected"

                if args.show_landmarks:
                    draw_landmarks(
                        display_source,
                        hand_landmarks,
                    )

            state = update_blur_state(
                state,
                peace_detected,
            )

            if state.blur_active:
                display_frame = cv2.GaussianBlur(
                    display_source,
                    (blur_kernel, blur_kernel),
                    0,
                )
            else:
                display_frame = display_source

            current_time = time.time()

            fps = 1.0 / max(
                current_time - previous_time,
                1e-6,
            )

            previous_time = current_time

            draw_status(
                display_frame,
                gesture_name,
                state.blur_active,
                fps,
            )

            # Window dibuat wide, tapi aspect ratio kamera tetap aman
            output_frame = fit_frame_to_window(
                display_frame,
                args.window_width,
                args.window_height,
            )

            cv2.imshow(
                window_name,
                output_frame,
            )

            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()