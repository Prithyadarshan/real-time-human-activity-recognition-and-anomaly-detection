"""MediaPipe pose extraction and the shared 30-frame feature pipeline."""

from pathlib import Path
import urllib.request

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

SEQ_LEN = 30
POSE_FEATURES = 132

POSE_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_lite/float16/latest/pose_landmarker_lite.task"
)


def ensure_pose_model(path: str | Path) -> Path:
    """Download the lightweight MediaPipe model if it is missing."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    if not path.exists():
        print(f"Downloading MediaPipe pose model to {path}")
        urllib.request.urlretrieve(POSE_MODEL_URL, path)

    return path


def normalize_pose_row(row: np.ndarray) -> np.ndarray:
    """Center pose coordinates at the hips and scale by torso length."""
    pose = row.reshape(33, 4).copy()

    if float(pose[:, 3].max()) >= 0.2:
        hip_center = pose[[23, 24], :3].mean(axis=0)
        shoulder_center = pose[[11, 12], :3].mean(axis=0)
        torso_scale = float(
            np.linalg.norm(shoulder_center[:2] - hip_center[:2])
        )

        if torso_scale > 1e-4:
            pose[:, :3] = (pose[:, :3] - hip_center) / torso_scale

    return pose.reshape(POSE_FEATURES).astype(np.float32)


def add_motion_features(pose_sequence: np.ndarray) -> np.ndarray:
    """Join 132 pose values with 132 frame-to-frame motion values."""
    pose_sequence = np.asarray(pose_sequence, dtype=np.float32)
    motion = np.diff(
        pose_sequence,
        axis=0,
        prepend=pose_sequence[:1],
    )
    return np.concatenate(
        [pose_sequence, motion],
        axis=1,
    ).astype(np.float32)


def extract_video_features(
    video_path: str | Path,
    pose_model_path: str | Path = "models/pose_landmarker_lite.task",
) -> tuple[np.ndarray, tuple[int, int, float]]:
    """Sample 30 frames and return (30, 264) features plus video metadata."""
    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {video_path}")

    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)

    if frame_count < 1:
        cap.release()
        raise ValueError("Input video contains no readable frames.")

    frame_indices = np.linspace(
        0,
        frame_count - 1,
        SEQ_LEN,
    ).astype(int)

    pose_model_path = ensure_pose_model(pose_model_path)

    options = vision.PoseLandmarkerOptions(
        base_options=python.BaseOptions(
            model_asset_path=str(pose_model_path)
        ),
        running_mode=vision.RunningMode.IMAGE,
        num_poses=1,
    )

    pose_rows = []

    with vision.PoseLandmarker.create_from_options(options) as landmarker:
        for frame_index in frame_indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_index))
            ok, frame = cap.read()

            if not ok:
                pose_rows.append(
                    np.zeros(POSE_FEATURES, dtype=np.float32)
                )
                continue

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=rgb,
            )
            result = landmarker.detect(mp_image)

            if result.pose_landmarks:
                raw_pose = np.asarray(
                    [
                        value
                        for landmark in result.pose_landmarks[0]
                        for value in (
                            landmark.x,
                            landmark.y,
                            landmark.z,
                            landmark.visibility,
                        )
                    ],
                    dtype=np.float32,
                )
                pose_rows.append(normalize_pose_row(raw_pose))
            else:
                pose_rows.append(
                    np.zeros(POSE_FEATURES, dtype=np.float32)
                )

    cap.release()

    pose_sequence = np.stack(pose_rows)
    model_features = add_motion_features(pose_sequence)

    return model_features, (width, height, fps)