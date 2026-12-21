"""Load pose CSV files into sequence tensors."""

import re
from pathlib import Path

import numpy as np
import pandas as pd

from pose_features import add_motion_features, normalize_pose_row

FEATURE_COLUMNS = [f"feature_{i}" for i in range(132)]


def load_activity_csv(csv_path: str | Path):
    """Load UCF pose features and return sequences, labels, and source groups."""
    df = pd.read_csv(csv_path)
    sequences, labels, groups = [], [], []

    for video, rows in df.groupby("video", sort=True):
        rows = rows.sort_values("frame")
        raw_pose = rows[FEATURE_COLUMNS].to_numpy(dtype=np.float32)
        pose_sequence = np.stack(
            [normalize_pose_row(row) for row in raw_pose]
        )
        sequences.append(add_motion_features(pose_sequence))

        label = str(rows["label"].iloc[0])
        labels.append(label)

        match = re.search(r"_g(\d+)_", str(video))
        group_id = match.group(1) if match else str(video)
        groups.append(f"{label}_g{group_id}")

    class_names = sorted(set(labels))
    class_to_id = {name: i for i, name in enumerate(class_names)}
    y = np.asarray([class_to_id[label] for label in labels], dtype=np.int64)

    return np.stack(sequences), y, class_names, np.asarray(groups)


def load_fall_csv(csv_path: str | Path):
    """Load normalized URFD pose features and return fall sequences."""
    df = pd.read_csv(csv_path)
    sequences, labels = [], []

    for _, rows in df.groupby("sequence", sort=True):
        rows = rows.sort_values("frame")
        pose_sequence = rows[FEATURE_COLUMNS].to_numpy(dtype=np.float32)
        sequences.append(add_motion_features(pose_sequence))
        labels.append(str(rows["label"].iloc[0]).lower())

    class_names = ["normal", "fall"]
    y = np.asarray(
        [1 if label == "fall" else 0 for label in labels],
        dtype=np.int64,
    )

    return np.stack(sequences), y, class_names