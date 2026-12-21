"""Predict action and fall probability for one input video."""

import argparse
import json
from pathlib import Path

import cv2
import torch

from activity_models import (
    ActivityLSTM,
    FallLSTM,
    load_checkpoint,
)
from pose_features import extract_video_features


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", required=True, type=Path)
    parser.add_argument(
        "--activity-checkpoint",
        type=Path,
        default=Path("models/activity_lstm_best.pt"),
    )
    parser.add_argument(
        "--fall-checkpoint",
        type=Path,
        default=Path("models/fall_lstm_best.pt"),
    )
    parser.add_argument(
        "--pose-model",
        type=Path,
        default=Path("models/pose_landmarker_lite.task"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/prediction.mp4"),
    )
    parser.add_argument("--fall-threshold", type=float, default=0.5)
    args = parser.parse_args()

    if not args.video.exists():
        raise FileNotFoundError(args.video)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    activity_checkpoint = load_checkpoint(
        args.activity_checkpoint, device
    )
    fall_checkpoint = load_checkpoint(
        args.fall_checkpoint, device
    )

    activity_names = list(activity_checkpoint["class_names"])
    fall_names = list(fall_checkpoint["class_names"])

    activity_model = ActivityLSTM(len(activity_names)).to(device)
    activity_model.load_state_dict(
        activity_checkpoint["model_state"]
    )

    fall_model = FallLSTM().to(device)
    fall_model.load_state_dict(fall_checkpoint["model_state"])

    activity_model.eval()
    fall_model.eval()

    features, (width, height, fps) = extract_video_features(
        args.video,
        args.pose_model,
    )

    x = torch.tensor(
        features[None, ...],
        dtype=torch.float32,
        device=device,
    )

    with torch.no_grad():
        activity_probs = torch.softmax(
            activity_model(x), dim=1
        )[0].cpu().numpy()
        fall_probs = torch.softmax(
            fall_model(x), dim=1
        )[0].cpu().numpy()

    action_index = int(activity_probs.argmax())
    action = activity_names[action_index]
    action_confidence = float(activity_probs[action_index])

    fall_index = next(
        i for i, name in enumerate(fall_names)
        if name.lower() == "fall"
    )
    fall_probability = float(fall_probs[fall_index])
    fall_alert = fall_probability >= args.fall_threshold

    args.output.parent.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(args.video))
    writer = cv2.VideoWriter(
        str(args.output),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps or 25.0,
        (width, height),
    )

    if not writer.isOpened():
        cap.release()
        raise RuntimeError(
            f"Could not create output video: {args.output}"
        )

    action_text = f"Action: {action} ({action_confidence:.1%})"
    fall_text = (
        f"{'FALL ALERT' if fall_alert else 'No fall alert'}"
        f" | {fall_probability:.1%}"
    )
    fall_color = (0, 0, 255) if fall_alert else (0, 220, 0)

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        cv2.rectangle(
            frame, (10, 10), (min(width - 10, 760), 86),
            (0, 0, 0), -1
        )
        cv2.putText(
            frame, action_text, (20, 42),
            cv2.FONT_HERSHEY_SIMPLEX, 0.8,
            (0, 255, 0), 2, cv2.LINE_AA
        )
        cv2.putText(
            frame, fall_text, (20, 73),
            cv2.FONT_HERSHEY_SIMPLEX, 0.7,
            fall_color, 2, cv2.LINE_AA
        )
        writer.write(frame)

    cap.release()
    writer.release()

    summary = {
        "video": str(args.video),
        "action": action,
        "action_confidence": action_confidence,
        "fall_probability": fall_probability,
        "fall_alert": fall_alert,
        "fall_threshold": args.fall_threshold,
        "annotated_video": str(args.output),
    }

    summary_path = args.output.with_suffix(".json")
    summary_path.write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    print(json.dumps(summary, indent=2))
    print(f"Annotated video saved to: {args.output}")
    print(f"Prediction summary saved to: {summary_path}")


if __name__ == "__main__":
    main()