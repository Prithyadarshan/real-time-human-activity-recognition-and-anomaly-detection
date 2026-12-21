"""Train the five-class activity LSTM from the UCF pose CSV."""

import argparse
import copy
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import classification_report
from sklearn.model_selection import StratifiedGroupKFold
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from activity_models import ActivityLSTM
from dataset_loader import load_activity_csv


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--csv",
        type=Path,
        default=Path("data/ucf101_pose_dataset.csv"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("models/activity_lstm_best.pt"),
    )
    args = parser.parse_args()

    X, y, class_names, groups = load_activity_csv(args.csv)

    # Search for a group-separated 20% validation split with balanced classes.
    target_per_class = len(y) / 5 / len(class_names)
    best_split = None
    best_score = float("inf")

    for seed in range(50):
        splitter = StratifiedGroupKFold(
            n_splits=5,
            shuffle=True,
            random_state=seed,
        )

        for train_idx, val_idx in splitter.split(X, y, groups):
            counts = np.bincount(y[val_idx], minlength=len(class_names))
            score = float(np.square(counts - target_per_class).sum())

            if score < best_score:
                best_split = (train_idx, val_idx)
                best_score = score

    train_idx, val_idx = best_split
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_loader = DataLoader(
        TensorDataset(
            torch.tensor(X[train_idx], dtype=torch.float32),
            torch.tensor(y[train_idx], dtype=torch.long),
        ),
        batch_size=16,
        shuffle=True,
    )
    val_loader = DataLoader(
        TensorDataset(
            torch.tensor(X[val_idx], dtype=torch.float32),
            torch.tensor(y[val_idx], dtype=torch.long),
        ),
        batch_size=16,
    )

    model = ActivityLSTM(len(class_names)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    loss_fn = nn.CrossEntropyLoss()

    best_accuracy = -1.0
    best_state = None
    stale_epochs = 0
    patience = 5

    for epoch in range(25):
        model.train()
        losses = []

        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.item()))

        model.eval()
        predictions = []
        actual = []

        with torch.no_grad():
            for xb, yb in val_loader:
                predicted = model(xb.to(device)).argmax(dim=1)
                predictions.extend(predicted.cpu().tolist())
                actual.extend(yb.tolist())

        accuracy = float(
            np.mean(np.asarray(predictions) == np.asarray(actual))
        )
        print(
            f"Epoch {epoch + 1:02d} | "
            f"loss {np.mean(losses):.3f} | "
            f"validation accuracy {accuracy:.3f}"
        )

        if accuracy > best_accuracy:
            best_accuracy = accuracy
            best_state = copy.deepcopy(model.state_dict())
            stale_epochs = 0
        else:
            stale_epochs += 1

        if stale_epochs >= patience:
            print("Early stopping.")
            break

    model.load_state_dict(best_state)
    print(
        classification_report(
            actual,
            predictions,
            labels=list(range(len(class_names))),
            target_names=class_names,
            zero_division=0,
        )
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state": model.state_dict(),
            "class_names": class_names,
        },
        args.output,
    )
    print(f"Saved checkpoint: {args.output}")


if __name__ == "__main__":
    main()