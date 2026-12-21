"""Train the binary fall LSTM from the URFD pose CSV."""

import argparse
import copy
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import balanced_accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from activity_models import FallLSTM
from dataset_loader import load_fall_csv


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--csv",
        type=Path,
        default=Path("data/urfd_pose_dataset.csv"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("models/fall_lstm_best.pt"),
    )
    args = parser.parse_args()

    X, y, class_names = load_fall_csv(args.csv)
    X_train, X_val, y_train, y_val = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader = DataLoader(
        TensorDataset(
            torch.tensor(X_train, dtype=torch.float32),
            torch.tensor(y_train, dtype=torch.long),
        ),
        batch_size=8,
        shuffle=True,
    )
    val_loader = DataLoader(
        TensorDataset(
            torch.tensor(X_val, dtype=torch.float32),
            torch.tensor(y_val, dtype=torch.long),
        ),
        batch_size=8,
    )

    model = FallLSTM().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    train_counts = torch.bincount(
        torch.tensor(y_train),
        minlength=2,
    ).float()
    class_weights = train_counts.sum() / (2 * train_counts)
    loss_fn = nn.CrossEntropyLoss(
        weight=class_weights.to(device)
    )

    best_score = -1.0
    best_state = None
    stale_epochs = 0
    patience = 6

    for epoch in range(30):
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

        score = float(balanced_accuracy_score(actual, predictions))
        print(
            f"Epoch {epoch + 1:02d} | "
            f"loss {np.mean(losses):.3f} | "
            f"validation balanced accuracy {score:.3f}"
        )

        if score > best_score:
            best_score = score
            best_state = copy.deepcopy(model.state_dict())
            stale_epochs = 0
        else:
            stale_epochs += 1

        if stale_epochs >= patience:
            print("Early stopping.")
            break

    model.load_state_dict(best_state)
    model.eval()
    predictions = []
    actual = []

    with torch.no_grad():
        for xb, yb in val_loader:
            predicted = model(xb.to(device)).argmax(dim=1)
            predictions.extend(predicted.cpu().tolist())
            actual.extend(yb.tolist())

    print(
        classification_report(
            actual,
            predictions,
            labels=[0, 1],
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