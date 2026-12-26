"""Evaluate trained drowsiness and age models on test datasets."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.age_detection.estimator import AgeEstimatorNet
from models.drowsiness_detection.classifier import DrowsinessCNN
from training.train_age import AgeImageDataset
from utils.preprocessing import get_eval_transforms


def evaluate_drowsiness(test_dir: Path, weights_path: Path, input_size=(128, 128)) -> None:
    """Compute accuracy, precision, recall, and F1 on the drowsiness test split."""
    if not weights_path.exists():
        print(f"[Drowsiness] Weights not found at {weights_path}. Skipping.")
        return

    ds = ImageFolder(str(test_dir), transform=get_eval_transforms(input_size))
    if len(ds) == 0:
        print(f"[Drowsiness] No test images in {test_dir}. Skipping.")
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = DrowsinessCNN(num_classes=2).to(device)
    state = torch.load(weights_path, map_location=device, weights_only=True)
    if isinstance(state, dict) and "model_state_dict" in state:
        state = state["model_state_dict"]
    model.load_state_dict(state)
    model.eval()

    loader = DataLoader(ds, batch_size=32, shuffle=False, num_workers=0)
    tp = fp = tn = fn = 0
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            preds = model(images).argmax(dim=1)
            tp += ((preds == 1) & (labels == 1)).sum().item()
            fp += ((preds == 1) & (labels == 0)).sum().item()
            tn += ((preds == 0) & (labels == 0)).sum().item()
            fn += ((preds == 0) & (labels == 1)).sum().item()

    total = max(1, tp + fp + tn + fn)
    acc = (tp + tn) / total
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = 2 * prec * rec / max(1e-8, prec + rec)
    print(
        f"[Drowsiness Test] Samples: {total} | Acc: {acc:.2%} | "
        f"Precision: {prec:.2%} | Recall: {rec:.2%} | F1: {f1:.2%}"
    )


def evaluate_age(test_dir: Path, weights_path: Path, input_size=(128, 128)) -> None:
    """Compute Mean Absolute Error (MAE) on the age test split."""
    if not weights_path.exists():
        print(f"[Age] Weights not found at {weights_path}. Skipping.")
        return

    ds = AgeImageDataset(test_dir, transform=get_eval_transforms(input_size))
    if len(ds) == 0:
        print(f"[Age] No test images in {test_dir}. Skipping.")
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = AgeEstimatorNet().to(device)
    state = torch.load(weights_path, map_location=device, weights_only=True)
    if isinstance(state, dict) and "model_state_dict" in state:
        state = state["model_state_dict"]
    model.load_state_dict(state)
    model.eval()

    loader = DataLoader(ds, batch_size=32, shuffle=False, num_workers=0)
    total_err = 0.0
    with torch.no_grad():
        for images, ages in loader:
            images, ages = images.to(device), ages.to(device)
            preds = model(images)
            total_err += torch.abs(preds - ages).sum().item()

    print(f"[Age Test] Samples: {len(ds)} | MAE: {total_err / len(ds):.2f} years")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Drowsiness and Age Models")
    parser.add_argument("--drowsiness-test", type=Path, default=PROJECT_ROOT / "datasets/drowsiness/test")
    parser.add_argument(
        "--drowsiness-weights",
        type=Path,
        default=PROJECT_ROOT / "models/drowsiness_detection/weights/drowsiness_model.pth",
    )
    parser.add_argument("--age-test", type=Path, default=PROJECT_ROOT / "datasets/age/test")
    parser.add_argument(
        "--age-weights",
        type=Path,
        default=PROJECT_ROOT / "models/age_detection/weights/age_model.pth",
    )
    args = parser.parse_args()

    evaluate_drowsiness(args.drowsiness_test, args.drowsiness_weights)
    evaluate_age(args.age_test, args.age_weights)


if __name__ == "__main__":
    main()
