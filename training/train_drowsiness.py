"""Train the Sleeping vs. Awake PyTorch CNN classifier."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.drowsiness_detection.classifier import DrowsinessCNN
from utils.preprocessing import get_eval_transforms, get_train_transforms

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".ppm", ".bmp", ".pgm", ".tif", ".tiff", ".webp"}


def _has_images_for_each_class(root: Path, classes: list[str]) -> bool:
    """Return whether each expected ImageFolder class contains a supported image."""
    return root.is_dir() and all(
        any(
            path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
            for path in (root / class_name).rglob("*")
        )
        for class_name in classes
    )


def train_drowsiness(
    train_dir: Path,
    val_dir: Path,
    output_weights: Path,
    epochs: int = 20,
    batch_size: int = 32,
    lr: float = 1e-3,
    input_size: tuple[int, int] = (128, 128),
) -> None:
    """Train DrowsinessCNN on ImageFolder (awake/, sleeping/) and save best weights."""
    if epochs < 1 or batch_size < 1 or lr <= 0:
        raise ValueError("epochs, batch_size, and lr must be positive")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training DrowsinessCNN on device: {device}")

    train_ds = ImageFolder(str(train_dir), transform=get_train_transforms(input_size))
    if len(train_ds) == 0:
        raise RuntimeError(f"No training images found in {train_dir}")

    expected_classes = {"awake": 0, "sleeping": 1}
    if train_ds.class_to_idx != expected_classes:
        raise ValueError(
            "Drowsiness training data must contain exactly the 'awake' and 'sleeping' "
            f"folders (mapped to {expected_classes}); found {train_ds.class_to_idx}"
        )

    print(f"Class mapping: {train_ds.class_to_idx} | Train samples: {len(train_ds)}")
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)

    val_loader = None
    if _has_images_for_each_class(val_dir, train_ds.classes):
        val_ds = ImageFolder(str(val_dir), transform=get_eval_transforms(input_size))
        if len(val_ds) > 0:
            if val_ds.class_to_idx != train_ds.class_to_idx:
                raise ValueError(
                    "Validation class folders must match the training class mapping; "
                    f"train={train_ds.class_to_idx}, validation={val_ds.class_to_idx}"
                )
            val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    else:
        print(
            f"No validation images found for every class in {val_dir}. "
            "Skipping validation; checkpoint selection will use training accuracy. "
            "Add images to each validation class for a reliable validation score."
        )

    model = DrowsinessCNN(num_classes=2).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))

    best_acc = -1.0
    output_weights.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for images, labels in tqdm(train_loader, desc=f"Epoch {epoch}/{epochs}", leave=False):
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * images.size(0)
            preds = logits.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

        scheduler.step()
        train_acc = correct / max(1, total)
        train_loss = running_loss / max(1, total)

        val_acc = train_acc
        if val_loader is not None:
            model.eval()
            v_correct = 0
            v_total = 0
            with torch.no_grad():
                for images, labels in val_loader:
                    images, labels = images.to(device), labels.to(device)
                    preds = model(images).argmax(dim=1)
                    v_correct += (preds == labels).sum().item()
                    v_total += labels.size(0)
            val_acc = v_correct / max(1, v_total)

        print(
            f"Epoch {epoch:02d}/{epochs} | "
            f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2%} | Val Acc: {val_acc:.2%}"
        )

        if val_acc >= best_acc:
            best_acc = val_acc
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "class_to_idx": train_ds.class_to_idx,
                    "val_acc": best_acc,
                },
                output_weights,
            )

    print(f"Training complete. Best accuracy: {best_acc:.2%}. Saved to {output_weights}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Drowsiness Classifier")
    parser.add_argument("--train-dir", type=Path, default=PROJECT_ROOT / "datasets/drowsiness/train")
    parser.add_argument("--val-dir", type=Path, default=PROJECT_ROOT / "datasets/drowsiness/val")
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "models/drowsiness_detection/weights/drowsiness_model.pth",
    )
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    args = parser.parse_args()

    train_drowsiness(
        train_dir=args.train_dir,
        val_dir=args.val_dir,
        output_weights=args.output,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
    )


if __name__ == "__main__":
    main()
