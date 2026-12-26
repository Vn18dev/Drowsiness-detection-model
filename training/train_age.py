"""Train the PyTorch CNN age estimation model."""

from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path
from typing import List, Tuple

import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.age_detection.estimator import AgeEstimatorNet
from utils.preprocessing import get_eval_transforms, get_train_transforms

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


class AgeImageDataset(Dataset):
    """Loads age-labeled face images from a CSV or UTKFace-style `<age>_*.jpg` filenames."""

    def __init__(self, root_dir: Path, transform=None, csv_name: str = "labels.csv") -> None:
        self.root_dir = Path(root_dir)
        self.transform = transform
        self.samples: List[Tuple[Path, float]] = []

        csv_path = self.root_dir / csv_name
        if csv_path.exists():
            with open(csv_path, "r", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                if not reader.fieldnames or not {"filename", "age"}.issubset(reader.fieldnames):
                    raise ValueError(
                        f"{csv_path} must have 'filename' and 'age' columns"
                    )
                for line_number, row in enumerate(reader, start=2):
                    try:
                        filename = row["filename"].strip()
                        age = float(row["age"])
                    except (AttributeError, TypeError, ValueError) as exc:
                        raise ValueError(
                            f"Invalid filename or age in {csv_path} at line {line_number}"
                        ) from exc
                    if not filename or not math.isfinite(age) or not 1 <= age <= 95:
                        raise ValueError(
                            f"Invalid filename or age (expected 1-95) in {csv_path} "
                            f"at line {line_number}"
                        )
                    img_path = self.root_dir / filename
                    if not img_path.is_file():
                        raise FileNotFoundError(
                            f"Image listed in {csv_path} does not exist: {img_path}"
                        )
                    self.samples.append((img_path, age))
        else:
            for p in sorted(self.root_dir.rglob("*")):
                if p.suffix.lower() in IMAGE_EXTS:
                    # Support UTKFace naming: <age>_<gender>_<race>_...
                    prefix = p.stem.split("_")[0]
                    if prefix.isdigit():
                        self.samples.append((p, float(prefix)))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        img_path, age = self.samples[idx]
        img = Image.open(img_path).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, torch.tensor(age, dtype=torch.float32)


def train_age(
    train_dir: Path,
    val_dir: Path,
    output_weights: Path,
    epochs: int = 25,
    batch_size: int = 32,
    lr: float = 1e-3,
    input_size: tuple[int, int] = (128, 128),
) -> None:
    """Train AgeEstimatorNet using Smooth L1 loss and save best weights."""
    if epochs < 1 or batch_size < 1 or lr <= 0:
        raise ValueError("epochs, batch_size, and lr must be positive")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training AgeEstimatorNet on device: {device}")

    train_ds = AgeImageDataset(train_dir, transform=get_train_transforms(input_size))
    if len(train_ds) == 0:
        raise RuntimeError(
            f"No age-labeled images found in {train_dir}. "
            "Provide labels.csv (filename,age) or <age>_*.jpg filenames."
        )

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)

    val_ds = AgeImageDataset(val_dir, transform=get_eval_transforms(input_size))
    val_loader = (
        DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)
        if len(val_ds) > 0
        else None
    )

    model = AgeEstimatorNet().to(device)
    criterion = nn.SmoothL1Loss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))

    best_mae = float("inf")
    output_weights.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        running_mae = 0.0

        for images, ages in tqdm(train_loader, desc=f"Epoch {epoch}/{epochs}", leave=False):
            images, ages = images.to(device), ages.to(device)
            optimizer.zero_grad()
            preds = model(images)
            loss = criterion(preds, ages)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * images.size(0)
            running_mae += torch.abs(preds - ages).sum().item()

        scheduler.step()
        train_loss = running_loss / len(train_ds)
        train_mae = running_mae / len(train_ds)

        val_mae = train_mae
        if val_loader is not None:
            model.eval()
            v_mae = 0.0
            with torch.no_grad():
                for images, ages in val_loader:
                    images, ages = images.to(device), ages.to(device)
                    preds = model(images)
                    v_mae += torch.abs(preds - ages).sum().item()
            val_mae = v_mae / len(val_ds)

        print(
            f"Epoch {epoch:02d}/{epochs} | "
            f"Train Loss: {train_loss:.4f} | Train MAE: {train_mae:.2f} yrs | Val MAE: {val_mae:.2f} yrs"
        )

        if val_mae <= best_mae:
            best_mae = val_mae
            torch.save(
                {"model_state_dict": model.state_dict(), "val_mae": best_mae},
                output_weights,
            )

    print(f"Training complete. Best MAE: {best_mae:.2f} yrs. Saved to {output_weights}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Age Estimator")
    parser.add_argument("--train-dir", type=Path, default=PROJECT_ROOT / "datasets/age/train")
    parser.add_argument("--val-dir", type=Path, default=PROJECT_ROOT / "datasets/age/val")
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "models/age_detection/weights/age_model.pth",
    )
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    args = parser.parse_args()

    train_age(
        train_dir=args.train_dir,
        val_dir=args.val_dir,
        output_weights=args.output,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
    )


if __name__ == "__main__":
    main()
