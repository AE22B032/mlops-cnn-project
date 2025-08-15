from pathlib import Path
from typing import Tuple

import argparse
import mlflow
from mlflow import pytorch as mlflow_pytorch
import torch
import torch.nn as nn
import torch.optim as optim
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from .model import SimpleCNN


DATA_DIR = Path("data/processed")
MODEL_DIR = Path("models")
MODEL_PATH = MODEL_DIR / "latest_model.pt"


class ImageFolderDataset(Dataset):
    def __init__(self, root: Path):
        self.samples = []  # list[tuple[Path, int]]
        self.classes = []
        class_to_idx = {}
        for cls in sorted([p for p in root.iterdir() if p.is_dir()]):
            class_to_idx[cls.name] = len(self.classes)
            self.classes.append(cls.name)
        for cls, idx in class_to_idx.items():
            for img_path in (root / cls).rglob("*"):
                if img_path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}:
                    self.samples.append((img_path, idx))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, i: int) -> Tuple[torch.Tensor, int]:
        path, label = self.samples[i]
        with Image.open(path) as img:
            img = img.convert("RGB").resize((32, 32))
        x = torch.tensor(list(img.getdata()), dtype=torch.float32).view(32, 32, 3)
        x = x.permute(2, 0, 1) / 255.0
        return x, label


def train(epochs: int = 1, lr: float = 1e-3, batch_size: int = 32, output_path: Path = MODEL_PATH) -> None:
    if not DATA_DIR.exists():
        raise FileNotFoundError(f"Processed data not found. Run data pipeline first: {DATA_DIR}")

    train_ds = ImageFolderDataset(DATA_DIR / "train")
    val_ds = ImageFolderDataset(DATA_DIR / "val")
    num_classes = max(len(train_ds.classes), 1)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size)

    model = SimpleCNN(num_classes=num_classes)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    mlflow.set_experiment("cnn-image-classifier")
    with mlflow.start_run():
        mlflow.log_params({"epochs": epochs, "lr": lr, "batch_size": batch_size, "num_classes": num_classes})

        for epoch in range(1, epochs + 1):
            model.train()
            total_loss = 0.0
            total = 0
            correct = 0
            for xb, yb in train_loader:
                optimizer.zero_grad()
                logits = model(xb)
                loss = criterion(logits, yb)
                loss.backward()
                optimizer.step()
                total_loss += loss.item() * xb.size(0)
                total += xb.size(0)
                correct += (logits.argmax(1) == yb).sum().item()
            train_loss = total_loss / max(total, 1)
            train_acc = correct / max(total, 1)

            # validation
            model.eval()
            v_total_loss = 0.0
            v_total = 0
            v_correct = 0
            with torch.no_grad():
                for xb, yb in val_loader:
                    logits = model(xb)
                    loss = criterion(logits, yb)
                    v_total_loss += loss.item() * xb.size(0)
                    v_total += xb.size(0)
                    v_correct += (logits.argmax(1) == yb).sum().item()
            val_loss = v_total_loss / max(v_total, 1)
            val_acc = v_correct / max(v_total, 1)

            mlflow.log_metrics({
                "train_loss": train_loss,
                "train_acc": train_acc,
                "val_loss": val_loss,
                "val_acc": val_acc,
            }, step=epoch)

    # Log and persist model
    mlflow_pytorch.log_model(model, artifact_path="model")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model, output_path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--output", type=str, default=str(MODEL_PATH))
    args = parser.parse_args()
    train(args.epochs, args.lr, args.batch_size, Path(args.output))


if __name__ == "__main__":
    main()
