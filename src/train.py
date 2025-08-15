import argparse
import os
from pathlib import Path

import mlflow
import mlflow.pytorch
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from src.model import SimpleCNN


def get_dataloaders(data_dir: Path, batch_size: int):
    transform = transforms.Compose([
        transforms.Resize((32, 32)),
        transforms.ToTensor(),
    ])

    train_path = data_dir / "train"
    val_path = data_dir / "val"

    if not train_path.exists() or not any(train_path.rglob("*.png")) and not any(train_path.rglob("*.jpg")):
        return None, None

    train_ds = datasets.ImageFolder(str(train_path), transform=transform)
    val_ds = datasets.ImageFolder(str(val_path), transform=transform) if val_path.exists() else None

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size) if val_ds else None
    return train_loader, val_loader


def train(epochs: int, lr: float, batch_size: int, output_path: Path):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    data_dir = Path("data/processed")
    loaders = get_dataloaders(data_dir, batch_size)
    if loaders == (None, None):
        print(f"No processed data found under {data_dir}. Skipping training.")
        return
    train_loader, val_loader = loaders

    num_classes = len(train_loader.dataset.classes)
    model = SimpleCNN(num_classes=num_classes).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    mlflow.set_tracking_uri("file:mlruns")
    with mlflow.start_run():
        mlflow.log_param("epochs", epochs)
        mlflow.log_param("lr", lr)
        mlflow.log_param("batch_size", batch_size)
        mlflow.log_param("num_classes", num_classes)

        for epoch in range(1, epochs + 1):
            model.train()
            running_loss = 0.0
            correct = 0
            total = 0
            for images, labels in train_loader:
                images, labels = images.to(device), labels.to(device)
                optimizer.zero_grad()
                outputs = model(images)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()
                running_loss += loss.item() * images.size(0)
                _, predicted = outputs.max(1)
                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()

            train_loss = running_loss / total if total > 0 else 0.0
            train_acc = correct / total if total > 0 else 0.0

            val_loss = 0.0
            val_acc = 0.0
            if val_loader:
                model.eval()
                v_total = 0
                v_correct = 0
                v_running = 0.0
                with torch.no_grad():
                    for images, labels in val_loader:
                        images, labels = images.to(device), labels.to(device)
                        outputs = model(images)
                        loss = criterion(outputs, labels)
                        v_running += loss.item() * images.size(0)
                        _, predicted = outputs.max(1)
                        v_total += labels.size(0)
                        v_correct += predicted.eq(labels).sum().item()
                val_loss = v_running / v_total if v_total > 0 else 0.0
                val_acc = v_correct / v_total if v_total > 0 else 0.0

            print(f"Epoch {epoch}: train_loss={train_loss:.4f} train_acc={train_acc:.4f} val_loss={val_loss:.4f} val_acc={val_acc:.4f}")
            mlflow.log_metrics({
                "train_loss": train_loss,
                "train_acc": train_acc,
                "val_loss": val_loss,
                "val_acc": val_acc,
            }, step=epoch)

        # Save model artifact
        output_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(model, output_path)
        print(f"Saved model to {output_path}")

        # Log model to MLflow
        mlflow.pytorch.log_model(model, artifact_path="model")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--output", type=str, default="models/latest_model.pt")
    args = parser.parse_args()
    train(args.epochs, args.lr, args.batch_size, Path(args.output))


if __name__ == "__main__":
    main()
