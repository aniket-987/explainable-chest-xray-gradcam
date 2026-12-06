"""
Phase 1: Data Preparation, Transfer Learning Training, and Evaluation Script.

Workflow:
    1. Automatically downloads and loads PneumoniaMNIST via `medmnist`.
    2. Applies 224x224 3-channel Torchvision transformations.
    3. Trains a Transfer Learning ResNet18 classifier with weighted CrossEntropyLoss.
    4. Tracks validation metrics and saves the best model checkpoint.
    5. Evaluates the best model on the held-out test set using Scikit-Learn
       (classification report + confusion matrix) and exports training curves.

Usage:
    python train.py
    python train.py --epochs 12 --batch-size 32 --lr 1e-4
"""

import argparse
import random
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
)
from tqdm import tqdm

from src.config import (
    BATCH_SIZE,
    CLASS_NAMES,
    LEARNING_RATE,
    MODEL_PATH,
    NUM_EPOCHS,
    RANDOM_SEED,
    RESULTS_DIR,
    WEIGHT_DECAY,
)
from src.dataset import get_dataloaders
from src.model import build_resnet18_classifier, load_trained_model, save_checkpoint


def set_seed(seed: int = RANDOM_SEED) -> None:
    """Fix random seeds across Python, NumPy, and PyTorch for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_one_epoch(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> Tuple[float, float]:
    """Run one full training pass over `loader` and return (avg_loss, accuracy)."""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    progress = tqdm(loader, desc="Training  ", leave=False)
    for images, labels in progress:
        images = images.to(device)
        # MedMNIST returns labels with shape (B, 1); squeeze to (B,) for CrossEntropyLoss
        labels = labels.squeeze(1).long().to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        batch_size = images.size(0)
        running_loss += loss.item() * batch_size
        preds = outputs.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += batch_size

        progress.set_postfix(loss=f"{loss.item():.4f}")

    return running_loss / total, correct / total


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Tuple[float, float, np.ndarray, np.ndarray]:
    """Evaluate `model` on `loader` and return (avg_loss, accuracy, y_true, y_pred)."""
    model.eval()
    running_loss = 0.0
    all_labels: List[np.ndarray] = []
    all_preds: List[np.ndarray] = []

    for images, labels in loader:
        images = images.to(device)
        labels = labels.squeeze(1).long().to(device)

        outputs = model(images)
        loss = criterion(outputs, labels)

        running_loss += loss.item() * images.size(0)
        preds = outputs.argmax(dim=1)

        all_labels.append(labels.cpu().numpy())
        all_preds.append(preds.cpu().numpy())

    y_true = np.concatenate(all_labels)
    y_pred = np.concatenate(all_preds)
    avg_loss = running_loss / len(y_true)
    acc = accuracy_score(y_true, y_pred)
    return avg_loss, acc, y_true, y_pred


def save_training_plots(
    history: Dict[str, List[float]],
    y_true: np.ndarray,
    y_pred: np.ndarray,
    results_dir: Path,
) -> None:
    """Save training/validation loss & accuracy curves and test confusion matrix."""
    results_dir.mkdir(parents=True, exist_ok=True)
    epochs = range(1, len(history["train_loss"]) + 1)

    # 1. Training & Validation Curves
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    axes[0].plot(epochs, history["train_loss"], marker="o", label="Train Loss")
    axes[0].plot(epochs, history["val_loss"], marker="s", label="Val Loss")
    axes[0].set_title("Training vs. Validation Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[0].grid(True, linestyle="--", alpha=0.5)

    axes[1].plot(epochs, history["train_acc"], marker="o", label="Train Accuracy")
    axes[1].plot(epochs, history["val_acc"], marker="s", label="Val Accuracy")
    axes[1].set_title("Training vs. Validation Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].legend()
    axes[1].grid(True, linestyle="--", alpha=0.5)

    fig.tight_layout()
    fig.savefig(results_dir / "training_curves.png", dpi=150)
    plt.close(fig)

    # 2. Test Confusion Matrix
    cm = confusion_matrix(y_true, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=CLASS_NAMES)
    fig_cm, ax_cm = plt.subplots(figsize=(5.5, 5))
    disp.plot(ax=ax_cm, cmap="Blues", values_format="d", colorbar=False)
    ax_cm.set_title("Test Set Confusion Matrix (PneumoniaMNIST)")
    fig_cm.tight_layout()
    fig_cm.savefig(results_dir / "confusion_matrix.png", dpi=150)
    plt.close(fig_cm)


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for configurable training runs."""
    parser = argparse.ArgumentParser(
        description="Train ResNet18 on PneumoniaMNIST for Chest X-Ray Classification."
    )
    parser.add_argument("--epochs", type=int, default=NUM_EPOCHS, help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE, help="Mini-batch size")
    parser.add_argument("--lr", type=float, default=LEARNING_RATE, help="Learning rate")
    parser.add_argument(
        "--output",
        type=Path,
        default=MODEL_PATH,
        help="Path to save the best model weights",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(RANDOM_SEED)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=" * 65)
    print("Explainable Chest X-Ray Classifier — Training Pipeline")
    print("=" * 65)
    print(f"Compute Device : {device}")
    print(f"Epochs         : {args.epochs}")
    print(f"Batch Size     : {args.batch_size}")
    print(f"Learning Rate  : {args.lr}")
    print(f"Checkpoint Out : {args.output}")
    print("-" * 65)

    # 1. Load PneumoniaMNIST automatically
    print("Loading PneumoniaMNIST dataset via medmnist...")
    train_loader, val_loader, test_loader, class_weights = get_dataloaders(
        batch_size=args.batch_size
    )
    print(
        f"Dataset sizes -> Train: {len(train_loader.dataset)} | "
        f"Val: {len(val_loader.dataset)} | Test: {len(test_loader.dataset)}"
    )
    print(f"Computed class weights (Normal, Pneumonia): {class_weights.tolist()}")

    # 2. Initialize Transfer Learning ResNet18 model
    model = build_resnet18_classifier(pretrained=True).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights.to(device))
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=WEIGHT_DECAY
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=2
    )

    # 3. Training & Validation Loop
    best_val_acc = 0.0
    best_val_loss = float("inf")
    history: Dict[str, List[float]] = {
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
    }

    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device
        )
        val_loss, val_acc, _, _ = evaluate(model, val_loader, criterion, device)
        scheduler.step(val_loss)

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        print(
            f"Epoch [{epoch:02d}/{args.epochs:02d}] | "
            f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f} | "
            f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}"
        )

        # Save best checkpoint prioritizing validation accuracy (tie-break on val loss)
        if (val_acc > best_val_acc) or (val_acc == best_val_acc and val_loss < best_val_loss):
            best_val_acc = val_acc
            best_val_loss = val_loss
            save_checkpoint(model, args.output, epoch, val_acc, val_loss)
            print(f"  -> Saved new best model (Val Acc: {val_acc:.4f})")

    # 4. Final Test Evaluation using Scikit-Learn
    print("\n" + "=" * 65)
    print("Evaluating Best Saved Model on Held-Out Test Set...")
    print("=" * 65)
    best_model, metadata = load_trained_model(args.output, device)
    test_loss, test_acc, y_true, y_pred = evaluate(
        best_model, test_loader, criterion, device
    )

    print(
        f"Best Checkpoint (Epoch {metadata.get('epoch', '?')}) | "
        f"Test Loss: {test_loss:.4f} | Test Accuracy: {test_acc:.4f}\n"
    )
    print("Scikit-Learn Classification Report:")
    print(classification_report(y_true, y_pred, target_names=CLASS_NAMES, digits=4))

    # 5. Export Training Curves & Confusion Matrix
    save_training_plots(history, y_true, y_pred, RESULTS_DIR)
    print(f"Evaluation artifacts saved to: {RESULTS_DIR}")


if __name__ == "__main__":
    main()
