"""
Transfer Learning model definition and checkpoint utilities.

Builds a ResNet18 backbone pre-trained on ImageNet and replaces its final
fully connected classification head for binary Chest X-Ray classification
(Normal vs. Pneumonia).
"""

from pathlib import Path
from typing import Tuple, Union

import torch
import torch.nn as nn
from torchvision.models import ResNet18_Weights, resnet18

from src.config import DROPOUT_RATE, NUM_CLASSES


def build_resnet18_classifier(
    num_classes: int = NUM_CLASSES,
    pretrained: bool = True,
    dropout_rate: float = DROPOUT_RATE,
) -> nn.Module:
    """
    Construct a Transfer Learning ResNet18 model for binary classification.

    Args:
        num_classes: Number of target output classes (2: Normal, Pneumonia).
        pretrained: If True, initialize backbone with ImageNet-1K weights.
        dropout_rate: Dropout probability applied before the final linear layer
            to reduce overfitting.

    Returns:
        Configured PyTorch `nn.Module` (ResNet18).
    """
    weights = ResNet18_Weights.DEFAULT if pretrained else None
    model = resnet18(weights=weights)

    # Replace the original 1000-class ImageNet head with a binary classifier head
    in_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Dropout(p=dropout_rate),
        nn.Linear(in_features, num_classes),
    )
    return model


def save_checkpoint(
    model: nn.Module,
    save_path: Union[str, Path],
    epoch: int,
    val_acc: float,
    val_loss: float,
) -> None:
    """
    Persist trained model weights and metadata to disk.

    Args:
        model: Trained PyTorch model.
        save_path: Destination `.pth` file path.
        epoch: Epoch number at which checkpoint was recorded.
        val_acc: Validation accuracy achieved at this epoch.
        val_loss: Validation loss achieved at this epoch.
    """
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    checkpoint = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "val_accuracy": val_acc,
        "val_loss": val_loss,
    }
    torch.save(checkpoint, save_path)


def load_trained_model(
    checkpoint_path: Union[str, Path],
    device: torch.device,
) -> Tuple[nn.Module, dict]:
    """
    Load a trained ResNet18 chest X-ray classifier from a saved checkpoint.

    Args:
        checkpoint_path: Path to the saved `.pth` checkpoint file.
        device: Target computation device (`cpu` or `cuda`).

    Returns:
        Tuple of (model in eval mode, checkpoint metadata dictionary).

    Raises:
        FileNotFoundError: If `checkpoint_path` does not exist.
    """
    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Trained model weights not found at '{checkpoint_path}'. "
            "Please run `python train.py` first to train and save the model."
        )

    # Instantiate architecture without re-downloading ImageNet weights
    model = build_resnet18_classifier(pretrained=False)

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    # Support both rich checkpoint dicts and raw state_dict files
    state_dict = (
        checkpoint["model_state_dict"]
        if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint
        else checkpoint
    )
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()

    metadata = checkpoint if isinstance(checkpoint, dict) else {}
    return model, metadata
