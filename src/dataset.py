"""
Dataset preparation and Torchvision preprocessing pipelines for PneumoniaMNIST.

Uses the `medmnist` library for zero-setup automatic dataset downloading and
defines separate training, validation/test, and single-image inference transforms.
"""

from pathlib import Path
from typing import Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision import transforms
from medmnist import PneumoniaMNIST

from src.config import (
    BATCH_SIZE,
    DATA_DIR,
    IMAGE_SIZE,
    IMAGENET_MEAN,
    IMAGENET_STD,
    NUM_WORKERS,
)


def get_train_transforms(image_size: int = IMAGE_SIZE) -> transforms.Compose:
    """
    Build Torchvision transforms for the training split.

    Steps:
        1. Resize native 28x28 PneumoniaMNIST images to 224x224 for ResNet18
           and high-resolution Grad-CAM localization.
        2. Convert 1-channel grayscale images to 3-channel RGB format.
        3. Apply mild, clinically plausible augmentations (horizontal flip,
           small rotation) to improve generalization.
        4. Convert to PyTorch tensor and normalize using ImageNet statistics.
    """
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.Grayscale(num_output_channels=3),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=10),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def get_eval_transforms(image_size: int = IMAGE_SIZE) -> transforms.Compose:
    """
    Build deterministic Torchvision transforms for validation, testing, and inference.

    Resizes images to 224x224, converts to 3-channel format, and normalizes
    with ImageNet mean and standard deviation without random augmentation.
    """
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.Grayscale(num_output_channels=3),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def compute_class_weights(labels: np.ndarray) -> torch.Tensor:
    """
    Compute inverse-frequency class weights from training labels.

    PneumoniaMNIST has noticeably more Pneumonia samples than Normal samples.
    Weighting CrossEntropyLoss prevents the model from biasing toward the
    majority class.

    Args:
        labels: Array of integer class labels from the training dataset.

    Returns:
        1D float32 tensor of weights [weight_normal, weight_pneumonia].
    """
    flat_labels = labels.reshape(-1).astype(np.int64)
    class_counts = np.bincount(flat_labels)
    total_samples = len(flat_labels)
    num_classes = len(class_counts)

    # Balanced weighting formula: N / (K * count_c)
    weights = total_samples / (num_classes * class_counts.astype(np.float32))
    return torch.tensor(weights, dtype=torch.float32)


def get_dataloaders(
    data_dir: Path = DATA_DIR,
    batch_size: int = BATCH_SIZE,
    num_workers: int = NUM_WORKERS,
) -> Tuple[DataLoader, DataLoader, DataLoader, torch.Tensor]:
    """
    Download (if needed) and construct PyTorch DataLoaders for PneumoniaMNIST.

    Args:
        data_dir: Root directory where `medmnist` stores `pneumoniamnist.npz`.
        batch_size: Mini-batch size for training and evaluation.
        num_workers: Number of subprocesses for data loading.

    Returns:
        Tuple of (train_loader, val_loader, test_loader, class_weights).
    """
    data_dir.mkdir(parents=True, exist_ok=True)

    train_transform = get_train_transforms()
    eval_transform = get_eval_transforms()

    # Zero-setup automatic download via medmnist
    train_dataset = PneumoniaMNIST(
        split="train",
        transform=train_transform,
        download=True,
        root=str(data_dir),
    )
    val_dataset = PneumoniaMNIST(
        split="val",
        transform=eval_transform,
        download=True,
        root=str(data_dir),
    )
    test_dataset = PneumoniaMNIST(
        split="test",
        transform=eval_transform,
        download=True,
        root=str(data_dir),
    )

    class_weights = compute_class_weights(train_dataset.labels)

    pin_memory = torch.cuda.is_available()

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )

    return train_loader, val_loader, test_loader, class_weights
