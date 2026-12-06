"""
Configuration constants and hyperparameters for the Chest X-Ray Classifier.

Centralizes directory paths, image preprocessing parameters, class labels,
and training hyperparameters so all modules remain consistent.
"""

from pathlib import Path

# ---------------------------------------------------------------------------
# Directory & File Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
DATA_DIR: Path = PROJECT_ROOT / "data"
MODELS_DIR: Path = PROJECT_ROOT / "models"
RESULTS_DIR: Path = PROJECT_ROOT / "results"

# Default path where the best trained model checkpoint is saved and loaded from
MODEL_PATH: Path = MODELS_DIR / "best_resnet18_pneumonia.pth"

# ---------------------------------------------------------------------------
# Image & Dataset Configuration
# ---------------------------------------------------------------------------
IMAGE_SIZE: int = 224  # Required input spatial size for ResNet18 & high-res Grad-CAM
NUM_CLASSES: int = 2   # Binary classification: 0 -> Normal, 1 -> Pneumonia

# ImageNet channel-wise normalization statistics (matched to pretrained ResNet18)
IMAGENET_MEAN: list[float] = [0.485, 0.456, 0.406]
IMAGENET_STD: list[float] = [0.229, 0.224, 0.225]

CLASS_NAMES: list[str] = ["Normal", "Pneumonia"]
PREDICTION_LABELS: dict[int, str] = {
    0: "Normal (No Pneumonia Detected)",
    1: "Pneumonia Detected",
}

# ---------------------------------------------------------------------------
# Training Hyperparameters
# ---------------------------------------------------------------------------
BATCH_SIZE: int = 32
NUM_EPOCHS: int = 10
LEARNING_RATE: float = 1e-4
WEIGHT_DECAY: float = 1e-4
DROPOUT_RATE: float = 0.3
RANDOM_SEED: int = 42

# Use 0 on Windows by default to avoid DataLoader multiprocessing spawn issues
NUM_WORKERS: int = 0
