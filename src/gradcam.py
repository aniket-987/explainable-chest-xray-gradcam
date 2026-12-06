"""
Phase 2: Custom Grad-CAM (Gradient-weighted Class Activation Mapping) Module.

Implements Grad-CAM from scratch using PyTorch forward/backward hooks,
NumPy, and OpenCV—without relying on external Grad-CAM wrapper libraries.

Reference:
    Selvaraju et al., "Grad-CAM: Visual Explanations from Deep Networks via
    Gradient-based Localization", ICCV 2017.
"""

from typing import Optional, Tuple, Union

import cv2
import numpy as np
import torch
import torch.nn as nn
from PIL import Image


class GradCAM:
    """
    Custom Grad-CAM explainer for Convolutional Neural Networks.

    Hooks into a specified target convolutional layer (for ResNet18, the final
    residual block `model.layer4[-1]`) to capture forward activation maps and
    backward class-score gradients, then computes a normalized 2D localization map.
    """

    def __init__(self, model: nn.Module, target_layer: nn.Module) -> None:
        """
        Initialize Grad-CAM and attach hooks to `target_layer`.

        Args:
            model: Trained PyTorch classification model.
            target_layer: Convolutional layer or block whose spatial feature
                maps will be visualized (e.g., `model.layer4[-1]`).
        """
        self.model = model
        self.target_layer = target_layer

        self.activations: Optional[torch.Tensor] = None
        self.gradients: Optional[torch.Tensor] = None

        # Register hooks to capture activations (forward) and gradients (backward)
        self._forward_handle = self.target_layer.register_forward_hook(
            self._save_activation
        )
        self._backward_handle = self.target_layer.register_full_backward_hook(
            self._save_gradient
        )

    def _save_activation(
        self,
        module: nn.Module,
        inputs: Tuple[torch.Tensor, ...],
        output: torch.Tensor,
    ) -> None:
        """Forward hook callback: store feature map activations A^k."""
        self.activations = output.detach()

    def _save_gradient(
        self,
        module: nn.Module,
        grad_input: Tuple[Optional[torch.Tensor], ...],
        grad_output: Tuple[Optional[torch.Tensor], ...],
    ) -> None:
        """Backward hook callback: store gradients d(y^c)/d(A^k)."""
        if grad_output[0] is not None:
            self.gradients = grad_output[0].detach()

    def remove_hooks(self) -> None:
        """Detach registered PyTorch hooks to prevent memory leaks."""
        self._forward_handle.remove()
        self._backward_handle.remove()

    def __enter__(self) -> "GradCAM":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.remove_hooks()

    def generate_cam(
        self,
        input_tensor: torch.Tensor,
        target_class: Optional[int] = None,
    ) -> Tuple[np.ndarray, int, np.ndarray]:
        """
        Compute the Grad-CAM localization map for a single input image tensor.

        Args:
            input_tensor: Preprocessed input tensor of shape `(1, 3, H, W)`.
            target_class: Class index to explain. If None, explains the top
                predicted class.

        Returns:
            Tuple containing:
                - `cam`: 2D NumPy float32 array normalized to `[0.0, 1.0]`.
                - `predicted_class`: Integer index of the model's top prediction.
                - `probabilities`: 1D NumPy array of softmax class probabilities.
        """
        if input_tensor.ndim != 4 or input_tensor.size(0) != 1:
            raise ValueError(
                f"Expected input_tensor of shape (1, C, H, W), got {tuple(input_tensor.shape)}"
            )

        self.model.eval()
        self.activations = None
        self.gradients = None

        # Ensure gradient tracking is active for backward pass even if called
        # inside a context where gradients were disabled elsewhere
        with torch.enable_grad():
            logits = self.model(input_tensor)
            probabilities = torch.softmax(logits, dim=1)[0].detach().cpu().numpy()
            predicted_class = int(logits.argmax(dim=1).item())

            class_idx = predicted_class if target_class is None else int(target_class)

            self.model.zero_grad()
            target_score = logits[0, class_idx]
            target_score.backward()

        if self.activations is None or self.gradients is None:
            raise RuntimeError(
                "Grad-CAM hooks failed to capture activations or gradients. "
                "Verify that `target_layer` is part of the model forward graph."
            )

        # Global Average Pooling over spatial dimensions (H_f, W_f) -> alpha_k^c
        # Shape: (1, C, 1, 1)
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)

        # Weighted linear combination of forward activation maps -> sum_k(alpha_k^c * A^k)
        # Shape: (H_f, W_f)
        cam = (weights * self.activations).sum(dim=1).squeeze(0)

        # Apply ReLU to keep only features with positive influence on target_class
        cam = torch.relu(cam).cpu().numpy().astype(np.float32)

        # Normalize heatmap to [0, 1] safely
        cam_min = float(cam.min())
        cam_max = float(cam.max())
        if cam_max - cam_min > 1e-8:
            cam = (cam - cam_min) / (cam_max - cam_min)
        else:
            cam = np.zeros_like(cam, dtype=np.float32)

        return cam, predicted_class, probabilities


def overlay_heatmap_on_image(
    original_image: Union[Image.Image, np.ndarray],
    cam_map: np.ndarray,
    alpha: float = 0.4,
    colormap: int = cv2.COLORMAP_JET,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Resize a Grad-CAM activation map, colorize it with OpenCV, and blend it
    onto the original chest X-ray image.

    Args:
        original_image: Original X-ray as a PIL Image or RGB uint8 NumPy array.
        cam_map: 2D normalized Grad-CAM map in `[0.0, 1.0]`.
        alpha: Opacity of the colorized heatmap overlay (`0.0` to `1.0`).
        colormap: OpenCV colormap constant (default: `cv2.COLORMAP_JET`).

    Returns:
        Tuple of `(overlay_rgb, heatmap_rgb)` as uint8 RGB NumPy arrays
        with shape `(H, W, 3)`.
    """
    if isinstance(original_image, Image.Image):
        original_rgb = np.array(original_image.convert("RGB"), dtype=np.uint8)
    else:
        original_rgb = original_image.astype(np.uint8)
        if original_rgb.ndim == 2:
            original_rgb = cv2.cvtColor(original_rgb, cv2.COLOR_GRAY2RGB)

    height, width = original_rgb.shape[:2]

    # Upsample low-resolution feature map (e.g. 7x7) to match the original X-ray size
    cam_resized = cv2.resize(cam_map, (width, height), interpolation=cv2.INTER_CUBIC)
    cam_resized = np.clip(cam_resized, 0.0, 1.0)

    # Convert [0, 1] float map to [0, 255] uint8 and apply Jet colormap
    heatmap_uint8 = np.uint8(255 * cam_resized)
    heatmap_bgr = cv2.applyColorMap(heatmap_uint8, colormap)
    # OpenCV applyColorMap returns BGR; convert to RGB for Pillow/Streamlit display
    heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB)

    # Alpha-blend original X-ray and colorized activation map
    overlay_rgb = cv2.addWeighted(
        original_rgb, 1.0 - alpha, heatmap_rgb, alpha, 0.0
    )
    return overlay_rgb, heatmap_rgb
