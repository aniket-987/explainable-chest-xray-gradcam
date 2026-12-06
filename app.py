"""
Phase 3: Streamlit Web Application for Explainable Chest X-Ray Classification.

Provides an interactive UI where users can upload a Chest X-Ray image (JPG/PNG),
obtain a Normal vs. Pneumonia classification with confidence scores from the
trained ResNet18 model, and inspect a side-by-side Custom Grad-CAM heatmap
highlighting the lung regions that influenced the model's decision.

Usage:
    streamlit run app.py
"""

from typing import Optional, Tuple

import numpy as np
import streamlit as st
import torch
from PIL import Image

from src.config import CLASS_NAMES, MODEL_PATH, PREDICTION_LABELS
from src.dataset import get_eval_transforms
from src.gradcam import GradCAM, overlay_heatmap_on_image
from src.model import load_trained_model

# ---------------------------------------------------------------------------
# Page Configuration
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Explainable Chest X-Ray Classifier (Grad-CAM)",
    page_icon="🫁",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource
def get_model_and_device() -> Tuple[torch.nn.Module, dict, torch.device]:
    """
    Load and cache the trained ResNet18 model in Streamlit's resource cache
    so weights are read from disk only once across user interactions.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, metadata = load_trained_model(MODEL_PATH, device)
    return model, metadata, device


def predict_and_explain(
    image: Image.Image,
    model: torch.nn.Module,
    device: torch.device,
    alpha: float,
    target_class: Optional[int],
) -> Tuple[int, np.ndarray, np.ndarray, np.ndarray]:
    """
    Run inference and generate a Custom Grad-CAM overlay for an uploaded X-ray.

    Args:
        image: Uploaded PIL image in RGB mode.
        model: Trained ResNet18 model.
        device: Computation device (`cpu` or `cuda`).
        alpha: Blending factor for Grad-CAM overlay.
        target_class: Optional class index to explain (None -> predicted class).

    Returns:
        Tuple of `(predicted_class, probabilities, overlay_rgb, heatmap_rgb)`.
    """
    transform = get_eval_transforms()
    input_tensor = transform(image).unsqueeze(0).to(device)

    # Hook into the final residual convolutional block of ResNet18 (`layer4[-1]`)
    with GradCAM(model=model, target_layer=model.layer4[-1]) as gradcam:
        cam_map, predicted_class, probabilities = gradcam.generate_cam(
            input_tensor=input_tensor,
            target_class=target_class,
        )

    overlay_rgb, heatmap_rgb = overlay_heatmap_on_image(
        original_image=image,
        cam_map=cam_map,
        alpha=alpha,
    )
    return predicted_class, probabilities, overlay_rgb, heatmap_rgb


def main() -> None:
    # -----------------------------------------------------------------------
    # Header
    # -----------------------------------------------------------------------
    st.title("🫁 Explainable Chest X-Ray Classifier with Grad-CAM")
    st.markdown(
        "Upload a chest X-ray image (**JPG / PNG**) to classify **Normal vs. Pneumonia** "
        "using a Transfer Learning **ResNet18** model and inspect **Custom Grad-CAM** "
        "heatmaps showing which lung regions drove the prediction."
    )
    st.divider()

    # -----------------------------------------------------------------------
    # Sidebar Controls & Project Info
    # -----------------------------------------------------------------------
    with st.sidebar:
        st.header("⚙️ Visualization Settings")
        alpha = st.slider(
            "Grad-CAM Overlay Opacity",
            min_value=0.10,
            max_value=0.80,
            value=0.40,
            step=0.05,
            help="Controls how strongly the colorized Grad-CAM heatmap blends over the X-ray.",
        )

        target_choice = st.selectbox(
            "Grad-CAM Target Class",
            options=[
                "Predicted Class (Default)",
                "Pneumonia (Class 1)",
                "Normal (Class 0)",
            ],
            help="Choose which class's gradients are visualized in the heatmap.",
        )
        target_class_map = {
            "Predicted Class (Default)": None,
            "Normal (Class 0)": 0,
            "Pneumonia (Class 1)": 1,
        }
        selected_target_class = target_class_map[target_choice]

        st.divider()
        st.header("📘 Project Architecture")
        st.markdown(
            "- **Dataset:** `PneumoniaMNIST` (MedMNIST)\n"
            "- **Backbone:** Pre-trained `ResNet18` (224×224, 3-ch)\n"
            "- **Explainability:** Custom PyTorch Hook Grad-CAM (`layer4[-1]`)\n"
            "- **Framework:** PyTorch, OpenCV, Streamlit"
        )
        st.warning(
            "**Academic Disclaimer:** This application is an MCA mini-project "
            "built for educational and research demonstration only. It is **not** "
            "intended for clinical diagnosis."
        )

    # -----------------------------------------------------------------------
    # Load Trained Model
    # -----------------------------------------------------------------------
    try:
        model, metadata, device = get_model_and_device()
    except FileNotFoundError as err:
        st.error(str(err))
        st.code("python train.py", language="bash")
        st.stop()

    val_acc = metadata.get("val_accuracy")
    epoch_num = metadata.get("epoch")
    if val_acc is not None:
        st.sidebar.success(
            f"Loaded checkpoint (Epoch {epoch_num}, Val Acc: {val_acc:.2%}) on `{device}`"
        )

    # -----------------------------------------------------------------------
    # Image Upload & Inference
    # -----------------------------------------------------------------------
    uploaded_file = st.file_uploader(
        "Upload a Chest X-Ray Image (JPG, JPEG, PNG)",
        type=["jpg", "jpeg", "png"],
    )

    if uploaded_file is None:
        st.info("👆 Please upload a chest X-ray image above to run classification and Grad-CAM.")
        return

    original_image = Image.open(uploaded_file).convert("RGB")

    with st.spinner("Analyzing chest X-ray and computing Grad-CAM heatmap..."):
        pred_idx, probs, overlay_rgb, heatmap_rgb = predict_and_explain(
            image=original_image,
            model=model,
            device=device,
            alpha=alpha,
            target_class=selected_target_class,
        )

    pred_label = PREDICTION_LABELS[pred_idx]
    confidence = float(probs[pred_idx])
    explained_idx = pred_idx if selected_target_class is None else selected_target_class
    explained_name = CLASS_NAMES[explained_idx]

    # -----------------------------------------------------------------------
    # Display 1: Prediction & Confidence Score
    # -----------------------------------------------------------------------
    st.subheader("📊 Diagnostic Prediction")
    if pred_idx == 1:
        st.error(f"**Prediction:** {pred_label}  |  **Confidence:** {confidence:.2%}")
    else:
        st.success(f"**Prediction:** {pred_label}  |  **Confidence:** {confidence:.2%}")

    m_col1, m_col2 = st.columns(2)
    with m_col1:
        st.metric(label="Normal Probability", value=f"{probs[0]:.2%}")
        st.progress(float(probs[0]))
    with m_col2:
        st.metric(label="Pneumonia Probability", value=f"{probs[1]:.2%}")
        st.progress(float(probs[1]))

    st.divider()

    # -----------------------------------------------------------------------
    # Display 2 & 3: Original X-Ray & Custom Grad-CAM Side-by-Side
    # -----------------------------------------------------------------------
    st.subheader("🔍 Visual Explainability (Original X-Ray vs. Grad-CAM)")
    img_col1, img_col2 = st.columns(2)

    with img_col1:
        st.markdown("**Original Uploaded X-Ray**")
        st.image(
            original_image,
            caption=f"Uploaded Image ({original_image.width}×{original_image.height})",
            width="stretch",
        )

    with img_col2:
        st.markdown(f"**Grad-CAM Heatmap Overlay ({explained_name})**")
        st.image(
            overlay_rgb,
            caption=f"Grad-CAM Activation Overlay — Target: {explained_name}",
            width="stretch",
        )

    with st.expander("View Standalone Grad-CAM Heatmap & Interpretation Guide"):
        hm_col, guide_col = st.columns([1, 1.4])
        with hm_col:
            st.image(
                heatmap_rgb,
                caption="Raw Colorized Activation Map (COLORMAP_JET)",
                width="stretch",
            )
        with guide_col:
            st.markdown(
                """
                **How to Read the Grad-CAM Heatmap:**
                - **Red / Warm Regions:** Highest positive gradient importance — pixels and lung opacities that strongly pushed the model toward the target class.
                - **Yellow / Green Regions:** Moderate contribution to the classification score.
                - **Blue / Cool Regions:** Minimal influence on the model's decision.
                """
            )


if __name__ == "__main__":
    main()
