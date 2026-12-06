# Explainable Chest X-Ray Classifier with Grad-CAM

An MCA mini-project that classifies chest X-ray images into **Normal** vs. **Pneumonia** using Transfer Learning (**ResNet18** on **PneumoniaMNIST**) and provides visual explainability via a **custom Grad-CAM** implementation served through a **Streamlit** web interface.

---

## Project Structure

```text
explainable-chest-xray-gradcam/
├── src/
│   ├── __init__.py       # Package initializer
│   ├── config.py         # Paths, hyperparameters, normalization constants
│   ├── dataset.py        # MedMNIST PneumoniaMNIST auto-loader & 224x224 3-ch transforms
│   ├── model.py          # Pre-trained ResNet18 binary classifier & checkpoint helpers
│   └── gradcam.py        # Custom Grad-CAM with PyTorch hooks + OpenCV overlay
├── train.py              # Phase 1: Training, validation, Scikit-Learn report & plots
├── app.py                # Phase 3: Streamlit Web UI for X-ray upload & Grad-CAM display
├── requirements.txt      # Phase 4: Python dependencies
└── README.md             # Setup & execution guide
```

---

## Step-by-Step Setup & Execution Guide

### 1. Create and Activate a Virtual Environment (Recommended)

**Windows (PowerShell):**
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

**macOS / Linux:**
```bash
python3 -m venv venv
source venv/bin/activate
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Run the Training Pipeline (Phase 1)

`train.py` automatically downloads `PneumoniaMNIST` via `medmnist` into `data/` (no Kaggle API or manual downloads required), trains ResNet18, saves the best checkpoint to `models/best_resnet18_pneumonia.pth`, prints the Scikit-Learn classification report, and saves training curves & confusion matrix plots in `results/`.

```bash
python train.py
```

Optional flags:
```bash
python train.py --epochs 10 --batch-size 32 --lr 0.0001
```

### 4. Verify Saved Model Weights & Artifacts

After training completes, confirm these generated files exist:
- `models/best_resnet18_pneumonia.pth` (saved PyTorch checkpoint)
- `results/training_curves.png` (train/val loss and accuracy plots)
- `results/confusion_matrix.png` (test set confusion matrix)

### 5. Launch the Streamlit Web App (Phase 3)

```bash
streamlit run app.py
```

Open the local URL printed in your terminal (typically `http://localhost:8501`), upload a chest X-ray image (`.jpg`, `.jpeg`, or `.png`), and inspect the predicted class, confidence scores, and side-by-side Grad-CAM heatmap.
