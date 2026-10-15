<div align="center">

# 🩺 Melanoma Detection with Swin Transformer

**Explainable deep learning for classifying skin lesions as benign or malignant**

Undergraduate thesis project · **Nawsheen Salsabeel** · East Delta University

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-app-FF4B4B?logo=streamlit&logoColor=white)
![Accuracy](https://img.shields.io/badge/Test%20accuracy-93.10%25-1E6FD9)
![ROC-AUC](https://img.shields.io/badge/ROC--AUC-0.9819-14A3A3)

<img src="docs/app_malignant.png" alt="Streamlit app showing a malignant-risk prediction with Grad-CAM heatmap" width="900">

</div>

> [!WARNING]
> **Research prototype, not a medical diagnosis. Consult a dermatologist.**

---

## ✨ Overview

Melanoma is the deadliest form of skin cancer, but it is highly treatable when caught early. This project fine-tunes a **Swin Transformer Small**, a hierarchical vision transformer that uses shifted attention windows, to classify dermoscopic images of skin lesions. A **Streamlit** web app runs the trained model on CPU and explains each prediction with a **Grad-CAM** heatmap.

**Features**

- 🔬 **Binary classification**: benign vs. malignant, with softmax confidence
- 🔥 **Grad-CAM explanations**: shows which regions of the lesion drove the prediction
- 🎨 **Clinical-style interface**: color-coded result card (red = malignant risk, green = likely benign)
- 💻 **Runs on CPU**: no GPU needed for inference

## 📊 Results

Evaluated on the dataset's separate test set of **1,000 images** (500 benign / 500 malignant):

| Metric | Value |
|---|---|
| **Accuracy** | **93.10 %** |
| **ROC-AUC** | **0.9819** |
| Validation accuracy | 95.20 % |

| Class | Precision | Recall | F1-score |
|---|---|---|---|
| Benign | 0.9152 | 0.9500 | 0.9323 |
| Malignant | 0.9480 | 0.9120 | 0.9297 |

### Grad-CAM examples

Top row: input images. Bottom row: Grad-CAM overlays, where warmer colors mark regions with more influence on the prediction.

<p align="center"><img src="docs/gradcam_examples.png" alt="Grad-CAM examples on benign and malignant lesions" width="850"></p>

<table>
<tr>
<td align="center"><b>Likely benign</b></td>
<td align="center"><b>Malignant risk</b></td>
</tr>
<tr>
<td><img src="docs/app_benign.png" alt="Benign prediction in the app"></td>
<td><img src="docs/app_malignant.png" alt="Malignant prediction in the app"></td>
</tr>
</table>

## 🧠 Method

| | |
|---|---|
| **Backbone** | `torchvision.models.swin_s` pretrained on ImageNet-1K |
| **Head** | Classification layer replaced with `Linear(768 → 2)` |
| **Classes** | `0 = benign`, `1 = malignant` |
| **Input** | RGB, resized to 224 × 224, ImageNet normalization |
| **Optimizer** | AdamW (lr 3e-5, weight decay 1e-4), batch size 32 |
| **Augmentation** | Random horizontal and vertical flips, ±15° rotation |
| **Regularization** | Early stopping on validation loss (patience 5; best epoch 6) |
| **Explainability** | Grad-CAM on the final Swin stage after layer norm |

**Dataset:** a balanced 5,000 benign / 5,000 malignant subset of the Kaggle [Melanoma Skin Cancer Dataset of 10000 Images](https://www.kaggle.com/datasets/hasnainjaved/melanoma-skin-cancer-dataset-of-10000-images), split 80 / 20 into training and validation sets.

The full training pipeline is in [`swim-small.ipynb`](swim-small.ipynb).

## 🚀 Getting started

### 1. Clone and install

```bash
git clone https://github.com/Nawsheen22/melanoma-detection-swin.git
cd melanoma-detection-swin

python -m venv venv
# Windows
venv\Scripts\activate
# macOS / Linux
source venv/bin/activate

pip install -r requirements.txt
```

`requirements.txt` installs CPU-only PyTorch wheels, so you don't need CUDA.

### 2. Download the trained weights

The weights file (~190 MB) is too large for the repository. Download **[`swin_s_melanoma.pth`](https://github.com/Nawsheen22/melanoma-detection-swin/releases/download/v1.0/swin_s_melanoma.pth)** from the [Releases page](https://github.com/Nawsheen22/melanoma-detection-swin/releases) and save it in the project root, next to `app.py`.

### 3. Run the app

```bash
streamlit run app.py
```

Open <http://localhost:8501>, go to the **Analyze** tab and upload a JPG or PNG image.

### 4. (Optional) Test on the sample images

```bash
python test_predictions.py
```

This prints the true label (taken from the filename), the predicted label and the confidence for each image in `test_images/test_images/`.

## 📁 Project structure

```
melanoma-detection-swin/
├── app.py                  # Streamlit web app
├── model_utils.py          # Model, preprocessing, prediction, Grad-CAM
├── test_predictions.py     # Batch test on the sample images
├── swim-small.ipynb        # Training & evaluation notebook
├── requirements.txt
├── .streamlit/config.toml  # Light theme and brand colors
├── test_images/            # Sample images (true label in filename)
└── docs/                   # Screenshots and figures for this README
```

## ⚠️ Limitations

- Trained and evaluated on a single public dataset, so performance may drop on images from other devices, lighting conditions or skin tones.
- Not clinically validated. Confidence scores are model outputs, not calibrated clinical risk.
- Intended for research and education only. It must not replace examination by a qualified dermatologist.

## 🙏 Acknowledgements

- Dataset: [Melanoma Skin Cancer Dataset of 10000 Images](https://www.kaggle.com/datasets/hasnainjaved/melanoma-skin-cancer-dataset-of-10000-images) on Kaggle
- Model: Liu et al., *Swin Transformer: Hierarchical Vision Transformer using Shifted Windows* (ICCV 2021)
- Explainability: Selvaraju et al., *Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization* (ICCV 2017)

---

<div align="center">

Made by <b>Nawsheen Salsabeel</b> · East Delta University

</div>
