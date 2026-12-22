# Traffic Sign Recognition

A Deep Learning project for multi-class traffic sign classification using the **German Traffic Sign Recognition Benchmark (GTSRB)** dataset. The project explores baseline neural networks, custom CNN architectures, pretrained models using PyTorch and Transfer Learning, Post-Training Dynamic Quantization, and full local deployment.

## Project Overview

The main objective is to develop, evaluate, optimize, and deploy multiple deep learning models capable of recognizing traffic signs across **43 classes**.

The project covers:
- Dataset exploration and preprocessing.
- Image processing using OpenCV.
- Baseline model development (MLP).
- Custom CNN development from scratch.
- Transfer Learning using pretrained architectures (Feature Extraction & Fine-Tuning).
- Post-Training Dynamic Quantization (`INT8`) for VGG16.
- Model evaluation and comparison.
- Explainability using Grad-CAM.
- Error analysis.
- Full model deployment through a FastAPI REST API and Gradio web interface.

## Models

### Baseline Models
- Multi-Layer Perceptron (MLP)
- Custom Convolutional Neural Network (CNN)

### Transfer Learning Models
- MobileNetV2
- EfficientNet-B0
- ResNet50
- DenseNet121
- VGG16
- VGG16 (INT8 Dynamic Quantization)

## GTSRB Vision Model Comparison

Evaluated on the same **12,630** test images across **43** traffic sign classes. All accuracy and F1 metrics are shown as percentages.

### 1. Model Comparison Table

Grouped by model family and training strategy.

| Model | Strategy | Val Acc | Test Acc | Macro Prec | Macro Rec | Macro F1 | Total Params | Trainable Params | Size (MB) | Train Time (min) | Latency (ms/img) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| MLP | From Scratch (`48x48`) | 98.07% | 89.43% | 88.70% | 85.85% | 86.66% | 7.63M | 7.63M | 29.12 | 26.63 | 0.71 |
| CNN | From Scratch | 98.70% | 93.86% | 93.00% | 90.61% | 91.32% | **465.7K** | 465.7K | **5.36** | 59.72 | **0.66** |
| MobileNetV2 | Feature Extraction | 77.89% | 67.70% | 63.37% | 57.31% | 58.51% | 2.28M | 55.1K | 8.94 | 27.00 | 0.96 |
| MobileNetV2 | Fine-Tuning | 96.01% | 89.00% | 85.83% | 83.96% | 84.28% | 2.28M | 1.74M | 8.93 | 26.00 | 0.91 |
| DenseNet121 | Feature Extraction | 89.31% | 77.88% | 74.42% | 71.41% | 71.44% | 7.00M | **44.1K** | 27.29 | 30.40 | 3.15 |
| DenseNet121 | Fine-Tuning | 99.34% | 92.49% | 90.39% | 88.20% | 88.71% | 7.00M | 2.20M | 27.29 | 30.90 | 3.64 |
| EfficientNet-B0 | Feature Extraction | 93.45% | 78.80% | 72.02% | 69.47% | 69.89% | 4.06M | 55.1K | 15.80 | **22.64** | 2.40 |
| EfficientNet-B0 | Fine-Tuning | **99.77%** | 94.32% | 92.56% | 90.77% | 91.16% | 4.06M | 3.21M | 15.79 | 23.71 | 2.37 |
| ResNet50 | Feature Extraction | 86.07% | 73.48% | 67.51% | 63.27% | 64.23% | 23.60M | 88.1K | 90.30 | 31.37 | 3.53 |
| ResNet50 | Fine-Tuning | 99.67% | 95.42% | 93.61% | 92.86% | 92.85% | 23.60M | 15.05M | 90.30 | 32.58 | 3.55 |
| VGG16 | Feature Extraction | 98.24% | 90.80% | 89.73% | 88.81% | 88.81% | 134.44M | 119.72M | 512.85 | 35.11 | 5.14 |
| VGG16 | Fine-Tuning | 99.64% | 95.70% | **95.36%** | 94.39% | **94.72%** | 134.44M | 126.80M | 512.85 | 37.25 | 5.10 |
| **VGG16 (INT8)** | Post-Training Dynamic Quantization (INT8, Linear) | 99.64% | **95.72%** | 95.35% | **94.40%** | **94.72%** | 134.44M | 0 (PTQ) | 170.35 | 0.00 (No retrain) | 248.91* |

*\*PyTorch `qint8` dynamic quantization runs on **CPU**, so VGG16 (INT8) latency was measured on CPU (unlike the GPU `Tesla T4` latencies reported for the FP32 models).*

---

### 2. Winner Selection & Key Takeaways

- **Best Overall Accuracy — VGG16 (INT8) & VGG16 (Fine-Tuning):** **VGG16 (INT8)** leads with **95.72% Test Accuracy**, **94.40% Macro Recall**, and **94.72% Macro F1** (`+0.02%` over FP32 VGG16 Fine-Tuning at **95.70%**), while **cutting model disk size by 66.8%** (`512.85 MB → 170.35 MB`).
- **Best Validation Accuracy & Fastest Pretrained Training — EfficientNet-B0 (Fine-Tuning):** Achieves the highest validation accuracy at **99.77%** and **94.32% Test Accuracy** with only **4.06M** parameters, **15.79 MB** disk size, and **23.71 min** training time.
- **Strong High-Capacity Backbone — ResNet50 (Fine-Tuning):** Reaches **95.42% Test Accuracy** and **92.85% Macro F1** with **23.60M** parameters and `3.55 ms/img` GPU latency.
- **Most Compact & Fastest Inference — Custom CNN (From Scratch):** With only **465.7K** parameters (**5.36 MB**), it achieves the lowest latency (**0.66 ms/img**) and an impressive **93.86% Test Accuracy** without any pretrained weights.
- **Best Lightweight Pretrained / Edge Option — MobileNetV2 (Fine-Tuning):** Uses **2.28M** parameters and **8.93 MB** disk space at **0.91 ms/img** latency, reaching **89.00% Test Accuracy**.
- **Best Balanced Dense Architecture — DenseNet121 (Fine-Tuning):** Achieves **92.49% Test Accuracy** and **88.71% Macro F1** with **7.00M** parameters (`27.29 MB`).
- **Fine-Tuning vs. Feature Extraction Gains:** Unfreezing backbone layers improved Test Accuracy across every pretrained architecture:
  - **ResNet50:** `+21.94%` (`73.48% → 95.42%`)
  - **MobileNetV2:** `+21.30%` (`67.70% → 89.00%`)
  - **EfficientNet-B0:** `+15.52%` (`78.80% → 94.32%`)
  - **DenseNet121:** `+14.61%` (`77.88% → 92.49%`)
  - **VGG16:** `+4.90%` (`90.80% → 95.70%`)

## Tech Stack

**Deep Learning & Optimization**
- Python
- PyTorch (`torch.ao.quantization` for INT8 Dynamic Quantization)
- Torchvision
- Scikit-learn

**Data Processing and Visualization**
- NumPy
- Pandas
- Matplotlib
- Seaborn
- OpenCV

**Deployment**
- FastAPI
- Uvicorn
- Gradio
- Pillow
- Requests

**Development Tools**
- Google Colab
- Jupyter Notebook
- VS Code
- Git and GitHub

## Repository Structure

```text
Traffic-Sign-Recognition/
├── backend/
│   ├── __init__.py
│   ├── main.py
│   ├── predict.py
│   └── model_loader.py
│
├── frontend/
│   └── app.py
│
├── models/
│   ├── Quantized/
│   │   ├── quantize_vgg16.py
│   │   └── eval_vgg16_int8.py
│   └── class_names.json
│
├── src/
│   └── data_pipeline.py
│
├── data/
├── notebooks/
├── results/
├── docs/
├── requirements.txt
├── .gitignore
└── README.md
```

## Dataset

The project uses the **German Traffic Sign Recognition Benchmark (GTSRB)** dataset, containing **43** traffic sign categories:
- **Train:** 31,367 images
- **Validation:** 7,842 images
- **Test:** 12,630 images

The dataset is hosted externally on Google Drive and is not stored in this repository.

See `data/README.md` for dataset organization and setup instructions.

## Getting Started

### 1. Clone the Repository

```bash
git clone [https://github.com/M-H26/Traffic-Sign-Recognition.git](https://github.com/M-H26/Traffic-Sign-Recognition.git)
cd Traffic-Sign-Recognition
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Prepare the Model Files

Place the trained model checkpoints and `class_names.json` inside the `models/` directory:

```text
models/
├── class_names.json
├── best_mobilenetv2_finetuning.pth
├── densenet121_finetuned_best.pth
├── efficientnet_b0_finetuning_best.pth
├── resnet50_finetuning_best.pth
├── vgg16_finetuning_best.pth
├── vgg16_finetuned_int8.pth
├── custom_cnn_best.pth
└── mlp_best.pth
```

### 4. Run the Backend

From the project root:

```bash
python -m uvicorn backend.main:app --reload
```

The API will be available at: `http://127.0.0.1:8000`

Interactive API documentation: `http://127.0.0.1:8000/docs`

### 5. Run the Frontend

Open another terminal from the project root:

```bash
python frontend/app.py
```

Gradio will provide a local URL, usually: `http://127.0.0.1:7860`

Upload a traffic sign image, select any of the deployed models from the dropdown, and view the top-3 predictions with confidence scores.

## Deployment

The project includes a complete local client-server deployment pipeline:

- **FastAPI Backend (`backend/main.py`):** Provides `/health`, `/models`, and `/predict` REST endpoints with image validation and error handling.
- **Model Registry & Caching (`backend/model_loader.py`):** Supports dynamic loading, per-model preprocessing (`224x224` for CNNs/pretrained models, `48x48` for MLP), in-memory caching, and `INT8` quantized model loading on CPU.
- **Inference Engine (`backend/predict.py`):** Runs forward inference and returns the top-3 predicted classes and confidence percentages.
- **Gradio Frontend (`frontend/app.py`):** Interactive web interface allowing users to upload images and compare all deployed models live.

## Experiments and Evaluation

All models were evaluated and compared using:
- Accuracy (Validation & Test)
- Macro Precision, Macro Recall, and Macro F1-score
- Confusion Matrix
- Training and Validation Curves
- Model Size (MB) & Parameter Count
- Inference Latency (ms/image)
- Explainability (Grad-CAM) and Error Analysis
- Post-Training Dynamic Quantization (`FP32` vs. `INT8` size, accuracy, and CPU latency)

## Team Members & Roles

| Member | Role | Responsibilities |
|---|---|---|
| Mohamed Hany | Data Preprocessing, Deep Learning, Backend & Deployment Developer | Data Cleaning, Preprocessing, OpenCV (CLAHE), Shared Data Loaders, MobileNetV2 Feature Extraction & Fine-Tuning, Grad-CAM, VGG16 INT8 Post-Training Dynamic Quantization**, **FastAPI Backend & Gradio Deployment (All Models) |
| Marwan Alaa | Custom CNN Developer | Custom CNN Architecture, Model Training, Evaluation & Error Analysis |
| Mahmoud Gad | Deep Learning Models Developer | EfficientNet-B0 & VGG16 Feature Extraction, Fine-Tuning & Evaluation |
| Ahmed Wael | Deep Learning Models Developer | ResNet50 Feature Extraction & Fine-Tuning, MLP Baseline Development |
| Ammar Mohamed | Data Analysis & Deep Learning Developer | Exploratory Data Analysis (EDA), Dataset Visualization, Class Distribution Analysis, DenseNet121 Feature Extraction & Fine-Tuning |

### Shared Responsibilities

All team members contributed to:
- Model Evaluation and Comparison.
- Results Documentation.
- GitHub Version Control and Contributions.
- Final Project Presentation.

## Project Status

**Finished** — All models (including **VGG16 INT8**) trained, evaluated, and deployed to the backend and web interface.

## Author

**Mohamed Hany Hamouda**

Computer Science – Data Science

GitHub: [M-H26](https://github.com/M-H26)

LinkedIn: [Mohamed Hany](https://www.linkedin.com/in/mohamed-hamouda06/)