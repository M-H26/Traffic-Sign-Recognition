# Traffic Sign Recognition

A Deep Learning project for multi-class traffic sign classification using the **German Traffic Sign Recognition Benchmark (GTSRB)** dataset. The project explores baseline neural networks, custom CNN architectures, and pretrained models using PyTorch and Transfer Learning.

## Project Overview

The main objective is to develop and evaluate multiple deep learning models capable of recognizing traffic signs across **43 classes**.

The project covers:
- Dataset exploration and preprocessing.
- Image processing using OpenCV.
- Baseline model development.
- Custom CNN development.
- Transfer Learning using pretrained architectures.
- Feature Extraction and Fine-Tuning.
- Model evaluation and comparison.
- Explainability using Grad-CAM.
- Error analysis.
- Model deployment through a REST API and web interface.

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
# GTSRB Vision Model Comparison

Evaluated on the same **12,630** test images across **43** traffic sign classes. All accuracy and F1 metrics are shown as percentages.

## 1. Model Comparison Table

Sorted by **Test Accuracy** descending.

| Model | Strategy | Val Acc | Test Acc | Macro Prec | Macro Rec | Macro F1 | Total Params | Trainable Params | Size (MB) | Train Time (min) | Latency (ms/img) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **ResNet50** | Fine-Tuning | **99.67%** | **95.42%** | **93.61%** | **92.86%** | **92.85%** | 23.60M | 15.05M | 90.3 | 32.58 | 3.55 |
| DenseNet121 | Fine-Tuning | 99.34% | 92.49% | 90.39% | 88.20% | 88.71% | 7.00M | 2.20M | 27.29 | 30.90 | 3.64 |
| MLP | From Scratch (`48x48`) | 98.07% | 89.43% | 88.70% | 85.85% | 86.66% | 7.63M | 7.63M | 29.12 | 26.63 | **0.71** |
| **MobileNetV2** | Fine-Tuning | 96.01% | 89.00% | 85.83% | 83.96% | 84.28% | **2.28M** | 1.74M | **8.93** | 26 | 0.91 |
| DenseNet121 | Feature Extraction | 89.31% | 77.88% | 74.42% | 71.41% | 71.44% | 7.00M | **44.1K** | 27.29 | 30.40 | 3.15 |
| ResNet50 | Feature Extraction | 86.07% | 73.48% | 67.51% | 63.27% | 64.23% | 23.60M | 88.1K | 90.3 | 31.37 | 3.53 |
| MobileNetV2 | Feature Extraction | 77.89% | 67.70% | 63.37% | 57.31% | 58.51% | **2.28M** | 55.1K | **8.94** | 27 | 0.96 |

> **Notes:** `—` indicates the metric was not recorded in the source file. All CNNs were evaluated on `224x224` images (batch size `32`–`64`), while the MLP used `48x48` inputs (batch size `32`). Hardware was NVIDIA Tesla T4.

---

## 2. Winner Selection & Key Takeaways

* **Best Overall Performance — ResNet50 (Fine-Tuning):** Leads every classification metric by a clear margin, reaching **95.42% Test Accuracy** and **92.85% Macro F1** (`+2.93%` accuracy and `+4.14%` Macro F1 over DenseNet121 Fine-Tuning). Its trade-off is higher capacity (`23.60M` parameters) and moderate latency (`3.55 ms/img`).
* **Best Balanced CNN — DenseNet121 (Fine-Tuning):** Achieves **92.49% Test Accuracy** and **88.71% Macro F1** with **70% fewer parameters** than ResNet50 (`7.00M` vs. `23.60M`) and a compact `27.29 MB` checkpoint.
* **Best Lightweight / Edge Option — MobileNetV2 (Fine-Tuning):** Uses only **`2.28M` parameters** and **`8.93 MB`** disk space with **`0.91 ms/img`** latency (`1,095 img/s`), while still achieving **89.00% Test Accuracy**.
* **Fastest Inference — MLP (From Scratch):** Delivers the lowest latency at **`0.71 ms/img`** and slightly edges out MobileNetV2 Fine-Tuning on Test Accuracy (**89.43%** vs. **89.00%**), though it has a larger checkpoint (`29.12 MB`) and uses smaller `48x48` inputs.
* **Fine-Tuning vs. Feature Extraction:** Unfreezing backbone layers gave massive gains across every pretrained CNN — **+21.94%** on ResNet50, **+21.30%** on MobileNetV2, and **+14.61%** on DenseNet121.

## Tech Stack

**Deep Learning**
- Python
- PyTorch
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
│   └── class_names.json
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

The project uses the **German Traffic Sign Recognition Benchmark (GTSRB)** dataset, containing 43 traffic sign categories.

The dataset is hosted externally on Google Drive and is not stored in this repository.

**Dataset Link:** [Add Google Drive link]

See `data/README.md` for dataset organization and setup instructions.

## Getting Started

### 1. Clone the Repository

```bash
git clone https://github.com/M-H26/Traffic-Sign-Recognition.git
cd Traffic-Sign-Recognition
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Prepare the Model Files

Place the trained MobileNetV2 Fine-Tuning checkpoint and class mapping file inside the `models/` directory:

```text
models/
├── best_mobilenetv2_finetuning.pth
└── class_names.json
```


### 4. Run the Backend

From the project root:

```bash
python -m uvicorn backend.main:app --reload
```

The API will be available at:

`http://127.0.0.1:8000`

API documentation:

`http://127.0.0.1:8000/docs`

### 5. Run the Frontend

Open another terminal from the project root:

```bash
python frontend/app.py
```

Gradio will provide a local URL, usually:

`http://127.0.0.1:7860`

Upload a traffic sign image to receive the model's top-3 predictions and confidence scores.

## Deployment

The project includes a local deployment pipeline:

- **FastAPI Backend:** Provides image prediction and health-check endpoints.
- **Uvicorn:** Runs the API server.
- **Gradio Frontend:** Provides an interactive interface for image uploads.
- **MobileNetV2:** Currently integrated as the deployed model.

Additional model selection support will be integrated after the remaining models are completed.

## Experiments and Evaluation

The models will be evaluated and compared using:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix
- Training and Validation Performance
- Model Size
- Number of Parameters
- Inference Speed

Explainability and error analysis will also be used to understand model predictions and classification mistakes.


## Team Members & Roles

| Member | Role | Responsibilities |
|---|---|---|
| Mohamed Hany | Data Preprocessing & Deep Learning Developer | Data Cleaning, Preprocessing, OpenCV (CLAHE), Data Loaders, MobileNetV2 Feature Extraction & Fine-Tuning, Grad-CAM |
| Marwan Alaa | Custom CNN Developer | Custom CNN Architecture, Model Training, Evaluation & Error Analysis |
| Mahmoud Gad | Deep Learning Models Developer | EfficientNet-B0 & VGG16 Feature Extraction, Fine-Tuning & Evaluation |
| Ahmed Wael | Deep Learning Models Developer | ResNet50 Feature Extraction & Fine-Tuning, MLP Baseline Development |
| Ammar Mohamed | Data Analysis & Deep Learning Developer | Exploratory Data Analysis (EDA), Dataset Visualization, Class Distribution Analysis, DenseNet121 Feature Extraction & Fine-Tuning |

### Shared Responsibilities

All team members contribute to:
- Model Evaluation and Comparison.
- Results Documentation.
- GitHub Version Control and Contributions.
- Final Project Presentation.

## Project Status

In Progress.

## Author

**Mohamed Hany Hamouda**

Computer Science – Data Science

GitHub: [M-H26](https://github.com/M-H26)

LinkedIn: [Mohamed Hany](https://www.linkedin.com/in/mohamed-hamouda06/)