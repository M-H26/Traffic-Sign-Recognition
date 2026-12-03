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

*Model development and evaluation are currently in progress.*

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