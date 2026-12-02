import json
from pathlib import Path

import torch
import torch.nn as nn
from torchvision import models, transforms


# =====================================
# Project Paths
# =====================================

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"

CLASS_NAMES_PATH = MODELS_DIR / "class_names.json"


# =====================================
# Device Configuration
# =====================================

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# =====================================
# Model Registry
# =====================================

MODEL_REGISTRY = {
    "mobilenetv2": {
        "name": "MobileNetV2",
        "available": True,
        "checkpoint": "best_mobilenetv2_finetuning.pth",
        "architecture": "mobilenetv2",
        "num_classes": 43,
        "image_size": 224
    },

    "efficientnet_b0": {
        "name": "EfficientNet-B0",
        "available": False
    },

    "resnet50": {
        "name": "ResNet50",
        "available": False
    },

    "densenet121": {
        "name": "DenseNet121",
        "available": False
    },

    "vgg16": {
        "name": "VGG16",
        "available": False
    },

    "custom_cnn": {
        "name": "Custom CNN",
        "available": False
    },

    "mlp": {
        "name": "MLP",
        "available": False
    }
}


# =====================================
# Inference Transform
# =====================================

def get_transform(image_size=224):

    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])


# =====================================
# Model Cache
# =====================================

MODEL_CACHE = {}


# =====================================
# Architecture Builder
# =====================================

def build_model(model_name, num_classes):

    if model_name == "mobilenetv2":

        model = models.mobilenet_v2(weights=None)

        in_features = model.classifier[1].in_features

        model.classifier[1] = nn.Linear(
            in_features,
            num_classes
        )

        return model

    raise ValueError(
        f"Architecture not implemented: {model_name}"
    )


# =====================================
# Load Selected Model
# =====================================

def load_model(model_name):

    if model_name not in MODEL_REGISTRY:
        raise ValueError(
            f"Unknown model: {model_name}"
        )

    config = MODEL_REGISTRY[model_name]

    if not config["available"]:
        raise RuntimeError(
            f"{config['name']} is not available yet."
        )

    # Return cached model if already loaded
    if model_name in MODEL_CACHE:
        return MODEL_CACHE[model_name]

    checkpoint_path = MODELS_DIR / config["checkpoint"]

    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Model checkpoint not found: {checkpoint_path}"
        )

    if not CLASS_NAMES_PATH.exists():
        raise FileNotFoundError(
            f"Class names not found: {CLASS_NAMES_PATH}"
        )

    # Load class names
    with open(
        CLASS_NAMES_PATH,
        "r",
        encoding="utf-8"
    ) as file:

        class_names = json.load(file)

    if len(class_names) != config["num_classes"]:
        raise ValueError(
            f"Expected {config['num_classes']} classes."
        )

    # Build architecture
    model = build_model(
        config["architecture"],
        config["num_classes"]
    )

    # Load trained weights
    checkpoint = torch.load(
        checkpoint_path,
        map_location=DEVICE,
        weights_only=True
    )

    model.load_state_dict(checkpoint)

    # Evaluation mode
    model = model.to(DEVICE)
    model.eval()

    # Prepare preprocessing
    inference_transform = get_transform(
        config["image_size"]
    )

    # Store in cache
    MODEL_CACHE[model_name] = (
        model,
        class_names,
        inference_transform
    )

    print(
        f"{config['name']} loaded successfully on {DEVICE}"
    )

    return MODEL_CACHE[model_name]


# =====================================
# Get Selected Model
# =====================================

def get_model(model_name="mobilenetv2"):

    return load_model(model_name)


# =====================================
# Get Available Models
# =====================================

def get_available_models():

    return {
        key: config["name"]
        for key, config in MODEL_REGISTRY.items()
        if config["available"]
    }