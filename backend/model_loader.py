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
        "available": True,
        "checkpoint": "efficientnet_b0_finetuning_best.pth",
        "architecture": "efficientnet_b0",
        "num_classes": 43,
        "image_size": 224
    },

    "resnet50": {
        "name": "ResNet50",
        "available": True,
        "checkpoint": "resnet50_finetuning_best.pth",
        "architecture": "resnet50",
        "num_classes": 43,
        "image_size": 224
    },

    "densenet121": {
        "name": "DenseNet121",
        "available": True,
        "checkpoint": "densenet121_finetuned_best.pth",
        "architecture": "densenet121",
        "num_classes": 43,
        "image_size": 224
    },

    "vgg16": {
        "name": "VGG16",
        "available": True,
        "checkpoint": "vgg16_finetuning_best.pth",
        "architecture": "vgg16",
        "num_classes": 43,
        "image_size": 224
    },
    "vgg16_int8": {
        "name": "VGG16 (INT8)",
        "available": True,
        "checkpoint": "vgg16_finetuned_int8.pth",
        "architecture": "vgg16",
        "num_classes": 43,
        "image_size": 224,
        "quantized": True
    },

    "custom_cnn": {
        "name": "Custom CNN",
        "available": True,
        "checkpoint": "custom_cnn_marwan_best.pth",
        "architecture": "custom_cnn",
        "num_classes": 43,
        "image_size": 224
    },

    "mlp": {
        "name": "MLP",
        "available": True,
        "checkpoint": "mlp_best.pth",
        "architecture": "mlp",
        "num_classes": 43,
        "image_size": 48
    },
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
class CustomTrafficSignCNN(nn.Module):
    def __init__(self, num_classes=43, dropout_rate=0.4):
        super().__init__()
        self.block1 = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.block2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.block3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Dropout2d(p=0.15)
        )
        self.block4 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Dropout2d(p=0.20)
        )
        self.gap = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout_rate),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)
        x = self.gap(x)
        x = self.classifier(x)
        return x
class MLP(nn.Module):
    def __init__(self, hidden=(512, 256), dropout=0.3, image_size=48, num_classes=43):
        super().__init__()
        layers, in_features = [nn.Flatten()], 3 * image_size * image_size
        for h in hidden:
            layers += [
                nn.Linear(in_features, h),
                nn.BatchNorm1d(h),
                nn.ReLU(),
                nn.Dropout(dropout)
            ]
            in_features = h
        layers.append(nn.Linear(in_features, num_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


def build_model(model_name, num_classes, **kwargs):

    if model_name == "mobilenetv2":
        model = models.mobilenet_v2(weights=None)
        in_features = model.classifier[1].in_features
        model.classifier[1] = nn.Linear(in_features, num_classes)
        return model

    if model_name == "densenet121":
        model = models.densenet121(weights=None)
        in_features = model.classifier.in_features
        model.classifier = nn.Linear(in_features, num_classes)
        return model

    if model_name == "efficientnet_b0":
        model = models.efficientnet_b0(weights=None)
        in_features = model.classifier[1].in_features
        model.classifier[1] = nn.Linear(in_features, num_classes)
        return model
    
    if model_name == "resnet50":
        model = models.resnet50(weights=None)
        in_features = model.fc.in_features
        model.fc = nn.Linear(in_features, num_classes)
        return model

    if model_name == "mlp":
        return MLP(
            hidden=kwargs.get("hidden", (512, 256)),
            dropout=kwargs.get("dropout", 0.3),
            image_size=kwargs.get("image_size", 48),
            num_classes=num_classes
        )
    if model_name == "custom_cnn":
        return CustomTrafficSignCNN(num_classes=num_classes, dropout_rate=0.4)
    if model_name == "vgg16":
        model = models.vgg16(weights=None)
        in_features = model.classifier[6].in_features
        model.classifier[6] = nn.Linear(in_features, num_classes)
        return model
    
    raise ValueError(f"Architecture not implemented: {model_name}")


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

    # Load trained weights first
    checkpoint = torch.load(
        checkpoint_path,
        map_location=DEVICE,
        weights_only=False
    )

    model_kwargs = {}
    if isinstance(checkpoint, dict):
        if "config" in checkpoint and config["architecture"] == "mlp":
            model_kwargs["hidden"] = tuple(checkpoint["config"].get("hidden", (512, 256)))
            model_kwargs["dropout"] = checkpoint["config"].get("dropout", 0.3)
            model_kwargs["image_size"] = config["image_size"]
        if "model_state_dict" in checkpoint:
            checkpoint = checkpoint["model_state_dict"]
# Build architecture
    model = build_model(
        config["architecture"],
        config["num_classes"],
        **model_kwargs
    )

    is_quantized = config.get("quantized", False)

    # If the checkpoint is saved as INT8, convert the architecture before load_state_dict
    if is_quantized:
        model = torch.ao.quantization.quantize_dynamic(
            model,
            {nn.Linear},
            dtype=torch.qint8
        )

    model.load_state_dict(checkpoint)

    # Evaluation mode (INT8 model always stays on CPU)
    if not is_quantized:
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

    run_device = "cpu" if is_quantized else DEVICE
    print(
        f"{config['name']} loaded successfully on {run_device}"
    )

    return MODEL_CACHE[model_name]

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
        weights_only=False
    )
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        checkpoint = checkpoint["model_state_dict"]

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