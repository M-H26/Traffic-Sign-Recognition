
import torch
import torch.nn.functional as F
from PIL import Image

from backend.model_loader import (
    DEVICE,
    get_model
)


def predict_image(
    image: Image.Image,
    model_name: str = "mobilenetv2"
):

    # Get selected model
    model, class_names, inference_transform = get_model(
        model_name
    )

    # Convert image to RGB
    image = image.convert("RGB")

    # Apply model-specific preprocessing
    image_tensor = inference_transform(image)

    # Add batch dimension
    image_tensor = image_tensor.unsqueeze(0).to(DEVICE)

    # Model inference
    with torch.no_grad():

        outputs = model(image_tensor)

        probabilities = F.softmax(outputs, dim=1)

        top_probs, top_indices = torch.topk(
            probabilities,
            k=3,
            dim=1
        )

    # Prepare results
    predictions = []

    for probability, class_id in zip(
        top_probs[0].tolist(),
        top_indices[0].tolist()
    ):

        predictions.append({
            "class_id": class_id,
            "sign_name": class_names[str(class_id)],
            "confidence": round(probability * 100, 2)
        })

    return predictions
