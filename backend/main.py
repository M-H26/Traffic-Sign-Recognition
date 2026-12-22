
from io import BytesIO

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError

from backend.predict import predict_image
from backend.model_loader import (
    MODEL_REGISTRY,
    get_available_models
)


app = FastAPI(
    title="Traffic Sign Recognition API",
    description="Traffic Sign Recognition using Deep Learning",
    version="2.0.0"
)


# =====================================
# Health Check
# =====================================

@app.get("/health")
def health_check():

    return {
        "status": "healthy",
        "available_models": get_available_models(),
        "ready": True
    }


# =====================================
# Available Models
# =====================================

@app.get("/models")
def list_models():

    return {
        "models": [
            {
                "id": model_id,
                "name": config["name"],
                "available": config["available"]
            }
            for model_id, config in MODEL_REGISTRY.items()
        ]
    }


# =====================================
# Prediction
# =====================================

@app.post("/predict")
async def predict(
    file: UploadFile = File(...),
    model_name: str = Form("mobilenetv2")
):

    try:

        # Validate selected model
        if model_name not in MODEL_REGISTRY:
            raise HTTPException(
                status_code=404,
                detail=f"Unknown model: {model_name}"
            )

        if not MODEL_REGISTRY[model_name]["available"]:
            raise HTTPException(
                status_code=503,
                detail=f"{MODEL_REGISTRY[model_name]['name']} is not available yet."
            )

        # Read uploaded image
        image_bytes = await file.read()

        if not image_bytes:
            raise HTTPException(
                status_code=400,
                detail="Uploaded file is empty."
            )

        # Validate image
        image = Image.open(BytesIO(image_bytes))
        image.verify()

        image = Image.open(
            BytesIO(image_bytes)
        ).convert("RGB")

        # Run prediction
        predictions = predict_image(
            image,
            model_name
        )

        return {
            "filename": file.filename,
            "model": MODEL_REGISTRY[model_name]["name"],
            "predictions": predictions
        }

    except HTTPException:
        raise
    except HTTPException:
        raise

    except FileNotFoundError as error:
        raise HTTPException(
            status_code=500,
            detail=str(error)
        )

    except (UnidentifiedImageError, OSError):
        raise HTTPException(
            status_code=400,
            detail="Invalid image file."
        )
    except (UnidentifiedImageError, OSError):
        raise HTTPException(
            status_code=400,
            detail="Invalid image file."
        )
