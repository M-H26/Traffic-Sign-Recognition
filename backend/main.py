
from contextlib import asynccontextmanager
from io import BytesIO

from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError

from backend.predict import predict_image


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Model is loaded once when predict.py is imported
    app.state.model_ready = True
    yield


app = FastAPI(
    title="Traffic Sign Recognition API",
    description="Traffic sign classification using MobileNetV2",
    version="1.0.0",
    lifespan=lifespan
)


@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "model": "MobileNetV2 Fine-Tuning",
        "ready": app.state.model_ready
    }


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    try:
        image_bytes = await file.read()

        if not image_bytes:
            raise HTTPException(
                status_code=400,
                detail="Uploaded file is empty."
            )

        image = Image.open(BytesIO(image_bytes))
        image.verify()

        image = Image.open(BytesIO(image_bytes)).convert("RGB")

        predictions = predict_image(image)

        return {
            "filename": file.filename,
            "predictions": predictions
        }

    except HTTPException:
        raise

    except (UnidentifiedImageError, OSError):
        raise HTTPException(
            status_code=400,
            detail="Invalid image file."
        )
