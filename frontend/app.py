
import gradio as gr
import requests
from io import BytesIO


API_BASE_URL = "http://127.0.0.1:8000"
API_URL = f"{API_BASE_URL}/predict"
MODELS_URL = f"{API_BASE_URL}/models"


# =====================================
# Get Available Models
# =====================================

def get_available_models():

    try:
        response = requests.get(
            MODELS_URL,
            timeout=5
        )

        response.raise_for_status()

        models_data = response.json()["models"]

        available_models = [
            (model["name"], model["id"])
            for model in models_data
            if model["available"]
        ]

        return available_models if available_models else [
            ("MobileNetV2", "mobilenetv2")
        ]

    except requests.exceptions.RequestException:
        return [
            ("MobileNetV2", "mobilenetv2")
        ]


MODEL_CHOICES = get_available_models()


# =====================================
# Prediction Function
# =====================================

def predict_traffic_sign(image, model_name):

    if image is None:
        return "Please upload an image first."

    if not model_name:
        return "Please select a model."

    try:

        # Convert image to PNG bytes
        image = image.convert("RGB")

        image_buffer = BytesIO()
        image.save(image_buffer, format="PNG")
        image_buffer.seek(0)

        # Send image and selected model to FastAPI
        response = requests.post(
            API_URL,
            files={
                "file": (
                    "traffic_sign.png",
                    image_buffer.getvalue(),
                    "image/png"
                )
            },
            data={
                "model_name": model_name
            },
            timeout=60
        )

        response.raise_for_status()

        response_data = response.json()

        results = response_data["predictions"]
        selected_model = response_data["model"]

        output = (
            f"### Model: {selected_model}\n\n"
            "### Top 3 Predictions\n\n"
        )

        for index, prediction in enumerate(results, start=1):

            output += (
                f"**{index}. {prediction['sign_name']}**\n\n"
                f"Confidence: {prediction['confidence']}%\n\n"
            )

        return output

    except requests.exceptions.HTTPError as error:

        try:
            detail = error.response.json().get(
                "detail",
                str(error)
            )
            return f"API Error: {detail}"

        except Exception:
            return f"API Error: {error}"

    except requests.exceptions.RequestException as error:
        return f"API Connection Error: {error}"

    except Exception as error:
        return f"Unexpected Error: {error}"


# =====================================
# Gradio Interface
# =====================================

demo = gr.Interface(
    fn=predict_traffic_sign,

    inputs=[
        gr.Image(
            type="pil",
            label="Upload Traffic Sign"
        ),

        gr.Dropdown(
            choices=MODEL_CHOICES,
            value=MODEL_CHOICES[0][1],
            label="Select Model",
            interactive=True
        )
    ],

    outputs=gr.Markdown(
        label="Prediction Results"
    ),

    title="Traffic Sign Recognition",

    description=(
        "Upload a traffic sign image and select "
        "a deep learning model for classification."
    ),

    submit_btn="Predict"
)


if __name__ == "__main__":
    demo.launch()
