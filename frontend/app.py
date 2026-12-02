
import gradio as gr
import requests
from io import BytesIO


API_URL = "http://127.0.0.1:8000/predict"


def predict_traffic_sign(image):

    if image is None:
        return "Please upload an image first."

    try:
        # Convert image to PNG bytes
        image = image.convert("RGB")

        image_buffer = BytesIO()
        image.save(image_buffer, format="PNG")
        image_buffer.seek(0)

        # Send image to FastAPI
        response = requests.post(
            API_URL,
            files={
                "file": (
                    "traffic_sign.png",
                    image_buffer.getvalue(),
                    "image/png"
                )
            },
            timeout=60
        )

        response.raise_for_status()

        results = response.json()["predictions"]

        output = "### Top 3 Predictions\n\n"

        for index, prediction in enumerate(results, start=1):
            output += (
                f"**{index}. {prediction['sign_name']}**\n\n"
                f"Confidence: {prediction['confidence']}%\n\n"
            )

        return output

    except requests.exceptions.RequestException as error:
        return f"API Connection Error: {error}"

    except Exception as error:
        return f"Unexpected Error: {error}"


demo = gr.Interface(
    fn=predict_traffic_sign,
    inputs=gr.Image(type="pil", label="Upload Traffic Sign"),
    outputs=gr.Markdown(label="Prediction Results"),
    title="Traffic Sign Recognition",
    description="Upload a traffic sign image to classify it using MobileNetV2.",
    submit_btn="Predict"
)


if __name__ == "__main__":
    demo.launch()
