import json
from pathlib import Path

import gradio as gr
import numpy as np
import tensorflow as tf

IMG_SIZE = (224, 224)
MODEL_PATH = Path("flower_model.keras")
LABELS_PATH = Path("class_names.json")
CONFIG_PATH = Path("app_config.json")

if not MODEL_PATH.exists() or not LABELS_PATH.exists():
    raise FileNotFoundError(
        "Model files are missing. Train the notebook and place flower_model.keras "
        "and class_names.json beside app.py."
    )

model = tf.keras.models.load_model(MODEL_PATH)
class_names = json.loads(LABELS_PATH.read_text())
config = json.loads(CONFIG_PATH.read_text()) if CONFIG_PATH.exists() else {"threshold": 0.70}
THRESHOLD = float(config.get("threshold", 0.70))

def classify(image):
    if image is None:
        return {}, "Please upload a flower photo."
    image = image.convert("RGB").resize(IMG_SIZE)
    arr = np.asarray(image, dtype=np.float32)[None, ...]
    probabilities = model.predict(arr, verbose=0)[0]
    scores = {name: float(score) for name, score in zip(class_names, probabilities)}
    best = max(scores, key=scores.get)
    confidence = scores[best]
    if confidence >= THRESHOLD:
        message = f"**Best match: {best.title()}** — {confidence:.1%} model confidence."
    else:
        message = (
            "**Not sure.** The model's confidence is below the selected threshold. "
            "Try a clear, well-lit close-up. This model only knows daisy, dandelion, "
            "rose, sunflower and tulip."
        )
    return scores, message

demo = gr.Interface(
    fn=classify,
    inputs=gr.Image(type="pil", image_mode="RGB", label="Upload a flower photo"),
    outputs=[
        gr.Label(num_top_classes=5, label="Prediction probabilities"),
        gr.Markdown(label="Result")
    ],
    title="🌼 Flower Identifier AI",
    description=(
        "An educational five-class flower classifier using MobileNetV2 transfer learning. "
        "Supported classes: daisy, dandelion, rose, sunflower and tulip. "
        "Not intended for plant safety or edibility decisions."
    ),
    examples=None,
    theme=gr.themes.Soft()
)

if __name__ == "__main__":
    demo.launch()
