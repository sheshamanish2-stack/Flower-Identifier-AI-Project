# Flower Identifier AI

A five-class computer-vision project that recognises **daisy, dandelion, rose, sunflower and tulip** from images. It follows the supplied *Flower Identifier AI Project – Student Guide*.

## Project contents
- `notebooks/flower_classifier.ipynb` — complete Colab workflow: data exploration, stratified split, augmentation, baseline CNN, MobileNetV2 feature extraction, fine-tuning, evaluation and threshold analysis.
- `app.py` — Gradio upload-and-predict web app.
- `MODEL_CARD.md` — intended use, limitations and responsible-AI notes.
- `PROJECT_REPORT.md` — report structure with fields to fill using your real run results.
- `requirements.txt` — Python dependencies.

## Run the notebook
1. Open [Google Colab](https://colab.research.google.com/).
2. Upload `notebooks/flower_classifier.ipynb`.
3. Choose Runtime → Change runtime type → T4 GPU (if available).
4. Run all cells. The notebook downloads TensorFlow Flowers and trains both models.
5. Download `flower_model.keras`, `class_names.json`, and `app_config.json` from the Colab file panel.

## Run the web app locally
Put those three generated files in the same folder as `app.py`, then:

```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python app.py
```

Open the local URL printed by Gradio.

## Dataset
TensorFlow Flowers: 3,670 photos in five folders. Download:
`https://storage.googleapis.com/download.tensorflow.org/example_images/flower_photos.tgz`

The guide identifies the photos as CC BY 2.0 and says photographer credits are in `LICENSE.txt` inside the archive. Preserve those credits if redistributing images. Do not upload the dataset photos to GitHub.

## Results
Do not invent accuracy figures. Run the notebook and copy the measured test accuracy, class metrics and threshold results into `PROJECT_REPORT.md` and `MODEL_CARD.md`.

## Limitations
This model only predicts among five flower classes. A confidence threshold can produce “Not sure”, but softmax confidence does not prove that an image belongs to one of the known classes. Never use it for edibility, toxicity, medical, pet-safety or touch-safety decisions.
