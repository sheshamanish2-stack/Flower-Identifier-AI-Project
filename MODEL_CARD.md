# Model Card — Flower Identifier AI

## Model details

* Model family: MobileNetV2 with a custom five-class classification head.
* Input: RGB image resized to 224 × 224.
* Output classes: daisy, dandelion, rose, sunflower, tulip.
* Training approach: frozen-base feature extraction followed by gentle fine-tuning of the top 30 layers.
* Project owner: \[Akshat Shesha]
* Model date/version: 13/12/2026

## Intended use

Educational proof of concept for recognising five common flower types in clear photographs, inspired by a nursery “snap and identify” feature.

## Not intended for

* Identifying arbitrary plants or species outside the five labels.
* Deciding whether a plant is edible, poisonous, medicinal, or safe to touch.
* Medical, veterinary, agricultural chemical, or other safety-critical decisions.

## Training data

TensorFlow Flowers dataset, expected total 3,670 images:

* Daisy: 633
* Dandelion: 898
* Rose: 641
* Sunflower: 699
* Tulip: 799

The guide specifies a stratified 70% train / 15% validation / 15% test split and CC BY 2.0 licensing. Photographer credits are supplied in `LICENSE.txt` in the dataset archive.

## Performance

Complete after running the notebook:

* Baseline CNN test accuracy: \[measured value]
* MobileNetV2 + fine-tuning test accuracy: \[measured value]
* Per-class precision / recall / F1: \[paste classification report]
* Selected confidence threshold: \[selected value]
* Coverage at threshold: \[measured value]
* Accuracy among answered samples: \[measured value]

## Known limitations

* Only five flower classes are supported.
* Multiple flowers, small or distant flowers, unusual lighting, backgrounds and images unlike the training set may reduce performance.
* The classifier may still assign a known class to an out-of-scope image. The threshold reduces some uncertain answers but does not provide reliable open-set recognition.
* Dataset class counts are not perfectly balanced.
* Performance depends on image quality and similarity to the training distribution.

## Ethical considerations

* Do not upload private or sensitive photographs.
* Respect CC BY 2.0 and retain photographer attribution when redistributing dataset photos.
* Clearly communicate uncertainty and intended use.
* Do not present predictions as safety advice.

## Reporting problems

\[https://github.com/sheshamanish2-stack/Flower-Identifier-AI-Project/upload/main]

