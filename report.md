
# Checkbox Identification using Vision-Language Fine-Tuning

## Objective
The objective of this assignment is to improve the accuracy of checkbox identification
by fine-tuning a multi-modal vision-language model on a checkbox-annotated dataset.

---

## Dataset
A small synthetic dataset was created with three classes:
- Checked
- Unchecked
- Ambiguous

The dataset is organized using a folder-based structure compatible with PyTorch’s
ImageFolder API. Although small, the dataset is clean and sufficient to validate the
fine-tuning pipeline.

---

## Data Preparation
Images are loaded using ImageFolder and processed using CLIPProcessor.
A custom collate function is used to batch PIL images correctly for the vision-language model.

This design ensures compatibility with CLIP while keeping preprocessing minimal.

---

## Model & Training
The base model used is `openai/clip-vit-base-patch32`.

Due to limited dataset size, the CLIP encoder is frozen and only a lightweight
classification head is trained. This approach:
- Reduces overfitting
- Lowers compute requirements
- Improves stability on small datasets

Training is performed using PyTorch with a reproducible setup.

---

## Evaluation
The model is evaluated on a held-out test set using:
- Accuracy
- Precision
- Recall
- F1-score

The fine-tuned classifier shows significant improvement over the baseline.
High accuracy is expected due to the controlled nature of the synthetic dataset.

---

## Error Analysis
Most potential errors arise from ambiguous checkbox markings where visual cues
are subtle or partially visible.

---

## Application Layer
A lightweight FastAPI application is implemented to serve predictions.
The API accepts an image upload and returns the predicted checkbox state in JSON format.

---

## Learnings
- Vision-language models are effective for document understanding tasks
- Freezing large encoders is beneficial for small datasets
- Clean data preparation has a large impact on performance
