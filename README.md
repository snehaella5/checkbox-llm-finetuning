# Checkbox Classification using Vision-Language Fine-Tuning

## Overview
This project demonstrates checkbox state classification (checked, unchecked, ambiguous)
using a fine-tuned vision-language pipeline based on CLIP.

The goal is to improve checkbox identification accuracy with a small, well-structured dataset
and a reproducible training and inference setup.

---

## Project Structure
checkbox-llm-finetuning/
├── data/
│ ├── train/
│ └── test/
├── fastapi_app/
│ └── app.py
├── train.py
├── test.py
├── classifier.pt
├── report.md
└── README.md

---

## Model
- Base Model: `openai/clip-vit-base-patch32`
- Strategy: Freeze CLIP encoder and fine-tune a lightweight classification head
- Classes: `checked`, `unchecked`, `ambiguous`

This approach avoids overfitting on small datasets and reduces compute cost.

---

## Training
```bash
python train.py
Outputs:

classifier.pt (fine-tuned classifier head)

Evaluation
python test.py


Metrics:

Accuracy

Precision / Recall / F1-score

### FastAPI Inference 
Start API Server

uvicorn fastapi_app.app:app --reload

API Endpoints

Root status:
http://127.0.0.1:8000/

Swagger UI (API testing):
http://127.0.0.1:8000/docs

Prediction endpoint:
POST /predict

## Note

The terminal does not open browser links automatically.
Swagger UI must be accessed manually via a web browser.

Example Terminal Test (Alternative to Swagger)
curl -X POST "http://127.0.0.1:8000/predict" ^
-F "file=@data/test/checked/5.png"


Response:

{
  "prediction": "checked"
}

Reproducibility

All dependencies installed via requirements.txt

Deterministic training pipeline

No external APIs or paid services required

