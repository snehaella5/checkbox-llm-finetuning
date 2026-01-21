from fastapi import FastAPI, UploadFile, File
from PIL import Image
import torch
from transformers import CLIPModel, CLIPProcessor

app = FastAPI(
    title="Checkbox Classification API",
    docs_url="/docs",
    redoc_url="/redoc"
)


device = "cuda" if torch.cuda.is_available() else "cpu"

processor = CLIPProcessor.from_pretrained(
    "openai/clip-vit-base-patch32",
    use_fast=True
)

model = CLIPModel.from_pretrained(
    "openai/clip-vit-base-patch32"
).to(device)
model.eval()

classifier = torch.nn.Linear(512, 3).to(device)
classifier.load_state_dict(
    torch.load("classifier.pt", map_location=device)
)
classifier.eval()

labels = ["ambiguous", "checked", "unchecked"]


#  ROOT ENDPOINT
@app.get("/")
def root():
    return {
        "status": "OK",
        "message": "Checkbox Classification API is running",
        "endpoints": {
            "predict": "/predict",
            "docs": "/docs"
        }
    }


#  PREDICTION ENDPOINT
@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    image = Image.open(file.file).convert("RGB")

    inputs = processor(
        images=image,
        return_tensors="pt"
    ).to(device)

    with torch.no_grad():
        features = model.get_image_features(**inputs)
        logits = classifier(features)
        pred = logits.argmax(dim=1).item()

    return {
        "prediction": labels[pred]
    }
