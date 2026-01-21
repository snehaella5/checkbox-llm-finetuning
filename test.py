import torch
from torchvision import datasets
from torch.utils.data import DataLoader
from transformers import CLIPModel, CLIPProcessor
from sklearn.metrics import accuracy_score, classification_report
from tqdm import tqdm

device = "cuda" if torch.cuda.is_available() else "cpu"

processor = CLIPProcessor.from_pretrained(
    "openai/clip-vit-base-patch32",
    use_fast=True
)

model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(device)
model.eval()

classifier = torch.nn.Linear(512, 3).to(device)
classifier.load_state_dict(torch.load("classifier.pt", map_location=device))
classifier.eval()

# Dataset
test_dataset = datasets.ImageFolder("data/test")


def collate_fn(batch):
    images, labels = zip(*batch)
    return list(images), torch.tensor(labels)

test_loader = DataLoader(
    test_dataset,
    batch_size=8,
    shuffle=False,
    collate_fn=collate_fn
)

y_true = []
y_pred = []

with torch.no_grad():
    for images, labels in tqdm(test_loader):
        inputs = processor(
            images=images,
            return_tensors="pt"
        ).to(device)

        image_features = model.get_image_features(**inputs)
        logits = classifier(image_features)
        preds = logits.argmax(dim=1).cpu().tolist()

        y_true.extend(labels.tolist())
        y_pred.extend(preds)

print("Accuracy:", accuracy_score(y_true, y_pred))
print(classification_report(y_true, y_pred, target_names=test_dataset.classes))
