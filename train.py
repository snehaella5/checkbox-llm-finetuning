import torch
from torchvision import datasets
from torch.utils.data import DataLoader
from transformers import CLIPModel, CLIPProcessor
from tqdm import tqdm

device = "cuda" if torch.cuda.is_available() else "cpu"

processor = CLIPProcessor.from_pretrained(
    "openai/clip-vit-base-patch32",
    use_fast=True
)

model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(device)
model.eval()  # we are NOT fine-tuning CLIP itselff..

classifier = torch.nn.Linear(512, 3).to(device)
optimizer = torch.optim.AdamW(classifier.parameters(), lr=1e-4)
loss_fn = torch.nn.CrossEntropyLoss()

# Dataset
train_dataset = datasets.ImageFolder("data/train")

# 🔥 THIS IS THE FIX
def collate_fn(batch):
    images, labels = zip(*batch)
    return list(images), torch.tensor(labels)

train_loader = DataLoader(
    train_dataset,
    batch_size=8,
    shuffle=True,
    collate_fn=collate_fn
)

for epoch in range(5):
    total_loss = 0.0

    for images, labels in tqdm(train_loader):
        inputs = processor(
            images=images,
            return_tensors="pt"
        ).to(device)

        with torch.no_grad():
            image_features = model.get_image_features(**inputs)

        logits = classifier(image_features)
        loss = loss_fn(logits, labels.to(device))

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    print(f"Epoch {epoch+1} | Loss: {total_loss/len(train_loader):.4f}")

torch.save(classifier.state_dict(), "classifier.pt")
print("Training completed successfully.")
