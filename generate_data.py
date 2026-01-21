from PIL import Image, ImageDraw
import random
import os

labels = ["checked", "unchecked", "ambiguous"]

def generate_checkbox(label):
    img = Image.new("RGB", (224, 224), "white")
    draw = ImageDraw.Draw(img)

    draw.rectangle([60, 60, 160, 160], outline="black", width=4)

    if label == "checked":
        draw.line([70,110,100,140,150,80], fill="black", width=6)
    elif label == "ambiguous":
        draw.line([80,110,140,110], fill="black", width=6)

    return img

def create_split(split_name, count):
    for label in labels:
        os.makedirs(f"data/{split_name}/{label}", exist_ok=True)

    for i in range(count):
        label = random.choice(labels)
        img = generate_checkbox(label)
        img.save(f"data/{split_name}/{label}/{i}.png")

create_split("train", 300)
create_split("test", 90)

print("Dataset generated correctly.")
