import os
import shutil

import torch
import tqdm
from datasets import load_dataset
from transformers import AutoImageProcessor, ViTForImageClassification

# Create output embedding directories
ROOT_DIR = "./embeddings"
if os.path.exists(ROOT_DIR):
    shutil.rmtree(ROOT_DIR)
    print(f"Deleted existing embedding directory...")
os.mkdir(ROOT_DIR)

# 1. Load the processor and model
model_id = "google/vit-base-patch16-224"
processor = AutoImageProcessor.from_pretrained(model_id)
model = ViTForImageClassification.from_pretrained(model_id)

dataset = load_dataset("microsoft/cats_vs_dogs")

for idx, item in enumerate(tqdm.tqdm(dataset["train"])):
    image = item["image"]
    labels = item["labels"]
    cur_emb_path = os.path.join(ROOT_DIR, str(labels))
    if not os.path.exists(cur_emb_path):
        os.mkdir(cur_emb_path)
    try:
        # 2. Prepare the image
        inputs = processor(images=image, return_tensors="pt")
        # 3. Forward pass with hidden states enabled
        with torch.no_grad():
            outputs = model(**inputs, output_hidden_states=True)
        # 4. Extract the embeddings
        # hidden_states is a tuple of all layers. The last one is [-1].
        # We take the [CLS] token, which is the first token [:, 0, :]
        last_hidden_state = outputs.hidden_states[-1]
        embeddings = last_hidden_state[:, 0, :]
        torch.save(embeddings.unsqueeze(0), f"{cur_emb_path}/{idx}.pt")
    except Exception as e:
        print(f"Something went wrong, skipping sample with index {idx}")
