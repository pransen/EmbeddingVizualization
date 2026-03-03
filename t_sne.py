import os

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.manifold import TSNE

# 1. Configuration
folders = ["0", "1"]  # Your two folders (0 for cats, 1 for dogs)
all_embeddings = []
all_labels = []

# 2. Load the tensors
for label in folders:
    folder_path = f"./embeddings/{label}"  # Adjust path if folders are elsewhere
    for file_name in os.listdir(folder_path):
        if file_name.endswith(".pt") or file_name.endswith(".pth"):
            file_path = os.path.join(folder_path, file_name)

            # Load the 768-dim tensor
            embedding = torch.load(file_path, weights_only=True)

            # Convert to numpy and ensure it's flat (1D)
            embedding_np = embedding.detach().cpu().numpy().flatten()

            all_embeddings.append(embedding_np)
            all_labels.append(int(label))

# Convert list to a single 2D NumPy array [n_samples, 768]
X = np.array(all_embeddings)
y = np.array(all_labels)

# 3. Initialize and Fit t-SNE
# Perplexity should be smaller than the total number of samples
tsne = TSNE(
    n_components=2, perplexity=30, random_state=42, init="pca", learning_rate="auto"
)
X_embedded = tsne.fit_transform(X)

# 4. Plot
plt.figure(figsize=(10, 7))
scatter = plt.scatter(
    X_embedded[:, 0], X_embedded[:, 1], c=y, cmap="coolwarm", alpha=0.6
)
plt.colorbar(scatter, ticks=[0, 1], label="Class (0=Cat, 1=Dog)")
plt.title("t-SNE: ViT Embeddings (Cats vs Dogs)")
plt.xlabel("t-SNE 1")
plt.ylabel("t-SNE 2")
plt.savefig("tsne_plot.png", dpi=150, bbox_inches="tight")
plt.close()
print("Plot saved as tsne_plot.png")
