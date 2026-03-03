# Vision Transformers - Cats vs Dogs Embeddings

## Project Overview

This project leverages Vision Transformers (ViT) to extract and analyze embeddings from images in the **Microsoft Cats vs Dogs dataset**. The embeddings are then visualized using t-SNE (t-Distributed Stochastic Neighbor Embedding) to gain insights into how the model learns to differentiate between cats and dogs.

## What This Project Does

1. **Embedding Extraction**: Uses a pre-trained Vision Transformer model (`google/vit-base-patch16-224`) from Hugging Face to extract 768-dimensional embeddings from images.
2. **Embedding Storage**: Saves embeddings as PyTorch tensors, organized by class (0 for cats, 1 for dogs).
3. **Visualization**: Uses t-SNE to reduce the high-dimensional embeddings to 2D and visualize the distribution.

## Project Structure

```
.
├── model.py          # Script to extract embeddings from images
├── t_sne.py          # Script to perform t-SNE visualization
├── requirements.txt  # Project dependencies
├── tsne_plot.png     # t-SNE visualization output
├── embeddings/       # Directory containing extracted embeddings
│   ├── 0/           # Embeddings for cats
│   └── 1/           # Embeddings for dogs
└── README.md        # This file
```

## Requirements

Install dependencies using:

```bash
pip install -r requirements.txt
```

Key dependencies:
- **torch**: Deep learning framework
- **transformers**: Hugging Face transformers library
- **datasets**: Hugging Face datasets library
- **scikit-learn**: For t-SNE algorithm
- **matplotlib**: For visualization
- **numpy**: Numerical computations
- **pillow**: Image processing

## Usage

### Step 1: Extract Embeddings

Run the embedding extraction script:

```bash
python model.py
```

This script will:
- Download the Microsoft Cats vs Dogs dataset
- Load the pre-trained ViT model
- Extract embeddings for each image
- Save embeddings organized by class in the `embeddings/` directory

### Step 2: Visualize with t-SNE

After embeddings are extracted, run the visualization script:

```bash
python t_sne.py
```

This will:
- Load all extracted embeddings
- Apply t-SNE dimensionality reduction
- Generate a scatter plot showing the distribution
- Save the plot as `tsne_plot.png`

## t-SNE Visualization

![t-SNE Plot](tsne_plot.png)

The t-SNE plot above shows the 2D projection of the 768-dimensional embeddings extracted by ViT. Each point represents an image:
- **Red points**: Dogs (label 1)
- **Blue points**: Cats (label 0)

The clustering demonstrates how well the Vision Transformer separates cats and dogs based on their learned visual features.

## Model Details

- **Model**: `google/vit-base-patch16-224`
- **Architecture**: Vision Transformer (ViT-Base)
- **Input Size**: 224×224 pixels
- **Embedding Dimension**: 768
- **Token Used**: [CLS] token from the last hidden state

## t-SNE Parameters

- **n_components**: 2 (for 2D visualization)
- **perplexity**: 30
- **random_state**: 42 (for reproducibility)
- **initialization**: PCA
- **learning_rate**: auto

## Results

The embeddings show clear separation between cats and dogs, indicating that the ViT model has learned meaningful discriminative features that effectively distinguish between the two classes.

## License

This project uses pre-trained models from Hugging Face and the Microsoft Cats vs Dogs dataset.
