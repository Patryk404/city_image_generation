# City-Specific Image Generation with Stable Diffusion and LoRA

## Overview

Can a generative model learn what makes a city visually distinctive?

This project explores that question by fine-tuning Stable Diffusion 1.5 using **Low-Rank Adaptation (LoRA)** to generate city-conditioned street imagery of Buenos Aires and San Francisco.

Using a dataset of 210 real-world photographs, I developed an end-to-end generative modeling pipeline that adapts a pretrained diffusion model to capture city-specific architectural styles, streetscapes, and visual characteristics without retraining the entire model.

The project extends an earlier image classification and interpretability analysis into generative modeling: instead of predicting which city a photograph represents, the objective is to generate new images that reflect the visual characteristics of each city.

## Results

The LoRA-adapted model produced more city-specific visual outputs than the original Stable Diffusion baseline.

Key findings:

- **210 training images:** 105 photographs per city.
- **Parameter-efficient fine-tuning:** Only 797,184 parameters were trainable, approximately 0.093% of the model's total parameters.
- **City-specific generation:** LoRA outputs exhibited more recognizable architectural and streetscape characteristics.
- **CLIP evaluation:** Generated images achieved nearest-real-image cosine similarities between approximately 0.72 and 0.79.
- **Embedding analysis:** PCA projections of CLIP image embeddings showed that LoRA-generated images clustered more closely around their corresponding real-city image distributions than baseline outputs.

## Visual Results

The following comparisons illustrate the difference between the pretrained model and the LoRA-adapted model.

### Buenos Aires

Generated images using the original Stable Diffusion model versus the city-adapted model.

### San Francisco

Generated images using the original Stable Diffusion model versus the city-adapted model.

See the notebook for the complete visual comparisons and evaluation plots.

## Technical Approach

The project follows five main stages:

**1. Data Collection and Preprocessing**

- Collected 210 photographs of outdoor architecture and streetscapes.
- Balanced dataset: 105 Buenos Aires images and 105 San Francisco images.
- Applied image orientation correction, center cropping, resizing to 512 × 512, and RGB normalization to [-1, 1].
- Created stratified training and validation splits (80/20) using a fixed random seed.

**2. Model Architecture**

Used the pretrained Stable Diffusion v1.5 architecture, consisting of:
- CLIP text encoder
- Variational Autoencoder (VAE)
- Conditional U-Net
- DDPM noise scheduler

The pretrained backbone was kept frozen during fine-tuning.

**3. LoRA Fine-Tuning**

Applied parameter-efficient fine-tuning to the U-Net attention layers.

| Hyperparameter | Configuration |
|---|---|
| Base model | Stable Diffusion v1.5 |
| Fine-tuning method | LoRA |
| LoRA rank | 8 |
| Target modules | `to_q`, `to_v` |
| Learning rate | 1e-4 |
| Batch size | 2 |
| Training steps | 1,500 |
| Trainable parameters | 797,184 |
| Optimizer | AdamW |

**4. Conditional Image Generation**

Compared the original pretrained model against the LoRA-adapted model using identical city-specific prompts and controlled random seeds.

Example prompt:

`a street in Buenos Aires, high realism, cinematic lighting`

**5. Model Evaluation**

Evaluated the generated images using two complementary approaches:

- **CLIP similarity:** Compared generated images with city-specific text prompts and real reference photographs using cosine similarity between image and text embeddings.
- **PCA on CLIP embeddings:** Projected real and generated image embeddings into two dimensions to examine city-specific clustering patterns.

## Evaluation Results

The CLIP-based evaluation produced the following ranges:

| Metric | Observed range |
|---|---:|
| CLIP text-to-image similarity | 0.21–0.30 |
| Nearest real-image similarity | 0.72–0.79 |

The PCA analysis showed that LoRA-generated samples were more closely aligned with their corresponding real-city distributions than the base model outputs.

These findings suggest that parameter-efficient fine-tuning can introduce recognizable city-specific visual characteristics even with a relatively small training dataset.

## Technologies

Python · PyTorch · Hugging Face Diffusers · Transformers · PEFT · LoRA · Stable Diffusion · CLIP · NumPy · Pandas · Scikit-learn · Matplotlib · Seaborn · Google Colab

## Repository Structure

```text
City_Image_Generation/
│
├── main.ipynb          # End-to-end ML pipeline
├── written_work.pdf    # Detailed methodology and analysis
└── README.md           # Project documentation
```

## Acknowledgments and References

- Rombach et al. (2022). *High-Resolution Image Synthesis with Latent Diffusion Models.*
- Hu et al. (2021). *LoRA: Low-Rank Adaptation of Large Language Models.*
- Hugging Face Diffusers documentation.
- OpenAI CLIP: *Learning Transferable Visual Models From Natural Language Supervision.*

