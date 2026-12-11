# Kolam GAN

PyTorch WGAN-GP for Kolam and Rangoli recreation from the Kaggle rangoli_images dataset.

## Overview

Kolam GAN learns the visual distribution of Rangoli and Kolam images and produces new 64 by 64 RGB samples from random latent vectors. It writes a fixed-noise eight by eight image grid at every epoch, matching the kind of training progression shown in the reference.

## Key features

- WGAN-GP objective for stable adversarial training
- DCGAN-style generator and critic in PyTorch
- Recursive loader for extracted Kaggle images
- Checkpoints and per-epoch fixed-noise sample grids
- CUDA acceleration with CPU fallback

## Architecture

```text
noise (128) → ┌───────────┐ → generated Kolam
              │ Generator │
              └───────────┘
real + generated → ┌────────┐ → Wasserstein score
                   │ Critic │
                   └────────┘
```

The generator upsamples from 4 by 4 to 64 by 64 using transposed convolutions. The critic downsamples to one score. Gradient penalty constrains critic gradients for more stable training.

## Workflow

1. Download and extract the Kaggle rangoli_images dataset.
2. Train WGAN-GP with light flips and rotations.
3. Inspect image grids under runs/kolam-wgan-gp/samples.
4. Select a checkpoint and generate a new image grid.

## Evaluation and insights

GANs do not have classification accuracy. Assess quality with sample grids, diversity, and FID or KID on held-out real images. The fixed-noise grids should evolve from texture to coherent motifs. Do not claim high accuracy until quantitative evaluation has been run on this dataset.

## Tech stack

PyTorch, Torchvision, Pillow, Kaggle CLI, CUDA optional, and Docker.

## Repository structure

dataset.py is the recursive image dataset. models.py contains the generator and critic. train.py produces checkpoints and epoch grids. generate.py samples a trained checkpoint.

## Installation and setup

Create a Python environment, install requirements, authenticate the Kaggle CLI with your own token, then download the rangoli_images dataset:

python -m venv .venv

pip install -r requirements.txt

kaggle datasets download -d ashish369/rangoli-images -p data --unzip

python train.py --data data --epochs 150 --batch-size 64

The verified dataset is https://www.kaggle.com/datasets/ashish369/rangoli-images. The repository intentionally does not store dataset images or Kaggle credentials.

## Inference API reference

python generate.py --checkpoint runs/kolam-wgan-gp/checkpoint.pt --count 64 --out kolams.png

checkpoint selects a saved training checkpoint, count selects the number of new samples, and out selects the image-grid output.

## Docker deployment

docker build -t kolam-gan .

docker run --rm --gpus all -v DATA_PATH:/app/data -v RUNS_PATH:/app/runs kolam-gan --data /app/data --epochs 150

Remove the GPU flag on CPU-only hosts. Training will be much slower without CUDA.

## License

MIT. See LICENSE.
