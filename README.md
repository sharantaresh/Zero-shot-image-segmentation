# Zero-shot Medical Image Segmentation

This repository contains an end-to-end framework for zero-shot segmentation of medical images using CLIP and UNet architectures.

## Features

- Zero-shot segmentation using CLIP embeddings
- UNet decoder for precise segmentation masks
- Support for custom text prompts
- Comprehensive metrics (Dice, IoU, Precision, Recall)
- Configurable training pipeline using Hydra
- Experiment tracking with Weights & Biases

## Project Structure

```
├── configs/
│   └── config.yaml          # Main configuration file
├── src/
│   ├── models/
│   │   ├── zero_shot_segmenter.py  # Main model architecture
│   │   └── unet.py         # UNet decoder implementation
│   ├── data/
│   │   └── dataset.py      # Dataset handling
│   ├── utils/
│   │   ├── metrics.py      # Evaluation metrics
│   │   └── transforms.py   # Data augmentations
│   └── train.py            # Training script
```

## Requirements

- PyTorch
- torchvision
- pytorch-lightning
- hydra-core
- albumentations
- wandb
- opencv-python
- numpy
- CLIP

## Setup

1. Create a virtual environment:
```bash
python -m venv .venv
source .venv/bin/activate  # Linux/Mac
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

## Data Preparation

Organize your data in the following structure:
```
data/
├── train/
│   ├── images/
│   ├── masks/
│   └── prompts.txt
├── val/
│   ├── images/
│   ├── masks/
│   └── prompts.txt
└── test/
    ├── images/
    ├── masks/
    └── prompts.txt
```

## Training

To train the model:

```bash
python src/train.py
```

You can modify the configuration in `configs/config.yaml` to adjust hyperparameters, model architecture, and training settings.

## Configuration

The `config.yaml` file contains all configurable parameters:

- Model architecture (CLIP encoder, UNet decoder)
- Training parameters (learning rate, batch size, etc.)
- Dataset parameters (image size, splits, etc.)
- Logging and checkpoint settings
- Evaluation metrics

## Metrics

The framework provides the following evaluation metrics:
- Dice Score
- IoU (Intersection over Union)
- Precision
- Recall

## License

MIT
