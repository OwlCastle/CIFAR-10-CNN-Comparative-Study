# CIFAR-10 CNN Comparative Study

## Overview

This project implements a convolutional neural network (CNN) using PyTorch for CIFAR-10 image classification.

The network is designed and trained from scratch without pretrained weights. Eight experimental configurations are evaluated to investigate the effects of activation functions, optimizers, residual connections, network depth and width, and data augmentation.

All eight configurations achieve over 85% test accuracy, with the best-performing configuration reaching 91.56%.

## Dataset

The CIFAR-10 dataset contains 60,000 RGB images across 10 object categories.

- Training samples: 50,000
- Test samples: 10,000
- Image dimensions: 32 × 32 × 3
- Number of classes: 10

The dataset is automatically downloaded through `torchvision.datasets.CIFAR10`.

Channel-wise normalization is applied using the following statistics:

| Channel | Mean | Standard Deviation |
|---|---:|---:|
| Red | 0.4914 | 0.2470 |
| Green | 0.4822 | 0.2435 |
| Blue | 0.4465 | 0.2616 |

Dataset sources:

- [Official CIFAR-10 Dataset](https://www.cs.toronto.edu/~kriz/cifar.html)
- [CIFAR-10 on Hugging Face](https://huggingface.co/datasets/uoft-cs/cifar10)

## Model Architecture

The baseline model consists of six convolutional layers organized into three stages, followed by global average pooling, dropout, and a fully connected classification layer.

| Stage | Configuration | Output Shape |
|---|---|---|
| Input | RGB image | 3 × 32 × 32 |
| Stage 1 | Conv-BN-ReLU × 2 + MaxPool | 64 × 16 × 16 |
| Stage 2 | Conv-BN-ReLU × 2 + MaxPool | 128 × 8 × 8 |
| Stage 3 | Conv-BN-ReLU × 2 + MaxPool | 256 × 4 × 4 |
| Global Average Pooling | AdaptiveAvgPool2d | 256 × 1 × 1 |
| Dropout | p = 0.1 | 256 |
| Classification | Fully connected layer | 10 |

All convolutional layers use 3 × 3 kernels, stride 1, padding 1, and no bias.

**Total trainable parameters: 1,148,874**

## Implementation

- Custom convolutional neural network architecture
- Batch normalization and dropout
- ReLU and SiLU activation functions
- Adam and AdamW optimization
- Identity residual connections
- Parameter-matched architecture search
- Random horizontal flipping and spatial augmentation
- Cosine annealing learning rate scheduling
- Automatic mixed-precision training
- Checkpoint saving and training resumption
- Automated metric logging and visualization

## Experimental Setup

All eight configurations share the same training budget and common hyperparameters.

| Parameter | Value |
|---|---|
| Epochs | 50 per configuration |
| Batch size | 128 |
| Initial learning rate | 0.001 |
| Weight decay | 0.0001 |
| Loss function | Cross-Entropy |
| Learning rate scheduler | Cosine Annealing |
| Optimizer betas | (0.9, 0.999) |
| Optimizer epsilon | 1e-8 |
| Random seed | 2026 |
| Training precision | Mixed Precision (FP16) |
| Hardware | NVIDIA Tesla T4 |
| Environment | Google Colab |

The baseline configuration uses ReLU, Adam, no residual connections, and no random data augmentation.

Each comparative experiment modifies the factor under investigation while keeping the common training settings unchanged.

## Experimental Results

All results correspond to the final training epoch rather than the highest test accuracy observed during training.

| Configuration | Parameters | Train Accuracy | Test Accuracy | Test Loss |
|---|---:|---:|---:|---:|
| Baseline (ReLU + Adam) | 1,148,874 | 100.00% | 88.38% | 0.502 |
| SiLU | 1,148,874 | 100.00% | 88.09% | 0.541 |
| AdamW | 1,148,874 | 100.00% | 88.39% | 0.674 |
| Residual Connections | 1,148,874 | 100.00% | 87.84% | 0.531 |
| Wider and Shallower | 1,142,738 | 100.00% | 85.23% | 0.655 |
| Narrower and Deeper | 1,147,002 | 100.00% | 88.79% | 0.509 |
| Horizontal Flip | 1,148,874 | 100.00% | 90.27% | 0.440 |
| Horizontal Flip + Random Crop | 1,148,874 | 99.42% | **91.56%** | **0.330** |

### Activation Functions

ReLU achieves 88.38% test accuracy, compared with 88.09% for SiLU. Both configurations fully fit the training dataset, with no clear generalization improvement from SiLU under the shared training settings.

### Optimizers

Adam and AdamW achieve nearly identical test accuracy.

Although AdamW decouples weight decay from gradient-based parameter updates, it does not provide a meaningful accuracy improvement under the selected hyperparameters.

### Residual Connections

Identity residual connections are introduced within each two-convolution stage without increasing the number of trainable parameters.

The residual configuration achieves 87.84% test accuracy, compared with 88.38% for the baseline.

### Network Depth and Width

Two alternative architectures are constructed through a parameter-matching search to investigate the allocation of model capacity.

| Architecture | Channels | Layers per Stage | Parameters | Test Accuracy |
|---|---|---|---:|---:|
| Baseline | (64, 128, 256) | (2, 2, 2) | 1,148,874 | 88.38% |
| Wider and Shallower | (72, 136, 280) | (1, 1, 2) | 1,142,738 | 85.23% |
| Narrower and Deeper | (48, 96, 200) | (3, 3, 3) | 1,147,002 | 88.79% |

Both alternative architectures differ from the baseline by less than 1% in parameter count.

Under approximately equal parameter budgets, the narrower and deeper architecture achieves higher test accuracy than the wider and shallower architecture.

### Data Augmentation

Three augmentation strategies are evaluated:

- No random augmentation
- Random horizontal flipping with probability 0.5
- Random horizontal flipping followed by 4-pixel reflection padding and random cropping

| Augmentation | Test Accuracy | Improvement |
|---|---:|---:|
| None | 88.38% | — |
| Horizontal Flip | 90.27% | +1.89 pp |
| Horizontal Flip + Random Crop | 91.56% | +3.18 pp |

Data augmentation provides the largest improvement among the evaluated configurations.

The combined augmentation strategy also reduces test loss from 0.502 to 0.330, indicating improved generalization in this experiment.

## Key Findings

- All eight CNN configurations achieve over 85% test accuracy.
- Data augmentation provides the largest observed improvement in generalization.
- Network depth and width affect classification performance even under nearly identical parameter budgets.
- Increasing architectural complexity does not necessarily improve classification accuracy.
- SiLU, AdamW, and the tested residual connections do not outperform the baseline by a meaningful margin under the shared training settings.
- The best-performing configuration achieves 91.56% test accuracy using approximately 1.15 million trainable parameters.

## Repository Structure

```text
CIFAR-10-CNN-Comparative-Study/
├── cnn_experiments.ipynb
└── README.md
```

The notebook contains the complete data preprocessing, model implementation, training pipeline, comparative experiments, evaluation procedures, and visualizations.

## Requirements

- Python 3
- PyTorch
- torchvision
- NumPy
- Matplotlib
- CUDA-compatible GPU
- Google Colab or an appropriately configured Jupyter environment

Install the required packages if they are not already available:

```bash
pip install torch torchvision numpy matplotlib notebook
```

## Usage

1. Open `cnn_experiments.ipynb` in Google Colab.
2. Enable a GPU runtime.
3. Set `SAVE_TO_DRIVE` according to your preferred output location.
4. Run all notebook cells.

The CIFAR-10 dataset is downloaded automatically.

By default, the notebook saves training outputs and checkpoints to Google Drive. Set `SAVE_TO_DRIVE = False` to use temporary Colab storage instead.

For execution outside Google Colab, modify the dataset and output paths accordingly.

## Generated Outputs

The training pipeline automatically generates:

- Experiment configuration files
- Layer-wise parameter summaries
- Model checkpoints
- Per-epoch training histories
- Training and test loss curves
- Training and test accuracy curves
- Comparative experiment visualizations
- Final results in CSV format

Training can be resumed from saved checkpoints if interrupted.

## Limitations

The reported results are based on single runs with a fixed random seed rather than averages across multiple independent runs.

No separate validation set is used. Test metrics are recorded after each epoch for descriptive comparison, but hyperparameters and training duration are fixed in advance, and results are reported at the final epoch.

The experiments are intended to investigate comparative behavior under controlled settings rather than maximize benchmark performance.

## Technologies

Python · PyTorch · torchvision · CUDA · NumPy · Matplotlib · Google Colab · Computer Vision

## Acknowledgments

This project was developed as part of a deep learning course. The CNN architecture, training pipeline, and comparative experiments were implemented without a provided starter-code framework.

The CIFAR-10 dataset was introduced by Alex Krizhevsky, Vinod Nair, and Geoffrey Hinton.

