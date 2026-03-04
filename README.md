# SegNet Semantic Segmentation on Mapillary Vistas

![Python](https://img.shields.io/badge/Python-3.11-blue?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)
![CUDA](https://img.shields.io/badge/CUDA-12.4-76B900?logo=nvidia&logoColor=white)
![TensorBoard](https://img.shields.io/badge/TensorBoard-Logging-FF6F00?logo=tensorflow&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)

A **from-scratch PyTorch implementation of SegNet** for pixel-level semantic segmentation of urban street scenes, trained on the [Mapillary Vistas](https://www.mapillary.com/dataset/vistas) dataset. The project covers the full deep learning pipeline — custom dataset loading, encoder–decoder architecture design, combined loss training, and TensorBoard-based experiment tracking.

---

## Overview

Semantic segmentation is the task of assigning a class label to every pixel in an image. It is foundational to autonomous driving, robotics, and AR/VR, where understanding the full spatial layout of a scene (road, sidewalk, vehicles, pedestrians, sky) is critical.

This project implements **SegNet** — a lightweight encoder–decoder network that uses **MaxPool indices** to guide upsampling instead of transposed convolutions, making it memory-efficient. The model is trained end-to-end on the Mapillary Vistas street-scene benchmark using a **composite loss** that combines Cross-Entropy with Jaccard/IoU loss to jointly optimise both pixel accuracy and region overlap.

---

## Key Highlights

- **Architecture built from scratch** — no pretrained backbone; every layer defined by hand in PyTorch
- **MaxPool index-based upsampling** — faithful SegNet decoder using `nn.MaxUnpool2d` with stored indices from the encoder
- **5-level encoder–decoder** — 3 → 64 → 128 → 256 → 512 → 1024 channels, mirrored in reverse for the decoder
- **Batch Normalisation + LeakyReLU** in every convolutional block for stable training
- **Composite loss function** — `CE Loss + (1 - IoU) × 100` to simultaneously minimise pixel-level error and maximise region overlap
- **TorchMetrics Jaccard Index** for rigorous multi-class IoU evaluation (12 classes, `ignore_index=0`)
- **Early stopping with patience** to automatically halt training when validation loss stops improving
- **TensorBoard integration** — training/validation scalars logged at every 10-batch interval for full visibility
- **Custom `MapillaryDataset`** class with configurable data limit, split routing, and class remapping from 66 → 12 categories
- **GPU-accelerated training** on NVIDIA GeForce RTX 2060 (CUDA 12.4)

---

## Architecture

SegNet follows a symmetric encoder–decoder design. The encoder progressively halves spatial resolution with MaxPooling (saving the pooling indices), while the decoder mirrors the encoder exactly, using saved indices to perform sparse, non-learnable upsampling.

```
Input Image  [B, 3, H, W]
      │
      ▼
┌─────────────────────────────────────────────────────────┐
│                      ENCODER                            │
│                                                         │
│  ConvBlock(3→64)   ──MaxPool2d──►  indices₁, shape₁    │
│  ConvBlock(64→128) ──MaxPool2d──►  indices₂, shape₂    │
│  ConvBlock(128→256)──MaxPool2d──►  indices₃, shape₃    │
│  ConvBlock(256→512)──MaxPool2d──►  indices₄, shape₄    │
│  ConvBlock(512→1024)─MaxPool2d──►  indices₅, shape₅    │
└─────────────────────────────────────────────────────────┘
      │
      ▼
┌─────────────────────────────────────────────────────────┐
│                      DECODER                            │
│                                                         │
│  MaxUnpool2d(idx₅) → ConvBlock(1024→512)               │
│  MaxUnpool2d(idx₄) → ConvBlock(512→256)                │
│  MaxUnpool2d(idx₃) → ConvBlock(256→128)                │
│  MaxUnpool2d(idx₂) → ConvBlock(128→64)                 │
│  MaxUnpool2d(idx₁) → ConvBlock(64→N_classes)           │
└─────────────────────────────────────────────────────────┘
      │
      ▼
  Softmax(dim=1)
      │
      ▼
Segmentation Map  [B, 12, H, W]

Where ConvBlock = [Conv2d → BatchNorm2d → LeakyReLU] × 2 (or × 3 for deeper levels)
```

---

## Dataset

[Mapillary Vistas v1.2](https://www.mapillary.com/dataset/vistas) is a large-scale street-level image dataset for semantic understanding of urban environments, containing diverse, globally sourced images with 66 original semantic categories.

| Split      | Images  | Format          | Notes                                   |
|------------|---------|-----------------|------------------------------------------|
| Training   | 5,000   | JPEG (images) + PNG (masks) | Limited subset used for this experiment  |
| Validation | 1,999   | JPEG + PNG      | Full validation split                    |
| Testing    | 2,000   | JPEG + PNG      | Held-out test set                        |

**Class remapping:** The original 66 categories are reduced to 12 for this experiment — 11 semantic classes (e.g., road infrastructure, vegetation, vehicles, sky, pedestrians) are assigned labels 1–11; all other categories are merged into the background class (label 0, `ignore_index`).

**Mask encoding:** Mask PNG pixel values are divided by 255 to recover the original label integers (Mapillary Vistas stores labels scaled by 255).

---

## Training Configuration

| Parameter         | Value                              |
|-------------------|------------------------------------|
| Epochs (planned)  | 10                                 |
| Epochs (run)      | 1 (2,348 / 2,500 batches)         |
| Batch size        | 2                                  |
| Optimiser         | Adam                               |
| Learning rate     | 1e-4                               |
| Loss function     | CE + (1 − IoU) × 100               |
| IoU metric        | Multiclass Jaccard (12 cls)        |
| Early stopping    | Patience = 3 epochs                |
| Device            | NVIDIA GeForce RTX 2060 (6 GB)     |
| CUDA version      | 12.4                               |
| Input resolution  | Variable (native dataset res)      |
| TensorBoard log   | Every 10 batches                   |

---

## Visualisations

### Sample Street Scene with Segmentation Mask Overlay

A single training image with its ground-truth segmentation mask overlaid at 80% opacity. Colours represent different semantic classes.

![Sample image with mask overlay](assets/sample_image_with_mask_overlay.png)

---

### Batch of Training Samples with Masks

A batch of 2 images shown side-by-side with their corresponding overlaid ground-truth labels. Demonstrates the diversity of real-world street scenes in the Mapillary dataset.

![Batch samples with masks](assets/batch_sample_images_with_masks.png)

---

## Results

### Training Curves — Epoch 1 (2,348 steps)

![Training curves](assets/training_curves.png)

**Honest analysis of the curves:**

**Cross-Entropy Loss:** Started at ~2.48 (near the theoretical maximum for random 12-class predictions, which is ln(12) ≈ 2.485) and declined steadily to ~2.15–2.20 by batch 2,348. The smoothed curve shows a clear, consistent downward trend throughout the single epoch, confirming the model is learning meaningful features rather than memorising noise.

**IoU Score:** Started near zero (~0.04) — expected for an untrained model — and climbed to ~0.27–0.35 by the end of the epoch. The jagged raw signal reflects per-batch variability (due to batch size of 2 and highly variable scene complexity), but the smoothed trend shows a strong, monotonic increase. This is particularly encouraging given that only 1 epoch completed before the training run was interrupted.

**Key observations:**
- The model successfully learns within a single epoch, demonstrating that the architecture and loss are correctly formulated
- The composite loss `CE + (1 - IoU) × 100` provides a strong gradient signal, prioritising both pixel accuracy and spatial coherence
- Training was interrupted (KeyboardInterrupt) at batch 2,348/2,500 of epoch 1; validation metrics and multi-epoch convergence remain as future work
- With full multi-epoch training on the complete dataset, significantly higher IoU (typically 40–60% mIoU on Mapillary for this class of model) would be expected

---

## Project Structure

```
segnet-semantic-segmentation/
│
├── SegNet.ipynb                    # Main notebook: data loading, model, training
│
├── assets/                         # Visualisations and result plots
│   ├── sample_image_with_mask_overlay.png   # Single sample + mask overlay
│   ├── batch_sample_images_with_masks.png   # Batch visualisation
│   └── training_curves.png                 # CE loss & IoU over training steps
│
├── capstone_logs/                  # TensorBoard event files
│   └── run_1e_4_5000_images/       # Experiment: lr=1e-4, 5000 training images
│       └── events.out.tfevents.*   # Scalar logs (train/valid CE, IoU, total)
│
├── .gitignore                      # Excludes Dataset/, *.pth, __pycache__, etc.
└── README.md
```

> **Note:** The `Dataset/` folder (~553 MB of JPEG images + PNG masks) is excluded via `.gitignore`. Download Mapillary Vistas v1.2 and place it at `Dataset/` to reproduce training.

---

## Setup & Usage

### 1. Clone the repository

```bash
git clone https://github.com/Rakshithch/segnet-semantic-segmentation.git
cd segnet-semantic-segmentation
```

### 2. Install dependencies

```bash
pip install torch torchvision torchmetrics tensorboard matplotlib pillow pandas numpy
```

> Requires Python 3.9+ and a CUDA-capable GPU for training. CPU inference is also supported.

### 3. Obtain the dataset

Download [Mapillary Vistas v1.2](https://www.mapillary.com/dataset/vistas) and extract it so the directory structure matches:

```
Dataset/
├── training/
│   ├── images/     ← JPEG street images
│   └── instances/  ← PNG segmentation masks (values × 255)
├── validation/
│   ├── images/
│   └── instances/
└── testing/
    ├── images/
    └── instances/
```

### 4. Run the notebook

```bash
jupyter notebook SegNet.ipynb
```

Or open it directly in VS Code / JupyterLab. Run all cells sequentially — the notebook will:
1. Load and preview the dataset
2. Build the SegNet model
3. Train with Adam + composite loss
4. Log metrics to TensorBoard

### 5. Monitor training with TensorBoard

```bash
tensorboard --logdir=capstone_logs/run_1e_4_5000_images
```

Then open `http://localhost:6006` in your browser.

---

## Tech Stack

| Component         | Technology                        |
|-------------------|-----------------------------------|
| Language          | Python 3.11                       |
| Deep Learning     | PyTorch 2.x                       |
| Computer Vision   | torchvision                       |
| Metrics           | TorchMetrics (Jaccard Index)      |
| Experiment Tracking | TensorBoard                     |
| Data Handling     | PIL / Pillow, NumPy               |
| Visualisation     | Matplotlib                        |
| Data Processing   | Pandas                            |
| Hardware          | NVIDIA RTX 2060, CUDA 12.4        |
| Environment       | Jupyter Notebook, Windows 11      |

---

## Skills Demonstrated

**Deep Learning & Computer Vision**
- Semantic segmentation with encoder–decoder architectures
- SegNet implementation from scratch (no pretrained backbone)
- MaxPool index-based upsampling (lossless spatial information recovery)
- Multi-class pixel-wise classification (12 classes)
- Combined Cross-Entropy + IoU composite loss function design
- Batch Normalisation, LeakyReLU, Softmax activation

**PyTorch Engineering**
- Custom `nn.Module` subclassing (`SegNet`, `ConvBlock`)
- Custom `Dataset` class with class remapping and data augmentation hooks
- `DataLoader` with shuffle and batching
- `torch.save` / `torch.load` for model checkpointing
- GPU memory management (`torch.cuda.empty_cache`)
- `torch.no_grad()` context for efficient validation

**Experiment Design & Monitoring**
- TensorBoard scalar logging (`SummaryWriter`)
- Early stopping with configurable patience
- Per-batch and per-epoch metric tracking
- Training/validation curve analysis

**Data Engineering**
- Multi-split dataset management (train / validation / test)
- Custom mask label remapping from 66 → 12 classes
- Mapillary Vistas v1.2 format handling (PNG masks scaled ×255)
- Configurable dataset size limiting for rapid prototyping

**Software Engineering**
- Clean, modular, readable Python code in a research notebook
- Reproducible experiment runs with named checkpoints
- Version-controlled with Git, `.gitignore` best practices

---

## Author

**Rakshith C H**
GitHub: [https://github.com/Rakshithch](https://github.com/Rakshithch)

---

## License

This project is licensed under the MIT License.
