# CONVOLUTIONAL NEURAL NETWORK ON ROTATED IMAGES
# Centroid-Aligned Polar CNN (CAP-CNN): Geometric Invariance Under Rotation & Translation

A PyTorch implementation and empirical study evaluating the vulnerabilities of Standard Convolutional Neural Networks (CNNs) under affine transformations (rotation and spatial translation), alongside a custom **Centroid-Aligned Polar CNN (CAP-CNN)** designed to achieve geometric invariance without data augmentation.

---

##  Overview

Standard CNNs rely on Cartesian convolution kernels, making them inherently sensitive to image rotation and vulnerable to aliasing during spatial subsampling. When evaluated on out-of-distribution orientations (e.g., 90°–270° rotations), standard models suffer severe accuracy collapse.

This project implements and benchmarks **CAP-CNN**, an architecture that neutralizes spatial shifts and converts rotational transformations into linear shifts prior to feature extraction.

---

##  Model Architectures

### 1. Standard Baseline CNN (`StandardCNN`)
* **Feature Extractor:** Two blocks of standard $3\times3$ `Conv2d` (16 and 32 channels) with ReLU activations and $2\times2$ `MaxPool2d`.
* **Classifier:** Flattened feature map ($1568$ units) $\rightarrow$ `Linear(1568, 128)` $\rightarrow$ `ReLU` $\rightarrow$ `Linear(128, 10)`.
* **Total Parameters:** `206,922`

### 2. Centroid-Aligned Polar CNN (`CAP_CNN`)
* **Centroid Alignment Layer (`CentroidAlignLayer`):** Computes first-order spatial image moments ($m_{00}, m_{10}, m_{01}$) to dynamically recenter the object via bilinear grid sampling, neutralizing spatial translations.
* **Polar Coordinate Mapping (`PolarTransformLayer`):** Maps Cartesian $(x, y)$ coordinates onto a $64 \times 64$ polar grid $(r, \theta)$ ($r \in [0.05, 1.0]$, $\theta \in [0, 2\pi]$), converting image rotations into periodic linear shifts along the angular axis ($\theta$).
* **Circular Convolution Blocks (`CircularConvBlock`):** Three blocks (32, 64, and 128 channels) using **circular padding** along the angular dimension ($\theta$) and zero padding along the radial dimension ($r$), paired with `BatchNorm2d` and ReLU.
* **Anti-Aliased Subsampling (`BlurPool2d`):** Replaces standard max-pooling with a $3\times3$ binomial low-pass filter ($\frac{1}{16}[1, 2, 1]^T[1, 2, 1]$) before strided downsampling to prevent high-frequency aliasing.
* **Global Angular Pooling & Classifier:** Applies global max-pooling across the angular axis ($\theta$) to yield a rotation-invariant representation ($128 \times 8$), followed by `Linear(1024, 256)` $\rightarrow$ `BatchNorm1d` $\rightarrow$ `ReLU` $\rightarrow$ `Dropout(0.25)` $\rightarrow$ `Linear(256, 10)`.
* **Total Parameters:** `358,378`

---

##  Experimental Results (MNIST)

Both models were trained exclusively on **unrotated, centered (0°) MNIST** images (`Adam`, `lr=0.001`, `CrossEntropyLoss`) and evaluated across unseen geometric transformations without test-time augmentation.

### 1. Isolated Rotation Robustness ($0^\circ$ to $360^\circ$, $0\text{ px}$ shift)

| Rotation Angle | Standard CNN Acc (%) | CAP-CNN Acc (%) | Standard CNN Macro F1 (%) | CAP-CNN Macro F1 (%) |
| :---: | :---: | :---: | :---: | :---: |
| **0° / 360°** | **99.07%** | 97.80% | **99.06%** | 97.76% |
| **30°** | 78.48% | **94.91%** | 78.86% | **94.84%** |
| **60°** | 23.30% | **97.04%** | 21.09% | **96.99%** |
| **90°** | 12.42% | **97.58%** | 9.36% | **97.54%** |
| **120°** | 21.45% | **95.40%** | 19.39% | **95.34%** |
| **150°** | 35.45% | **97.01%** | 34.57% | **96.96%** |
| **180°** | 37.66% | **97.66%** | 36.60% | **97.62%** |
| **210°** | 31.21% | **94.80%** | 28.46% | **94.71%** |
| **240°** | 17.27% | **96.42%** | 15.68% | **96.35%** |
| **270°** | 11.80% | **97.33%** | 8.38% | **97.27%** |
| **300°** | 28.12% | **94.32%** | 27.25% | **94.23%** |
| **330°** | 84.72% | **96.95%** | 84.60% | **96.90%** |
| **Mean (0°–360°)** | **44.62%** | **96.54%** | — | — |

* **Key Finding:** Across full $360^\circ$ rotations, CAP-CNN improves mean accuracy by **+51.92%** and maintains a worst-case accuracy of **94.32%** (at $300^\circ$), whereas Standard CNN drops to **11.80%** (at $270^\circ$).

---

### 2. Translation Robustness ($1\text{ px}$ to $4\text{ px}$ diagonal shifts at $0^\circ$)

| Diagonal Shift $(dx, dy)$ | Standard CNN Acc (%) | CAP-CNN Acc (%) | Standard CNN Macro F1 (%) | CAP-CNN Macro F1 (%) |
| :---: | :---: | :---: | :---: | :---: |
| **(1, 1) px** | **97.66%** | 95.04% | **97.65%** | 94.93% |
| **(2, 2) px** | 82.07% | **84.80%** | 82.31% | **84.70%** |
| **(3, 3) px** | 45.50% | **64.66%** | 43.47% | **64.65%** |
| **(4, 4) px** | 17.54% | **40.98%** | 14.97% | **38.94%** |
| **Mean (1–4 px)** | **60.69%** | **71.37%** | — | — |

---

### 3. Combined Rotation + Translation ($2\text{ px}$ offset: $\Delta x=+2, \Delta y=-2$)

* **0°:** Standard CNN (`89.15%`) vs. CAP-CNN (`86.99%`)
* **90°:** Standard CNN (`16.95%`) vs. CAP-CNN (**`83.83%`**)
* **180°:** Standard CNN (`25.41%`) vs. CAP-CNN (**`84.60%`**)
* **270°:** Standard CNN (`7.70%`) vs. CAP-CNN (**`82.82%`**)

---

##  Tech Stack & Dependencies

* **Deep Learning:** `torch`, `torchvision`
* **Model Inspection:** `torchinfo`, `torchview`, `torchsummary`, `graphviz`
* **Data & Metrics:** `numpy`, `pandas`, `scikit-learn`
* **Visualization:** `matplotlib`, `seaborn`

---

##  Usage

1. **Install Dependencies:**
   ```bash
   pip install torch torchvision torchinfo torchview graphviz numpy pandas scikit-learn matplotlib seaborn
