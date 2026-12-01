# CIFAR-10 Image Classification: ANN vs CNN

A university AI project comparing a fully connected Artificial Neural Network (ANN) and Convolutional Neural Networks (CNNs) on the CIFAR-10 image dataset under controlled training conditions.

**Research question:** Why do CNNs generally perform better than fully connected ANNs for image classification?

## Dataset
- **CIFAR-10:** 60,000 colour RGB images (`32×32×3`), 10 balanced classes (`airplane`, `automobile`, `bird`, `cat`, `deer`, `dog`, `frog`, `horse`, `ship`, `truck`).
- **Split:** `45,000` training / `5,000` validation (`seed=42`, stratified) / `10,000` official test set (used only for final evaluation).

## Measured Results (Official Test Set, `10,000` Images)
| Model | Parameters | Epochs | Training Time | Test Loss | Test Accuracy | Macro F1 |
|---|---|---|---|---|---|---|
| **ANN** (`Flatten → Dense(512) → Dense(256) → Dense(10)`) | `1,707,274` | `10` | `26.31 s` | `1.4676` | **`47.50%`** | `0.4761` |
| **Baseline CNN** (`3× Conv2D + 2× MaxPool → Dense(64) → Dense(10)`) | `122,570` | `10` | `39.65 s` | `1.0126` | **`67.73%`** | `0.6765` |
| **Improved CNN** (`+ Augmentation, BatchNorm, Dropout, Callbacks`) | `320,074` | `15` (best: 14) | `125.56 s` | `0.6065` | **`78.86%`** | `0.7859` |

## Environment
- Kaggle Notebook (`GPU T4 x2`)
- TensorFlow `2.21.0`, NumPy `2.1.3`, Matplotlib `3.10.0`, Seaborn `0.13.2`, scikit-learn `1.6.1`

## Repository Contents
| File | Purpose |
|---|---|
| `notebook/cifar10-ann-vs-cnn.ipynb` | Final Kaggle notebook with all runs and visualizations |
| `RESULTS.md` | Full test metrics and per-class classification reports |
| `CODE_LOG.md` | Step-by-step log of every notebook cell, rationale, and output |
| `EXPERIMENT_CONFIG.md` | Exact architecture and hyperparameter configurations |
| `REFERENCE_ANALYSIS.md` | Review and fixes over the reference notebook |
| `PROJECT_PLAN.md` | Experimental design and fairness rules |
| `PROGRESS.md` | Project task checklist |
| `PRESENTATION_NOTES.md` | Concise explanations and faculty Q&A notes |
| `ISSUES.md` | Logged issues and resolutions |
