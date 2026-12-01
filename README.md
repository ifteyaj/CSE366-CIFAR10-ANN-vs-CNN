# CIFAR-10 Image Classification: ANN vs CNN

A university AI project comparing a fully connected neural network (ANN) and a convolutional neural network (CNN) on the CIFAR-10 image dataset.

**Research question:** Why do CNNs generally perform better than fully connected ANNs for image classification?

## Dataset
CIFAR-10: 60,000 colour images, 32×32 pixels, 10 classes
(airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck).
50,000 training images and 10,000 test images. The dataset is downloaded
automatically by `tensorflow.keras.datasets.cifar10.load_data()`.

## Models
- **A. ANN:** flatten the image, then Dense layers.
- **B. Baseline CNN:** convolution and pooling layers, then Dense layers.
- **C. Improved CNN (optional):** adds batch normalization, dropout, augmentation, early stopping.

## Environment
- Kaggle Notebook with GPU accelerator (training)
- Python, TensorFlow/Keras, NumPy, Matplotlib, Seaborn, scikit-learn

## Project files
| File | Purpose |
|---|---|
| PROGRESS.md | Completed and pending tasks |
| REFERENCE_ANALYSIS.md | Review of the reference notebook |
| PROJECT_PLAN.md | Experiments, fairness rules, plan |
| EXPERIMENT_CONFIG.md | Exact settings for each run |
| RESULTS.md | Measured results only |
| REPORT.md | Academic report draft |
| PRESENTATION_NOTES.md | Explanations and likely faculty questions |
| ISSUES.md | Errors and fixes |
| CODE_LOG.md | Step-by-step notebook code log and verified outputs |

## Status
Experiments, documentation logs, and exported Kaggle notebook (`notebook/cifar10-ann-vs-cnn.ipynb`) complete (`47.50%` ANN, `67.73%` Baseline CNN, `78.86%` Improved CNN). Final figures and final report upload pending (see placeholders in `figures/` and `report/`).