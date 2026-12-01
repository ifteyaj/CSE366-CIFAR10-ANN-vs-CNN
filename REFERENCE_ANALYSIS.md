# Reference Analysis

Source: `Image_Classification_ANN___CNN.ipynb` (uploaded notebook, Google Colab format, T4 GPU).
GitHub repo: Stephen5421/Image-Classification-using-ANN-CNN (only the README could be read, not the code).

## What the notebook does

| Item | ANN | CNN |
|---|---|---|
| Input | Flatten to 3,072 values | Keeps 32×32×3 image |
| Hidden layers | Dense(3000, ReLU), Dense(1000, ReLU) | Conv(32, 3×3) → MaxPool → Conv(64, 3×3) → MaxPool → Dense(64, ReLU) |
| Output | Dense(10, softmax) | Dense(10, softmax) |
| Optimizer | SGD (default settings) | Adam (default settings) |
| Loss | sparse_categorical_crossentropy | same |
| Epochs | 5 | 5 |
| Batch size | Not set (Keras default 32) | Not set (Keras default 32) |
| Validation split | None | None |
| Evaluation | classification_report on test set | model.evaluate on test set |
| Approx. parameters | ~12.2 million | ~167 thousand |

Preprocessing: labels reshaped from (N, 1) to (N,); pixels divided by 255.0.

## Reusable parts
- Dataset loading with `datasets.cifar10.load_data()`
- Label reshape
- Normalization
- `plot_sample` helper and class name list
- Model definitions as starting points
- `classification_report` code

## Problems to fix
1. **Unfair comparison:** ANN uses SGD, CNN uses Adam. Use the same optimizer for both.
2. **Very different model sizes:** the ANN has about 70 times more parameters. Note this in the report.
3. **Wrong confusion matrix:** `sns.heatmap(y_pred)` plots raw probabilities. Use `confusion_matrix(y_test, y_pred_classes)`.
4. **No validation split:** add 5,000 images from training data for validation.
5. **Missing outputs:** no training curves, training time, or correct/incorrect prediction views.
6. **Unverified claims in README:** the GitHub README reports ANN 65% and CNN 85%. These numbers are not supported by the notebook code. Do not cite them.

## Notes
- The notebook has no hyperparameter tuning and no saved checkpoints.
- The 5-epoch setting is short. It is acceptable for a baseline but should be stated as a limitation.