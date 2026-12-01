# Experiment Configuration

Fill each section before its training run. Do not change settings after a run without logging it in ISSUES.md or PROGRESS.md.

## Common settings
| Setting | Value |
|---|---|
| Dataset | CIFAR-10 (Keras built-in) |
| Random seed | 42 |
| Train / validation split | 45,000 / 5,000 (from the 50,000 training images) |
| Test set | 10,000 official test images (final evaluation only) |
| Normalization | Divide pixels by 255.0 |
| Batch size | 64 (confirmed) |
| Loss | sparse_categorical_crossentropy |
| Optimizer | Adam, learning rate 0.001 (same for ANN and baseline CNN) |

## Experiment A: ANN
| Setting | Value |
|---|---|
| Input | Flatten (32, 32, 3) → 3,072 |
| Hidden layers | Dense(512, ReLU), Dense(256, ReLU) |
| Output | Dense(10, softmax) |
| Epochs | 10 |
| Parameters | 1,707,274 (all trainable) |
| Training time | 26.31 seconds |

## Experiment B: Baseline CNN
| Setting | Value |
|---|---|
| Layers | Conv(32, 3×3, ReLU), MaxPool(2×2), Conv(64, 3×3, ReLU), MaxPool(2×2), Conv(64, 3×3, ReLU) |
| Head | Flatten, Dense(64, ReLU), Dense(10, softmax) |
| Epochs | 10 |
| Parameters | 122,570 (all trainable) |
| Training time | 39.65 seconds |

## Experiment C: Improved CNN (optional)
| Setting | Value |
|---|---|
| Changes from B | `padding="same"`, `BatchNormalization`, `Dropout(0.3)`, `RandomFlip("horizontal")`, `RandomTranslation(0.1, 0.1)`, `EarlyStopping(patience=3, restore_best_weights=True)`, `ReduceLROnPlateau(factor=0.5, patience=2)` |
| Epochs | Up to 15 (15 run; best weights restored from Epoch 14) |
| Parameters | 320,074 (319,626 trainable, 448 non-trainable) |
| Training time | 125.56 seconds |