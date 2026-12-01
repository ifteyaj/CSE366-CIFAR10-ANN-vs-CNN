# Code Log — CIFAR-10 ANN vs CNN

A step-by-step record of every Kaggle notebook cell used in `CIFAR10-ANN-vs-CNN`, why we wrote it, how it works, key lines, and the verified output from running it.

---

## Step 1: Environment and GPU Check
**Status:** Completed

### Code
```python
import tensorflow as tf
import numpy as np
import matplotlib
import seaborn as sns
import sklearn

print("TensorFlow version:", tf.__version__)
print("NumPy version:", np.__version__)
print("Matplotlib version:", matplotlib.__version__)
print("Seaborn version:", sns.__version__)
print("scikit-learn version:", sklearn.__version__)

gpus = tf.config.list_physical_devices("GPU")
print("GPUs detected:", len(gpus))
for gpu in gpus:
    print(" -", gpu)
```

### Why we used this code
- Confirms that only the five allowed libraries (`TensorFlow`, `NumPy`, `Matplotlib`, `Seaborn`, `scikit-learn`) are loaded and records exact software versions for the report.
- Verifies that TensorFlow actually detects the Kaggle GPU hardware before loading data or training models.

### Key lines
- `tf.config.list_physical_devices("GPU")`: queries TensorFlow for available GPU accelerators.

### Observed output
- TensorFlow `2.21.0`, NumPy `2.1.3`, Matplotlib `3.10.0`, Seaborn `0.13.2`, scikit-learn `1.6.1`
- GPUs detected: `2` (`/physical_device:GPU:0`, `/physical_device:GPU:1`)

---

## Step 2: Load CIFAR-10 and Verify Shapes
**Status:** Completed

### Code
```python
(X_train_full, y_train_full), (X_test, y_test) = tf.keras.datasets.cifar10.load_data()

print("X_train_full shape:", X_train_full.shape, "| dtype:", X_train_full.dtype)
print("y_train_full shape:", y_train_full.shape, "| dtype:", y_train_full.dtype)
print("X_test shape:", X_test.shape, "| dtype:", X_test.dtype)
print("y_test shape:", y_test.shape, "| dtype:", y_test.dtype)
print("Pixel range:", X_train_full.min(), "to", X_train_full.max())
print("Unique labels:", np.unique(y_train_full))
```

### Why we used this code
- Automatically downloads the official 60,000-image CIFAR-10 dataset (`50,000` training + `10,000` test) without needing manual uploads.
- Checks image dimensions (`32×32×3` = height × width × RGB colour channels), raw pixel range (`0–255`), and label format before preprocessing.

### Key lines
- `tf.keras.datasets.cifar10.load_data()`: downloads and unpacks CIFAR-10 into NumPy arrays.
- `np.unique(y_train_full)`: confirms all 10 class IDs (`0` through `9`) are present.

### Observed output
- `X_train_full`: `(50000, 32, 32, 3)`, `uint8`; `y_train_full`: `(50000, 1)`, `uint8`
- `X_test`: `(10000, 32, 32, 3)`, `uint8`; `y_test`: `(10000, 1)`, `uint8`
- Pixel range: `0 to 255`; Unique labels: `[0 1 2 3 4 5 6 7 8 9]`

---

## Step 3: Check Labels and Display Sample Images
**Status:** Completed

### Code
```python
import matplotlib.pyplot as plt

y_train_full = y_train_full.reshape(-1)
y_test = y_test.reshape(-1)

class_names = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck"
]

print("y_train_full new shape:", y_train_full.shape)
print("y_test new shape:", y_test.shape)

counts = np.bincount(y_train_full)
for idx, name in enumerate(class_names):
    print(f"Class {idx} ({name}): {counts[idx]} images")

plt.figure(figsize=(10, 4))
for i in range(10):
    plt.subplot(2, 5, i + 1)
    plt.imshow(X_train_full[i])
    plt.title(class_names[y_train_full[i]])
    plt.axis("off")
plt.tight_layout()
plt.show()
```

### Why we used this code
- Reuses the reference notebook's label flattening (`reshape(-1)`) and class-name mapping so labels are simple 1D integers instead of 2D columns.
- Verifies class balance across all 10 classes and visually inspects sample 32×32 images.

### Key lines
- `reshape(-1)`: converts `(N, 1)` label arrays into `(N,)`.
- `np.bincount(y_train_full)`: counts how many images belong to each class `0`–`9`.
- `plt.imshow(...)`: displays sample RGB images with their class names.

### Observed output
- `y_train_full`: `(50000,)`, `y_test`: `(10000,)`
- Exactly `5000` images in every class (`0` through `9`), confirming a balanced dataset.

---

## Step 4: Normalize Pixels and Create Train/Validation Split
**Status:** Completed

### Code
```python
from sklearn.model_selection import train_test_split

SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)

X_train_full_norm = X_train_full.astype("float32") / 255.0
X_test_norm = X_test.astype("float32") / 255.0

X_train, X_val, y_train, y_val = train_test_split(
    X_train_full_norm,
    y_train_full,
    test_size=5000,
    random_state=SEED,
    stratify=y_train_full
)

print("X_train:", X_train.shape, "| y_train:", y_train.shape)
print("X_val:  ", X_val.shape,   "| y_val:  ", y_val.shape)
print("X_test: ", X_test_norm.shape, "| y_test: ", y_test.shape)
print("Normalized range:", X_train.min(), "to", X_train.max(), "| dtype:", X_train.dtype)
```

### Why we used this code
- Scales pixels from `0–255` to `0.0–1.0` (`float32`) so gradient-based training is faster and numerically stable. Storing into new `_norm` arrays prevents accidentally dividing by `255.0` twice if the cell is re-run.
- Fixes the reference notebook's missing validation set by splitting 50,000 training images into `45,000` training + `5,000` validation (`seed=42`, stratified) while keeping `X_test_norm` untouched until final evaluation.

### Key lines
- `.astype("float32") / 255.0`: normalizes uint8 pixels to GPU-friendly 32-bit floats in `[0.0, 1.0]`.
- `train_test_split(..., test_size=5000, random_state=SEED, stratify=y_train_full)`: creates a reproducible, class-balanced 45,000 / 5,000 split.

### Observed output
- `X_train: (45000, 32, 32, 3)`, `X_val: (5000, 32, 32, 3)`, `X_test: (10000, 32, 32, 3)`
- Normalized range: `0.0 to 1.0`, `dtype: float32`

---

## Step 5: Build and Compile the ANN (Model A)
**Status:** Completed

### Code
```python
from tensorflow.keras import layers, models, optimizers

tf.keras.utils.set_random_seed(SEED)

ann_model = models.Sequential([
    layers.Input(shape=(32, 32, 3)),
    layers.Flatten(),
    layers.Dense(512, activation="relu"),
    layers.Dense(256, activation="relu"),
    layers.Dense(10, activation="softmax")
])

ann_model.compile(
    optimizer=optimizers.Adam(learning_rate=0.001),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

ann_model.summary()
```

### Why we used this code
- Implements Experiment A (`Flatten -> Dense(512) -> Dense(256) -> Dense(10)`) from `EXPERIMENT_CONFIG.md`.
- Fixes the reference notebook's unfair optimizer mismatch by using `Adam(learning_rate=0.001)`, the same optimizer used for the Baseline CNN.

### Key lines
- `layers.Flatten()`: converts each `32×32×3` image into a 1D vector of `3,072` numbers (losing 2D spatial layout).
- `layers.Dense(10, activation="softmax")`: outputs 10 class probabilities summing to `1.0`.
- `optimizers.Adam(learning_rate=0.001)`: fair optimizer shared between ANN and Baseline CNN.

### Observed output
- Total params: `1,707,274` (`6.51 MB`), all trainable (`dense`: `1,573,376`, `dense_1`: `131,328`, `dense_2`: `2,570`).

---

## Step 6: Train the ANN (Model A)
**Status:** Completed

### Code
```python
import time

start_time = time.perf_counter()
ann_history = ann_model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=10,
    batch_size=64,
    verbose=1
)
ann_train_time = time.perf_counter() - start_time
print(f"\nANN Training Time: {ann_train_time:.2f} seconds")
```

### Why we used this code
- Trains the ANN for 10 epochs with batch size 64 on the 45,000 training images while tracking validation loss/accuracy on the 5,000 validation images every epoch.
- Uses `time.perf_counter()` so training duration is measured identically across all models.

### Key lines
- `validation_data=(X_val, y_val)`: monitors generalization/overfitting per epoch without using the test set.
- `epochs=10, batch_size=64`: matches `EXPERIMENT_CONFIG.md` fairness rules.

### Observed output
- Epoch 1/10: `accuracy: 0.3203`, `loss: 1.8821`, `val_accuracy: 0.3370`, `val_loss: 1.8114`
- Epoch 10/10: `accuracy: 0.5182`, `loss: 1.3465`, `val_accuracy: 0.4678`, `val_loss: 1.4943`
- `ANN Training Time: 26.31 seconds`

---

## Step 7: Evaluate the ANN on the Official Test Set
**Status:** Completed

### Code
```python
from sklearn.metrics import classification_report, precision_score, recall_score, f1_score

ann_test_loss, ann_test_acc = ann_model.evaluate(X_test_norm, y_test, verbose=0)
ann_y_pred = ann_model.predict(X_test_norm, verbose=0)
ann_y_pred_classes = np.argmax(ann_y_pred, axis=1)

ann_prec = precision_score(y_test, ann_y_pred_classes, average="macro")
ann_rec = recall_score(y_test, ann_y_pred_classes, average="macro")
ann_f1 = f1_score(y_test, ann_y_pred_classes, average="macro")

print(f"ANN Test Loss:       {ann_test_loss:.4f}")
print(f"ANN Test Accuracy:   {ann_test_acc:.4f} ({ann_test_acc * 100:.2f}%)")
print(f"ANN Macro Precision: {ann_prec:.4f}")
print(f"ANN Macro Recall:    {ann_rec:.4f}")
print(f"ANN Macro F1-score:  {ann_f1:.4f}\n")

print("ANN Classification Report:")
print(classification_report(y_test, ann_y_pred_classes, target_names=class_names, digits=4))
```

### Why we used this code
- Performs the single final evaluation of the ANN on the untouched 10,000-image official test set.
- Produces macro precision, recall, F1-score, and a 10-class report for `RESULTS.md`.

### Key lines
- `ann_model.evaluate(X_test_norm, y_test)`: computes final test loss and test accuracy.
- `np.argmax(ann_y_pred, axis=1)`: converts predicted probabilities into class labels `0`–`9`.

### Observed output
- Test Loss: `1.4676`, Test Accuracy: `0.4750` (`47.50%`)
- Macro Precision: `0.4896`, Macro Recall: `0.4750`, Macro F1-score: `0.4761`

---

## Step 8: Build and Compile the Baseline CNN (Model B)
**Status:** Completed

### Code
```python
tf.keras.utils.set_random_seed(SEED)

cnn_model = models.Sequential([
    layers.Input(shape=(32, 32, 3)),
    layers.Conv2D(32, (3, 3), activation="relu"),
    layers.MaxPooling2D((2, 2)),
    layers.Conv2D(64, (3, 3), activation="relu"),
    layers.MaxPooling2D((2, 2)),
    layers.Conv2D(64, (3, 3), activation="relu"),
    layers.Flatten(),
    layers.Dense(64, activation="relu"),
    layers.Dense(10, activation="softmax")
])

cnn_model.compile(
    optimizer=optimizers.Adam(learning_rate=0.001),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

cnn_model.summary()
```

### Why we used this code
- Implements Experiment B from `EXPERIMENT_CONFIG.md`, preserving 2D spatial structure with `Conv2D` and `MaxPooling2D` before the `Dense` classification head.
- Uses the exact same random seed (`42`), optimizer (`Adam`, `lr=0.001`), and loss function as the ANN for a fair comparison.

### Key lines
- `layers.Conv2D(...)`: slides small `3×3` filters across the image to detect local spatial features (edges, textures).
- `layers.MaxPooling2D((2, 2))`: reduces spatial size by 2× while keeping the strongest feature activations.

### Observed output
- Total params: `122,570` (`478.79 KB`), all trainable (`conv2d`: `896`, `conv2d_1`: `18,496`, `conv2d_2`: `36,928`, `dense_3`: `65,600`, `dense_4`: `650`).

---

## Step 9: Train the Baseline CNN (Model B)
**Status:** Completed

### Code
```python
start_time = time.perf_counter()
cnn_history = cnn_model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=10,
    batch_size=64,
    verbose=1
)
cnn_train_time = time.perf_counter() - start_time
print(f"\nBaseline CNN Training Time: {cnn_train_time:.2f} seconds")
```

### Why we used this code
- Trains the Baseline CNN under the exact same conditions as the ANN (`10` epochs, `batch_size=64`, `45,000` training / `5,000` validation images) and measures wall-clock training time with `time.perf_counter()`.

### Key lines
- `validation_data=(X_val, y_val)`: checks generalization after each epoch without touching the test set.
- `epochs=10, batch_size=64`: identical training budget to the ANN for a fair comparison.

### Observed output
- Epoch 1/10: `accuracy: 0.4211`, `loss: 1.5805`, `val_accuracy: 0.4962`, `val_loss: 1.3844`
- Epoch 10/10: `accuracy: 0.7622`, `loss: 0.6875`, `val_accuracy: 0.6846`, `val_loss: 0.9899`
- `Baseline CNN Training Time: 39.65 seconds`

---

## Step 10: Evaluate the Baseline CNN on the Official Test Set
**Status:** Completed

### Code
```python
cnn_test_loss, cnn_test_acc = cnn_model.evaluate(X_test_norm, y_test, verbose=0)
cnn_y_pred = cnn_model.predict(X_test_norm, verbose=0)
cnn_y_pred_classes = np.argmax(cnn_y_pred, axis=1)

cnn_prec = precision_score(y_test, cnn_y_pred_classes, average="macro")
cnn_rec = recall_score(y_test, cnn_y_pred_classes, average="macro")
cnn_f1 = f1_score(y_test, cnn_y_pred_classes, average="macro")

print(f"Baseline CNN Test Loss:       {cnn_test_loss:.4f}")
print(f"Baseline CNN Test Accuracy:   {cnn_test_acc:.4f} ({cnn_test_acc * 100:.2f}%)")
print(f"Baseline CNN Macro Precision: {cnn_prec:.4f}")
print(f"Baseline CNN Macro Recall:    {cnn_rec:.4f}")
print(f"Baseline CNN Macro F1-score:  {cnn_f1:.4f}\n")

print("Baseline CNN Classification Report:")
print(classification_report(y_test, cnn_y_pred_classes, target_names=class_names, digits=4))
```

### Why we used this code
- Evaluates the trained Baseline CNN once on the untouched 10,000-image official test set using the exact same metrics as the ANN.

### Key lines
- `cnn_model.evaluate(X_test_norm, y_test)`: computes final test loss and test accuracy.
- `np.argmax(cnn_y_pred, axis=1)`: converts predicted probabilities into class labels `0`–`9`.

### Observed output
- Test Loss: `1.0126`, Test Accuracy: `0.6773` (`67.73%`)
- Macro Precision: `0.7071`, Macro Recall: `0.6773`, Macro F1-score: `0.6765`

---

## Step 11: Plot Training and Validation Curves (Both Models)
**Status:** Completed

### Code
```python
epochs_range = range(1, 11)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Accuracy plot
axes[0].plot(epochs_range, ann_history.history["accuracy"], "b--", label="ANN Train")
axes[0].plot(epochs_range, ann_history.history["val_accuracy"], "b-o", label="ANN Val")
axes[0].plot(epochs_range, cnn_history.history["accuracy"], "g--", label="CNN Train")
axes[0].plot(epochs_range, cnn_history.history["val_accuracy"], "g-o", label="CNN Val")
axes[0].set_title("Training & Validation Accuracy (ANN vs Baseline CNN)")
axes[0].set_xlabel("Epoch")
axes[0].set_ylabel("Accuracy")
axes[0].legend()
axes[0].grid(True, alpha=0.3)

# Loss plot
axes[1].plot(epochs_range, ann_history.history["loss"], "b--", label="ANN Train")
axes[1].plot(epochs_range, ann_history.history["val_loss"], "b-o", label="ANN Val")
axes[1].plot(epochs_range, cnn_history.history["loss"], "g--", label="CNN Train")
axes[1].plot(epochs_range, cnn_history.history["val_loss"], "g-o", label="CNN Val")
axes[1].set_title("Training & Validation Loss (ANN vs Baseline CNN)")
axes[1].set_xlabel("Epoch")
axes[1].set_ylabel("Loss")
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("training_curves_comparison.png", dpi=150, bbox_inches="tight")
plt.show()
```

### Why we used this code
- Fixes a missing piece of the reference notebook (no training curves) by plotting training and validation accuracy/loss for both models side by side across all 10 epochs.
- Saves the figure as `training_curves_comparison.png` in `/kaggle/working/` for the report and presentation.

### Key lines
- `ann_history.history[...]` / `cnn_history.history[...]`: accesses recorded per-epoch training and validation metrics.
- `plt.savefig("training_curves_comparison.png", ...)`: saves a high-resolution image for `REPORT.md` and slides.

### Observed output
- Saved `training_curves_comparison.png`. Visual plot confirms `CNN Val` leads `ANN Val` from Epoch 1 onward (~21% gap by Epoch 10), and `CNN Val` loss flattens after ~Epoch 4–5 while `CNN Train` loss keeps falling (moderate overfitting).

---

## Step 12: Create Fixed Confusion Matrices (Both Models)
**Status:** Completed

### Code
```python
from sklearn.metrics import confusion_matrix

ann_cm = confusion_matrix(y_test, ann_y_pred_classes)
cnn_cm = confusion_matrix(y_test, cnn_y_pred_classes)

fig, axes = plt.subplots(1, 2, figsize=(16, 6))

sns.heatmap(
    ann_cm, annot=True, fmt="d", cmap="Blues",
    xticklabels=class_names, yticklabels=class_names, ax=axes[0]
)
axes[0].set_title("ANN Confusion Matrix (Test Set)")
axes[0].set_xlabel("Predicted Label")
axes[0].set_ylabel("True Label")

sns.heatmap(
    cnn_cm, annot=True, fmt="d", cmap="Greens",
    xticklabels=class_names, yticklabels=class_names, ax=axes[1]
)
axes[1].set_title("Baseline CNN Confusion Matrix (Test Set)")
axes[1].set_xlabel("Predicted Label")
axes[1].set_ylabel("True Label")

plt.tight_layout()
plt.savefig("confusion_matrices_comparison.png", dpi=150, bbox_inches="tight")
plt.show()
```

### Why we used this code
- Fixes the reference notebook's bug (`sns.heatmap(y_pred)` plotted raw probabilities instead of a 10×10 confusion matrix).
- Uses `confusion_matrix(y_test, y_pred_classes)` for both ANN and Baseline CNN so we can see exact counts of correct predictions (diagonal) and which classes get confused with each other (off-diagonal).

### Key lines
- `confusion_matrix(y_test, ann_y_pred_classes)` and `confusion_matrix(y_test, cnn_y_pred_classes)`: builds the true 10×10 count grids.
- `sns.heatmap(..., annot=True, fmt="d", ...)`: prints integer counts inside each cell with readable class names.

### Observed output
- Saved `confusion_matrices_comparison.png`.
- ANN biggest confusions: `dog` → `cat` (`345` vs `276` correct), `automobile` → `truck` (`221`), `bird` → `deer` (`173`).
- Baseline CNN much stronger diagonal (`ship: 884`, `frog: 796`, `truck: 750`, `deer: 736`, `horse: 726`, `automobile: 725`); biggest remaining confusions: `dog` → `cat` (`248`), `airplane` → `ship` (`184`), `bird` → `cat` (`178`).

---

## Step 13: Show Sample Correct and Incorrect Predictions
**Status:** Completed

### Code
```python
correct_idx = np.where(cnn_y_pred_classes == y_test)[0][:5]
incorrect_idx = np.where(cnn_y_pred_classes != y_test)[0][:5]

fig, axes = plt.subplots(2, 5, figsize=(15, 6))

for i, idx in enumerate(correct_idx):
    axes[0, i].imshow(X_test[idx])
    axes[0, i].set_title(
        f"Correct\nTrue: {class_names[y_test[idx]]}\nCNN: {class_names[cnn_y_pred_classes[idx]]} | ANN: {class_names[ann_y_pred_classes[idx]]}",
        color="green", fontsize=9
    )
    axes[0, i].axis("off")

for i, idx in enumerate(incorrect_idx):
    axes[1, i].imshow(X_test[idx])
    axes[1, i].set_title(
        f"Incorrect\nTrue: {class_names[y_test[idx]]}\nCNN: {class_names[cnn_y_pred_classes[idx]]} | ANN: {class_names[ann_y_pred_classes[idx]]}",
        color="red", fontsize=9
    )
    axes[1, i].axis("off")

plt.tight_layout()
plt.savefig("sample_predictions.png", dpi=150, bbox_inches="tight")
plt.show()
```

### Why we used this code
- Shows concrete test images where the Baseline CNN succeeded and failed, along with what the ANN predicted on those same images, making error analysis visual and easy to explain during the demo.

### Key lines
- `np.where(cnn_y_pred_classes == y_test)[0][:5]`: finds the indices of the first 5 correct CNN test predictions.
- `np.where(cnn_y_pred_classes != y_test)[0][:5]`: finds the indices of the first 5 incorrect CNN test predictions.

### Observed output
- Saved `sample_predictions.png`.
- Top row (CNN correct): `cat`, `ship` (ANN said `truck`), `ship` (ANN said `airplane`), `frog` (ANN said `deer`), `frog`.
- Bottom row (CNN incorrect): `airplane` → `ship` (ANN `bird`), `airplane` → `deer` (ANN `cat`), `dog` → `deer` (ANN `automobile`), `ship` → `frog` (ANN `ship`), `airplane` → `bird` (ANN `airplane`).

---

## Step 14: Build and Compile the Improved CNN (Model C)
**Status:** Completed

### Code
```python
tf.keras.utils.set_random_seed(SEED)

improved_cnn = models.Sequential([
    layers.Input(shape=(32, 32, 3)),
    layers.RandomFlip("horizontal"),
    layers.RandomTranslation(0.1, 0.1),

    layers.Conv2D(32, (3, 3), padding="same", activation="relu"),
    layers.BatchNormalization(),
    layers.MaxPooling2D((2, 2)),

    layers.Conv2D(64, (3, 3), padding="same", activation="relu"),
    layers.BatchNormalization(),
    layers.MaxPooling2D((2, 2)),

    layers.Conv2D(64, (3, 3), padding="same", activation="relu"),
    layers.BatchNormalization(),
    layers.Dropout(0.3),

    layers.Flatten(),
    layers.Dense(64, activation="relu"),
    layers.BatchNormalization(),
    layers.Dropout(0.3),
    layers.Dense(10, activation="softmax")
])

improved_cnn.compile(
    optimizer=optimizers.Adam(learning_rate=0.001),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

improved_cnn.summary()
```

### Why we used this code
- Implements Experiment C from `EXPERIMENT_CONFIG.md` to reduce the overfitting seen in the Baseline CNN (`68.46%` val vs `76.22%` train accuracy) and improve test accuracy beyond `67.73%`.
- Adds Keras built-in data augmentation (`RandomFlip`, `RandomTranslation`), `BatchNormalization` for faster/more stable training, `padding="same"` to preserve edge features during shifts, and `Dropout(0.3)` for regularization.

### Key lines
- `layers.RandomFlip("horizontal")` & `layers.RandomTranslation(0.1, 0.1)`: augment training images on the fly (automatically disabled during validation/testing).
- `layers.BatchNormalization()`: normalizes layer outputs to stabilize and speed up learning.
- `layers.Dropout(0.3)`: randomly drops 30% of activations during training to prevent memorization.

### Observed output
- Total params: `320,074` (`1.22 MB`) — Trainable: `319,626` (`1.22 MB`), Non-trainable: `448` (`1.75 KB`, from `BatchNormalization` running statistics).

---

## Step 15: Train the Improved CNN (Model C)
**Status:** Completed

### Code
```python
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

early_stop = EarlyStopping(
    monitor="val_loss",
    patience=3,
    restore_best_weights=True,
    verbose=1
)

reduce_lr = ReduceLROnPlateau(
    monitor="val_loss",
    factor=0.5,
    patience=2,
    min_lr=1e-5,
    verbose=1
)

start_time = time.perf_counter()
improved_history = improved_cnn.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=15,
    batch_size=64,
    callbacks=[early_stop, reduce_lr],
    verbose=1
)
improved_train_time = time.perf_counter() - start_time
print(f"\nImproved CNN Training Time: {improved_train_time:.2f} seconds")
print(f"Epochs run: {len(improved_history.history['loss'])}")
```

### Why we used this code
- Trains the Improved CNN for up to 15 epochs with `batch_size=64` on the same train/validation split, using `EarlyStopping` (patience 3, restoring best weights) and `ReduceLROnPlateau` (halving LR on plateau) as planned in `EXPERIMENT_CONFIG.md`.

### Key lines
- `EarlyStopping(..., patience=3, restore_best_weights=True)`: stops early if `val_loss` stops improving and keeps the best epoch weights.
- `ReduceLROnPlateau(..., factor=0.5, patience=2)`: lowers the learning rate automatically when progress slows.

### Observed output
- Epoch 1/15: `accuracy: 0.4610`, `loss: 1.5318`, `val_accuracy: 0.5566`, `val_loss: 1.2402`
- `ReduceLROnPlateau` lowered LR to `0.0005` at Epoch 5, and to `0.00025` at Epoch 9.
- Best Epoch (14/15, restored by `EarlyStopping`): `accuracy: 0.7676`, `loss: 0.6706`, `val_accuracy: 0.7920`, `val_loss: 0.5914`
- Epoch 15/15: `accuracy: 0.7699`, `loss: 0.6609`, `val_accuracy: 0.7772`, `val_loss: 0.6347`
- `Improved CNN Training Time: 125.56 seconds`, `Epochs run: 15`

---

## Step 16: Evaluate the Improved CNN on the Official Test Set
**Status:** Completed

### Code
```python
imp_test_loss, imp_test_acc = improved_cnn.evaluate(X_test_norm, y_test, verbose=0)
imp_y_pred = improved_cnn.predict(X_test_norm, verbose=0)
imp_y_pred_classes = np.argmax(imp_y_pred, axis=1)

imp_prec = precision_score(y_test, imp_y_pred_classes, average="macro")
imp_rec = recall_score(y_test, imp_y_pred_classes, average="macro")
imp_f1 = f1_score(y_test, imp_y_pred_classes, average="macro")

print(f"Improved CNN Test Loss:       {imp_test_loss:.4f}")
print(f"Improved CNN Test Accuracy:   {imp_test_acc:.4f} ({imp_test_acc * 100:.2f}%)")
print(f"Improved CNN Macro Precision: {imp_prec:.4f}")
print(f"Improved CNN Macro Recall:    {imp_rec:.4f}")
print(f"Improved CNN Macro F1-score:  {imp_f1:.4f}\n")

print("Improved CNN Classification Report:")
print(classification_report(y_test, imp_y_pred_classes, target_names=class_names, digits=4))
```

### Why we used this code
- Evaluates the restored best weights (from Epoch 14) of the Improved CNN on the official 10,000-image test set using the exact same metrics as ANN and Baseline CNN.

### Key lines
- `improved_cnn.evaluate(X_test_norm, y_test)`: evaluates using Epoch 14 weights restored by `EarlyStopping`.
- `np.argmax(imp_y_pred, axis=1)`: extracts predicted class IDs `0`–`9`.

### Observed output
- Test Loss: `0.6065`, Test Accuracy: `0.7886` (`78.86%`)
- Macro Precision: `0.7883`, Macro Recall: `0.7886`, Macro F1-score: `0.7859`

---

## Step 17: Final 3-Model Comparison Chart and Summary Table
**Status:** Completed

### Code
```python
model_names = ["ANN", "Baseline CNN", "Improved CNN"]
accuracies = [ann_test_acc * 100, cnn_test_acc * 100, imp_test_acc * 100]
losses = [ann_test_loss, cnn_test_loss, imp_test_loss]
times = [ann_train_time, cnn_train_time, improved_train_time]
params = [ann_model.count_params(), cnn_model.count_params(), improved_cnn.count_params()]

print(f"{'Model':<15} | {'Params':>10} | {'Time (s)':>8} | {'Test Loss':>9} | {'Test Acc':>9}")
print("-" * 62)
for n, p, t, l, a in zip(model_names, params, times, losses, accuracies):
    print(f"{n:<15} | {p:>10,} | {t:>8.2f} | {l:>9.4f} | {a:>8.2f}%")

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
colors = ["steelblue", "seagreen", "darkorange"]

bars1 = axes[0].bar(model_names, accuracies, color=colors)
axes[0].set_title("Official Test Accuracy (%)")
axes[0].set_ylabel("Accuracy (%)")
axes[0].set_ylim(0, 100)
for bar, val in zip(bars1, accuracies):
    axes[0].text(bar.get_x() + bar.get_width() / 2, val + 1.5, f"{val:.2f}%", ha="center", fontweight="bold")

bars2 = axes[1].bar(model_names, losses, color=colors)
axes[1].set_title("Official Test Loss")
axes[1].set_ylabel("Loss")
for bar, val in zip(bars2, losses):
    axes[1].text(bar.get_x() + bar.get_width() / 2, val + 0.03, f"{val:.4f}", ha="center", fontweight="bold")

plt.tight_layout()
plt.savefig("model_comparison.png", dpi=150, bbox_inches="tight")
plt.show()
```

### Why we used this code
- Prints a clean comparison table and side-by-side bar chart inside the Kaggle notebook for all three models (`ANN`, `Baseline CNN`, `Improved CNN`) so the notebook is demo-ready before saving/exporting.

### Key lines
- `count_params()`: reads exact parameter count directly from each compiled Keras model.
- `plt.savefig("model_comparison.png", ...)`: saves the final 3-model comparison graphic.

### Observed output
- Saved `model_comparison.png`.
- Summary table confirmed:
  - `ANN`: `1,707,274` params | `26.31 s` | Loss `1.4676` | Acc `47.50%`
  - `Baseline CNN`: `122,570` params | `39.65 s` | Loss `1.0126` | Acc `67.73%`
  - `Improved CNN`: `320,074` params | `125.56 s` | Loss `0.6065` | Acc `78.86%`
