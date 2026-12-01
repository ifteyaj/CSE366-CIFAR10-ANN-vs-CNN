# Presentation Notes

## One-minute summary
We compared a fully connected network (ANN), a Baseline CNN, and an Improved CNN on CIFAR-10 (`60,000` small `32×32` colour images across `10` classes). Using the exact same `45,000 / 5,000` train-validation split (`seed=42`), `Adam` optimizer (`lr=0.001`), batch size (`64`), and `10` epochs on a Kaggle `GPU T4 x2`, the Baseline CNN reached **`67.73%`** test accuracy (`122,570` parameters, `39.65 s`) while the ANN reached **`47.50%`** (`1,707,274` parameters, `26.31 s`)—showing a **`+20.23%`** accuracy gain with nearly **14× fewer parameters**. Adding `BatchNormalization`, `Dropout(0.3)`, `padding="same"`, data augmentation, `ReduceLROnPlateau`, and `EarlyStopping` (`15` epochs) in our Improved CNN reduced overfitting and boosted test accuracy further to **`78.86%`** (`320,074` parameters, `125.56 s`).

## Simple explanations
- **Flattening:** the ANN turns the `32×32×3` image into one long list of `3,072` numbers. This loses the information about which pixels are next to each other.
- **Convolution:** a small `3×3` filter slides across the image and detects local patterns such as edges, corners, and colours regardless of position.
- **Pooling:** `MaxPooling2D` shrinks the feature maps by half, keeping the strongest signals and reducing computation.
- **BatchNormalization & Dropout:** `BatchNormalization` stabilizes layer values for faster learning, while `Dropout(0.3)` randomly turns off 30% of neurons during training so the network cannot memorize training images.
- **Data Augmentation:** `RandomFlip` and `RandomTranslation` create slightly varied training images on the fly without needing to collect new data.
- **Softmax output:** turns the 10 class scores into probabilities that add up to `1.0`.
- **Accuracy:** share of the 10,000 test images classified correctly (`47.50%`, `67.73%`, `78.86%`).
- **Precision:** of the images predicted as a class, how many were truly that class.
- **Recall:** of the images that truly belong to a class, how many were found.
- **F1-score:** a single number balancing precision and recall.
- **Confusion matrix:** a `10×10` grid showing correct counts on the diagonal and which classes get mixed up off the diagonal.

## Likely faculty questions
1. *Why is the CNN better than the ANN?* It keeps the 2D spatial layout and shares small `3×3` filters across the image, so our Baseline CNN beat the ANN by `+20.23` percentage points (`67.73%` vs `47.50%`) while using nearly 14× fewer parameters (`122,570` vs `1,707,274`).
2. *Why did the ANN train faster if it had more parameters?* The ANN took `26.31 s` vs the Baseline CNN's `39.65 s` because dense matrix multiplications are faster per step on a GPU than sliding 2D convolutions—even though the ANN's accuracy stayed much lower.
3. *How did you improve the CNN from `67.73%` to `78.86%`?* By addressing the overfitting we saw after Epoch 5 using `padding="same"`, `BatchNormalization`, `Dropout(0.3)`, horizontal flip/shift augmentation, `ReduceLROnPlateau`, and `EarlyStopping` (which restored Epoch 14 weights).
4. *Why did you change the reference code?* The reference notebook used different optimizers (`SGD` for ANN, `Adam` for CNN), had no validation split, and had a bug (`sns.heatmap(y_pred)` plotting raw probabilities instead of `confusion_matrix(y_test, y_pred_classes)`). We fixed all three.
5. *Why use a validation split?* Splitting `5,000` images from the `50,000` training set let us tune callbacks and monitor overfitting without ever touching the `10,000` official test images until final evaluation.
6. *Is the 65%/85% from the GitHub README correct?* No—inspecting the repository showed those README numbers were unverified (the reference CNN actually evaluated to `68.37%` in its notebook), so we report only our own measured Kaggle results (`47.50%`, `67.73%`, `78.86%`).
7. *Why were `cat`, `dog`, and `bird` still the hardest classes?* At tiny `32×32` resolution, animals share similar shapes and colours (e.g., `dog` vs `cat` or a standing `dog` vs `deer`), whereas rigid vehicles like `ship` (`0.8921` F1) and `automobile` (`0.8860` F1) have clearer shapes.

## Demo checklist
- [x] Notebook runs top to bottom in Kaggle (`CIFAR10-ANN-vs-CNN`)
- [x] Training curves visible (`training_curves_comparison.png`)
- [x] Confusion matrices visible (`confusion_matrices_comparison.png`)
- [x] Sample correct and incorrect predictions visible (`sample_predictions.png`)
- [x] 3-model comparison table and chart ready (`model_comparison.png`)
- [ ] Click **Save Version** and download `.ipynb` + `.png` figures from Kaggle Output
