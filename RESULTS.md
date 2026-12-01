# Results

All values below are measured directly from our Kaggle `GPU T4 x2` runs (`TensorFlow 2.21.0`, `seed=42`, `45,000` train / `5,000` validation / `10,000` official test).

## Test results (official test set)

| Metric | ANN | Baseline CNN | Improved CNN |
|---|---|---|---|
| Parameters | 1,707,274 | 122,570 | 320,074 (319,626 trainable) |
| Test accuracy | 0.4750 (47.50%) | 0.6773 (67.73%) | 0.7886 (78.86%) |
| Test loss | 1.4676 | 1.0126 | 0.6065 |
| Precision (macro) | 0.4896 | 0.7071 | 0.7883 |
| Recall (macro) | 0.4750 | 0.6773 | 0.7886 |
| F1-score (macro) | 0.4761 | 0.6765 | 0.7859 |
| Training time | 26.31 seconds | 39.65 seconds | 125.56 seconds |
| Epochs run | 10 | 10 | 15 (best restored: Epoch 14) |

## Per-class results

### ANN Classification Report
```text
              precision    recall  f1-score   support

    airplane     0.5940    0.4740    0.5273      1000
  automobile     0.5659    0.6180    0.5908      1000
        bird     0.3682    0.3380    0.3525      1000
         cat     0.2979    0.4320    0.3527      1000
        deer     0.4230    0.4420    0.4323      1000
         dog     0.3960    0.2760    0.3253      1000
        frog     0.4870    0.5260    0.5058      1000
       horse     0.5688    0.4960    0.5299      1000
        ship     0.7238    0.5240    0.6079      1000
       truck     0.4713    0.6240    0.5370      1000

    accuracy                         0.4750     10000
   macro avg     0.4896    0.4750    0.4761     10000
weighted avg     0.4896    0.4750    0.4761     10000
```

### Baseline CNN Classification Report
```text
              precision    recall  f1-score   support

    airplane     0.8179    0.5750    0.6753      1000
  automobile     0.8907    0.7250    0.7993      1000
        bird     0.7925    0.3590    0.4942      1000
         cat     0.4273    0.6290    0.5089      1000
        deer     0.5851    0.7360    0.6519      1000
         dog     0.5936    0.5930    0.5933      1000
        frog     0.7256    0.7960    0.7592      1000
       horse     0.7658    0.7260    0.7454      1000
        ship     0.6682    0.8840    0.7611      1000
       truck     0.8039    0.7500    0.7760      1000

    accuracy                         0.6773     10000
   macro avg     0.7071    0.6773    0.6765     10000
weighted avg     0.7071    0.6773    0.6765     10000
```

### Improved CNN Classification Report
```text
              precision    recall  f1-score   support

    airplane     0.7748    0.8670    0.8183      1000
  automobile     0.8605    0.9130    0.8860      1000
        bird     0.7400    0.6660    0.7011      1000
         cat     0.6752    0.5780    0.6228      1000
        deer     0.8036    0.6750    0.7337      1000
         dog     0.7255    0.7030    0.7141      1000
        frog     0.7155    0.9030    0.7984      1000
       horse     0.8390    0.8340    0.8365      1000
        ship     0.8994    0.8850    0.8921      1000
       truck     0.8493    0.8620    0.8556      1000

    accuracy                         0.7886     10000
   macro avg     0.7883    0.7886    0.7859     10000
weighted avg     0.7883    0.7886    0.7859     10000
```

## Confusion matrices
- `confusion_matrices_comparison.png` (ANN vs Baseline CNN, using `confusion_matrix(y_test, y_pred_classes)`)

## Training curves
- `training_curves_comparison.png` (ANN vs Baseline CNN across 10 epochs)

## Sample predictions
- `sample_predictions.png` (5 correct and 5 incorrect Baseline CNN predictions alongside ANN predictions)
- `model_comparison.png` (3-model Official Test Accuracy and Test Loss bar charts)

## Notes on runs
- All three models ran cleanly in a single Kaggle `GPU T4 x2` session without restarts.
- For Experiment C (Improved CNN), `ReduceLROnPlateau` lowered learning rate to `0.0005` at Epoch 5 and `0.00025` at Epoch 9; `EarlyStopping(patience=3)` restored weights from the best epoch (Epoch 14: `val_accuracy: 0.7920`, `val_loss: 0.5914`).
- A harmless TensorFlow C++ `meta_optimizer.cc:967` warning printed at the start of Experiment C training with no impact on execution or results.
