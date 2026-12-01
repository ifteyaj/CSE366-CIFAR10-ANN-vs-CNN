# Issues Log

Record every error, unexpected output, or change of plan.

| Date | Step | Problem | Cause | Fix | Status |
|---|---|---|---|---|---|
| 2026-12-01 | Setup | GPU not visible under Accelerator after Persona verification | Open notebook session had not refreshed verification state | Refreshed session and selected `GPU T4 x2` | Resolved |
| 2026-12-01 | Step 15 (Improved CNN) | Red `meta_optimizer.cc:967` LayoutOptimizer stderr warning at Epoch 1 | TensorFlow C++ graph optimizer skipped one internal NHWC-to-NCHW layout pass on Dropout | Harmless; GPU training completed normally at 11 ms/step | Closed (No action needed) |

## Known issues from the reference notebook
| Issue | Impact | Planned fix |
|---|---|---|
| SGD for ANN, Adam for CNN | Unfair comparison | Same optimizer for both |
| `sns.heatmap(y_pred)` | Plots probabilities, not a confusion matrix | Use `confusion_matrix(y_test, y_pred_classes)` |
| No validation split | Cannot monitor overfitting | Split 5,000 images from training set |
| Batch size not set | Hidden setting | Set explicitly (64) |
| README accuracy values unverified | Possible false claims in report | Do not cite; use own results |