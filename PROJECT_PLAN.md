# Project Plan

## Experiments
| ID | Model | Status | Required |
|---|---|---|---|
| A | ANN (fully connected) | Planned | Yes |
| B | Baseline CNN | Planned | Yes |
| C | Improved CNN | Planned | Optional |

## Fairness rules
- Same training/validation split for all models (seed 42).
- Same official test set, used only for final evaluation.
- Same optimizer, batch size, and epoch count for A and B.
- Training time measured the same way for every model.
- Nothing reported that was not produced by an actual run.

## Essential tasks (must finish)
1. Environment check on Kaggle GPU
2. Load data, explore, normalize, split
3. Build, train, evaluate ANN
4. Build, train, evaluate baseline CNN
5. Comparison table and graphs
6. Write results and report

## Optional tasks
- Improved CNN (only after A and B work)
- Extra visualizations
- Gradio or simple prediction interface

## Build order
1. Setup and environment check
2. Data exploration and split
3. ANN
4. Baseline CNN
5. Comparison
6. Improved CNN (if time allows)
7. Report and presentation notes

## Planned epochs
- ANN: 10 (same as CNN, for fairness)
- Baseline CNN: 10
- Improved CNN: up to 15 with early stopping (patience 3)