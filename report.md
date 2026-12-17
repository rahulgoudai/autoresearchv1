# Fashion-MNIST Hybrid Autoresearch Report

## Executive Summary
**Two-stage improvement found:** Stage 1 Optuna moved validation from **88.93%** to **89.61%** (+0.69 pp), and Stage 2 Diagnostic LLM (2/10 accepted) pushed validation to **91.57%** (+1.96 pp over Stage 1; **+2.64 pp** total). Official test accuracy moved from **88.33%** (Baseline) → **89.22%** (Stage 1) → **90.95%** (Stage 2, **+2.62 pp** total).

## Three-Stage Comparison (3 Seeds)

| Metric | Initial Baseline | Stage 1 Optuna Best | Stage 2 LLM Best |
| --- | --- | --- | --- |
| Validation Avg | 88.93% | 89.61% (+0.69 pp) | 91.57% (+2.64 pp) |
| Validation Seeds ([1, 2, 3]) | 89.17%, 88.73%, 88.88% | 89.71%, 89.89%, 89.24% | 91.50%, 91.80%, 91.42% |
| Train Avg / Gap | 96.69% (+7.76 pp) | 98.66% (+9.05 pp) | 96.84% (+5.27 pp) |
| Official Test Avg | 88.33% | 89.22% (+0.89 pp) | 90.95% (+2.62 pp) |
| Official Test Seeds ([1, 2, 3]) | 88.43%, 88.29%, 88.27% | 89.24%, 89.40%, 89.02% | 90.83%, 91.10%, 90.93% |
| Parameter Count | 206922 | 878730 | 2053130 |

## Stage 1 Optuna Insights
- **Trials:** 9 completed, 16 pruned (total 25).
- **Winning Stage 1 config:** `{"learning_rate": 0.001, "batch_size": 128, "optimizer": "adamw", "num_filters": 64, "dropout": 0.0}`
- **Parameter importances (computed):** `{"num_filters": 0.3101, "batch_size": 0.277, "dropout": 0.277, "learning_rate": 0.0804, "optimizer": 0.0553}`

### Stage 2 Winning Architectural Changes
- Observed code features in winning `train_model.py`: BatchNorm layers, learning-rate scheduling, weight decay, residual/skip-style tensor addition (check code).
- Run 2 (`exploit`, val=91.33%): Adding BatchNorm2d after convolutions, a CosineAnnealingLR scheduler with AdamW, and slight weight decay while keeping the successful 64-base-filter architecture will improve training stability and optimization, pushing validation accuracy past 91.5%.
- Run 5 (`explore`, val=91.57%): Adding residual (skip) connections around the convolutional blocks and label smoothing in CrossEntropyLoss will improve gradient flow, reduce overfitting, and increase the 3-seed validation accuracy past the 91.5% target.

## Stage 2 Experiment Log (`results.csv`)

| Run | Strategy | Status | Seed 1 Val | 3-Seed Avg Val | Avg Gap | Params | Time (s) | Hypothesis |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | `explore` | rejected_screen | 88.72% | — | +3.10 pp | 149962 | 32.76 | Adding BatchNormalization, residual/skip connections or Global Average Pooling along with a CosineAnnealingLR learning rate scheduler and moderate weight decay will improve representation capacity and generalization, pushing validation accuracy past the 91.5% target. |
| 2 | `exploit` | accepted | 91.39% | 91.33% | +6.74 pp | 1868234 | 164.61 | Adding BatchNorm2d after convolutions, a CosineAnnealingLR scheduler with AdamW, and slight weight decay while keeping the successful 64-base-filter architecture will improve training stability and optimization, pushing validation accuracy past 91.5%. |
| 3 | `explore` | rejected_screen | 86.12% | — | +0.65 pp | 1868234 | 63.17 | Adding strong data augmentations (RandomCrop and RandomHorizontalFlip) in the training loop along with label smoothing in the CrossEntropyLoss will further regularize the network and boost the 3-seed validation accuracy past the 91.5% threshold. |
| 4 | `exploit` | rejected | 91.40% | 91.12% | +5.66 pp | 3420154 | 318.07 | Increasing num_filters to 80 and fine-tuning learning rate to 0.0025 with label smoothing will slightly increase network capacity and regularization, boosting validation accuracy past 91.5%. |
| 5 | `explore` | accepted | 91.50% | 91.57% | +5.27 pp | 2053130 | 280.66 | Adding residual (skip) connections around the convolutional blocks and label smoothing in CrossEntropyLoss will improve gradient flow, reduce overfitting, and increase the 3-seed validation accuracy past the 91.5% target. |
| 6 | `exploit` | rejected_screen | 91.35% | — | +5.72 pp | 2053130 | 93.83 | Tuning learning rate to 0.0022 and dropout to 0.1 on the current ResNetCNN architecture will squeeze out slightly higher accuracy and stabilize training across all seeds. |
| 7 | `explore` | rejected_screen | 85.10% | — | +0.89 pp | 2053130 | 112.94 | Adding dynamic batch-level data augmentations (RandomCrop and RandomHorizontalFlip) to the training pipeline will improve feature robustness and generalization on Fashion-MNIST, raising the 3-seed average validation accuracy above 91.5%. |
| 8 | `exploit` | crashed | — | — | — | — | 0.00 | Increasing num_filters to 72 and adding a small learning rate warmup along with optimized weight decay on the established ResNetCNN architecture will push the 3-seed validation accuracy even higher above the 91.5% target. |
| 9 | `explore` | rejected_screen | 85.10% | — | +0.89 pp | 2053130 | 92.17 | Adding fast torchvision.transforms.v2 data augmentation (RandomCrop with padding and RandomHorizontalFlip) to the training batch pipeline will improve representation robustness, prevent overfitting, and lift the 3-seed validation accuracy further above 91.5% while remaining well within the 120-second per-seed timeout. |
| 10 | `exploit` | rejected_screen | 91.01% | — | +4.96 pp | 2053130 | 87.96 | Fine-tuning the initial learning rate to 0.0022 and maintaining the robust ResNetCNN residual architecture with label smoothing and CosineAnnealingLR will further improve optimization trajectory, consistently exceeding the 91.5% 3-seed validation accuracy target. |

## Artifacts & Usage
- **Progress plot:** [progress.png](progress.png)
- **API usage (2026-12-17):** 27 requests, 15 retries, 89142 total tokens logged in `api_usage.json`.

![Hybrid Autoresearch Progress](progress.png)
