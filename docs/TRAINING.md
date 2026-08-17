# Training

This document records the training protocol for **MOOSE YOLOX-S EXP01**.

## 1. Objective

The goal was to adapt an official COCO-pretrained YOLOX-S detector to aerial UAV person detection while preserving a leakage-safe evaluation protocol.

The model contains one class:

```text
person
```

## 2. Upstream implementation

Framework:

```text
YOLOX
```

Exact source commit:

```text
6ddff4824372906469a7fae2dc3206c7aa4bbaee
```

## 3. Initialization

```text
Architecture: YOLOX-S
Initialization: official COCO-pretrained YOLOX-S weights
```

The same COCO model is used as the frozen baseline.

## 4. Experiment configuration

Tracked file:

```text
configs/moose_yolox_s_640_exp01.py
```

| Parameter | EXP01 |
|---|---:|
| Classes | 1 |
| Input / test size | 640 × 640 |
| Multi-scale range | 0 |
| Max epochs | 300 |
| Warmup epochs | 5 |
| No-augmentation epochs | 15 |
| Base LR per image | 0.01 / 64 |
| Scheduler | `yoloxwarmcos` |
| Minimum LR ratio | 0.05 |
| EMA | enabled |
| Weight decay | 5e-4 |
| Momentum | 0.9 |
| Evaluation interval | 10 epochs |
| Test confidence | 0.01 |
| NMS | 0.65 |

`multiscale_range = 0` fixes training at 640 × 640.

## 5. Augmentation

| Augmentation | Value |
|---|---:|
| Mosaic probability | 1.0 |
| MixUp probability | 1.0 |
| HSV probability | 1.0 |
| Horizontal flip | 0.5 |
| Degrees | 10 |
| Translate | 0.1 |
| Mosaic scale | 0.1–2.0 |
| MixUp scale | 0.5–1.5 |
| Shear | 2 |

The final 15 epochs use the YOLOX no-augmentation phase.

## 6. Data

Training:

```text
3,701 images
65,418 person annotations
```

Validation:

```text
1,139 images
12,892 person annotations
```

Frozen test data was excluded from training and checkpoint selection.

## 7. Portable data path

Default:

```text
datasets/processed/moose_v1_coco
```

Override:

```bash
export MOOSE_DATA_DIR=/absolute/path/to/moose_v1_coco
```

## 8. Training wrapper

```text
training/train_yolox.py
```

Example:

```bash
python training/train_yolox.py   --yolox-root /path/to/YOLOX   --data-dir datasets/processed/moose_v1_coco   --checkpoint /path/to/yolox_s.pth   --batch-size 8
```

Original effective training environment:

```text
1 × NVIDIA T4
batch size = 8
FP16 enabled
dataset cache = RAM
```

The wrapper configures:

```text
MOOSE_DATA_DIR
PYTHONPATH
TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
```

## 9. Interrupted-session recovery

Kaggle runtime/persistence interruptions required checkpoint resume. With newer PyTorch behavior, resume required:

```bash
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
```

The final run reached epoch 300.

## 10. Model selection

Best checkpoint:

```text
epoch 295
```

Best combined validation AP50:95:

```text
0.11954898086854909
```

Approximate corresponding metrics:

```text
AP50  ≈ 0.396
AP75  ≈ 0.029
AR100 ≈ 0.228
```

Metrics slightly declined after epoch 295, so epoch 295 was retained rather than simply using epoch 300.

## 11. Training history

```text
results/metrics/exp01_validation_history.csv
figures/exp01_validation_history.png
```

Regenerate the plot with:

```bash
python evaluation/make_final_figures.py
```

## 12. Final checkpoint

Private/local artifact:

```text
artifacts/private/yolox_s_moose_exp01_best.pth
```

SHA-256:

```text
67a05fa5a33f23460a4f57a689c489c9fe4c5a7b14ffeb85bc15470a360d5816
```

## 13. Reproducibility limitation

The original run used:

```text
seed = None
```

Therefore bit-for-bit retraining is not guaranteed. The exact architecture, source commit, splits, parameters, selection rule, final metrics and artifact hashes are preserved, but a new run may not produce the identical checkpoint.

## 14. Evaluation integrity

Frozen tests were not used to choose augmentation, learning rate, training duration, checkpoint or preferred confidence threshold.

Per-sequence NTUT analysis was performed only after training to understand failures.

## 15. Experiment status

EXP01 is retained as a reproducible V1 research/prototype baseline. Future experiments should be versioned separately instead of overwriting this configuration and result set.
