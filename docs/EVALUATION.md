# Evaluation

This document describes the evaluation protocol and final results for **MOOSE YOLOX-S EXP01**.

## 1. Principles

Evaluation was designed around:

- a frozen COCO-pretrained baseline;
- frozen independent test partitions;
- source-specific validation;
- sequence-level NTUT analysis;
- operational precision/recall analysis;
- qualitative comparison;
- explicit reporting of regressions and domain shift.

## 2. Generic evaluator

Script:

```text
evaluation/evaluate_detector.py
```

It performs YOLOX inference on a COCO-format person dataset and stores prediction, ground-truth and metric JSON outputs.

## 3. Baseline frozen-test results

### NTUT

```text
AP50:95 = 0.103136
AP50    = 0.336854
AP75    = 0.032619
AR100   = 0.177886
```

### Small Object

```text
AP50:95 = 0.002778
AP50    = 0.010614
AP75    = 0.001800
AR100   = 0.014238
```

## 4. EXP01 frozen-test results

### NTUT

```text
AP50:95 = 0.044668
AP50    = 0.144178
AP75    = 0.017709
AR100   = 0.092199
```

Inference + postprocess on the T4 evaluation environment was approximately 17.18 ms/image.

### Small Object

```text
AP50:95 = 0.120609
AP50    = 0.295729
AP75    = 0.082341
AR100   = 0.162724
```

Inference + postprocess was approximately 17.16 ms/image.

## 5. Frozen-test comparison

| Dataset | Metric | Baseline | EXP01 |
|---|---|---:|---:|
| NTUT | AP50:95 | 0.1031 | 0.0447 |
| NTUT | AP50 | 0.3369 | 0.1442 |
| Small Object | AP50:95 | 0.0028 | 0.1206 |
| Small Object | AP50 | 0.0106 | 0.2957 |

The Small Object test shows a large improvement over the generic COCO detector. The aggregate NTUT score regresses, which required sequence-level investigation.

## 6. Source-specific validation

### NTUT validation

Baseline:

```text
AP50:95 = 0.050564
AP50    = 0.195236
AP75    = 0.009182
AR100   = 0.128101
```

EXP01:

```text
AP50:95 = 0.134876
AP50    = 0.403084
AP75    = 0.042383
AR100   = 0.251044
```

### Small Object validation

EXP01:

```text
AP50:95 = 0.113898
AP50    = 0.409736
AP75    = 0.018457
AR100   = 0.217405
```

Fine-tuning improved both validation domains. The NTUT test regression is therefore sequence-specific domain shift rather than a general failure on NTUT.

## 7. NTUT per-sequence analysis

Script:

```text
evaluation/analyze_ntut_sequences.py
```

| Sequence | Images | Persons | Baseline AP50:95 | EXP01 AP50:95 |
|---|---:|---:|---:|---:|
| Drone_004 | 506 | 1,397 | 0.031720 | 0.254149 |
| Drone_014 | 720 | 10,437 | 0.140532 | 0.009989 |
| Drone_024 | 281 | 2,838 | 0.025197 | 0.074979 |
| Drone_050 | 425 | 1,006 | 0.004746 | 0.006975 |

`Drone_014` contains roughly two thirds of NTUT test persons and dominates the aggregate regression.

## 8. Operational precision / recall / F1

Script:

```text
evaluation/precision_recall_sweep.py
```

Matching threshold:

```text
IoU >= 0.50
```

### NTUT validation

| Confidence | Precision | Recall | F1 |
|---:|---:|---:|---:|
| 0.01 | 17.2% | 63.6% | 27.1% |
| 0.03 | 23.6% | 59.1% | 33.8% |
| 0.05 | 27.6% | 57.0% | 37.2% |
| 0.10 | 34.2% | 53.9% | 41.9% |
| 0.20 | 42.3% | 49.4% | 45.6% |
| 0.30 | 48.9% | 45.7% | 47.2% |
| 0.40 | 54.3% | 41.9% | 47.3% |
| 0.50 | 60.2% | 37.3% | 46.1% |

### Small Object validation

| Confidence | Precision | Recall | F1 |
|---:|---:|---:|---:|
| 0.01 | 14.9% | 59.6% | 23.8% |
| 0.03 | 22.6% | 57.1% | 32.4% |
| 0.05 | 26.6% | 55.5% | 36.0% |
| 0.10 | 32.8% | 53.4% | 40.6% |
| 0.20 | 43.3% | 49.4% | 46.2% |
| 0.30 | 54.9% | 45.4% | 49.7% |
| 0.40 | 65.5% | 41.2% | 50.6% |
| 0.50 | 75.4% | 34.8% | 47.7% |

These values show why person detection should not be summarized as one universal “accuracy” value.

## 9. Figures

Tracked figures:

```text
figures/frozen_test_AP50_comparison.png
figures/frozen_test_AP50_95_comparison.png
figures/exp01_validation_history.png
figures/small_object_gt_vs_baseline_vs_exp01.png
```

Regeneration:

```bash
python evaluation/make_final_figures.py
```

NTUT qualitative imagery remains private because redistribution rights are unresolved.

## 10. Evaluation integrity

Frozen tests were not used for model selection. The NTUT sequence-level analysis is a post-hoc diagnostic and documents real failure modes rather than hiding them.
