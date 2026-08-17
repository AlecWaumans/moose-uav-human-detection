# Model Card — MOOSE YOLOX-S EXP01

## Model summary

**Name:** MOOSE YOLOX-S EXP01
**Task:** Aerial person detection
**Architecture:** YOLOX-S
**Classes:** 1 (`person`)
**Input:** 640 × 640 BGR imagery
**Status:** research/prototype

EXP01 is a COCO-pretrained YOLOX-S detector fine-tuned on MOOSE v1, a combined aerial person-detection dataset.

## Intended use

Research and engineering evaluation of person detection from UAV imagery.

## Out-of-scope use

The model is not intended as a certified safety system and should not be treated as the sole source of truth for decisions involving people.

## Training data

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

Sources:

```text
NTUT
Small Object Aerial Person
```

Sequence-aware splitting was used to reduce leakage from adjacent aerial frames.

## Training configuration

```text
architecture          YOLOX-S
classes               1
input                  640 × 640
epochs                 300
best epoch             295
warmup                 5 epochs
no-augmentation phase  15 epochs
EMA                    enabled
mosaic                 enabled
mixup                  enabled
test confidence        0.01
NMS IoU                0.65
```

YOLOX commit:

```text
6ddff4824372906469a7fae2dc3206c7aa4bbaee
```

## Validation performance

Best checkpoint:

```text
AP50:95 = 0.11954898086854909
AP50    ≈ 0.396
AP75    ≈ 0.029
AR100   ≈ 0.228
```

## Frozen-test performance

### NTUT

```text
AP50:95 = 0.044668
AP50    = 0.144178
AP75    = 0.017709
AR100   = 0.092199
```

COCO baseline:

```text
AP50:95 = 0.103136
AP50    = 0.336854
```

### Small Object Aerial Person

```text
AP50:95 = 0.120609
AP50    = 0.295729
AP75    = 0.082341
AR100   = 0.162724
```

COCO baseline:

```text
AP50:95 = 0.002778
AP50    = 0.010614
```

## Domain-shift finding

```text
Drone_004: strong improvement
Drone_014: strong regression
Drone_024: improvement
Drone_050: poor for both models
```

`Drone_014` contains a large majority of NTUT test persons and dominates the aggregate NTUT result.

## Operational threshold behavior

Example on Small Object validation:

```text
confidence 0.01 → precision 14.9%, recall 59.6%
confidence 0.40 → precision 65.5%, recall 41.2%
```

A deployment threshold must be selected for the operational objective rather than described as a universal model accuracy.

## ONNX export

```text
opset       11
input       [1, 3, 640, 640]
output      [1, 8400, 6]
decode      external
NMS         external
```

Preprocessing:

```text
BGR
float32
0–255
no normalization
aspect-ratio preserving resize
padding value 114
NCHW
```

## PyTorch ↔ ONNX equivalence

```text
max absolute error   0.0000345707
mean absolute error  0.0000007151
RMSE                 0.0000016129
rtol                 1e-3
atol                 1e-4
allclose              True
```

## Artifact hashes

Checkpoint:

```text
67a05fa5a33f23460a4f57a689c489c9fe4c5a7b14ffeb85bc15470a360d5816
```

ONNX:

```text
1e46ae989a0fdc98519e8037f5ddcd1bb89c4d315fed78ccd95fe137981bb0f2
```

## Distribution

The checkpoint and ONNX model are intentionally kept private while redistribution/usage implications of all training sources remain unresolved.

## Known limitations

- sequence-specific domain shift;
- difficult tiny-person detection;
- difficult low-visibility imagery;
- confidence-dependent false-positive / false-negative trade-off;
- limited domain diversity;
- no safety certification;
- no end-to-end onboard/flight validation in this repository;
- original training seed was not explicitly fixed.

See:

```text
docs/LIMITATIONS.md
```
