# MOOSE UAV Human Detection

Fine-tuning, evaluation and deployment export pipeline for **aerial person detection from UAV imagery** using YOLOX-S.

This repository contains the machine-learning and computer-vision work developed for the MOOSE fixed-wing UAV project: dataset preparation, leakage-safe splitting, model fine-tuning, frozen-test evaluation, domain-shift analysis, operational precision/recall analysis and ONNX export.

The focus of this repository is the **ML/CV model lifecycle**. Flight control, ROS 2, MAVLink, mission logic and ground-station integration are intentionally outside its scope.

---

## Project objective

The target application is person detection from a fixed-wing UAV carrying an onboard camera and embedded GPU computer.

A standard COCO-pretrained YOLOX-S detector was adapted to aerial imagery where people are often:

- very small relative to the image;
- observed from a top-down or oblique perspective;
- partially occluded;
- densely grouped;
- affected by altitude, lighting and scene changes.

The project was designed around three priorities:

1. **prevent data leakage between related aerial sequences;**
2. **evaluate on frozen independent test sets;**
3. **produce a deployment-ready ONNX model with verified numerical equivalence.**

---

## Pipeline

```text
Raw aerial datasets
        │
        ▼
Dataset inspection
        │
        ▼
Annotation cleaning
        │
        ▼
Sequence-aware splitting
        │
        ▼
Cross-dataset duplicate checks
        │
        ▼
Unified MOOSE training dataset
        │
        ▼
YOLOX-S fine-tuning
        │
        ▼
Frozen-test evaluation
        │
        ├── COCO metrics
        ├── Precision / Recall / F1
        ├── Source-specific validation
        └── Sequence-level error analysis
        │
        ▼
ONNX export
        │
        ▼
PyTorch ↔ ONNX equivalence verification
```

---

## Model

| Property | Value |
|---|---|
| Architecture | YOLOX-S |
| Initialization | Official COCO-pretrained weights |
| Detection classes | 1 (`person`) |
| Input resolution | 640 × 640 |
| Training epochs | 300 |
| Best validation epoch | 295 |
| Optimizer schedule | YOLOX warm cosine |
| EMA | Enabled |
| Mosaic | Enabled |
| MixUp | Enabled |
| Final no-augmentation phase | 15 epochs |
| Evaluation confidence | 0.01 |
| NMS IoU threshold | 0.65 |

The experiment configuration is available in:

```text
configs/moose_yolox_s_640_exp01.py
```

The YOLOX source version used for the experiment was pinned to commit:

```text
6ddff4824372906469a7fae2dc3206c7aa4bbaee
```

---

## Training data

MOOSE v1 combines two aerial person-detection sources.

### Training split

| Source | Images | Person annotations |
|---|---:|---:|
| NTUT | 1,596 | 21,885 |
| Small Object Aerial Person | 2,105 | 43,533 |
| **Combined MOOSE train** | **3,701** | **65,418** |

### Validation split

| Source | Images | Person annotations |
|---|---:|---:|
| NTUT | 541 | 3,975 |
| Small Object Aerial Person | 598 | 8,917 |
| **Combined MOOSE validation** | **1,139** | **12,892** |

The final test sequences were kept separate and were **not used for model selection**.

Sequence-aware splitting was used instead of random image-level splitting to reduce leakage between adjacent frames from the same aerial sequence.

Cross-dataset exact and near-duplicate checks were also performed before training.

More details will be documented in [`docs/DATASETS.md`](docs/DATASETS.md).

---

## Training result

The best validation checkpoint was reached at epoch **295**.

| Metric | Best validation result |
|---|---:|
| AP50:95 | 0.1195 |
| AP50 | ~0.396 |
| AP75 | ~0.029 |
| AR100 | ~0.228 |

![EXP01 validation history](figures/exp01_validation_history.png)

The final checkpoint SHA-256 is:

```text
67a05fa5a33f23460a4f57a689c489c9fe4c5a7b14ffeb85bc15470a360d5816
```

---

## Frozen-test evaluation

A COCO-pretrained YOLOX-S model was evaluated as the baseline before comparing it with MOOSE EXP01.

### AP50:95

| Frozen test | COCO baseline | MOOSE EXP01 | Change |
|---|---:|---:|---:|
| NTUT | 0.1031 | 0.0447 | -0.0585 |
| Small Object Aerial Person | 0.0028 | 0.1206 | +0.1178 |

### AP50

| Frozen test | COCO baseline | MOOSE EXP01 | Change |
|---|---:|---:|---:|
| NTUT | 0.3369 | 0.1442 | -0.1927 |
| Small Object Aerial Person | 0.0106 | 0.2957 | +0.2851 |

![Frozen-test AP50 comparison](figures/frozen_test_AP50_comparison.png)

![Frozen-test AP50:95 comparison](figures/frozen_test_AP50_95_comparison.png)

The Small Object frozen test demonstrates a large improvement over the generic COCO detector.

The aggregate NTUT result is more complex and exposed a significant **sequence-specific domain shift**.

---

## NTUT domain-shift analysis

The NTUT frozen test contains four independent source sequences.

| Sequence | Images | Persons | Baseline AP50:95 | EXP01 AP50:95 |
|---|---:|---:|---:|---:|
| Drone_004 | 506 | 1,397 | 0.0317 | **0.2541** |
| Drone_014 | 720 | 10,437 | **0.1405** | 0.0100 |
| Drone_024 | 281 | 2,838 | 0.0252 | **0.0750** |
| Drone_050 | 425 | 1,006 | 0.0047 | 0.0070 |

EXP01 improves strongly on `Drone_004` and `Drone_024`.

However, `Drone_014` contains more than ten thousand person annotations and experiences a major performance regression after fine-tuning. Because this sequence represents a large fraction of the NTUT test annotations, it dominates the aggregate NTUT result.

`Drone_050` remains difficult for both detectors, especially because of challenging visibility and very small targets.

This analysis is intentionally retained rather than hiding the regression: the result demonstrates why aggregate metrics alone are insufficient for evaluating UAV perception systems.

---

## Operational precision / recall

COCO AP metrics are useful for model comparison but do not directly answer the operational question:

> At a given confidence threshold, how many real people are detected and how many detections are false alarms?

The repository therefore includes a confidence-threshold sweep using an IoU matching threshold of **0.50**.

Example validation results for EXP01:

### NTUT validation

| Confidence | Precision | Recall | F1 |
|---:|---:|---:|---:|
| 0.01 | 17.2% | 63.6% | 27.1% |
| 0.10 | 34.2% | 53.9% | 41.9% |
| 0.20 | 42.3% | 49.4% | 45.6% |
| 0.30 | 48.9% | 45.7% | 47.2% |
| 0.40 | 54.3% | 41.9% | 47.3% |
| 0.50 | 60.2% | 37.3% | 46.1% |

### Small Object validation

| Confidence | Precision | Recall | F1 |
|---:|---:|---:|---:|
| 0.01 | 14.9% | 59.6% | 23.8% |
| 0.10 | 32.8% | 53.4% | 40.6% |
| 0.20 | 43.3% | 49.4% | 46.2% |
| 0.30 | 54.9% | 45.4% | 49.7% |
| 0.40 | 65.5% | 41.2% | 50.6% |
| 0.50 | 75.4% | 34.8% | 47.7% |

This illustrates the normal detection trade-off:

- lower thresholds improve recall but generate more false positives;
- higher thresholds improve precision but miss more people.

No single confidence threshold should therefore be described as a universal model “accuracy”.

---

## Qualitative comparison

The following example compares ground truth, the COCO baseline and MOOSE EXP01 on Small Object Aerial Person imagery:

![Small Object qualitative comparison](figures/small_object_gt_vs_baseline_vs_exp01.png)

The generic COCO detector performs poorly on many small aerial targets, while the fine-tuned model recovers substantially more detections.

Qualitative NTUT analysis was also performed locally. Those images are intentionally not redistributed in this public repository while dataset redistribution rights remain unresolved.

---

## ONNX deployment export

The best EXP01 checkpoint was exported to ONNX for downstream embedded inference.

### Export contract

| Property | Value |
|---|---|
| ONNX opset | 11 |
| Input name | `images` |
| Input shape | `1 × 3 × 640 × 640` |
| Input dtype | `float32` |
| Input layout | NCHW |
| Color order | BGR |
| Pixel scale | 0–255 |
| Normalization | None |
| Resize | Aspect-ratio preserving |
| Padding value | 114 |
| Output name | `output` |
| Output shape | `1 × 8400 × 6` |
| Decode | External |
| NMS | External |

The raw output contains YOLOX predictions prior to grid/stride decoding and NMS.

Detection score is computed from:

```text
objectness × person_class_score
```

The complete machine-readable contract is stored in:

```text
model/deployment_contract.json
```

---

## PyTorch ↔ ONNX verification

The exported model was compared numerically against the PyTorch model using the same deterministic input.

Reference verification result:

```text
PyTorch output shape : (1, 8400, 6)
ONNX output shape    : (1, 8400, 6)

max absolute error   : 0.0000345707
mean absolute error  : 0.0000007151
RMSE                 : 0.0000016129

rtol                 : 1e-3
atol                 : 1e-4
allclose              : True
```

Therefore:

```text
PyTorch ≈ ONNX : VERIFIED
```

ONNX SHA-256:

```text
1e46ae989a0fdc98519e8037f5ddcd1bb89c4d315fed78ccd95fe137981bb0f2
```

---

## Repository structure

```text
moose-human-detection-training/
│
├── configs/
│   ├── moose_yolox_s_640_exp01.py
│   ├── ntut_split.yaml
│   └── small_object_split.yaml
│
├── datasets/
│   └── manifests/
│       └── sources.yaml
│
├── scripts/
│   ├── dataset conversion
│   ├── annotation validation
│   ├── sequence inspection
│   ├── duplicate detection
│   └── MOOSE v1 dataset construction
│
├── training/
│   └── train_yolox.py
│
├── evaluation/
│   ├── evaluate_detector.py
│   ├── precision_recall_sweep.py
│   ├── analyze_ntut_sequences.py
│   └── make_final_figures.py
│
├── export/
│   ├── export_onnx.py
│   └── verify_onnx.py
│
├── results/
│   ├── inspection/
│   └── metrics/
│
├── figures/
│
├── model/
│   └── deployment_contract.json
│
├── artifacts/
│   └── private/
│
├── docs/
│
├── requirements.txt
└── README.md
```

Raw datasets, trained weights, ONNX binaries, TensorRT engines and other large/private artifacts are excluded from Git.

---

## Reproducing the environment

Create a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
```

Install repository dependencies:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The project depends on the official YOLOX repository.

Clone YOLOX separately:

```bash
git clone https://github.com/Megvii-BaseDetection/YOLOX.git
cd YOLOX
git checkout 6ddff4824372906469a7fae2dc3206c7aa4bbaee
python -m pip install -v -e .
```

Then return to this repository.

---

## Training

The portable training wrapper is:

```text
training/train_yolox.py
```

Example:

```bash
python training/train_yolox.py \
  --yolox-root /path/to/YOLOX \
  --data-dir datasets/processed/moose_v1_coco \
  --checkpoint /path/to/yolox_s.pth \
  --batch-size 8
```

The script automatically configures the environment required by the experiment, including:

```text
MOOSE_DATA_DIR
PYTHONPATH
TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
```

See [`docs/TRAINING.md`](docs/TRAINING.md) for the complete experiment protocol.

---

## Evaluation

Generic COCO-format evaluation:

```bash
python evaluation/evaluate_detector.py \
  --yolox-root /path/to/YOLOX \
  --images-dir /path/to/test/images \
  --annotations /path/to/instances_test2017.json \
  --checkpoint /path/to/model.pth \
  --exp-file configs/moose_yolox_s_640_exp01.py \
  --name exp01_test
```

Operational Precision / Recall / F1 analysis:

```bash
python evaluation/precision_recall_sweep.py \
  --annotations /path/to/instances_val2017.json \
  --predictions /path/to/predictions.json \
  --name validation
```

NTUT sequence-level analysis:

```bash
python evaluation/analyze_ntut_sequences.py \
  --annotations /path/to/ntut_test.json \
  --baseline-predictions /path/to/baseline_predictions.json \
  --finetuned-predictions /path/to/exp01_predictions.json
```

Generate final plots:

```bash
python evaluation/make_final_figures.py
```

---

## Export to ONNX

Export:

```bash
python export/export_onnx.py \
  --yolox-root /path/to/YOLOX \
  --checkpoint artifacts/private/yolox_s_moose_exp01_best.pth
```

Verify PyTorch ↔ ONNX equivalence:

```bash
python export/verify_onnx.py \
  --yolox-root /path/to/YOLOX \
  --checkpoint artifacts/private/yolox_s_moose_exp01_best.pth \
  --onnx artifacts/private/yolox_s_moose_exp01_640.onnx
```

---

## Reproducibility

The repository preserves:

- exact YOLOX source commit;
- experiment configuration;
- sequence split definitions;
- annotation validation reports;
- duplicate-check tooling;
- training metrics;
- frozen-test metrics;
- source-specific analysis;
- sequence-specific analysis;
- deployment contract;
- model hashes;
- ONNX equivalence methodology.

One limitation is that the original EXP01 training run did not explicitly set a global random seed. Exact bit-for-bit retraining is therefore not guaranteed.

See [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md).

---

## Model limitations

EXP01 should be considered a **research/prototype UAV perception model**, not a safety-certified detector.

Known limitations include:

- strong sensitivity to domain shift;
- reduced performance on specific NTUT sequences;
- difficult detection of extremely small people;
- sensitivity to poor lighting and visibility;
- precision/recall trade-offs depending on confidence threshold;
- limited training-domain diversity;
- no guarantee of reliable detection for safety-critical decisions.

The NTUT `Drone_014` result is an important example of these limitations.

See [`docs/LIMITATIONS.md`](docs/LIMITATIONS.md).

---

## Dataset and artifact policy

This repository does **not** redistribute the raw datasets.

The trained `.pth` checkpoint and exported `.onnx` model are also intentionally kept private until the usage and redistribution implications of all training sources have been clarified.

Ignored private artifacts are stored locally under:

```text
artifacts/private/
```

Large model artifacts are protected by `.gitignore` rules.

Dataset provenance and licensing notes are documented separately in:

```text
datasets/manifests/sources.yaml
docs/DATASETS.md
```

---

## Documentation

Detailed documentation is organized as:

- [`docs/DATASETS.md`](docs/DATASETS.md) — dataset provenance, cleaning and splitting;
- [`docs/TRAINING.md`](docs/TRAINING.md) — complete EXP01 training configuration;
- [`docs/EVALUATION.md`](docs/EVALUATION.md) — evaluation methodology and results;
- [`docs/DEPLOYMENT.md`](docs/DEPLOYMENT.md) — preprocessing, output decoding and ONNX contract;
- [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md) — reproducibility procedure and hashes;
- [`docs/LIMITATIONS.md`](docs/LIMITATIONS.md) — known failure modes and domain shift;
- [`model/MODEL_CARD.md`](model/MODEL_CARD.md) — model card for MOOSE YOLOX-S EXP01.

---

## Technical report

A detailed technical report covering dataset engineering, leakage prevention,
YOLOX-S fine-tuning, frozen-test evaluation, domain-shift analysis and ONNX
verification is available here:

[**MOOSE UAV Human Detection — Technical Report (PDF)**](report/MOOSE_UAV_Human_Detection_Technical_Report.pdf)

## Scope

This repository stops at the validated ML/CV deployment artifact:

```text
datasets
   ↓
fine-tuned model
   ↓
evaluation
   ↓
ONNX
   ↓
numerical verification
```

Integration into ROS 2, TensorRT, onboard UAV software, mission logic or flight testing belongs to the wider MOOSE UAV project and is deliberately maintained separately.
