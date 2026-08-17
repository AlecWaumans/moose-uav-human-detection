# Reproducibility

This document records the information required to reproduce and audit **MOOSE YOLOX-S EXP01**.

## 1. Upstream source

YOLOX commit:

```text
6ddff4824372906469a7fae2dc3206c7aa4bbaee
```

Clone and pin:

```bash
git clone https://github.com/Megvii-BaseDetection/YOLOX.git
cd YOLOX
git checkout 6ddff4824372906469a7fae2dc3206c7aa4bbaee
python -m pip install -v -e .
```

## 2. Experiment definition

```text
configs/moose_yolox_s_640_exp01.py
```

## 3. Split definitions and provenance

```text
configs/ntut_split.yaml
configs/small_object_split.yaml
datasets/manifests/sources.yaml
```

Prepared datasets themselves are not committed.

## 4. Reproducible entry points

Training:

```text
training/train_yolox.py
```

Evaluation:

```text
evaluation/evaluate_detector.py
evaluation/precision_recall_sweep.py
evaluation/analyze_ntut_sequences.py
evaluation/make_final_figures.py
```

Export:

```text
export/export_onnx.py
export/verify_onnx.py
```

## 5. Artifact hashes

Checkpoint:

```text
67a05fa5a33f23460a4f57a689c489c9fe4c5a7b14ffeb85bc15470a360d5816
```

ONNX:

```text
1e46ae989a0fdc98519e8037f5ddcd1bb89c4d315fed78ccd95fe137981bb0f2
```

## 6. ONNX equivalence reference

```text
shape = (1, 8400, 6)
max abs error  = 0.0000345707
mean abs error = 0.0000007151
RMSE           = 0.0000016129
rtol = 1e-3
atol = 1e-4
allclose = True
```

## 7. Known determinism limitation

The original training run used:

```text
seed = None
```

Therefore exact bit-identical retraining is not guaranteed.

The project preserves the data protocol, sequence splits, source commit, experiment definition, evaluation procedure, model-selection rule, final metrics and artifact hashes.

## 8. Recommended future improvement

For EXP02 or later:

- set a fixed global seed;
- record Python, PyTorch, CUDA and GPU versions;
- export an immutable dependency lock;
- record dataset manifest hashes;
- persist full training logs;
- use a new experiment identifier rather than modifying EXP01.

## 9. Repository safety checks

Check status:

```bash
git status --short
```

Find machine-specific paths:

```bash
grep -R "/Users/" -n . --exclude-dir=.git --exclude-dir=.venv
```

Find Kaggle paths:

```bash
grep -R "/kaggle/" -n . --exclude-dir=.git --exclude-dir=.venv
```

Compile Python:

```bash
find scripts training evaluation export configs   -name "*.py" -print0 | xargs -0 python -m py_compile
```

Check private binaries are not tracked:

```bash
git ls-files | grep -E '\.(pth|pt|onnx|engine|trt)$'
```

Expected public result: no private model binaries tracked.

## 10. Publication boundary

Public:

```text
code
configuration
metrics
safe figures
documentation
```

Private/local:

```text
raw datasets
processed datasets
NTUT qualitative imagery
PTH checkpoint
ONNX model
TensorRT artifacts
```
