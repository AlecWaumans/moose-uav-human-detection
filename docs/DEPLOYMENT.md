# Deployment Contract

This document defines the exact inference contract for the exported **MOOSE YOLOX-S EXP01** ONNX model.

## 1. Artifact

Private/local ONNX:

```text
artifacts/private/yolox_s_moose_exp01_640.onnx
```

SHA-256:

```text
1e46ae989a0fdc98519e8037f5ddcd1bb89c4d315fed78ccd95fe137981bb0f2
```

Machine-readable contract:

```text
model/deployment_contract.json
```

## 2. Graph contract

```text
opset = 11
input name = images
input shape = [1, 3, 640, 640]
input dtype = float32
layout = NCHW
output name = output
output shape = [1, 8400, 6]
```

## 3. Preprocessing

Expected preprocessing:

```text
color order: BGR
pixel range: 0–255
normalization: none
resize: preserve aspect ratio
padding value: 114
layout: NCHW
dtype: float32
```

Do not silently add ImageNet-style normalization unless a future model is explicitly trained/exported for it.

## 4. Raw output

The ONNX graph exports raw YOLOX predictions before final decode and NMS.

For one class:

```text
[1, 8400, 6]
```

Final detection score:

```text
objectness × person_class_score
```

## 5. Decode

YOLOX grid/stride decoding is external.

The export uses:

```text
model.head.decode_in_inference = False
```

Therefore the first four raw values must not be interpreted directly as final image-space boxes.

## 6. NMS

NMS is external to the ONNX graph.

Reference NMS IoU threshold:

```text
0.65
```

COCO evaluation confidence:

```text
0.01
```

Example operational confidence used in qualitative inspection:

```text
0.30
```

Operational confidence must be chosen from the required precision/recall trade-off.

## 7. Coordinate restoration

After decode in the padded 640 × 640 space, detections must be mapped back using the preprocessing resize ratio and clipped to the original image dimensions.

## 8. Export

Script:

```text
export/export_onnx.py
```

Example:

```bash
python export/export_onnx.py   --yolox-root /path/to/YOLOX   --checkpoint artifacts/private/yolox_s_moose_exp01_best.pth   --output artifacts/private/yolox_s_moose_exp01_640.onnx
```

## 9. PyTorch ↔ ONNX verification

Script:

```text
export/verify_onnx.py
```

Reference:

```text
PyTorch shape : (1, 8400, 6)
ONNX shape    : (1, 8400, 6)

max abs error : 0.0000345707
mean abs      : 0.0000007151
RMSE          : 0.0000016129

rtol          : 1e-3
atol          : 1e-4
allclose      : True
```

The comparison is performed on raw outputs before decode and NMS, isolating the framework conversion itself.

## 10. Scope

This repository validates the deployment artifact through ONNX export and numerical equivalence. TensorRT engine construction and onboard runtime integration are intentionally outside this repository's completion scope.
