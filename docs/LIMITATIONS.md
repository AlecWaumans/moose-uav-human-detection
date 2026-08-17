# Limitations

MOOSE YOLOX-S EXP01 is a **research/prototype aerial person detector**. It is not a safety-certified perception system.

## 1. Domain shift

The largest observed limitation is sequence-specific domain shift.

On NTUT `Drone_014`:

```text
baseline AP50:95 = 0.140532
EXP01    AP50:95 = 0.009989
```

At the same time, EXP01 improves strongly on `Drone_004` and `Drone_024`.

This shows that aggregate validation performance does not guarantee uniform generalization to every unseen aerial domain.

## 2. Extremely small targets

People can occupy very few pixels in high-altitude imagery. Performance degrades when the visual evidence available to the detector becomes insufficient.

`Drone_050` is difficult for both the baseline and EXP01.

## 3. Lighting and visibility

Poor illumination, low contrast, shadows and scene changes can reduce detection quality. The current data does not cover every condition an operational UAV may encounter.

## 4. Precision/recall trade-off

At low confidence, recall improves but false positives increase. At high confidence, precision improves but more real people are missed.

Example on Small Object validation:

```text
confidence 0.01 → precision 14.9%, recall 59.6%
confidence 0.40 → precision 65.5%, recall 41.2%
```

There is no single universal “accuracy” value for the detector.

## 5. Training-domain coverage

MOOSE v1 combines two aerial sources, but real-world UAV missions can vary much more in:

- altitude;
- optics;
- weather;
- season;
- terrain;
- clothing;
- target density;
- motion blur;
- lighting.

## 6. Single class

The model detects only:

```text
person
```

It does not classify vehicles, animals, obstacles or other objects.

## 7. Fixed input

EXP01 is trained and exported at:

```text
640 × 640
```

The ONNX artifact uses fixed batch and spatial dimensions.

## 8. Dataset licensing constraints

Because NTUT redistribution rights were unresolved:

- NTUT raw imagery is not published;
- NTUT qualitative figures remain private;
- combined trained weights remain private;
- the ONNX artifact remains private.

## 9. Training determinism

The original run used:

```text
seed = None
```

Bit-for-bit retraining therefore cannot be guaranteed.

## 10. No safety claim

EXP01 must not be used as the sole source of truth for safety-critical decisions. Missed detections and false positives remain possible.

## 11. No onboard integration claim

This repository validates the model only through the ONNX export and equivalence stage. It does not claim validation of TensorRT production runtime, ROS 2 integration, onboard Jetson execution, geolocation, mission decisions or end-to-end flight.

## 12. Recommended future work

A future EXP02 should focus on:

- broader domain diversity;
- failure cases similar to `Drone_014`;
- more low-light and tiny-person examples;
- fixed deterministic seed;
- ablations;
- dedicated operational threshold validation;
- possible tiling or higher-resolution strategies.

If future tuning responds to findings from the current frozen tests, a new independent final test set should be used.
