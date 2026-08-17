# Datasets

This document describes the dataset preparation, split strategy, cleaning rules and leakage controls used to build **MOOSE v1** for aerial person detection.

## 1. Dataset policy

The preparation pipeline follows four principles:

1. related frames from the same aerial sequence stay in the same split;
2. frozen test data is never used for checkpoint or hyperparameter selection;
3. invalid or ambiguous annotations are removed before training;
4. exact and near-duplicate imagery is checked across sources.

Raw datasets are not redistributed by this repository.

## 2. Sources

MOOSE v1 combines:

- **NTUT UAV imagery**
- **Small Object Aerial Person**

The two sources differ in camera viewpoint, altitude, scene appearance, target scale and density. Provenance metadata is stored in:

```text
datasets/manifests/sources.yaml
```

## 3. NTUT split

### Train

```text
Drone_005
Drone_031
Drone_049
```

### Validation

```text
Drone_023
```

### Frozen test

```text
Drone_004
Drone_014
Drone_024
Drone_050
```

No sequence appears in more than one partition.

### Final NTUT counts

| Split | Images | Person annotations |
|---|---:|---:|
| Train | 1,596 | 21,885 |
| Validation | 541 | 3,975 |
| Frozen test | 1,932 | 15,678 |

Inspection covered invalid boxes, clipping, unresolved images, annotation consistency, non-human labels and duplicated COCO boxes. Unresolved images were excluded. Three clipped annotations identified as non-human objects were also excluded.

Relevant scripts include:

```text
scripts/convert_ntut.py
scripts/inspect_ntut.py
scripts/inspect_ntut_unannotated.py
scripts/analyze_ntut_entities.py
scripts/audit_ntut_clipping.py
scripts/audit_ntut_clipping_severity.py
scripts/apply_ntut_exclusions.py
scripts/remove_duplicate_coco_boxes.py
scripts/verify_annotations.py
scripts/visualize_ntut_annotations.py
```

## 4. Small Object Aerial Person

This source is especially relevant to UAV detection because many people occupy only a small fraction of the image. The source is documented as **CC BY 4.0**.

### Prepared split

| Split | Images | Person annotations |
|---|---:|---:|
| Train | 2,105 | 43,533 |
| Validation | 598 | 8,917 |
| Frozen test | 433 | 9,250 |

Related frames were grouped at sequence level to avoid train/validation/test leakage.

Relevant scripts:

```text
scripts/convert_small_object.py
scripts/inspect_small_object_sequences.py
scripts/build_small_object_split.py
scripts/audit_small_object_clipping.py
scripts/apply_small_object_exclusions.py
scripts/visualize_small_object_annotations.py
scripts/verify_annotations.py
```

Final split definition:

```text
configs/small_object_split.yaml
```

## 5. Combined MOOSE v1

### Training

| Source | Images | Persons |
|---|---:|---:|
| NTUT | 1,596 | 21,885 |
| Small Object Aerial Person | 2,105 | 43,533 |
| **Total** | **3,701** | **65,418** |

### Validation

| Source | Images | Persons |
|---|---:|---:|
| NTUT | 541 | 3,975 |
| Small Object Aerial Person | 598 | 8,917 |
| **Total** | **1,139** | **12,892** |

Single class:

```text
person
```

Dataset builder and verifier:

```text
scripts/build_moose_v1.py
scripts/verify_moose_v1.py
```

## 6. Frozen-test policy

Frozen tests were not used to select checkpoints, choose augmentations, tune the learning rate, choose the number of epochs or optimize validation confidence. Test-sequence analysis was performed only after training as post-hoc error analysis.

## 7. Cross-dataset duplicates

Exact duplicate checking:

```text
scripts/check_cross_dataset_duplicates.py
```

Near-duplicate checking:

```text
scripts/check_cross_dataset_near_duplicates.py
```

Final audit:

```text
Exact cross-dataset duplicate candidates: 0
Near-duplicate cross-dataset candidates:  0
```

## 8. Why sequence-aware splitting matters

Adjacent UAV frames are often nearly identical. A random image-level split can leak almost the same scene into training and test.

Preferred strategy:

```text
sequence A → train
sequence B → validation
sequence C → test
```

This creates a harder but more realistic evaluation of generalization to unseen flights.

## 9. Source-specific validation

Fine-tuned EXP01:

| Validation source | AP50:95 | AP50 | AP75 | AR100 |
|---|---:|---:|---:|---:|
| NTUT | 0.1349 | 0.4031 | 0.0424 | 0.2510 |
| Small Object | 0.1139 | 0.4097 | 0.0185 | 0.2174 |

COCO baseline on NTUT validation:

```text
AP50:95 = 0.0506
AP50    = 0.1952
AP75    = 0.0092
AR100   = 0.1281
```

## 10. NTUT frozen-test composition

| Sequence | Images | Person annotations |
|---|---:|---:|
| Drone_004 | 506 | 1,397 |
| Drone_014 | 720 | 10,437 |
| Drone_024 | 281 | 2,838 |
| Drone_050 | 425 | 1,006 |

Total:

```text
1,932 images
15,678 person annotations
```

`Drone_014` contains roughly two thirds of NTUT test annotations and therefore strongly influences the aggregate result.

## 11. Annotation format

Final annotations use COCO detection format. Bounding boxes use:

```text
[x, y, width, height]
```

COCO category:

```text
person → category id 1
```

Model class index:

```text
person → 0
```

## 12. Local layout

```text
datasets/
├── raw/
├── processed/
│   └── moose_v1_coco/
└── manifests/
    └── sources.yaml
```

Alternative data location:

```bash
export MOOSE_DATA_DIR=/absolute/path/to/moose_v1_coco
```

## 13. Licensing and publication policy

Small Object Aerial Person is documented as CC BY 4.0.

NTUT redistribution and usage rights were not sufficiently resolved during this project. Therefore NTUT imagery, NTUT qualitative figures, combined-model weights and the exported ONNX artifact remain private.

Dataset licenses remain separate from any license applied to this repository's source code.
