
"""
Audit Small Object Aerial Person YOLO annotations for image-boundary clipping.

The script reconstructs pixel-space boxes from normalized YOLO labels, detects boxes
extending outside the source image, measures retained area after clipping and writes
visual-review material. It is an inspection utility and does not modify the dataset.
"""

from pathlib import Path
import cv2
import yaml
import re


ROOT = Path("datasets/raw/small_object_aerial_person")
CONFIG = Path("configs/small_object_split.yaml")
OUTPUT = Path("results/inspection/small_object_clipping")

# Inspect all original source partitions because sequence leakage was
# assessed independently of the dataset-provided split labels.
SOURCE_SPLITS = ["Train", "Valid", "Test"]


def infer_sequence(filename):
    """Infer the underlying aerial source sequence from an image filename."""
    stem = Path(filename).stem
    stem = re.sub(r"^\d+_", "", stem)
    stem = re.sub(r"_crop$", "", stem, flags=re.IGNORECASE)
    stem = re.sub(r"_\d+$", "", stem)
    return stem


with open(CONFIG) as f:
    config = yaml.safe_load(f)

sequence_to_split = {}

for split, data in config["splits"].items():
    for sequence in data["sequences"]:
        sequence_to_split[sequence] = split


OUTPUT.mkdir(parents=True, exist_ok=True)

clipped = []


for source_split in SOURCE_SPLITS:

    image_dir = ROOT / "Images" / source_split
    label_dir = ROOT / "Annotations" / "Yolo" / source_split

    for image_path in sorted(image_dir.glob("*.jpg")):

        sequence = infer_sequence(image_path.name)

        label_path = label_dir / f"{image_path.stem}.txt"

        image = cv2.imread(str(image_path))

        if image is None:
            continue

        h, w = image.shape[:2]

        for line_number, line in enumerate(
            label_path.read_text().splitlines(),
            start=1,
        ):

            if not line.strip():
                continue

            cls, cx, cy, bw, bh = line.split()

            cx = float(cx)
            cy = float(cy)
            bw = float(bw)
            bh = float(bh)

            x1 = (cx - bw / 2) * w
            y1 = (cy - bh / 2) * h
            x2 = (cx + bw / 2) * w
            y2 = (cy + bh / 2) * h

            outside = (
                x1 < 0
                or y1 < 0
                or x2 > w
                or y2 > h
            )

            if not outside:
                continue

            original_area = max(0, x2 - x1) * max(0, y2 - y1)

            cx1 = max(0, min(w, x1))
            cy1 = max(0, min(h, y1))
            cx2 = max(0, min(w, x2))
            cy2 = max(0, min(h, y2))

            clipped_area = (
                max(0, cx2 - cx1)
                * max(0, cy2 - cy1)
            )

            retained = (
                clipped_area / original_area
                if original_area > 0
                else 0
            )

            clipped.append(
                {
                    "image": image_path,
                    "sequence": sequence,
                    "split": sequence_to_split[sequence],
                    "line": line_number,
                    "bbox": (cx1, cy1, cx2, cy2),
                    "retained": retained,
                }
            )


clipped.sort(key=lambda x: x["retained"])


print()
print("=" * 60)
print("SMALL OBJECT CLIPPING AUDIT")
print("=" * 60)
print("Clipped boxes:", len(clipped))


for index, item in enumerate(clipped, start=1):

    image = cv2.imread(str(item["image"]))

    x1, y1, x2, y2 = item["bbox"]

    cv2.rectangle(
        image,
        (int(x1), int(y1)),
        (int(x2), int(y2)),
        (0, 255, 0),
        3,
    )

    text = (
        f"#{index:02d} "
        f"{item['sequence']} "
        f"{item['split']} "
        f"retained={item['retained'] * 100:.1f}%"
    )

    cv2.putText(
        image,
        text,
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (255, 255, 255),
        2,
    )

    destination = (
        OUTPUT
        / f"{index:02d}_{item['split']}_{item['image'].name}"
    )

    cv2.imwrite(
        str(destination),
        image,
    )

    print(
        f"#{index:02d} "
        f"{item['split']:<5} "
        f"{item['sequence']:<15} "
        f"retained={item['retained'] * 100:.1f}% "
        f"{item['image'].name}"
    )


print()
print("Output:", OUTPUT)