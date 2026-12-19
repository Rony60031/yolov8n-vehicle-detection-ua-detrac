
from pathlib import Path
from collections import Counter
import random
import yaml
import cv2
import csv
import math
import re

CONFIG = Path(r"D:\Vehicle_Detection_Data\ua_detrac_grouped\data.yaml")
OUTPUT = Path("outputs/ground_truth_samples")

random.seed(20261215)

with open(CONFIG, encoding="utf-8") as f:
    config = yaml.safe_load(f)

root = Path(config["path"])
names = config["names"]

OUTPUT.mkdir(parents=True, exist_ok=True)

expected = {"train": 16740, "valid": 425, "test": 409}
summary = []
video_sets = {}

print("=" * 60)
print("GROUND TRUTH VISUALIZATION")
print("=" * 60)

contact_images = []

for split in ["train", "valid", "test"]:

    image_dir = root / split / "images"
    label_dir = root / split / "labels"

    images = sorted(
        p for p in image_dir.iterdir()
        if p.suffix.lower() in
        {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    )

    labels = list(label_dir.glob("*.txt"))

    assert len(images) == expected[split], (
        f"Unexpected image count: {split}"
    )

    assert len(images) == len(labels)

    assert {p.stem for p in images} == {
        p.stem for p in labels
    }

    class_counts = Counter()
    videos = set()
    records = []

    for image in images:

        img = cv2.imread(str(image))

        if img is None:
            raise RuntimeError(f"Corrupt image: {image}")

        h, w = img.shape[:2]
        label = label_dir / (image.stem + ".txt")
        content = label.read_text(encoding="utf-8").strip()

        if not content:
            raise RuntimeError(f"Empty label: {image.name}")

        match = re.search(r"(MVI_\d+)_img(\d+)", image.stem)

        if not match:
            raise RuntimeError(f"Unknown source frame: {image.name}")

        videos.add(match.group(1))
        boxes = []

        for line in content.splitlines():

            values = line.split()

            if len(values) != 5:
                raise RuntimeError(f"Invalid annotation: {image.name}")

            cls = int(values[0])
            x, y, bw, bh = map(float, values[1:])

            if not 0 <= cls < len(names):
                raise RuntimeError("Invalid class ID")

            if not all(math.isfinite(v) for v in [x, y, bw, bh]):
                raise RuntimeError("Invalid coordinate")

            if not (
                0 <= x <= 1 and 0 <= y <= 1
                and 0 < bw <= 1 and 0 < bh <= 1
            ):
                raise RuntimeError("Invalid normalized bounding box")

            x1 = int((x - bw / 2) * w)
            y1 = int((y - bh / 2) * h)
            x2 = int((x + bw / 2) * w)
            y2 = int((y + bh / 2) * h)

            if x1 < -1 or y1 < -1 or x2 > w+1 or y2 > h+1:
                raise RuntimeError("Bounding box outside image")

            boxes.append((cls, x1, y1, x2, y2))
            class_counts[names[cls]] += 1

        records.append((image, boxes))

    video_sets[split] = videos

    selected = random.sample(records, 4)

    for index, (image, boxes) in enumerate(selected, 1):

        img = cv2.imread(str(image))

        for cls, x1, y1, x2, y2 in boxes:

            cv2.rectangle(
                img, (x1, y1), (x2, y2), (0, 220, 0), 2
            )

            cv2.putText(
                img,
                names[cls],
                (max(0, x1), max(18, y1 - 5)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 220, 0),
                2
            )

        filename = f"{split}_sample_{index:02d}.jpg"
        destination = OUTPUT / filename

        if not cv2.imwrite(str(destination), img):
            raise RuntimeError(f"Could not save {filename}")

        preview = cv2.resize(img, (640, 360))
        contact_images.append(preview)

    summary.append({
        "split": split,
        "images": len(images),
        "labels": len(labels),
        "videos": len(videos),
        **{name: class_counts[name] for name in names},
        "total_objects": sum(class_counts.values())
    })

    print(f"\n{split.upper()} PASSED")
    print("Images:", len(images))
    print("Labels:", len(labels))
    print("Videos:", len(videos))
    print("Objects:", sum(class_counts.values()))

for a, b in [
    ("train", "valid"),
    ("train", "test"),
    ("valid", "test")
]:
    assert not (video_sets[a] & video_sets[b])

canvas = __import__("numpy").zeros(
    (1440, 1920, 3), dtype="uint8"
)

for i, img in enumerate(contact_images):
    row, col = divmod(i, 3)
    canvas[
        row*360:(row+1)*360,
        col*640:(col+1)*640
    ] = img

contact_path = OUTPUT / "ground_truth_contact_sheet.jpg"

assert cv2.imwrite(str(contact_path), canvas)

with open(
    OUTPUT / "visualization_summary.csv",
    "w", newline="", encoding="utf-8-sig"
) as f:

    writer = csv.DictWriter(
        f, fieldnames=summary[0].keys()
    )
    writer.writeheader()
    writer.writerows(summary)

print("\nALL INTEGRITY CHECKS PASSED")
print("Video overlap: 0")
print("Visualized images:", len(contact_images))
print("Contact sheet:", contact_path.resolve())
print("VISUALIZATION COMPLETED")
