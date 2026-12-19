from pathlib import Path
from collections import Counter
from PIL import Image
import math
import re
import yaml

ROOT = Path(r"D:\Vehicle_Detection_Data\ua_detrac")

with open(ROOT / "data.yaml", encoding="utf-8") as f:
    config = yaml.safe_load(f)

names = config["names"]
extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

all_classes = Counter()
frame_sets = {}
video_sets = {}

print("=" * 60)
print("UA-DETRAC DATASET QUALITY ANALYSIS")
print("=" * 60)

for split in ["train", "valid", "test"]:

    image_dir = ROOT / split / "images"
    label_dir = ROOT / split / "labels"

    images = sorted(
        p for p in image_dir.iterdir()
        if p.suffix.lower() in extensions
    )

    labels = sorted(label_dir.glob("*.txt"))

    image_names = {p.stem for p in images}
    label_names = {p.stem for p in labels}

    missing = image_names - label_names
    orphan = label_names - image_names

    class_counts = Counter()
    invalid = 0
    boundary_warnings = 0
    empty = 0
    corrupt = 0

    frames = set()
    videos = set()

    print(f"\n--- {split.upper()} DATASET ---")

    for i, image in enumerate(images, 1):

        match = re.search(
            r"(MVI_\d+)_img(\d+)", image.stem
        )

        if match:
            videos.add(match.group(1))
            frames.add(
                (match.group(1), match.group(2))
            )

        try:
            with Image.open(image) as img:
                img.load()
        except Exception:
            corrupt += 1

        if i % 2000 == 0:
            print(f"Checked {i}/{len(images)} images")

    for label in labels:

        lines = label.read_text(
            encoding="utf-8"
        ).strip().splitlines()

        if not lines:
            empty += 1

        for line in lines:

            parts = line.split()

            try:
                if len(parts) != 5:
                    raise ValueError()

                class_id = int(parts[0])

                x, y, w, h = map(float, parts[1:])

                if not 0 <= class_id < len(names):
                    raise ValueError()

                if not all(
                    math.isfinite(v)
                    and 0 <= v <= 1
                    for v in [x, y, w, h]
                ):
                    raise ValueError()

                if w <= 0 or h <= 0:
                    raise ValueError()

                class_counts[class_id] += 1

                if (
                    x - w/2 < -0.001
                    or y - h/2 < -0.001
                    or x + w/2 > 1.001
                    or y + h/2 > 1.001
                ):
                    boundary_warnings += 1

            except ValueError:
                invalid += 1

    print("Images:", len(images))
    print("Labels:", len(labels))
    print("Missing labels:", len(missing))
    print("Orphan labels:", len(orphan))
    print("Empty labels:", empty)
    print("Invalid annotations:", invalid)
    print("Bounding box boundary warnings:", boundary_warnings)
    print("Corrupt images:", corrupt)
    print("Recognized source frames:", len(frames))
    print("Video sequences:", len(videos))

    print("\nClass Distribution:")

    for class_id, name in enumerate(names):
        print(f"  {name}: {class_counts[class_id]}")

    all_classes.update(class_counts)
    frame_sets[split] = frames
    video_sets[split] = videos

print("\n" + "=" * 60)
print("OVERALL CLASS DISTRIBUTION")
print("=" * 60)

for class_id, name in enumerate(names):
    print(f"{name}: {all_classes[class_id]}")

print("Total annotated objects:", sum(all_classes.values()))

print("\n--- DATA LEAKAGE CHECK ---")

for a, b in [
    ("train", "valid"),
    ("train", "test"),
    ("valid", "test")
]:
    print(f"\n{a} vs {b}")
    print("Shared source frames:",
          len(frame_sets[a] & frame_sets[b]))
    print("Shared video sequences:",
          len(video_sets[a] & video_sets[b]))

print("\nDATASET ANALYSIS COMPLETED")
