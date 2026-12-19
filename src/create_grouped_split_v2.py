from pathlib import Path
from collections import defaultdict, Counter
from shutil import copy2
import csv
import random
import re
import yaml
import json

ROOT = Path(r"D:\Vehicle_Detection_Data\ua_detrac")
DEST = Path(r"D:\Vehicle_Detection_Data\ua_detrac_grouped")
TEMP = DEST.with_name(DEST.name + "_staging")

OUT = Path("outputs")
OUT.mkdir(exist_ok=True)

if DEST.exists() or TEMP.exists():
    raise RuntimeError("Destination or staging already exists. Inspect first.")

with open(ROOT / "data.yaml", encoding="utf-8") as f:
    config = yaml.safe_load(f)

names = config["names"]
extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

groups = defaultdict(list)
evaluation_stats = defaultdict(Counter)
excluded = []
total = 0

print("=" * 65)
print("CORRECTED VIDEO-WISE DATASET BUILDER")
print("=" * 65)

for split in ["train", "valid", "test"]:

    images = ROOT / split / "images"
    labels = ROOT / split / "labels"

    for image in sorted(images.iterdir()):

        if image.suffix.lower() not in extensions:
            continue

        total += 1

        match = re.search(
            r"(MVI_\d+)_img(\d+)", image.stem
        )

        if not match:
            raise RuntimeError(f"Unknown filename: {image.name}")

        video = match.group(1)
        frame = match.group(2)

        label = labels / (image.stem + ".txt")

        if not label.exists():
            raise RuntimeError(f"Missing label: {image.name}")

        content = label.read_text(encoding="utf-8").strip()

        if not content:
            excluded.append({
                "image": image.name,
                "original_split": split,
                "video": video,
                "reason": "Empty annotation"
            })
            continue

        counts = Counter()

        for line in content.splitlines():
            class_id = int(line.split()[0])
            counts[names[class_id]] += 1

        record = {
            "image": image,
            "label": label,
            "video": video,
            "frame": frame,
            "original_split": split,
            "counts": counts
        }

        groups[video].append(record)

        if split in ["valid", "test"]:
            evaluation_stats[video]["images"] += 1
            evaluation_stats[video].update(counts)

    print(f"Scanned original {split}")

videos = sorted(groups)

assert total == 23319
assert len(videos) == 100
assert len(excluded) == 5

print("Original images:", total)
print("Unique video sequences:", len(videos))
print("Empty annotations excluded:", len(excluded))

# Select a reproducible split with reasonable class coverage.

ratios = {
    "train": 0.70,
    "valid": 0.15,
    "test": 0.15
}

overall = Counter()

for video in videos:
    overall.update(evaluation_stats[video])

best_score = float("inf")
best_assignment = None
best_seed = None

for seed in range(42, 3042):

    shuffled = videos.copy()
    random.Random(seed).shuffle(shuffled)

    assignment = {
        "train": shuffled[:70],
        "valid": shuffled[70:85],
        "test": shuffled[85:]
    }

    score = 0

    for split, selected in assignment.items():

        counts = Counter()

        for video in selected:
            counts.update(evaluation_stats[video])

        for key in ["images"] + names:

            target = overall[key] * ratios[split]

            score += (
                (counts[key] - target) / max(target, 1)
            ) ** 2

            if counts[key] == 0:
                score += 1000

    if score < best_score:
        best_score = score
        best_assignment = assignment
        best_seed = seed

print("Selected random seed:", best_seed)

TEMP.mkdir(parents=True)

summary = []
manifest = []
copied = 0

for split, selected in best_assignment.items():

    image_dir = TEMP / split / "images"
    label_dir = TEMP / split / "labels"

    image_dir.mkdir(parents=True)
    label_dir.mkdir(parents=True)

    class_counts = Counter()
    frame_keys = set()
    image_count = 0

    for video in selected:

        for record in groups[video]:

            # Never move original training variants into evaluation sets.
            if (
                split in ["valid", "test"]
                and record["original_split"] == "train"
            ):
                excluded.append({
                    "image": record["image"].name,
                    "original_split": "train",
                    "video": video,
                    "reason": "Training variant of held-out video"
                })
                continue

            image_target = image_dir / record["image"].name
            label_target = label_dir / record["label"].name

            if image_target.exists() or label_target.exists():
                raise RuntimeError("Duplicate destination filename")

            copy2(record["image"], image_target)
            copy2(record["label"], label_target)

            frame_keys.add((video, record["frame"]))
            class_counts.update(record["counts"])
            image_count += 1
            copied += 1

            manifest.append({
                "image": record["image"].name,
                "video": video,
                "frame": record["frame"],
                "original_split": record["original_split"],
                "new_split": split
            })

            if copied % 2000 == 0:
                print(f"Copied {copied} images")

    actual_images = len(list(image_dir.iterdir()))
    actual_labels = len(list(label_dir.glob("*.txt")))

    assert actual_images == image_count
    assert actual_labels == image_count

    for name in names:
        if class_counts[name] == 0:
            raise RuntimeError(f"{split} has no {name} annotations")

    summary.append({
        "split": split,
        "videos": len(selected),
        "images": image_count,
        "labels": actual_labels,
        "unique_source_frames": len(frame_keys),
        **{name: class_counts[name] for name in names},
        "total_objects": sum(class_counts.values())
    })

# Verify video separation using the copied-file manifest.

video_sets = {
    split: {
        row["video"] for row in manifest
        if row["new_split"] == split
    }
    for split in ratios
}

for a, b in [
    ("train", "valid"),
    ("train", "test"),
    ("valid", "test")
]:
    assert len(video_sets[a] & video_sets[b]) == 0

assert [len(video_sets[s]) for s in ratios] == [70, 15, 15]
assert copied + len(excluded) == total

new_yaml = {
    "path": DEST.as_posix(),
    "train": "train/images",
    "val": "valid/images",
    "test": "test/images",
    "nc": len(names),
    "names": names
}

with open(TEMP / "data.yaml", "w", encoding="utf-8") as f:
    yaml.safe_dump(new_yaml, f, sort_keys=False)

def save_csv(filename, records):

    with open(
        TEMP / filename, "w",
        newline="", encoding="utf-8-sig"
    ) as f:
        writer = csv.DictWriter(
            f, fieldnames=list(records[0].keys())
        )
        writer.writeheader()
        writer.writerows(records)

save_csv("split_summary.csv", summary)
save_csv("split_manifest.csv", manifest)
save_csv("excluded_images.csv", excluded)

metadata = {
    "seed": best_seed,
    "search_attempts": 3000,
    "source_images": total,
    "retained_images": copied,
    "excluded_images": len(excluded),
    "evaluation_policy": "Original validation and test images only",
    "source_license": "CC BY 4.0"
}

with open(TEMP / "split_metadata.json", "w", encoding="utf-8") as f:
    json.dump(metadata, f, indent=2)

TEMP.rename(DEST)

for filename in [
    "split_summary.csv",
    "split_manifest.csv",
    "excluded_images.csv",
    "split_metadata.json"
]:
    copy2(DEST / filename, OUT / filename)

print("\n" + "=" * 65)
print("FINAL DATASET SUMMARY")
print("=" * 65)

for row in summary:
    print()
    for key, value in row.items():
        print(f"{key}: {value}")

print("\nTrain-valid video overlap: 0")
print("Train-test video overlap: 0")
print("Valid-test video overlap: 0")

print("Original images:", total)
print("Retained images:", copied)
print("Excluded images:", len(excluded))

print("\nDataset:", DEST)
print("YOLO config:", DEST / "data.yaml")

print("\nDATASET BUILD SUCCESSFUL")
