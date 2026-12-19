from pathlib import Path
from collections import defaultdict, Counter
from shutil import copy2
import random
import re
import math
import csv
import yaml
import json

SOURCE = Path(r"D:\Vehicle_Detection_Data\ua_detrac")
OUTPUT = Path(r"D:\Vehicle_Detection_Data\ua_detrac_grouped")
STAGING = Path(r"D:\Vehicle_Detection_Data\ua_detrac_grouped_staging")

EXCLUDED_IMAGES = {
    "MVI_39811_img00262_jpg.rf.624861173535e67fda9a20fc9103ef99.jpg",
    "MVI_40152_img01561_jpg.rf.9a2f204ea00dcec449c6fd09ae251c98.jpg",
    "MVI_40152_img01596_jpg.rf.c507c2fa2efe179553b804013f4578e7.jpg",
    "MVI_40152_img01598_jpg.rf.7bde9f77cdf12ef74a6f516b4ea51c23.jpg",
    "MVI_63544_img00815_jpg.rf.f221a4858a77fe7a77696261ae33310d.jpg",
}

EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
RATIOS = {"train": 0.70, "valid": 0.15, "test": 0.15}
SEED_BASE = 20261215
ATTEMPTS = 3000

def stop(message):
    raise RuntimeError(message)

print("=" * 65)
print("VIDEO-WISE INDEPENDENT DATASET BUILDER")
print("=" * 65)

if not SOURCE.is_dir():
    stop(f"Source dataset not found: {SOURCE}")

if OUTPUT.exists():
    stop(f"Output already exists. Nothing overwritten: {OUTPUT}")

if STAGING.exists():
    stop(
        f"Staging folder already exists. Inspect it first: {STAGING}"
    )

with open(SOURCE / "data.yaml", encoding="utf-8") as f:
    source_config = yaml.safe_load(f)

names = source_config["names"]

if not isinstance(names, list) or len(names) != 4:
    stop("Unexpected class configuration in data.yaml")

print("Classes:", names)

groups = defaultdict(list)
group_stats = defaultdict(lambda: {
    "images": 0,
    "objects": Counter()
})

excluded_records = []
all_frames = {}
all_image_names = set()
all_class_counts = Counter()
all_images = 0

for original_split in ["train", "valid", "test"]:

    image_dir = SOURCE / original_split / "images"
    label_dir = SOURCE / original_split / "labels"

    if not image_dir.is_dir() or not label_dir.is_dir():
        stop(f"Missing images or labels directory: {original_split}")

    images = sorted(
        p for p in image_dir.iterdir()
        if p.is_file() and p.suffix.lower() in EXTENSIONS
    )

    labels = list(label_dir.glob("*.txt"))

    image_stems = {p.stem for p in images}
    label_stems = {p.stem for p in labels}

    if image_stems != label_stems:
        stop(
            f"Image-label mismatch in {original_split}: "
            f"missing={len(image_stems-label_stems)}, "
            f"orphan={len(label_stems-image_stems)}"
        )

    print(f"\nReading {original_split}: {len(images)} images")

    for image in images:

        all_images += 1

        if image.name in all_image_names:
            stop(f"Duplicate image filename: {image.name}")

        all_image_names.add(image.name)

        match = re.search(
            r"(MVI_\d+)_img(\d+)",
            image.stem
        )

        if not match:
            stop(f"Cannot identify video/frame: {image.name}")

        video_id = match.group(1)
        frame_number = match.group(2)
        frame_key = (video_id, frame_number)

        if frame_key in all_frames:
            stop(
                "Duplicate source frame detected: "
                f"{frame_key}\n{all_frames[frame_key]}\n{image}"
            )

        all_frames[frame_key] = image

        label = label_dir / (image.stem + ".txt")
        content = label.read_text(encoding="utf-8").strip()

        if image.name in EXCLUDED_IMAGES:

            if content:
                stop(
                    f"Expected empty label but found annotations: {image.name}"
                )

            excluded_records.append({
                "image": image.name,
                "video_id": video_id,
                "original_split": original_split,
                "reason": "Empty label; visual inspection flagged possible missing annotations"
            })
            continue

        if not content:
            stop(
                f"Unexpected empty label: {image.name}. "
                "Inspect before continuing."
            )

        class_counts = Counter()

        for line_number, line in enumerate(content.splitlines(), 1):

            parts = line.split()

            if len(parts) != 5:
                stop(f"Malformed annotation: {label}, line {line_number}")

            try:
                class_id = int(parts[0])
                x, y, w, h = map(float, parts[1:])
            except ValueError:
                stop(f"Invalid annotation values: {label}")

            if not 0 <= class_id < len(names):
                stop(f"Invalid class ID: {label}")

            if not all(
                math.isfinite(v) and 0 <= v <= 1
                for v in [x, y, w, h]
            ):
                stop(f"Invalid normalized coordinates: {label}")

            if w <= 0 or h <= 0:
                stop(f"Invalid bounding box size: {label}")

            if (
                x-w/2 < -0.001 or y-h/2 < -0.001
                or x+w/2 > 1.001 or y+h/2 > 1.001
            ):
                stop(f"Bounding box outside image: {label}")

            class_counts[names[class_id]] += 1

        record = {
            "image": image,
            "label": label,
            "video_id": video_id,
            "frame_number": frame_number,
            "original_split": original_split,
            "class_counts": class_counts
        }

        groups[video_id].append(record)
        group_stats[video_id]["images"] += 1
        group_stats[video_id]["objects"].update(class_counts)
        all_class_counts.update(class_counts)

print("\n" + "=" * 65)
print("SOURCE DATA VALIDATION")
print("=" * 65)

print("Original images:", all_images)
print("Excluded images:", len(excluded_records))
print("Clean images:", sum(len(v) for v in groups.values()))
print("Unique video sequences:", len(groups))
print("Unique source frames:", len(all_frames))

if len(excluded_records) != len(EXCLUDED_IMAGES):
    stop(
        f"Expected {len(EXCLUDED_IMAGES)} excluded images, "
        f"found {len(excluded_records)}"
    )

if len(groups) != 100:
    stop(f"Expected 100 video sequences, found {len(groups)}")

if len(all_images) - len(excluded_records) != 23314:
    stop("Unexpected clean image count. Inspect source dataset.")

video_ids = sorted(groups)
total_clean_images = sum(len(v) for v in groups.values())

# Search for a group assignment with good image and class balance.
# The same video can never appear in multiple splits.

def calculate_score(assignment):

    split_images = Counter()
    split_objects = {
        split: Counter() for split in RATIOS
    }

    for split, assigned_videos in assignment.items():

        for video in assigned_videos:

            split_images[split] += group_stats[video]["images"]
            split_objects[split].update(
                group_stats[video]["objects"]
            )

    score = 0.0

    for split, ratio in RATIOS.items():

        target_images = total_clean_images * ratio

        score += 2.0 * (
            (split_images[split] - target_images)
            / max(target_images, 1)
        ) ** 2

        for name in names:

            target = all_class_counts[name] * ratio
            actual = split_objects[split][name]

            score += (
                (actual - target) / max(target, 1)
            ) ** 2

            if actual == 0:
                score += 1000

    return score

best_assignment = None
best_score = float("inf")
best_seed = None

print("\nSearching for a balanced video-wise split...")

for attempt in range(ATTEMPTS):

    seed = SEED_BASE + attempt
    shuffled = video_ids.copy()

    random.Random(seed).shuffle(shuffled)

    assignment = {
        "train": set(shuffled[:70]),
        "valid": set(shuffled[70:85]),
        "test": set(shuffled[85:])
    }

    score = calculate_score(assignment)

    if score < best_score:
        best_score = score
        best_assignment = assignment
        best_seed = seed

print("Best assignment found.")
print("Selected seed:", best_seed)
print("Balance score:", round(best_score, 6))

# Verify no video overlap before copying.

for a, b in [
    ("train", "valid"),
    ("train", "test"),
    ("valid", "test")
]:
    overlap = best_assignment[a] & best_assignment[b]

    if overlap:
        stop(f"Video overlap detected: {a} vs {b}: {overlap}")

# Prepare a staging directory. Original data remains untouched.

STAGING.mkdir(parents=True)

for split in RATIOS:
    (STAGING / split / "images").mkdir(parents=True)
    (STAGING / split / "labels").mkdir(parents=True)

manifest = []
summary = []
copied = 0
expected_images = total_clean_images

for split in ["train", "valid", "test"]:

    split_videos = best_assignment[split]
    split_records = [
        record
        for video in split_videos
        for record in groups[video]
    ]

    split_objects = Counter()

    for record in split_records:

        image_destination = (
            STAGING / split / "images" / record["image"].name
        )

        label_destination = (
            STAGING / split / "labels" / record["label"].name
        )

        copy2(record["image"], image_destination)
        copy2(record["label"], label_destination)

        split_objects.update(record["class_counts"])

        manifest.append({
            "image": record["image"].name,
            "video_id": record["video_id"],
            "frame_number": record["frame_number"],
            "original_split": record["original_split"],
            "new_split": split
        })

        copied += 1

        if copied % 1000 == 0:
            print(f"Copied {copied}/{expected_images} images")

    summary.append({
        "split": split,
        "video_sequences": len(split_videos),
        "images": len(split_records),
        "labels": len(split_records),
        **{name: split_objects[name] for name in names},
        "total_objects": sum(split_objects.values())
    })

# Create the new, corrected YOLO configuration.

new_config = {
    "path": OUTPUT.as_posix(),
    "train": "train/images",
    "val": "valid/images",
    "test": "test/images",
    "nc": len(names),
    "names": names,
    "license": "CC BY 4.0",
    "split_method": "video-wise independent split",
    "split_seed": best_seed
}

with open(STAGING / "data.yaml", "w", encoding="utf-8") as f:
    yaml.safe_dump(
        new_config,
        f,
        sort_keys=False,
        allow_unicode=True
    )

# Save experiment records.

with open(
    STAGING / "split_manifest.csv",
    "w",
    newline="",
    encoding="utf-8-sig"
) as f:

    writer = csv.DictWriter(
        f,
        fieldnames=[
            "image", "video_id", "frame_number",
            "original_split", "new_split"
        ]
    )
    writer.writeheader()
    writer.writerows(manifest)

with open(
    STAGING / "excluded_images.csv",
    "w",
    newline="",
    encoding="utf-8-sig"
) as f:

    writer = csv.DictWriter(
        f,
        fieldnames=[
            "image", "video_id", "original_split", "reason"
        ]
    )
    writer.writeheader()
    writer.writerows(excluded_records)

with open(
    STAGING / "split_summary.csv",
    "w",
    newline="",
    encoding="utf-8-sig"
) as f:

    writer = csv.DictWriter(
        f,
        fieldnames=[
            "split", "video_sequences", "images",
            "labels", *names, "total_objects"
        ]
    )
    writer.writeheader()
    writer.writerows(summary)

metadata = {
    "source": str(SOURCE),
    "output": str(OUTPUT),
    "random_seed": best_seed,
    "search_attempts": ATTEMPTS,
    "target_video_ratios": RATIOS,
    "video_sequences": len(groups),
    "original_images": all_images,
    "excluded_images": len(excluded_records),
    "clean_images": expected_images,
    "class_names": names
}

with open(STAGING / "split_metadata.json", "w", encoding="utf-8") as f:
    json.dump(metadata, f, indent=2)

# Final file-count verification.

image_count = sum(
    1 for p in STAGING.rglob("*")
    if p.is_file()
    and p.parent.name == "images"
    and p.suffix.lower() in EXTENSIONS
)

label_count = sum(
    1 for p in STAGING.rglob("*.txt")
    if p.parent.name == "labels"
)

if image_count != expected_images or label_count != expected_images:
    stop(
        f"Copied file count mismatch: images={image_count}, "
        f"labels={label_count}, expected={expected_images}"
    )

# Verify the video-wise separation in the actual manifest.

manifest_groups = {
    split: {
        row["video_id"]
        for row in manifest
        if row["new_split"] == split
    }
    for split in RATIOS
}

for a, b in [
    ("train", "valid"),
    ("train", "test"),
    ("valid", "test")
]:
    if manifest_groups[a] & manifest_groups[b]:
        stop(f"Final manifest overlap: {a} vs {b}")

# Publish only after all checks pass.

STAGING.rename(OUTPUT)

print("\n" + "=" * 65)
print("NEW DATASET CREATED AND VERIFIED")
print("=" * 65)

for row in summary:

    print(f"\n{row['split'].upper()}")
    print("Videos:", row["video_sequences"])
    print("Images:", row["images"])
    print("Labels:", row["labels"])

    for name in names:
        print(f"{name}: {row[name]}")

    print("Total objects:", row["total_objects"])

print("\nExcluded images:", len(excluded_records))
print("Verified images:", image_count)
print("Verified labels:", label_count)
print("Train-valid video overlap:", 0)
print("Train-test video overlap:", 0)
print("Valid-test video overlap:", 0)

print("\nNEW DATASET LOCATION:")
print(OUTPUT)

print("\nYOLO CONFIGURATION:")
print(OUTPUT / "data.yaml")

print("\nCSV SUMMARY:")
print(OUTPUT / "split_summary.csv")

print("\nDATASET BUILD SUCCESSFUL")
