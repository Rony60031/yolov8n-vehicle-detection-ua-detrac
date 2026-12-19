from pathlib import Path
from collections import defaultdict, Counter
import re
import csv
import yaml

ROOT = Path(r"D:\Vehicle_Detection_Data\ua_detrac")
OUT = Path("outputs")
OUT.mkdir(exist_ok=True)

with open(ROOT / "data.yaml", encoding="utf-8") as f:
    config = yaml.safe_load(f)

names = config["names"]
extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

video_data = defaultdict(
    lambda: {"images": 0, "objects": Counter()}
)

split_videos = {}
empty_labels = []
unparsed = []

for split in ["train", "valid", "test"]:

    image_dir = ROOT / split / "images"
    label_dir = ROOT / split / "labels"

    videos = set()

    for image in image_dir.iterdir():

        if image.suffix.lower() not in extensions:
            continue

        match = re.search(
            r"(MVI_\d+)_img(\d+)", image.stem
        )

        if not match:
            unparsed.append(image.name)
            continue

        video_id = match.group(1)
        videos.add(video_id)

        key = (split, video_id)
        video_data[key]["images"] += 1

        label = label_dir / (image.stem + ".txt")

        if not label.exists():
            continue

        content = label.read_text(encoding="utf-8").strip()

        if not content:
            empty_labels.append((split, image.name))
            continue

        for line in content.splitlines():
            parts = line.split()

            if len(parts) != 5:
                continue

            try:
                class_id = int(parts[0])

                if 0 <= class_id < len(names):
                    video_data[key]["objects"][names[class_id]] += 1

            except ValueError:
                continue

    split_videos[split] = videos

output = OUT / "video_sequence_summary.csv"

with open(output, "w", newline="", encoding="utf-8-sig") as f:

    fields = [
        "split", "video_id", "images",
        *names, "total_objects"
    ]

    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()

    for (split, video), data in sorted(video_data.items()):

        row = {
            "split": split,
            "video_id": video,
            "images": data["images"]
        }

        for name in names:
            row[name] = data["objects"][name]

        row["total_objects"] = sum(data["objects"].values())
        writer.writerow(row)

print("=" * 55)
print("VIDEO SEQUENCE ANALYSIS")
print("=" * 55)

for split, videos in split_videos.items():
    print(f"{split}: {len(videos)} unique video sequences")

print("\nVIDEO OVERLAP")

for a, b in [
    ("train", "valid"),
    ("train", "test"),
    ("valid", "test")
]:
    shared = split_videos[a] & split_videos[b]
    print(f"{a} vs {b}: {len(shared)}")

print("\nEMPTY LABEL FILES:", len(empty_labels))

for split, name in empty_labels:
    print(split, name)

print("\nUNPARSED IMAGE NAMES:", len(unparsed))
print("\nCSV SAVED:", output.resolve())
print("\nVIDEO ANALYSIS COMPLETED")
