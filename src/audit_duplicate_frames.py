from pathlib import Path
from collections import defaultdict
from PIL import Image, ImageOps
import hashlib
import re
import csv

ROOT = Path(r"D:\Vehicle_Detection_Data\ua_detrac")
OUT = Path("outputs")
OUT.mkdir(exist_ok=True)

extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
groups = defaultdict(list)

def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

def pixel_hash(path):
    with Image.open(path) as img:
        img = ImageOps.exif_transpose(img).convert("RGB")
        h = hashlib.sha256()
        h.update(str(img.size).encode())
        h.update(img.tobytes())
        return h.hexdigest(), img.size

def label_hash(path):
    if not path.exists():
        return "MISSING"

    content = path.read_text(encoding="utf-8").strip()
    normalized = "\n".join(
        " ".join(line.split())
        for line in content.splitlines()
    )
    return hashlib.sha256(normalized.encode()).hexdigest()

print("=" * 65)
print("DUPLICATE SOURCE FRAME AUDIT")
print("=" * 65)

total = 0

for split in ["train", "valid", "test"]:

    image_dir = ROOT / split / "images"
    label_dir = ROOT / split / "labels"

    for image in image_dir.iterdir():

        if image.suffix.lower() not in extensions:
            continue

        total += 1

        match = re.search(
            r"(MVI_\d+)_img(\d+)", image.stem
        )

        if not match:
            continue

        key = (match.group(1), match.group(2))

        groups[key].append({
            "split": split,
            "image": image,
            "label": label_dir / (image.stem + ".txt")
        })

        if total % 2000 == 0:
            print(f"Scanned {total} images")

duplicates = {
    key: records
    for key, records in groups.items()
    if len(records) > 1
}

rows = []

print("\n" + "=" * 65)
print("DUPLICATE SOURCE FRAME RESULTS")
print("=" * 65)

for key, records in sorted(duplicates.items()):

    print(f"\nSOURCE FRAME: {key[0]} / {key[1]}")
    print("Copies:", len(records))

    details = []

    for record in records:

        try:
            file_hash = sha256_file(record["image"])
            pixels, size = pixel_hash(record["image"])
            labels = label_hash(record["label"])

        except Exception as e:
            print("ERROR:", record["image"], e)
            raise

        detail = {
            "split": record["split"],
            "video_id": key[0],
            "frame_number": key[1],
            "filename": record["image"].name,
            "file_hash": file_hash,
            "pixel_hash": pixels,
            "label_hash": labels,
            "width": size[0],
            "height": size[1],
            "image_path": str(record["image"])
        }

        details.append(detail)
        rows.append(detail)

        print("\nFile:", record["image"].name)
        print("Split:", record["split"])
        print("Dimensions:", size)
        print("File hash:", file_hash[:16])
        print("Pixel hash:", pixels[:16])
        print("Label hash:", labels[:16])

    pixel_variants = len({
        d["pixel_hash"] for d in details
    })

    label_variants = len({
        d["label_hash"] for d in details
    })

    file_variants = len({
        d["file_hash"] for d in details
    })

    print("\nPixel variants:", pixel_variants)
    print("Label variants:", label_variants)
    print("File variants:", file_variants)

    if pixel_variants == 1 and label_variants == 1:
        print("RESULT: EXACT PIXEL AND LABEL DUPLICATE")
    elif pixel_variants == 1:
        print("RESULT: SAME PIXELS, DIFFERENT LABELS")
    else:
        print("RESULT: DIFFERENT PIXEL CONTENTS")

report = OUT / "duplicate_frame_audit.csv"

with open(report, "w", newline="", encoding="utf-8-sig") as f:

    fields = [
        "split", "video_id", "frame_number",
        "filename", "file_hash", "pixel_hash",
        "label_hash", "width", "height", "image_path"
    ]

    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)

print("\n" + "=" * 65)
print("AUDIT SUMMARY")
print("=" * 65)
print("Total images scanned:", total)
print("Unique source frame keys:", len(groups))
print("Duplicate source frame groups:", len(duplicates))
print("Extra image copies:", sum(
    len(v)-1 for v in duplicates.values()
))
print("Report:", report.resolve())
print("\nDUPLICATE AUDIT COMPLETED")
