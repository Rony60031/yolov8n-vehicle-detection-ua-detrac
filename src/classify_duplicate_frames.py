from pathlib import Path
from collections import defaultdict, Counter
import csv

source = Path("outputs/duplicate_frame_audit.csv")
output = Path("outputs")

if not source.exists():
    raise FileNotFoundError(source)

groups = defaultdict(list)

with open(source, encoding="utf-8-sig", newline="") as f:
    for row in csv.DictReader(f):
        key = (row["video_id"], row["frame_number"])
        groups[key].append(row)

categories = Counter()
split_overlaps = Counter()
details = []

for (video, frame), records in sorted(groups.items()):

    pixels = {r["pixel_hash"] for r in records}
    labels = {r["label_hash"] for r in records}
    files = {r["file_hash"] for r in records}
    splits = sorted({r["split"] for r in records})

    if len(pixels) == 1 and len(labels) == 1:
        category = "SAME_PIXELS_SAME_LABELS"

    elif len(pixels) == 1 and len(labels) > 1:
        category = "SAME_PIXELS_DIFFERENT_LABELS"

    elif len(pixels) > 1 and len(labels) == 1:
        category = "DIFFERENT_PIXELS_SAME_LABELS"

    else:
        category = "DIFFERENT_PIXELS_DIFFERENT_LABELS"

    categories[category] += 1

    if len(splits) > 1:
        split_overlaps["cross_split_groups"] += 1

    details.append({
        "video_id": video,
        "frame_number": frame,
        "copies": len(records),
        "pixel_variants": len(pixels),
        "label_variants": len(labels),
        "file_variants": len(files),
        "splits": ",".join(splits),
        "category": category
    })

report = output / "duplicate_frame_group_summary.csv"

with open(report, "w", encoding="utf-8-sig", newline="") as f:

    fields = [
        "video_id", "frame_number", "copies",
        "pixel_variants", "label_variants",
        "file_variants", "splits", "category"
    ]

    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()
    writer.writerows(details)

print("=" * 65)
print("DUPLICATE FRAME CLASSIFICATION")
print("=" * 65)

print("Total duplicate groups:", len(groups))
print("Additional records:", sum(
    len(records)-1 for records in groups.values()
))

for category, count in categories.items():
    print(f"{category}: {count}")

print("\nCROSS-SPLIT ANALYSIS")
print("Repeated source frames across original splits:",
      split_overlaps["cross_split_groups"])

print("\nOUTPUT FILE:")
print(report.resolve())

print("\nCLASSIFICATION COMPLETED")
