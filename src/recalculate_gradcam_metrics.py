
from pathlib import Path
import csv
import cv2
import numpy as np

ROOT = Path(r"D:\Vehicle_Detection_Data")

IMAGE_DIR = ROOT / "ua_detrac_grouped" / "test" / "images"
LABEL_DIR = ROOT / "ua_detrac_grouped" / "test" / "labels"

CAM_DIR = ROOT / "gradcam_analysis" / "raw_heatmaps"

SOURCE_CSV = ROOT / "gradcam_analysis" / "gradcam_attention_metrics.csv"

OUTPUT_CSV = ROOT / "gradcam_analysis" / "gradcam_attention_metrics_corrected.csv"

CLASSES = ["bus", "car", "truck", "van"]
SCALES = ["P3", "P4", "P5"]


def read_ground_truth(label_path, target_class, width, height):

    mask = np.zeros((height, width), dtype=bool)

    if not label_path.exists():
        raise FileNotFoundError(label_path)

    for line in label_path.read_text(
        encoding="utf-8"
    ).splitlines():

        parts = line.split()

        if len(parts) < 5:
            continue

        try:
            class_id = int(float(parts[0]))

            x, y, w, h = map(float, parts[1:5])

        except ValueError:
            continue

        if class_id != target_class:
            continue

        x1 = int(np.floor((x - w / 2) * width))
        y1 = int(np.floor((y - h / 2) * height))

        x2 = int(np.ceil((x + w / 2) * width))
        y2 = int(np.ceil((y + h / 2) * height))

        x1 = np.clip(x1, 0, width)
        x2 = np.clip(x2, 0, width)

        y1 = np.clip(y1, 0, height)
        y2 = np.clip(y2, 0, height)

        if x2 > x1 and y2 > y1:
            mask[y1:y2, x1:x2] = True

    return mask


def calculate_metrics(cam, mask):

    background = ~mask

    total = float(cam.sum())

    if total <= 1e-12:
        raise ValueError("Empty Grad-CAM heatmap")

    vehicle_attention = float(cam[mask].sum())

    attention_fraction = vehicle_attention / total

    area_fraction = float(mask.mean())

    concentration = (
        attention_fraction / area_fraction
    )

    return {
        "vehicle_attention_fraction": attention_fraction,
        "vehicle_area_fraction": area_fraction,
        "attention_concentration": concentration,
        "vehicle_mean_attention": float(cam[mask].mean()),
        "background_mean_attention": (
            float(cam[background].mean())
            if background.any() else None
        ),
    }


def main():

    print("=" * 65)
    print("ORIGINAL-RESOLUTION ATTENTION METRIC CORRECTION")
    print("=" * 65)

    with SOURCE_CSV.open(
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as f:

        rows = list(csv.DictReader(f))

    if not rows:
        raise RuntimeError("Source CSV is empty")

    for index, row in enumerate(rows, start=1):

        image_name = row["image"]
        target_class = CLASSES.index(row["target_class"])
        scale = row["scale"]

        image_path = IMAGE_DIR / image_name

        label_path = (
            LABEL_DIR / (Path(image_name).stem + ".txt")
        )

        original = cv2.imread(str(image_path))

        if original is None:
            raise RuntimeError(
                f"Cannot read image: {image_path}"
            )

        height, width = original.shape[:2]

        pattern = (
            f"*_{Path(image_name).stem}_{scale}.png"
        )

        matches = list(CAM_DIR.glob(pattern))

        if len(matches) != 1:
            raise RuntimeError(
                f"Expected one heatmap for {image_name} "
                f"{scale}, found {len(matches)}"
            )

        raw_cam = cv2.imread(
            str(matches[0]),
            cv2.IMREAD_GRAYSCALE
        )

        if raw_cam is None:
            raise RuntimeError(
                f"Cannot read heatmap: {matches[0]}"
            )

        if raw_cam.shape != (height, width):

            raw_cam = cv2.resize(
                raw_cam,
                (width, height),
                interpolation=cv2.INTER_LINEAR
            )

        cam = raw_cam.astype(np.float64) / 255.0

        mask = read_ground_truth(
            label_path,
            target_class,
            width,
            height
        )

        if not mask.any():
            raise RuntimeError(
                f"No target-class ground truth: {image_name}"
            )

        metrics = calculate_metrics(cam, mask)

        row.update({
            key: str(value)
            for key, value in metrics.items()
        })

        print(
            f"{index:02d}/{len(rows)} "
            f"{row['target_class']:5s} "
            f"{scale}: "
            f"Concentration = "
            f"{metrics['attention_concentration']:.3f}"
        )

    fields = list(rows[0].keys())

    with OUTPUT_CSV.open(
        "w",
        encoding="utf-8-sig",
        newline=""
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=fields
        )

        writer.writeheader()
        writer.writerows(rows)

    print("\n" + "=" * 65)
    print("CORRECTED SUMMARY")
    print("=" * 65)

    for scale in SCALES:

        subset = [
            r for r in rows if r["scale"] == scale
        ]

        concentration = np.array([
            float(r["attention_concentration"])
            for r in subset
        ])

        attention = np.array([
            float(r["vehicle_attention_fraction"])
            for r in subset
        ])

        area = np.array([
            float(r["vehicle_area_fraction"])
            for r in subset
        ])

        print(f"\n{scale}")

        print(
            "Mean vehicle attention:",
            f"{attention.mean():.4f}"
        )

        print(
            "Mean vehicle area:",
            f"{area.mean():.4f}"
        )

        print(
            "Mean concentration:",
            f"{concentration.mean():.4f}"
        )

        print(
            "Median concentration:",
            f"{np.median(concentration):.4f}"
        )

        print(
            "Samples with concentration > 1:",
            int((concentration > 1).sum()),
            "/",
            len(concentration)
        )

    print("\nCORRECTED CSV SAVED:")
    print(OUTPUT_CSV)

    print("\nANALYSIS COMPLETED")


if __name__ == "__main__":
    main()
