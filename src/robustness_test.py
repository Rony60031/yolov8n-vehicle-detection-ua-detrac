
"""
UA-DETRAC YOLOv8n ROBUSTNESS TESTING

Experiments:
1. Clean Test Images
2. Gaussian Noise
3. Synthetic Fog
4. Brightness Reduction

Model:
Experiment 2 - YOLOv8n - LR 0.005

Original test images and labels are never modified.
No model retraining is performed.
"""

from pathlib import Path
import csv
import json
import shutil


import cv2
import numpy as np
import yaml

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from ultralytics import YOLO



# ============================================================
# 1. PATH CONFIGURATION
# ============================================================

ROOT = Path(r"D:\Vehicle_Detection_Data")

PROJECT_ROOT = Path(
    r"C:\Users\I.A RONY\Documents\Vehicle_Detection_Project"
)

MODEL_PATH = (
    ROOT
    / "training_runs"
    / "experiment2_yolov8n_lr0005"
    / "weights"
    / "best.pt"
)

DATASET_ROOT = ROOT / "ua_detrac_grouped"

SOURCE_IMAGES = DATASET_ROOT / "test" / "images"
SOURCE_LABELS = DATASET_ROOT / "test" / "labels"

SOURCE_YAML = DATASET_ROOT / "data.yaml"

OUTPUT_ROOT = ROOT / "robustness_tests"

DATASETS_ROOT = OUTPUT_ROOT / "datasets"

RUNS_ROOT = OUTPUT_ROOT / "validation_runs"

CONFIG_ROOT = OUTPUT_ROOT / "configs"


# ============================================================
# 2. EXPERIMENT PARAMETERS
# ============================================================

IMAGE_SIZE = 640

BATCH_SIZE = 2

DEVICE = 0

WORKERS = 0

CONFIDENCE = 0.001

IOU_THRESHOLD = 0.7

MAX_DETECTIONS = 300

SEED = 42

GAUSSIAN_SIGMA = 25

FOG_STRENGTH = 0.25

BRIGHTNESS_FACTOR = 0.50

IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp"
}


# ============================================================
# 3. LOAD CLASS INFORMATION
# ============================================================

def load_class_information():

    if not SOURCE_YAML.is_file():
        raise FileNotFoundError(
            f"Dataset YAML not found: {SOURCE_YAML}"
        )

    with open(
        SOURCE_YAML,
        "r",
        encoding="utf-8"
    ) as file:

        config = yaml.safe_load(file)

    raw_names = config.get("names")

    if isinstance(raw_names, list):

        class_names = raw_names

    elif isinstance(raw_names, dict):

        class_names = [
            raw_names[key]
            for key in sorted(
                raw_names,
                key=lambda value: int(value)
            )
        ]

    else:

        raise ValueError(
            "Invalid class names in data.yaml"
        )

    num_classes = int(
        config.get("nc", len(class_names))
    )

    if len(class_names) != num_classes:

        raise ValueError(
            "Number of classes does not match class names."
        )

    print("\nCLASS INFORMATION")

    print("Classes:", class_names)

    print("Number of classes:", num_classes)

    return class_names, num_classes


# ============================================================
# 4. VERIFY ORIGINAL DATASET
# ============================================================

def check_inputs():

    print("\nCHECKING INPUT PATHS")

    print("=" * 65)

    required_paths = [

        MODEL_PATH,

        SOURCE_YAML,

        SOURCE_IMAGES,

        SOURCE_LABELS,

        DATASET_ROOT / "train" / "images",

        DATASET_ROOT / "valid" / "images"

    ]

    for path in required_paths:

        if not path.exists():

            raise FileNotFoundError(
                f"Required path missing: {path}"
            )

        print("[OK]", path)

    image_files = sorted([

        path
        for path in SOURCE_IMAGES.iterdir()

        if path.is_file()

        and path.suffix.lower() in IMAGE_EXTENSIONS

    ])

    if not image_files:

        raise RuntimeError(
            "No test images found."
        )

    missing_labels = []

    for image_path in image_files:

        label_path = (

            SOURCE_LABELS

            / f"{image_path.stem}.txt"

        )

        if not label_path.is_file():

            missing_labels.append(
                image_path.name
            )

    if missing_labels:

        raise RuntimeError(
            f"Missing labels: {missing_labels[:10]}"
        )

    print("\nINPUT VERIFICATION SUCCESSFUL")

    print("Total test images:", len(image_files))

    print("Total matching labels:", len(image_files))

    return image_files


# ============================================================
# 5. GAUSSIAN NOISE TRANSFORMATION
# ============================================================

def gaussian_noise(image, index):

    rng = np.random.default_rng(
        SEED + index
    )

    noise = rng.normal(

        loc=0,

        scale=GAUSSIAN_SIGMA,

        size=image.shape

    )

    result = (

        image.astype(np.float32)

        + noise

    )

    result = np.clip(

        result,

        0,

        255

    )

    return result.astype(np.uint8)


# ============================================================
# 6. FOG TRANSFORMATION
# ============================================================

def synthetic_fog(image, index):

    white_overlay = np.full_like(

        image,

        255

    )

    result = cv2.addWeighted(

        image,

        1.0 - FOG_STRENGTH,

        white_overlay,

        FOG_STRENGTH,

        0

    )

    return result


# ============================================================
# 7. BRIGHTNESS REDUCTION
# ============================================================

def reduce_brightness(image, index):

    result = (

        image.astype(np.float32)

        * BRIGHTNESS_FACTOR

    )

    result = np.clip(

        result,

        0,

        255

    )

    return result.astype(np.uint8)


# ============================================================
# 8. CREATE YOLO DATASET YAML
# ============================================================

def create_evaluation_yaml(
    condition,
    test_images_dir,
    class_names
):

    CONFIG_ROOT.mkdir(

        parents=True,

        exist_ok=True

    )

    # All paths are explicit absolute paths.
    # This avoids relative-path resolution errors.

    config = {

        "path": DATASET_ROOT.as_posix(),

        "train": (
            DATASET_ROOT
            / "train"
            / "images"
        ).as_posix(),

        "val": (
            DATASET_ROOT
            / "valid"
            / "images"
        ).as_posix(),

        "test": test_images_dir.resolve().as_posix(),

        "nc": len(class_names),

        "names": class_names

    }

    yaml_path = (

        CONFIG_ROOT

        / f"{condition}.yaml"

    )

    with open(

        yaml_path,

        "w",

        encoding="utf-8"

    ) as file:

        yaml.safe_dump(

            config,

            file,

            sort_keys=False,

            allow_unicode=True

        )

    print("\nYAML CREATED:", yaml_path)

    return yaml_path


# ============================================================
# 9. CREATE PERTURBED DATASET
# ============================================================

def create_perturbed_dataset(
    condition,
    transform,
    source_image_files,
    class_names
):

    print("\n" + "=" * 65)

    print("CREATING:", condition.upper())

    print("=" * 65)

    dataset_dir = (

        DATASETS_ROOT

        / condition

    )

    images_dir = (

        dataset_dir

        / "images"

    )

    labels_dir = (

        dataset_dir

        / "labels"

    )

    # Remove only the generated dataset for this condition.
    # Never remove or modify the original dataset.

    if dataset_dir.exists():

        shutil.rmtree(dataset_dir)

    images_dir.mkdir(

        parents=True,

        exist_ok=True

    )

    labels_dir.mkdir(

        parents=True,

        exist_ok=True

    )

    total_images = len(source_image_files)

    for index, image_path in enumerate(

        source_image_files

    ):

        label_path = (

            SOURCE_LABELS

            / f"{image_path.stem}.txt"

        )

        if not label_path.is_file():

            raise FileNotFoundError(

                f"Missing label: {label_path}"

            )

        image = cv2.imread(

            str(image_path),

            cv2.IMREAD_COLOR

        )

        if image is None:

            raise RuntimeError(

                f"Cannot read image: {image_path}"

            )

        # Apply the selected transformation.

        transformed = transform(

            image,

            index

        )

        output_image = (

            images_dir

            / image_path.name

        )

        success = cv2.imwrite(

            str(output_image),

            transformed

        )

        if not success:

            raise RuntimeError(

                f"Cannot save image: {output_image}"

            )

        # Copy the original YOLO annotation unchanged.

        output_label = (

            labels_dir

            / label_path.name

        )

        shutil.copy2(

            label_path,

            output_label

        )

        if (index + 1) % 100 == 0:

            print(

                f"Processed {index + 1}/"

                f"{total_images} images"

            )

    # Verify generated files.

    output_images = [

        path

        for path in images_dir.iterdir()

        if path.is_file()

        and path.suffix.lower() in IMAGE_EXTENSIONS

    ]

    output_labels = list(

        labels_dir.glob("*.txt")

    )

    if len(output_images) != total_images:

        raise RuntimeError(

            "Generated image count mismatch."

        )

    if len(output_labels) != total_images:

        raise RuntimeError(

            "Generated label count mismatch."

        )

    # Verify every copied label is identical.

    for image_path in source_image_files:

        original_label = (

            SOURCE_LABELS

            / f"{image_path.stem}.txt"

        )

        copied_label = (

            labels_dir

            / original_label.name

        )

        if (

            original_label.read_bytes()

            != copied_label.read_bytes()

        ):

            raise RuntimeError(

                f"Label integrity error: {image_path.name}"

            )

    print("\nDATASET CREATION SUCCESSFUL")

    print("Images:", len(output_images))

    print("Labels:", len(output_labels))

    print("Location:", dataset_dir)

    return create_evaluation_yaml(

        condition,

        images_dir,

        class_names

    )


# ============================================================
# 10. CREATE VISUAL PERTURBATION EXAMPLES
# ============================================================

def create_perturbation_examples(
    source_image_files
):

    print("\nCREATING PERTURBATION EXAMPLE IMAGE")

    sample_files = source_image_files[:4]

    transforms = [

        ("Clean", None),

        ("Gaussian Noise", gaussian_noise),

        ("Fog", synthetic_fog),

        ("Brightness Reduced", reduce_brightness)

    ]

    fig, axes = plt.subplots(

        len(sample_files),

        len(transforms),

        figsize=(17, 12)

    )

    for row, image_path in enumerate(sample_files):

        image = cv2.imread(

            str(image_path),

            cv2.IMREAD_COLOR

        )

        if image is None:

            raise RuntimeError(
                f"Cannot read sample: {image_path}"
            )

        for col, (title, transform) in enumerate(transforms):

            if transform is None:

                displayed = image

            else:

                displayed = transform(

                    image,

                    row

                )

            displayed = cv2.cvtColor(

                displayed,

                cv2.COLOR_BGR2RGB

            )

            axes[row, col].imshow(

                displayed

            )

            if row == 0:

                axes[row, col].set_title(

                    title,

                    fontsize=11

                )

            axes[row, col].axis("off")

        axes[row, 0].set_ylabel(

            image_path.stem[:20],

            fontsize=8

        )

    plt.suptitle(

        "Visual Comparison of Traffic Image Perturbations",

        fontsize=15

    )

    plt.tight_layout()

    output_path = (

        OUTPUT_ROOT

        / "perturbation_examples.png"

    )

    plt.savefig(

        output_path,

        dpi=300,

        bbox_inches="tight"

    )

    plt.close()

    print("EXAMPLE IMAGE SAVED:", output_path)


# ============================================================
# 11. EVALUATE MODEL
# ============================================================

def evaluate_model(
    model,
    condition,
    data_yaml,
    class_names
):

    print("\n" + "=" * 65)

    print("EVALUATING:", condition.upper())

    print("=" * 65)

    metrics = model.val(

        data=str(data_yaml),

        split="test",

        imgsz=IMAGE_SIZE,

        batch=BATCH_SIZE,

        device=DEVICE,

        workers=WORKERS,

        conf=CONFIDENCE,

        iou=IOU_THRESHOLD,

        max_det=MAX_DETECTIONS,

        half=False,

        plots=True,

        project=str(RUNS_ROOT),

        name=condition,

        exist_ok=True,

        verbose=True

    )

    box = metrics.box

    result = {

        "condition": condition,

        "precision": float(box.mp),

        "recall": float(box.mr),

        "mAP50": float(box.map50),

        "mAP50_95": float(box.map)

    }

    print("\nOVERALL METRICS")

    for key, value in result.items():

        if key != "condition":

            print(

                f"{key}: {value:.5f}"

            )

    # Extract class-wise metrics.

    class_results = []

    class_ids = np.asarray(

        box.ap_class_index

    ).reshape(-1)

    precision_values = np.asarray(

        box.p

    ).reshape(-1)

    recall_values = np.asarray(

        box.r

    ).reshape(-1)

    ap50_values = np.asarray(

        box.ap50

    ).reshape(-1)

    ap_values = np.asarray(

        box.ap

    ).reshape(-1)

    for position, class_id in enumerate(class_ids):

        class_id = int(class_id)

        if class_id < 0 or class_id >= len(class_names):

            continue

        class_results.append({

            "condition": condition,

            "class": class_names[class_id],

            "precision": float(
                precision_values[position]
            ),

            "recall": float(
                recall_values[position]
            ),

            "mAP50": float(
                ap50_values[position]
            ),

            "mAP50_95": float(
                ap_values[position]
            )

        })

    return result, class_results


# ============================================================
# 12. SAVE CSV REPORTS
# ============================================================

def save_csv_reports(
    results,
    class_results
):

    print("\nSAVING CSV REPORTS")

    clean = results[0]

    summary_rows = []

    metric_names = [

        "precision",

        "recall",

        "mAP50",

        "mAP50_95"

    ]

    for original_row in results:

        row = dict(original_row)

        for metric in metric_names:

            difference = (

                clean[metric]

                - row[metric]

            ) * 100

            row[f"{metric}_drop_pp"] = round(

                difference,

                4

            )

        summary_rows.append(row)

    # Overall report.

    summary_path = (

        OUTPUT_ROOT

        / "robustness_summary.csv"

    )

    with open(

        summary_path,

        "w",

        newline="",

        encoding="utf-8"

    ) as file:

        writer = csv.DictWriter(

            file,

            fieldnames=list(

                summary_rows[0].keys()

            )

        )

        writer.writeheader()

        writer.writerows(

            summary_rows

        )

    # Class-wise report.

    class_path = (

        OUTPUT_ROOT

        / "robustness_class_metrics.csv"

    )

    class_fields = [

        "condition",

        "class",

        "precision",

        "recall",

        "mAP50",

        "mAP50_95"

    ]

    with open(

        class_path,

        "w",

        newline="",

        encoding="utf-8"

    ) as file:

        writer = csv.DictWriter(

            file,

            fieldnames=class_fields

        )

        writer.writeheader()

        writer.writerows(

            class_results

        )

    print("OVERALL CSV:", summary_path)

    print("CLASS CSV:", class_path)


# ============================================================
# 13. SAVE EXPERIMENT SETTINGS
# ============================================================

def save_settings(
    total_images,
    class_names
):

    settings = {

        "model": str(MODEL_PATH),

        "dataset": str(DATASET_ROOT),

        "test_images": total_images,

        "classes": class_names,

        "image_size": IMAGE_SIZE,

        "batch_size": BATCH_SIZE,

        "device": DEVICE,

        "workers": WORKERS,

        "confidence": CONFIDENCE,

        "iou_threshold": IOU_THRESHOLD,

        "max_detections": MAX_DETECTIONS,

        "seed": SEED,

        "gaussian_noise_sigma": GAUSSIAN_SIGMA,

        "fog_strength": FOG_STRENGTH,

        "brightness_factor": BRIGHTNESS_FACTOR,

        "retraining": False

    }

    settings_path = (

        OUTPUT_ROOT

        / "robustness_settings.json"

    )

    with open(

        settings_path,

        "w",

        encoding="utf-8"

    ) as file:

        json.dump(

            settings,

            file,

            indent=4

        )

    print("\nSETTINGS SAVED:", settings_path)


# ============================================================
# 14. OVERALL COMPARISON CHART
# ============================================================

def create_comparison_chart(results):

    conditions = [

        row["condition"]

        for row in results

    ]

    metric_config = [

        ("precision", "Precision"),

        ("recall", "Recall"),

        ("mAP50", "mAP@0.5"),

        ("mAP50_95", "mAP@0.5:0.95")

    ]

    x = np.arange(

        len(conditions)

    )

    width = 0.18

    plt.figure(

        figsize=(13, 7)

    )

    for index, (key, label) in enumerate(metric_config):

        values = [

            row[key]

            for row in results

        ]

        offset = (

            index - 1.5

        ) * width

        plt.bar(

            x + offset,

            values,

            width,

            label=label

        )

    plt.xticks(

        x,

        conditions,

        rotation=15

    )

    plt.ylabel(

        "Performance Score"

    )

    plt.xlabel(

        "Testing Condition"

    )

    plt.ylim(

        0,

        1.0

    )

    plt.title(

        "YOLOv8n Robustness Performance Comparison"

    )

    plt.legend()

    plt.grid(

        axis="y",

        alpha=0.25

    )

    plt.tight_layout()

    chart_path = (

        OUTPUT_ROOT

        / "robustness_metrics_comparison.png"

    )

    plt.savefig(

        chart_path,

        dpi=300,

        bbox_inches="tight"

    )

    plt.close()

    print("\nOVERALL CHART SAVED:", chart_path)


# ============================================================
# 15. CLASS-WISE mAP COMPARISON CHART
# ============================================================

def create_class_chart(
    class_results,
    class_names
):

    conditions = [

        "clean",

        "gaussian_noise",

        "fog",

        "brightness_reduced"

    ]

    x = np.arange(

        len(class_names)

    )

    width = 0.18

    plt.figure(

        figsize=(13, 7)

    )

    for index, condition in enumerate(conditions):

        values = []

        for class_name in class_names:

            matched = [

                row

                for row in class_results

                if row["condition"] == condition

                and row["class"] == class_name

            ]

            if matched:

                values.append(

                    matched[0]["mAP50"]

                )

            else:

                values.append(0.0)

        offset = (

            index - 1.5

        ) * width

        plt.bar(

            x + offset,

            values,

            width,

            label=condition

        )

    plt.xticks(

        x,

        class_names

    )

    plt.ylabel(

        "AP@0.5"

    )

    plt.xlabel(

        "Vehicle Class"

    )

    plt.ylim(

        0,

        1.0

    )

    plt.title(

        "Class-wise Robustness Comparison (AP@0.5)"

    )

    plt.legend()

    plt.grid(

        axis="y",

        alpha=0.25

    )

    plt.tight_layout()

    chart_path = (

        OUTPUT_ROOT

        / "robustness_classwise_comparison.png"

    )

    plt.savefig(

        chart_path,

        dpi=300,

        bbox_inches="tight"

    )

    plt.close()

    print("CLASS-WISE CHART SAVED:", chart_path)


# ============================================================
# 16. PRINT FINAL RESULTS
# ============================================================

def print_final_summary(results):

    print("\n")

    print("=" * 85)

    print("FINAL ROBUSTNESS TEST RESULTS")

    print("=" * 85)

    print(

        f"{'Condition':25s}"

        f"{'Precision':>12s}"

        f"{'Recall':>12s}"

        f"{'mAP50':>12s}"

        f"{'mAP50-95':>12s}"

    )

    print("-" * 85)

    for row in results:

        print(

            f"{row['condition']:25s}"

            f"{row['precision']:>12.4f}"

            f"{row['recall']:>12.4f}"

            f"{row['mAP50']:>12.4f}"

            f"{row['mAP50_95']:>12.4f}"

        )

    print("=" * 85)


# ============================================================
# 17. MAIN
# ============================================================

def main():

    print("=" * 70)

    print("YOLOv8n ROBUSTNESS TESTING")

    print("=" * 70)

    # Verify source data.

    source_image_files = check_inputs()

    # Load class information.

    class_names, num_classes = load_class_information()

    # Create output folders.

    for directory in [

        OUTPUT_ROOT,

        DATASETS_ROOT,

        RUNS_ROOT,

        CONFIG_ROOT

    ]:

        directory.mkdir(

            parents=True,

            exist_ok=True

        )

    # Load selected trained model.

    print("\nLOADING SELECTED YOLOv8n MODEL")

    model = YOLO(

        str(MODEL_PATH)

    )

    # Create clean YAML.

    clean_yaml = create_evaluation_yaml(

        "clean",

        SOURCE_IMAGES,

        class_names

    )

    # Define perturbation experiments.

    conditions = [

        (

            "gaussian_noise",

            gaussian_noise

        ),

        (

            "fog",

            synthetic_fog

        ),

        (

            "brightness_reduced",

            reduce_brightness

        )

    ]

    # Generate all perturbed datasets.

    dataset_configs = {}

    for condition, transform in conditions:

        dataset_configs[condition] = (

            create_perturbed_dataset(

                condition,

                transform,

                source_image_files,

                class_names

            )

        )

    # Create visual examples.

    create_perturbation_examples(

        source_image_files

    )

    # Start evaluations.

    results = []

    class_results = []

    print("\nSTARTING FOUR MODEL EVALUATIONS")

    # 1. Clean test evaluation.

    clean_result, clean_classes = evaluate_model(

        model,

        "clean",

        clean_yaml,

        class_names

    )

    results.append(clean_result)

    class_results.extend(clean_classes)

    # 2, 3 and 4. Perturbed test evaluations.

    for condition, transform in conditions:

        result, classes = evaluate_model(

            model,

            condition,

            dataset_configs[condition],

            class_names

        )

        results.append(result)

        class_results.extend(classes)

    # Save reports.

    save_csv_reports(

        results,

        class_results

    )

    save_settings(

        len(source_image_files),

        class_names

    )

    # Generate comparison charts.

    create_comparison_chart(

        results

    )

    create_class_chart(

        class_results,

        class_names

    )

    # Display final summary.

    print_final_summary(

        results

    )

    print("\n" + "=" * 70)

    print("ROBUSTNESS TESTING COMPLETED")

    print("=" * 70)

    print("\nOUTPUT DIRECTORY:")

    print(OUTPUT_ROOT)

    print("\nORIGINAL DATASET REMAINS UNCHANGED.")


# ============================================================
# 18. ENTRY POINT
# ============================================================

if __name__ == "__main__":

    main()
