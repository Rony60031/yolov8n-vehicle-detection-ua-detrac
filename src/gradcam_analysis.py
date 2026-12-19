
import csv
import json
import random
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO


# ============================================================
# CONFIGURATION
# ============================================================

MODEL_PATH = Path(
    r"D:\Vehicle_Detection_Data\training_runs"
    r"\experiment2_yolov8n_lr0005\weights\best.pt"
)

DATASET_ROOT = Path(
    r"D:\Vehicle_Detection_Data\ua_detrac_grouped"
)

IMAGE_DIR = DATASET_ROOT / "test" / "images"
LABEL_DIR = DATASET_ROOT / "test" / "labels"

OUTPUT_DIR = Path(
    r"D:\Vehicle_Detection_Data\gradcam_analysis"
)

IMAGE_SIZE = 640
SAMPLES_PER_CLASS = 3
RANDOM_SEED = 42

CLASS_NAMES = ["bus", "car", "truck", "van"]

TARGET_LAYERS = [15, 18, 21]

# Prediction index ranges verified from the model
SCALES = [
    ("P3", 15, 0, 6400),
    ("P4", 18, 6400, 8000),
    ("P5", 21, 8000, 8400),
]


# ============================================================
# VALIDATION
# ============================================================

print("=" * 70)
print("YOLOv8n MULTI-SCALE GRAD-CAM ANALYSIS")
print("=" * 70)

for path in [MODEL_PATH, IMAGE_DIR, LABEL_DIR]:

    if not path.exists():
        raise FileNotFoundError(f"Missing path: {path}")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OVERLAY_DIR = OUTPUT_DIR / "individual_overlays"
CAM_DIR = OUTPUT_DIR / "raw_heatmaps"

OVERLAY_DIR.mkdir(exist_ok=True)
CAM_DIR.mkdir(exist_ok=True)

print("All input paths verified.")


# ============================================================
# READ YOLO LABELS
# ============================================================

def read_labels(path):

    records = []

    if not path.exists():
        return records

    for line in path.read_text(
        encoding="utf-8"
    ).splitlines():

        parts = line.split()

        if len(parts) < 5:
            continue

        try:

            class_id = int(float(parts[0]))

            x, y, w, h = map(
                float, parts[1:5]
            )

            if (
                0 <= class_id < len(CLASS_NAMES)
                and all(np.isfinite(v) for v in [x, y, w, h])
                and w > 0
                and h > 0
            ):

                records.append(
                    (class_id, x, y, w, h)
                )

        except ValueError:

            continue

    return records


# ============================================================
# BALANCED SAMPLE SELECTION
# ============================================================

def select_samples():

    rng = random.Random(RANDOM_SEED)

    candidates = {
        i: [] for i in range(len(CLASS_NAMES))
    }

    label_cache = {}

    image_paths = sorted(
        p for p in IMAGE_DIR.iterdir()
        if p.suffix.lower() in [
            ".jpg", ".jpeg", ".png", ".bmp"
        ]
    )

    print("\nAvailable test images:", len(image_paths))

    for image_path in image_paths:

        label_path = LABEL_DIR / (
            image_path.stem + ".txt"
        )

        labels = read_labels(label_path)

        label_cache[image_path] = labels

        present_classes = {
            item[0] for item in labels
        }

        for class_id in present_classes:

            candidates[class_id].append(image_path)

    selected = []

    used = set()

    print("\nBALANCED SAMPLE SELECTION")

    for class_id, class_name in enumerate(CLASS_NAMES):

        options = candidates[class_id].copy()

        rng.shuffle(options)

        available = [
            p for p in options if p not in used
        ]

        if len(available) < SAMPLES_PER_CLASS:

            available += [
                p for p in options if p not in available
            ]

        chosen = available[:SAMPLES_PER_CLASS]

        if len(chosen) < SAMPLES_PER_CLASS:

            raise RuntimeError(
                f"Not enough samples for {class_name}"
            )

        for path in chosen:

            selected.append(
                (path, class_id, label_cache[path])
            )

            used.add(path)

        print(
            f"{class_name}: {len(chosen)} images"
        )

    print("Total selected samples:", len(selected))

    return selected


# ============================================================
# LETTERBOX PREPROCESSING
# ============================================================

def letterbox(image):

    original_h, original_w = image.shape[:2]

    ratio = min(
        IMAGE_SIZE / original_w,
        IMAGE_SIZE / original_h
    )

    resized_w = int(round(original_w * ratio))
    resized_h = int(round(original_h * ratio))

    resized = cv2.resize(
        image,
        (resized_w, resized_h),
        interpolation=cv2.INTER_LINEAR
    )

    dw = IMAGE_SIZE - resized_w
    dh = IMAGE_SIZE - resized_h

    left = dw // 2
    right = dw - left

    top = dh // 2
    bottom = dh - top

    padded = cv2.copyMakeBorder(
        resized,
        top,
        bottom,
        left,
        right,
        cv2.BORDER_CONSTANT,
        value=(114, 114, 114)
    )

    metadata = {
        "original_w": original_w,
        "original_h": original_h,
        "resized_w": resized_w,
        "resized_h": resized_h,
        "left": left,
        "top": top,
        "scale_x": resized_w / original_w,
        "scale_y": resized_h / original_h,
    }

    return padded, metadata


# ============================================================
# GRAD-CAM CALCULATION
# ============================================================

def calculate_gradcam(activation, gradient):

    weights = gradient.mean(
        dim=(2, 3),
        keepdim=True
    )

    cam = torch.relu(
        (weights * activation).sum(dim=1)
    )[0]

    cam = cam.detach().float().cpu().numpy()

    cam = np.nan_to_num(cam)

    cam -= cam.min()

    maximum = cam.max()

    if maximum > 1e-12:

        cam /= maximum

        valid = True

    else:

        valid = False

    return cam, valid


# ============================================================
# MAP CAM BACK TO ORIGINAL IMAGE
# ============================================================

def restore_cam(cam, metadata):

    canvas = cv2.resize(
        cam,
        (IMAGE_SIZE, IMAGE_SIZE),
        interpolation=cv2.INTER_LINEAR
    )

    left = metadata["left"]
    top = metadata["top"]

    rw = metadata["resized_w"]
    rh = metadata["resized_h"]

    crop = canvas[
        top:top + rh,
        left:left + rw
    ]

    original = cv2.resize(
        crop,
        (
            metadata["original_w"],
            metadata["original_h"]
        ),
        interpolation=cv2.INTER_LINEAR
    )

    return np.clip(original, 0, 1)


# ============================================================
# VEHICLE VS BACKGROUND ATTENTION
# ============================================================

def attention_statistics(
    cam,
    labels,
    target_class,
    metadata
):

    height, width = cam.shape

    mask = np.zeros(
        (height, width),
        dtype=np.uint8
    )

    for class_id, x, y, w, h in labels:

        if class_id != target_class:
            continue

        original_w = metadata["original_w"]
        original_h = metadata["original_h"]

        x1 = (
            (x - w / 2) * original_w
            * metadata["scale_x"]
            + metadata["left"]
        )

        y1 = (
            (y - h / 2) * original_h
            * metadata["scale_y"]
            + metadata["top"]
        )

        x2 = (
            (x + w / 2) * original_w
            * metadata["scale_x"]
            + metadata["left"]
        )

        y2 = (
            (y + h / 2) * original_h
            * metadata["scale_y"]
            + metadata["top"]
        )

        x1 = int(np.clip(
            np.floor(x1 / IMAGE_SIZE * width),
            0, width - 1
        ))

        x2 = int(np.clip(
            np.ceil(x2 / IMAGE_SIZE * width),
            0, width - 1
        ))

        y1 = int(np.clip(
            np.floor(y1 / IMAGE_SIZE * height),
            0, height - 1
        ))

        y2 = int(np.clip(
            np.ceil(y2 / IMAGE_SIZE * height),
            0, height - 1
        ))

        cv2.rectangle(
            mask,
            (x1, y1),
            (x2, y2),
            1,
            -1
        )

    vehicle = mask == 1
    background = mask == 0

    total_attention = float(cam.sum())

    if (
        not vehicle.any()
        or not background.any()
        or total_attention <= 1e-12
    ):

        return {
            "vehicle_attention_fraction": None,
            "vehicle_area_fraction": None,
            "attention_concentration": None,
            "vehicle_mean_attention": None,
            "background_mean_attention": None,
        }

    vehicle_attention = float(
        cam[vehicle].sum()
    )

    vehicle_area = float(
        vehicle.mean()
    )

    attention_fraction = (
        vehicle_attention / total_attention
    )

    concentration = (
        attention_fraction / vehicle_area
        if vehicle_area > 0 else None
    )

    return {
        "vehicle_attention_fraction": attention_fraction,
        "vehicle_area_fraction": vehicle_area,
        "attention_concentration": concentration,
        "vehicle_mean_attention": float(
            cam[vehicle].mean()
        ),
        "background_mean_attention": float(
            cam[background].mean()
        ),
    }


# ============================================================
# VISUALIZATION
# ============================================================

def create_overlay(original, cam):

    heat = cv2.applyColorMap(
        np.uint8(cam * 255),
        cv2.COLORMAP_JET
    )

    overlay = cv2.addWeighted(
        original,
        0.58,
        heat,
        0.42,
        0
    )

    return heat, overlay


# ============================================================
# CONTACT SHEET
# ============================================================

def make_tile(image, title, filename):

    tile_w = 320
    tile_h = 240

    header_h = 28
    footer_h = 26

    tile = np.full(
        (tile_h, tile_w, 3),
        255,
        dtype=np.uint8
    )

    cv2.putText(
        tile,
        title,
        (8, 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (0, 0, 0),
        1,
        cv2.LINE_AA
    )

    available_h = tile_h - header_h - footer_h

    h, w = image.shape[:2]

    scale = min(
        tile_w / w,
        available_h / h
    )

    nw = max(1, int(w * scale))
    nh = max(1, int(h * scale))

    resized = cv2.resize(
        image,
        (nw, nh),
        interpolation=cv2.INTER_AREA
    )

    x = (tile_w - nw) // 2
    y = header_h + (available_h - nh) // 2

    tile[y:y + nh, x:x + nw] = resized

    cv2.putText(
        tile,
        filename[:42],
        (6, tile_h - 8),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.35,
        (40, 40, 40),
        1,
        cv2.LINE_AA
    )

    return tile


# ============================================================
# MAIN
# ============================================================

def main():

    device = (
        "cuda:0"
        if torch.cuda.is_available()
        else "cpu"
    )

    print("\nDevice:", device)

    model = YOLO(str(MODEL_PATH))

    net = model.model.to(device)

    net.eval()
    net.requires_grad_(True)

    captured = {}
    handles = []

    def create_hook(index):

        def hook(module, inputs, output):

            if not isinstance(output, torch.Tensor):

                raise TypeError(
                    f"Layer {index} output is invalid"
                )

            captured[index] = output

        return hook

    for index in TARGET_LAYERS:

        handles.append(
            net.model[index].register_forward_hook(
                create_hook(index)
            )
        )

    samples = select_samples()

    csv_rows = []

    originals = {}
    overlays = {}

    try:

        for sample_number, (
            image_path,
            target_class,
            labels
        ) in enumerate(samples, start=1):

            print("\n" + "=" * 65)

            print(
                f"IMAGE {sample_number}/{len(samples)}"
            )

            print("File:", image_path.name)

            print(
                "Target class:",
                CLASS_NAMES[target_class]
            )

            original = cv2.imread(str(image_path))

            if original is None:

                print("WARNING: Image could not be read")
                continue

            originals[(image_path, target_class)] = original

            padded, metadata = letterbox(original)

            rgb = cv2.cvtColor(
                padded,
                cv2.COLOR_BGR2RGB
            )

            tensor = (
                torch.from_numpy(rgb.copy())
                .to(device)
                .permute(2, 0, 1)
                .unsqueeze(0)
                .float()
                .div(255.0)
            )

            tensor.requires_grad_(True)

            captured.clear()

            with torch.enable_grad():

                output = net(tensor)

                if (
                    not isinstance(output, tuple)
                    or len(output) < 2
                ):

                    raise RuntimeError(
                        "Unexpected model output structure"
                    )

                scores = output[1]["scores"]

                if scores.shape[-1] != 8400:

                    raise RuntimeError(
                        "Unexpected detection prediction count"
                    )

                activations = [
                    captured[index]
                    for index in TARGET_LAYERS
                ]

                for scale_index, (
                    scale_name,
                    layer_index,
                    start,
                    end
                ) in enumerate(SCALES):

                    scale_scores = scores[
                        0,
                        target_class,
                        start:end
                    ]

                    local_index = int(
                        scale_scores.detach().argmax().item()
                    )

                    target = scale_scores[local_index]

                    if not target.requires_grad:

                        raise RuntimeError(
                            f"{scale_name}: Score has no gradient"
                        )

                    gradients = torch.autograd.grad(
                        outputs=target,
                        inputs=activations,
                        retain_graph=(
                            scale_index < len(SCALES) - 1
                        ),
                        allow_unused=True
                    )

                    own_gradient = gradients[
                        TARGET_LAYERS.index(layer_index)
                    ]

                    if own_gradient is None:

                        raise RuntimeError(
                            f"{scale_name}: Gradient unavailable"
                        )

                    if own_gradient.abs().max().item() == 0:

                        raise RuntimeError(
                            f"{scale_name}: Gradient is zero"
                        )

                    activation = activations[
                        TARGET_LAYERS.index(layer_index)
                    ]

                    cam_small, cam_valid = calculate_gradcam(
                        activation,
                        own_gradient
                    )

                    cam_original = restore_cam(
                        cam_small,
                        metadata
                    )

                    heat, overlay = create_overlay(
                        original,
                        cam_original
                    )

                    stem = image_path.stem

                    prefix = (
                        f"{sample_number:02d}_"
                        f"{CLASS_NAMES[target_class]}_"
                        f"{stem}"
                    )

                    overlay_path = (
                        OVERLAY_DIR /
                        f"{prefix}_{scale_name}.jpg"
                    )

                    heat_path = (
                        CAM_DIR /
                        f"{prefix}_{scale_name}.png"
                    )

                    cv2.imwrite(
                        str(overlay_path),
                        overlay
                    )

                    cv2.imwrite(
                        str(heat_path),
                        np.uint8(cam_original * 255)
                    )

                    overlays[
                        (image_path, target_class, scale_name)
                    ] = overlay

                    attention = attention_statistics(
                        cam_small,
                        labels,
                        target_class,
                        metadata
                    )

                    row = {
                        "image": image_path.name,
                        "target_class": CLASS_NAMES[target_class],
                        "scale": scale_name,
                        "layer": layer_index,
                        "prediction_index": start + local_index,
                        "raw_class_score": float(
                            target.detach().item()
                        ),
                        "gradient_mean": float(
                            own_gradient.abs().mean().item()
                        ),
                        "gradient_max": float(
                            own_gradient.abs().max().item()
                        ),
                        "cam_valid": cam_valid,
                        **attention,
                    }

                    csv_rows.append(row)

                    print(
                        f"{scale_name} Layer {layer_index}: "
                        f"CAM {'VALID' if cam_valid else 'ZERO'}"
                    )

                    print(
                        "Score:",
                        round(row["raw_class_score"], 5)
                    )

                    print(
                        "Gradient mean:",
                        f"{row['gradient_mean']:.8f}"
                    )

            del tensor
            del output

            if torch.cuda.is_available():

                torch.cuda.empty_cache()

    finally:

        for handle in handles:
            handle.remove()

    # ========================================================
    # SAVE CSV
    # ========================================================

    csv_path = OUTPUT_DIR / "gradcam_attention_metrics.csv"

    if not csv_rows:

        raise RuntimeError("No Grad-CAM results were generated")

    with csv_path.open(
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(csv_rows[0].keys())
        )

        writer.writeheader()
        writer.writerows(csv_rows)

    print("\nCSV SAVED:", csv_path)

    # ========================================================
    # CONTACT SHEET
    # ========================================================

    tile_w = 320
    tile_h = 240

    contact = np.full(
        (
            len(samples) * tile_h,
            4 * tile_w,
            3
        ),
        255,
        dtype=np.uint8
    )

    for row_index, (
        image_path,
        target_class,
        labels
    ) in enumerate(samples):

        original = originals.get(
            (image_path, target_class)
        )

        if original is None:
            continue

        panels = [
            ("Original", original),
            (
                "P3 - Layer 15",
                overlays.get(
                    (image_path, target_class, "P3"),
                    original
                )
            ),
            (
                "P4 - Layer 18",
                overlays.get(
                    (image_path, target_class, "P4"),
                    original
                )
            ),
            (
                "P5 - Layer 21",
                overlays.get(
                    (image_path, target_class, "P5"),
                    original
                )
            ),
        ]

        for col, (title, image) in enumerate(panels):

            tile = make_tile(
                image,
                title,
                image_path.stem
            )

            y = row_index * tile_h
            x = col * tile_w

            contact[
                y:y + tile_h,
                x:x + tile_w
            ] = tile

    contact_path = (
        OUTPUT_DIR / "gradcam_contact_sheet.png"
    )

    cv2.imwrite(
        str(contact_path),
        contact
    )

    print("CONTACT SHEET SAVED:", contact_path)

    # ========================================================
    # SAVE SETTINGS
    # ========================================================

    settings = {
        "model": str(MODEL_PATH),
        "dataset": str(DATASET_ROOT),
        "device": device,
        "image_size": IMAGE_SIZE,
        "samples_per_class": SAMPLES_PER_CLASS,
        "total_samples": len(samples),
        "classes": CLASS_NAMES,
        "target_layers": TARGET_LAYERS,
        "scales": [
            {
                "name": name,
                "layer": layer,
                "prediction_start": start,
                "prediction_end": end - 1,
            }
            for name, layer, start, end in SCALES
        ],
        "random_seed": RANDOM_SEED,
        "attention_metric_note": (
            "Spatial overlap between class-specific Grad-CAM "
            "activation and corresponding ground-truth boxes. "
            "This is a descriptive diagnostic, not proof of "
            "causal feature dependence."
        ),
    }

    settings_path = (
        OUTPUT_DIR / "gradcam_settings.json"
    )

    settings_path.write_text(
        json.dumps(settings, indent=4),
        encoding="utf-8"
    )

    print("SETTINGS SAVED:", settings_path)

    # ========================================================
    # FINAL SUMMARY
    # ========================================================

    print("\n" + "=" * 70)
    print("GRAD-CAM ANALYSIS COMPLETED")
    print("=" * 70)

    print("Images processed:", len(originals))
    print("Grad-CAM maps:", len(csv_rows))

    print("Output directory:", OUTPUT_DIR)

    print("CSV:", csv_path)
    print("Contact sheet:", contact_path)

    print("=" * 70)


if __name__ == "__main__":

    main()
