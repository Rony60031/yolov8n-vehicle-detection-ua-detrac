
from pathlib import Path
import yaml
from ultralytics import YOLO


DATA_YAML = Path(
    r"D:\Vehicle_Detection_Data\ua_detrac_grouped\data.yaml"
)

RUNS_DIR = Path(
    r"D:\Vehicle_Detection_Data\training_runs"
)

RUN_NAME = "baseline_yolov8n_lr001_fixed"


def main():

    print("=" * 60)
    print("YOLOv8 BASELINE TRAINING")
    print("=" * 60)

    # Verify dataset
    if not DATA_YAML.exists():
        raise FileNotFoundError(DATA_YAML)

    with open(DATA_YAML, encoding="utf-8") as f:
        config = yaml.safe_load(f)

    print("Classes:", config["names"])
    print("Number of classes:", config["nc"])

    assert config["nc"] == 4
    assert config["names"] == ["bus", "car", "truck", "van"]

    root = Path(config.get("path", DATA_YAML.parent))
    if not root.is_absolute():
        root = DATA_YAML.parent / root

    for key in ["train", "val"]:
        p = Path(config[key])
        if not p.is_absolute():
            p = root / p

        if not p.exists():
            raise FileNotFoundError(
                f"{key} directory not found: {p}"
            )

        print(f"{key.upper()} verified:", p)

    # Output directory
    RUNS_DIR.mkdir(parents=True, exist_ok=True)

    # Load pretrained model
    print("\nLoading YOLOv8n...")

    model = YOLO("yolov8n.pt")

    print("Model loaded successfully.")

    # Training
    print("\nStarting baseline training...")

    results = model.train(

        data=str(DATA_YAML),

        epochs=30,
        imgsz=640,
        batch=2,

        device=0,
        workers=0,

        optimizer="SGD",
        lr0=0.01,
        lrf=0.01,
        momentum=0.937,
        weight_decay=0.0005,
        warmup_epochs=3,

        cos_lr=True,
        close_mosaic=10,
        mosaic=1.0,

        pretrained=True,
        amp=False,
        cache=False,

        seed=42,
        deterministic=True,

        patience=15,

        save=True,
        save_period=10,
        plots=True,
        val=True,

        project=str(RUNS_DIR),
        name=RUN_NAME,
        exist_ok=False,

        verbose=True
    )

    print("\n" + "=" * 60)
    print("BASELINE TRAINING COMPLETED")
    print("=" * 60)

    print("Results:", RUNS_DIR / RUN_NAME)
    print("Best model: weights/best.pt")
    print("Last model: weights/last.pt")


if __name__ == "__main__":
    main()
