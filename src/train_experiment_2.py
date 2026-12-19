
from pathlib import Path
import yaml
from ultralytics import YOLO

print("=" * 65)
print("EXPERIMENT 2: YOLOv8n - LEARNING RATE 0.005")
print("=" * 65)

# Load the exact baseline configuration
baseline_args = Path(
    r"D:\Vehicle_Detection_Data\training_runs"
    r"\baseline_yolov8n_lr001_fixed\args.yaml"
)

if not baseline_args.is_file():
    raise FileNotFoundError(
        f"Baseline configuration not found: {baseline_args}"
    )

with open(baseline_args, "r", encoding="utf-8") as f:
    config = yaml.safe_load(f)

# Preserve the original pretrained model
model_name = config.pop("model")

# Remove internal/non-training configuration fields
config.pop("save_dir", None)
config.pop("mode", None)
config.pop("task", None)

# Change ONLY the experimental learning rate
config["lr0"] = 0.005

# Give this experiment a separate output directory
config["project"] = r"D:\Vehicle_Detection_Data\training_runs"
config["name"] = "experiment2_yolov8n_lr0005"
config["exist_ok"] = False

# Validate dataset path
dataset = Path(config["data"])

if not dataset.is_file():
    raise FileNotFoundError(
        f"Dataset YAML not found: {dataset}"
    )

print("\nEXPERIMENT CONFIGURATION")
print("-" * 45)

for key in [
    "epochs", "patience", "batch", "imgsz",
    "optimizer", "lr0", "lrf", "momentum",
    "weight_decay", "warmup_epochs",
    "device", "workers", "seed",
    "deterministic", "pretrained",
    "close_mosaic", "amp"
]:
    print(f"{key}: {config.get(key)}")

print("\nLoading pretrained YOLOv8n model...")

model = YOLO(model_name)

print("\nStarting Experiment 2 training...")

results = model.train(**config)

print("\n" + "=" * 65)
print("EXPERIMENT 2 COMPLETED")
print("=" * 65)

print(
    "Results directory:",
    r"D:\Vehicle_Detection_Data\training_runs"
    r"\experiment2_yolov8n_lr0005"
)
