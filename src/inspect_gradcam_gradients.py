
from pathlib import Path

import cv2
import torch
from ultralytics import YOLO

MODEL_PATH = (
    r"D:\Vehicle_Detection_Data\training_runs"
    r"\experiment2_yolov8n_lr0005\weights\best.pt"
)

TEST_DIR = Path(
    r"D:\Vehicle_Detection_Data\ua_detrac_grouped\test\images"
)

TARGET_LAYERS = [15, 18, 21]

# YOLOv8 concatenates P3, P4 and P5 predictions.
# 80*80 = 6400, 40*40 = 1600, 20*20 = 400.

SCALES = [
    ("P3", 15, 0, 6400),
    ("P4", 18, 6400, 8000),
    ("P5", 21, 8000, 8400),
]

CLASS_NAMES = ["bus", "car", "truck", "van"]
TARGET_CLASS = 1

print("=" * 65)
print("MULTI-SCALE GRAD-CAM GRADIENT TEST")
print("=" * 65)

device = "cuda:0" if torch.cuda.is_available() else "cpu"
print("Device:", device)

# Load a real test image
image_paths = sorted(
    p for p in TEST_DIR.iterdir()
    if p.suffix.lower() in [".jpg", ".jpeg", ".png", ".bmp"]
)

if not image_paths:
    raise FileNotFoundError("No test images found.")

image = cv2.imread(str(image_paths[0]))

if image is None:
    raise RuntimeError("Could not read test image.")

image = cv2.resize(image, (640, 640))
image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

x = (
    torch.from_numpy(image)
    .to(device)
    .permute(2, 0, 1)
    .unsqueeze(0)
    .float()
    .div(255.0)
)

x.requires_grad_(True)

print("Test image:", image_paths[0].name)

# Load model and enable gradients
model = YOLO(MODEL_PATH)
net = model.model.to(device)
net.eval()
net.requires_grad_(True)

captured = {}
handles = []

def create_hook(index):

    def hook(module, inputs, output):

        if not isinstance(output, torch.Tensor):
            raise TypeError(f"Layer {index}: Invalid output")

        captured[index] = output

    return hook


for index in TARGET_LAYERS:

    handles.append(
        net.model[index].register_forward_hook(
            create_hook(index)
        )
    )


try:

    with torch.enable_grad():

        output = net(x)

        scores = output[1]["scores"]

        print("\nPREDICTION SHAPE:", tuple(output[0].shape))
        print("SCORE SHAPE:", tuple(scores.shape))

        if scores.shape[-1] != 8400:
            raise RuntimeError(
                "Unexpected prediction scale layout."
            )

        print("\nTARGET CLASS:", CLASS_NAMES[TARGET_CLASS])

        results = []

        for scale_index, (name, layer, start, end) in enumerate(SCALES):

            print("\n" + "-" * 55)
            print(f"TESTING {name} - LAYER {layer}")

            scale_scores = scores[
                0, TARGET_CLASS, start:end
            ]

            local_index = int(
                scale_scores.argmax().item()
            )

            target = scale_scores[local_index]

            print("Prediction range:", start, "to", end - 1)
            print("Selected index:", start + local_index)
            print("Target score:", round(target.item(), 6))

            activations = [
                captured[i] for i in TARGET_LAYERS
            ]

            gradients = torch.autograd.grad(
                outputs=target,
                inputs=activations,
                retain_graph=(scale_index < len(SCALES) - 1),
                allow_unused=True
            )

            own_gradient = None

            for index, gradient in zip(
                TARGET_LAYERS, gradients
            ):

                if gradient is None:

                    print(f"Layer {index}: NO GRADIENT PATH")
                    continue

                mean_grad = gradient.abs().mean().item()
                max_grad = gradient.abs().max().item()

                print(f"\nLayer {index}")
                print("Gradient shape:", tuple(gradient.shape))
                print("Mean absolute gradient:", mean_grad)
                print("Maximum absolute gradient:", max_grad)

                if index == layer:
                    own_gradient = gradient

            passed = (
                own_gradient is not None
                and own_gradient.abs().max().item() > 0
            )

            results.append(passed)

            print(
                f"\n{name} RESULT:",
                "PASS" if passed else "NEEDS INVESTIGATION"
            )

        print("\n" + "=" * 65)
        print("FINAL MULTI-SCALE GRADIENT RESULTS")

        for (name, _, _, _), passed in zip(SCALES, results):

            print(name, ":", "PASS" if passed else "FAIL")

        if all(results):
            print("\nALL THREE SCALES PASSED")
        else:
            print("\nSOME SCALES NEED FURTHER INVESTIGATION")

        print("=" * 65)

finally:

    for handle in handles:
        handle.remove()
