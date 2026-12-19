
from ultralytics import YOLO
import torch

MODEL_PATH = (
    r"D:\Vehicle_Detection_Data\training_runs"
    r"\experiment2_yolov8n_lr0005\weights\best.pt"
)

print("=" * 60)
print("GRAD-CAM LAYER INSPECTION")
print("=" * 60)

model = YOLO(MODEL_PATH)

net = model.model

net.eval()
net.to("cpu")

target_layer = net.model[21]

print("\nSelected Layer: 21")
print("Layer Type:", type(target_layer).__name__)

captured = {}

def hook(module, inputs, output):

    captured["output"] = output

handle = target_layer.register_forward_hook(hook)

dummy_input = torch.zeros(
    (1, 3, 640, 640),
    dtype=torch.float32
)

with torch.no_grad():

    output = net(dummy_input)

handle.remove()

features = captured["output"]

print("\nFEATURE MAP INFORMATION")

print("Output Type:", type(features).__name__)

if isinstance(features, torch.Tensor):

    print("Feature Shape:", tuple(features.shape))

    print("Channels:", features.shape[1])

    print("Height:", features.shape[2])

    print("Width:", features.shape[3])

else:

    print("Unexpected feature output structure.")

print("\nMODEL OUTPUT TYPE:", type(output).__name__)

print("\nLAYER INSPECTION COMPLETED")
