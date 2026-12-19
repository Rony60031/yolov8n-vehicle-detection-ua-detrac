from roboflow import Roboflow
from pathlib import Path
from getpass import getpass

print("=" * 55)
print("UA-DETRAC DATASET DOWNLOADER")
print("=" * 55)

api_key = getpass("Enter your Roboflow API Key (hidden): ")

if not api_key.strip():
    raise ValueError("API Key cannot be empty.")

rf = Roboflow(api_key=api_key)

workspace = rf.workspace("vehicle-detection-loakn")
project = workspace.project("ua-detrac-10k-sample")
version = project.version(1)

destination = Path(r"D:\Vehicle_Detection_Data\ua_detrac")
destination.mkdir(parents=True, exist_ok=True)

print("\nStarting dataset download...")
print("Destination:", destination.resolve())

dataset = version.download(
    "yolov8",
    location=str(destination.resolve()),
    overwrite=True
)

print("\nDATASET DOWNLOAD COMPLETED!")
print("Dataset location:", destination.resolve())
