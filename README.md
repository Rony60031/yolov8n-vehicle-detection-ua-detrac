# YOLOv8n Vehicle Detection using UA-DETRAC

## Project Overview
A four-class vehicle detection project using YOLOv8n and a customized UA-DETRAC dataset.

Classes:
- Car
- Bus
- Truck
- Van

## Dataset Preparation
A video-based grouped split was created using random seed 2980.

Total images: 17,574
Training: 16,740
Validation: 425
Testing: 409

The split contains 100 video sequences without overlap between partitions.

## Model Training
Three learning-rate experiments were conducted:

| Experiment | Learning Rate | Epochs |
|---|---:|---:|
| Baseline | 0.01 | 30 |
| Experiment 2 | 0.005 | 30 |
| Experiment 3 | 0.02 | 30 |

Selected configuration: Experiment 2.

## Final Test Results

| Metric | Score |
|---|---:|
| Precision | 0.7861 |
| Recall | 0.7920 |
| mAP50 | 0.7831 |
| mAP50-95 | 0.6244 |

## Robustness Analysis
Tests included:
- Gaussian noise
- Synthetic fog
- Reduced brightness

Gaussian noise caused the largest performance degradation.

## Interpretability
36 Grad-CAM heatmaps were generated across P3, P4 and P5 feature levels using 12 selected test images.

## Repository Structure
- src/: Python source code
- results/: Training graphs, test results, robustness analysis and Grad-CAM visualizations

## Notes
Datasets, virtual environments and trained model weights are excluded from this repository.

This project was developed as an individual academic project.
