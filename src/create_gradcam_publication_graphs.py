
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(r"D:\Vehicle_Detection_Data\gradcam_analysis")

INPUT_CSV = ROOT / "gradcam_attention_metrics_corrected.csv"

OUTPUT_DIR = ROOT / "publication_graphs"

SCALES = ["P3", "P4", "P5"]

CLASSES = ["bus", "car", "truck", "van"]

SCALE_LABELS = {
    "P3": "P3 - Layer 15",
    "P4": "P4 - Layer 18",
    "P5": "P5 - Layer 21",
}

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# LOAD AND VALIDATE DATA
# ============================================================

print("=" * 70)
print("GRAD-CAM PUBLICATION GRAPH GENERATOR")
print("=" * 70)

if not INPUT_CSV.exists():
    raise FileNotFoundError(INPUT_CSV)

df = pd.read_csv(INPUT_CSV)

required = [
    "image",
    "target_class",
    "scale",
    "vehicle_attention_fraction",
    "attention_concentration",
]

for column in required:
    if column not in df.columns:
        raise ValueError(f"Missing column: {column}")

for column in [
    "vehicle_attention_fraction",
    "attention_concentration",
]:
    df[column] = pd.to_numeric(
        df[column], errors="coerce"
    )

if df[required].isna().any().any():
    raise ValueError("Missing or invalid metric values found.")

if len(df) != 36:
    raise ValueError(
        f"Expected 36 rows, received {len(df)}"
    )

if set(df["scale"]) != set(SCALES):
    raise ValueError("Unexpected scale values.")

if set(df["target_class"]) != set(CLASSES):
    raise ValueError("Unexpected vehicle classes.")

if not (df["vehicle_attention_fraction"].between(0, 1).all()):
    raise ValueError("Invalid attention fractions.")

print("CSV VALIDATED")
print("Total observations:", len(df))
print("Classes:", CLASSES)
print("Scales:", SCALES)


# ============================================================
# AGGREGATION
# ============================================================

overall = (
    df.groupby("scale")
    .agg(
        samples=("image", "count"),
        mean_vehicle_attention=(
            "vehicle_attention_fraction", "mean"
        ),
        median_concentration=(
            "attention_concentration", "median"
        ),
        mean_concentration=(
            "attention_concentration", "mean"
        ),
        above_one=(
            "attention_concentration",
            lambda x: (x > 1).sum()
        ),
    )
    .reindex(SCALES)
    .reset_index()
)

classwise = (
    df.groupby(["target_class", "scale"])
    .agg(
        samples=("image", "count"),
        mean_vehicle_attention=(
            "vehicle_attention_fraction", "mean"
        ),
        median_concentration=(
            "attention_concentration", "median"
        ),
        above_one=(
            "attention_concentration",
            lambda x: (x > 1).sum()
        ),
    )
    .reset_index()
)

classwise["target_class"] = pd.Categorical(
    classwise["target_class"],
    categories=CLASSES,
    ordered=True,
)

classwise["scale"] = pd.Categorical(
    classwise["scale"],
    categories=SCALES,
    ordered=True,
)

classwise = classwise.sort_values(
    ["target_class", "scale"]
)

overall.to_csv(
    OUTPUT_DIR / "overall_gradcam_summary.csv",
    index=False
)

classwise.to_csv(
    OUTPUT_DIR / "classwise_gradcam_summary.csv",
    index=False
)

print("\nAGGREGATION COMPLETED")


# ============================================================
# GRAPH 1
# OVERALL VEHICLE ATTENTION BY SCALE
# ============================================================

fig, ax = plt.subplots(figsize=(9, 6))

x = np.arange(len(SCALES))

means = (
    overall["mean_vehicle_attention"].to_numpy() * 100
)

bars = ax.bar(x, means, width=0.55)

for i, scale in enumerate(SCALES):

    values = (
        df.loc[
            df["scale"] == scale,
            "vehicle_attention_fraction"
        ].to_numpy() * 100
    )

    jitter = np.linspace(-0.12, 0.12, len(values))

    ax.scatter(
        np.full(len(values), x[i]) + jitter,
        values,
        zorder=3,
        alpha=0.7,
        s=35,
    )

    ax.text(
        x[i],
        means[i] + max(means) * 0.025,
        f"{means[i]:.2f}%",
        ha="center",
        fontweight="bold",
    )

ax.set_xticks(x)
ax.set_xticklabels(
    [SCALE_LABELS[s] for s in SCALES]
)

ax.set_ylabel(
    "Mean Vehicle-region Attention (%)"
)

ax.set_xlabel("Feature Pyramid Scale")

ax.set_title(
    "Overall Vehicle Attention Across Scales",
    fontweight="bold",
    pad=15
)

ax.grid(axis="y", alpha=0.25)
ax.set_ylim(bottom=0, top=max(means) * 1.25)

fig.tight_layout()

fig.savefig(
    OUTPUT_DIR / "01_overall_vehicle_attention.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)


# ============================================================
# GRAPH 2
# OVERALL MEDIAN ATTENTION CONCENTRATION
# ============================================================

fig, ax = plt.subplots(figsize=(9, 6))

medians = overall["median_concentration"].to_numpy()

bars = ax.bar(
    x,
    medians,
    width=0.55
)

for i, scale in enumerate(SCALES):

    values = df.loc[
        df["scale"] == scale,
        "attention_concentration"
    ].to_numpy()

    positive = values > 0

    jitter = np.linspace(
        -0.12, 0.12, len(values)
    )

    ax.scatter(
        x[i] + jitter[positive],
        values[positive],
        alpha=0.7,
        s=35,
        zorder=3
    )

    zero_count = int((~positive).sum())

    if zero_count:
        ax.scatter(
            [x[i]],
            [0.12],
            marker="v",
            label="Zero-valued maps" if i == 0 else None,
            zorder=4
        )

    ax.text(
        x[i],
        medians[i] * 1.12,
        f"{medians[i]:.3f}",
        ha="center",
        fontweight="bold"
    )

ax.axhline(
    1.0,
    linestyle="--",
    linewidth=1.2,
    label="Reference concentration = 1"
)

ax.set_yscale("log")

ax.set_xticks(x)
ax.set_xticklabels(
    [SCALE_LABELS[s] for s in SCALES]
)

ax.set_ylabel(
    "Median Attention Concentration (log scale)"
)

ax.set_xlabel("Feature Pyramid Scale")

ax.set_title(
    "Overall Attention Concentration Across Scales",
    fontweight="bold",
    pad=15
)

ax.legend()
ax.grid(axis="y", alpha=0.25)

fig.tight_layout()

fig.savefig(
    OUTPUT_DIR / "02_overall_attention_concentration.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)


# ============================================================
# GRAPH 3
# CLASS-WISE MEDIAN CONCENTRATION
# ============================================================

pivot_concentration = (
    classwise.pivot(
        index="target_class",
        columns="scale",
        values="median_concentration"
    )
    .reindex(index=CLASSES, columns=SCALES)
)

fig, ax = plt.subplots(figsize=(11, 7))

x_class = np.arange(len(CLASSES))

width = 0.23

for i, scale in enumerate(SCALES):

    values = pivot_concentration[scale].to_numpy()

    positions = (
        x_class + (i - 1) * width
    )

    bars = ax.bar(
        positions,
        values,
        width,
        label=SCALE_LABELS[scale]
    )

    for bar, value in zip(bars, values):

        ax.annotate(
            f"{value:.2f}",
            (
                bar.get_x() + bar.get_width() / 2,
                value
            ),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            fontsize=8
        )

ax.axhline(
    1.0,
    linestyle="--",
    linewidth=1.2,
    label="Reference concentration = 1"
)

ax.set_yscale("log")

ax.set_xticks(x_class)
ax.set_xticklabels(
    [name.capitalize() for name in CLASSES]
)

ax.set_ylabel(
    "Median Attention Concentration (log scale)"
)

ax.set_xlabel("Vehicle Class")

ax.set_title(
    "Class-wise Grad-CAM Attention Concentration",
    fontweight="bold",
    pad=15
)

ax.legend()
ax.grid(axis="y", alpha=0.25)

fig.tight_layout()

fig.savefig(
    OUTPUT_DIR / "03_classwise_concentration.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)


# ============================================================
# GRAPH 4
# CLASS-WISE VEHICLE ATTENTION
# ============================================================

pivot_attention = (
    classwise.pivot(
        index="target_class",
        columns="scale",
        values="mean_vehicle_attention"
    )
    .reindex(index=CLASSES, columns=SCALES)
)

fig, ax = plt.subplots(figsize=(11, 7))

for i, scale in enumerate(SCALES):

    values = (
        pivot_attention[scale].to_numpy() * 100
    )

    positions = (
        x_class + (i - 1) * width
    )

    bars = ax.bar(
        positions,
        values,
        width,
        label=SCALE_LABELS[scale]
    )

    for bar, value in zip(bars, values):

        ax.annotate(
            f"{value:.1f}%",
            (
                bar.get_x() + bar.get_width() / 2,
                value
            ),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            fontsize=8
        )

ax.set_xticks(x_class)

ax.set_xticklabels(
    [name.capitalize() for name in CLASSES]
)

ax.set_ylabel(
    "Mean Vehicle-region Attention (%)"
)

ax.set_xlabel("Vehicle Class")

ax.set_title(
    "Class-wise Vehicle Attention Across Scales",
    fontweight="bold",
    pad=15
)

ax.legend()
ax.grid(axis="y", alpha=0.25)

fig.tight_layout()

fig.savefig(
    OUTPUT_DIR / "04_classwise_vehicle_attention.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)


# ============================================================
# FINAL REPORT
# ============================================================

print("\n" + "=" * 70)
print("PUBLICATION GRAPHS GENERATED SUCCESSFULLY")
print("=" * 70)

files = [
    "01_overall_vehicle_attention.png",
    "02_overall_attention_concentration.png",
    "03_classwise_concentration.png",
    "04_classwise_vehicle_attention.png",
]

for filename in files:

    path = OUTPUT_DIR / filename

    if not path.exists():
        raise RuntimeError(
            f"Graph not generated: {filename}"
        )

    print("[OK]", path)

print("\nSUMMARY CSV FILES")

print(OUTPUT_DIR / "overall_gradcam_summary.csv")
print(OUTPUT_DIR / "classwise_gradcam_summary.csv")

print("\nOUTPUT DIRECTORY:")
print(OUTPUT_DIR)

print("\nALL FOUR GRAPHS GENERATED")
print("=" * 70)
