# ==========================================================
# visualize_color_scatter.py
# ----------------------------------------------------------
# Visualizes all Rubik’s cube colors (from both original and
# augmented datasets) in 3D HSV space using Matplotlib.
# ----------------------------------------------------------
# Each color cluster is plotted in distinct RGB color for clarity.
# ==========================================================

import os
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

# ==========================================================
# 🗂️ Paths (change these if needed)
# ==========================================================
DATASET_DIRS = [
    r"dataset\input_dataset1",
    r"dataset\input_dataset2"
]

# ==========================================================
# 🎨 Color Mapping (matplotlib colors)
# ==========================================================
COLOR_MAP = {
    "white":  "#dcdcdc",
    "orange": "#ff7f00",
    "yellow": "#ffff00",
    "red":    "#ff0000",
    "blue":   "#0000ff",
    "green":  "#00ff00"
}

# ==========================================================
# 🧠 Helper: Load all HSV samples from dataset folders
# ==========================================================
def load_hsv_samples():
    data = {}
    for dataset_dir in DATASET_DIRS:
        if not os.path.exists(dataset_dir):
            print(f"⚠️ Folder not found: {dataset_dir}")
            continue

        for color in COLOR_MAP.keys():
            color_dir = os.path.join(dataset_dir, color)
            if not os.path.exists(color_dir):
                continue

            samples = []
            for fname in os.listdir(color_dir):
                if fname.endswith(".npy"):
                    arr = np.load(os.path.join(color_dir, fname))
                    samples.append(arr)

            if samples:
                samples = np.vstack(samples)
                if color not in data:
                    data[color] = samples
                else:
                    data[color] = np.vstack([data[color], samples])

    return data

# ==========================================================
# 📊 Visualization
# ==========================================================
def visualize_3d(data):
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection="3d")
    ax.set_title("Rubik's Cube Colors in HSV Space (3D Scatter)", fontsize=14, pad=20)

    for color, samples in data.items():
        h, s, v = samples[:, 0], samples[:, 1], samples[:, 2]
        ax.scatter(h, s, v, c=COLOR_MAP[color], label=color.capitalize(), s=20, alpha=0.6, edgecolor="k")

    ax.set_xlabel("Hue (0-179)")
    ax.set_ylabel("Saturation (0-255)")
    ax.set_zlabel("Value (0-255)")
    ax.legend()
    plt.tight_layout()
    plt.show()

# ==========================================================
# 🚀 Run
# ==========================================================
if __name__ == "__main__":
    print("\n--- Visualizing Rubik's Cube HSV Clusters ---\n")
    data = load_hsv_samples()

    if not data:
        print("❌ No data found! Please check your dataset paths.")
    else:
        for color, arr in data.items():
            print(f"{color.capitalize():<8} → {arr.shape[0]} samples loaded.")
        visualize_3d(data)