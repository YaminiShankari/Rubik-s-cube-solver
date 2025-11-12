# ==========================================================
# 📊 Evaluate Retrained Rubik's Cube Color SVM Model
# (Consistent with Enhanced model_training.py)
# ==========================================================

import os
import numpy as np
import joblib
import cv2
from sklearn.metrics import (
    accuracy_score, confusion_matrix, ConfusionMatrixDisplay, classification_report
)
from sklearn.model_selection import train_test_split
from sklearn.utils import shuffle
import matplotlib.pyplot as plt
from collections import Counter

# ----------------------------------------------------------
# ⚙️ Paths
# ----------------------------------------------------------
MODEL_PATH = "model"
ORIGINAL_DIR = r"dataset\input_dataset1"
AUGMENTED_DIR = r"dataset\input_dataset2"
USER_DIR = "user_dataset"
COLORS = ["white", "orange", "yellow", "red", "blue", "green"]

# ----------------------------------------------------------
# 🧩 Normalization + Feature Extraction
# ----------------------------------------------------------
def normalize_hsv(arr):
    hsv = np.array(arr, dtype=np.float32).reshape(-1, 3)
    h = hsv[:, 0].reshape(-1)
    s = hsv[:, 1].reshape(-1)
    v = hsv[:, 2].reshape(-1)

    v = cv2.normalize(v, None, 0, 255, cv2.NORM_MINMAX).reshape(-1)
    s = np.clip(s, 50, 255).reshape(-1)

    hsv[:, 0] = h
    hsv[:, 1] = s
    hsv[:, 2] = v
    return hsv

def extract_combined_features(hsv_arr):
    # Clip values and convert to uint8 before color conversions to avoid wraparound
    hsv_uint8 = np.clip(hsv_arr, 0, 255).astype(np.uint8)
    rgb_arr = cv2.cvtColor(np.uint8([hsv_uint8]), cv2.COLOR_HSV2RGB)[0].astype(np.float32)
    rgb_uint8 = np.clip(rgb_arr, 0, 255).astype(np.uint8)
    lab_arr = cv2.cvtColor(np.uint8([rgb_uint8]), cv2.COLOR_RGB2LAB)[0].astype(np.float32)
    return np.hstack([hsv_arr, lab_arr])

# ----------------------------------------------------------
# 🧠 Load dataset
# ----------------------------------------------------------
def load_dataset(base_dir):
    X_list, y_list = [], []
    for color in COLORS:
        cdir = os.path.join(base_dir, color)
        if not os.path.exists(cdir): continue
        for fname in os.listdir(cdir):
            if fname.endswith(".npy"):
                arr = np.load(os.path.join(cdir, fname))
                arr = np.atleast_2d(arr)
                if arr.shape[1] != 3:
                    print(f"⚠️ Skipping {fname} (shape {arr.shape})")
                    continue
                arr = normalize_hsv(arr)
                feats = extract_combined_features(arr)
                X_list.append(feats)
                y_list.extend([color] * arr.shape[0])
    if not X_list:
        return np.empty((0, 6)), np.empty((0,))
    return np.vstack(X_list), np.array(y_list)

# ----------------------------------------------------------
# 🚀 Load all datasets
# ----------------------------------------------------------
print("\n--- Loading Datasets ---")
X1, y1 = load_dataset(ORIGINAL_DIR)
X2, y2 = load_dataset(AUGMENTED_DIR)
X3, y3 = load_dataset(USER_DIR)

if not any([X1.size, X2.size, X3.size]):
    raise ValueError("❌ No datasets found!")

X = np.vstack([X for X in [X1, X2, X3] if X.size > 0])
y = np.concatenate([Y for Y in [y1, y2, y3] if Y.size > 0])
X, y = shuffle(X, y, random_state=42)

print(f"✅ Total: {len(y)} samples")
print(f"   ├── Original : {len(y1)}")
print(f"   ├── Augmented: {len(y2)}")
print(f"   └── User     : {len(y3)}")

# ----------------------------------------------------------
# 🧩 Load trained model
# ----------------------------------------------------------
print("\n--- Loading Model ---")
svm = joblib.load(os.path.join(MODEL_PATH, "svm_rbf_model.pkl"))
scaler = joblib.load(os.path.join(MODEL_PATH, "scaler.pkl"))
le = joblib.load(os.path.join(MODEL_PATH, "label_encoder.pkl"))

y_enc = le.transform(y)
X_scaled = scaler.transform(X)

# ----------------------------------------------------------
# ✂️ Train/Test Split + Evaluation
# ----------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y_enc, test_size=0.2, random_state=42, stratify=y_enc
)

print("\n--- Evaluating ---")
y_train_pred = svm.predict(X_train)
y_test_pred = svm.predict(X_test)

train_acc = accuracy_score(y_train, y_train_pred) * 100
test_acc = accuracy_score(y_test, y_test_pred) * 100
print(f"✅ Training Accuracy: {train_acc:.2f}%")
print(f"✅ Testing Accuracy : {test_acc:.2f}%")

# ----------------------------------------------------------
# 📊 Confusion Matrices
# ----------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(14, 6))
ConfusionMatrixDisplay(confusion_matrix(y_train, y_train_pred),
                       display_labels=le.classes_).plot(ax=axes[0], cmap="Blues", colorbar=False)
axes[0].set_title(f"Train Confusion ({train_acc:.2f}%)")

ConfusionMatrixDisplay(confusion_matrix(y_test, y_test_pred),
                       display_labels=le.classes_).plot(ax=axes[1], cmap="Greens", colorbar=False)
axes[1].set_title(f"Test Confusion ({test_acc:.2f}%)")
plt.tight_layout()
plt.show()

# ----------------------------------------------------------
# 🧾 Classification Report
# ----------------------------------------------------------
print("\n--- Detailed Report ---")
report = classification_report(y_test, y_test_pred, target_names=le.classes_)
print(report)

with open(os.path.join(MODEL_PATH, "evaluation_report.txt"), "w") as f:
    f.write(f"Training Accuracy: {train_acc:.2f}%\nTesting Accuracy: {test_acc:.2f}%\n\n{report}")

print(f"🧾 Report saved to: {MODEL_PATH}\\evaluation_report.txt")