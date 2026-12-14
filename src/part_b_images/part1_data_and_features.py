import os, random, warnings, joblib
import numpy as np, pandas as pd
import matplotlib.pyplot as plt, seaborn as sns
from PIL import Image
from tqdm import tqdm
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.cluster import KMeans
from sklearn.metrics import (accuracy_score, confusion_matrix, classification_report,
                             silhouette_score)
from features import load_and_resize, extract_features, IMG_SIZE
warnings.filterwarnings("ignore")

SEED = 42
random.seed(SEED); np.random.seed(SEED)

import kagglehub
DATA_DIR = kagglehub.dataset_download("nirmalsankalana/cassava-leaf-disease-classification")
print("Path to dataset files:", DATA_DIR)
PER_CLASS = 600
IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp")

class_files = {}
for root, _, files in os.walk(DATA_DIR):
    imgs = [os.path.join(root, f) for f in files if f.lower().endswith(IMG_EXT)]
    if imgs:
        class_files.setdefault(os.path.basename(root), []).extend(imgs)

raw_counts = pd.Series({k: len(v) for k, v in class_files.items()}).sort_values(ascending=False)
print("Classes found:", len(raw_counts)); print(raw_counts)
raw_counts.plot(kind="bar", title="Raw class distribution (before balancing)", color="steelblue")
plt.ylabel("# images"); plt.show()

sample_sizes = {Image.open(v[0]).size for v in class_files.values()}
print("Original image size (W,H) examples:", sample_sizes)

assert 3 <= len(class_files) <= 5, "Pick 3-5 classes (edit class_files)"
n_per = min(PER_CLASS, min(len(v) for v in class_files.values()))
rng = np.random.RandomState(SEED)
paths, labels = [], []
class_names = sorted(class_files)
for ci, cname in enumerate(class_names):
    chosen = rng.choice(class_files[cname], n_per, replace=False)
    paths += list(chosen); labels += [ci] * n_per
labels = np.array(labels)
print(f"Using {n_per} images per class -> total {len(paths)}  | classes: {class_names}")

X_img = np.stack([load_and_resize(p) for p in tqdm(paths)])
print("Images array:", X_img.shape, X_img.dtype, f"(resized to {IMG_SIZE}x{IMG_SIZE})")

fig, axs = plt.subplots(len(class_names), 4, figsize=(8, 2 * len(class_names)))
for ci, cname in enumerate(class_names):
    idx = np.where(labels == ci)[0][:4]
    for j, i in enumerate(idx):
        axs[ci, j].imshow(X_img[i]); axs[ci, j].axis("off")
    axs[ci, 0].set_title(cname, fontsize=8, loc="left")
plt.tight_layout(); plt.show()

idx = np.arange(len(labels))
idx_tr, idx_tmp = train_test_split(idx, test_size=0.30, stratify=labels, random_state=SEED)
idx_val, idx_te = train_test_split(idx_tmp, test_size=0.50, stratify=labels[idx_tmp], random_state=SEED)
y_tr, y_val, y_te = labels[idx_tr], labels[idx_val], labels[idx_te]
print("train / val / test:", len(idx_tr), len(idx_val), len(idx_te))
print(pd.DataFrame({"train": np.bincount(y_tr), "val": np.bincount(y_val), "test": np.bincount(y_te)},
                   index=class_names))

def feats(ids): return np.stack([extract_features(X_img[i]) for i in tqdm(ids)])
F_tr, F_val, F_te = feats(idx_tr), feats(idx_val), feats(idx_te)
n_hog = F_tr.shape[1] - 48
print(f"Raw feature dim: {F_tr.shape[1]}  (HOG={n_hog} + color hist=48)")

scaler = StandardScaler().fit(F_tr)
pca = PCA(n_components=0.95, random_state=SEED).fit(scaler.transform(F_tr))
prep = lambda F: pca.transform(scaler.transform(F))
Z_tr, Z_val, Z_te = prep(F_tr), prep(F_val), prep(F_te)
print("Final feature dim after PCA (95% variance):", Z_tr.shape[1])
