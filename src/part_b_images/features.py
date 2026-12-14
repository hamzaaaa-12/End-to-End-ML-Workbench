import numpy as np
from PIL import Image
from skimage.feature import hog
from skimage.color import rgb2gray, rgb2hsv

IMG_SIZE = 128


def load_and_resize(path_or_file, size=IMG_SIZE):
    img = Image.open(path_or_file).convert("RGB").resize((size, size), Image.BILINEAR)
    return np.asarray(img, dtype=np.uint8)


def extract_features(img_uint8):
    img = img_uint8.astype(np.float32) / 255.0
    gray = rgb2gray(img)
    hog_vec = hog(gray, orientations=9, pixels_per_cell=(16, 16),
                  cells_per_block=(2, 2), block_norm="L2-Hys")
    hsv = rgb2hsv(img)
    hist = [np.histogram(hsv[..., c], bins=16, range=(0, 1))[0] for c in range(3)]
    hist = np.concatenate(hist).astype(np.float32)
    hist /= hist.sum() + 1e-8
    return np.concatenate([hog_vec, hist])
