import numpy as np
import torch
from PIL import Image


def load_image(path):
    """Same as Part 4.1: JPG -> tensor (3, H, W) with values 0..1."""
    img = Image.open(path).convert("RGB")
    arr = np.asarray(img, dtype=np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1)


a = load_image("data/raw/train/trian_5k/blended/train_0001.jpg")
b = load_image("data/raw/train/trian_5k/blended/train_0002.jpg")
print("image A:", tuple(a.shape))
print("image B:", tuple(b.shape))

# Try 1: stack the two WHOLE images into one batch
try:
    batch = torch.stack([a, b])
    print("Try 1 worked:", tuple(batch.shape))
except RuntimeError as e:
    print("Try 1 FAILED:", e)

# Try 2: cut a 256 x 256 window from each image, then stack
a_crop = a[:, 0:256, 0:256]
b_crop = b[:, 0:256, 0:256]
batch = torch.stack([a_crop, b_crop])
print("Try 2 worked! batch shape:", tuple(batch.shape))
