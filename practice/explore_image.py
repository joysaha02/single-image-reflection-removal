import numpy as np
import torch
from PIL import Image

path = "data/raw/train/trian_5k/blended/train_0001.jpg"

# --- Step 1: open the JPG ---
img = Image.open(path).convert("RGB")
print("PIL size (width, height):", img.size)

# --- Step 2: look at it as numbers ---
arr = np.asarray(img)
print("NumPy shape (height, width, colors):", arr.shape)
print("Number type:", arr.dtype)
print("Top-left pixel [R, G, B]:", arr[0, 0])
print("Smallest / largest number:", arr.min(), arr.max())

# --- Step 3: convert to the format PyTorch wants ---
x = torch.from_numpy(arr.astype(np.float32) / 255.0)   # numbers now 0.0 .. 1.0
x = x.permute(2, 0, 1)                                  # (H, W, 3) -> (3, H, W)
print("PyTorch shape (colors, height, width):", tuple(x.shape))
print("Smallest / largest number:", x.min().item(), x.max().item())
