import random

import numpy as np
import torch
from PIL import Image
from torchvision.utils import save_image


def load_image(path):
    img = Image.open(path).convert("RGB")
    arr = np.asarray(img, dtype=np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1)


a = load_image("data/raw/train/trian_5k/blended/train_0001.jpg")
_, h, w = a.shape          # unpack (3, 1024, 576) into: ignore 3, h = 1024, w = 576
c = 256                    # crop size

print("photo: height", h, "width", w)
print("top can be 0 to", h - c, "| left can be 0 to", w - c)

crops = []
for k in range(5):
    top = random.randint(0, h - c)      # random whole number from 0 to h - c (both included)
    left = random.randint(0, w - c)
    crop = a[:, top:top + c, left:left + c]
    print(f"crop {k + 1}: top = {top:4d}, left = {left:4d}, shape = {tuple(crop.shape)}")
    crops.append(crop)

# Save the 5 crops side by side so we can look at them
save_image(torch.stack(crops), "random_crops.png", nrow=5)
print("saved random_crops.png")
