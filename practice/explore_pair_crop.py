import random

import numpy as np
import torch
from PIL import Image
from torchvision.utils import save_image


def load_image(path):
    img = Image.open(path).convert("RGB")
    arr = np.asarray(img, dtype=np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1)


name = "train_0001.jpg"
x = load_image(f"data/raw/train/trian_5k/blended/{name}")              # input  (with reflection)
y = load_image(f"data/raw/train/trian_5k/transmission_layer/{name}")   # target (clean)
_, h, w = x.shape
c = 256

inputs, targets, wrong = [], [], []
for k in range(4):
    # ONE random position, used for BOTH images
    top = random.randint(0, h - c)
    left = random.randint(0, w - c)
    xc = x[:, top:top + c, left:left + c]
    yc = y[:, top:top + c, left:left + c]

    # ONE flip decision, applied to BOTH images
    flip = random.random() < 0.5
    if flip:
        xc = xc.flip(-1)
        yc = yc.flip(-1)
    print(f"crop {k + 1}: top = {top}, left = {left}, flipped = {flip}")

    # For comparison only: a WRONG target, cut from a different random spot
    t2 = random.randint(0, h - c)
    l2 = random.randint(0, w - c)
    wrong.append(y[:, t2:t2 + c, l2:l2 + c])

    inputs.append(xc)
    targets.append(yc)

# Row 1: blended crops. Row 2: matching clean crops. Row 3: WRONG clean crops.
save_image(torch.stack(inputs + targets + wrong), "pair_crops.png", nrow=4)
print("saved pair_crops.png")
