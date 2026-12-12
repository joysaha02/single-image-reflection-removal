import csv
import random

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import Dataset


def load_image(path):
    """JPG -> tensor (3, H, W) with values 0..1        (Part 4.1)"""
    img = Image.open(path).convert("RGB")
    arr = np.asarray(img, dtype=np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1)


def read_csv(path):
    """Read a manifest from Part 3 into a list of rows."""
    with open(path) as f:
        return list(csv.DictReader(f))


class TrainCrops(Dataset):
    def __init__(self, csv_path, crop=256, crops_per_image=4, clean_prob=0.0):
        self.rows = read_csv(csv_path)     # the 5,000 pairs from train.csv
        self.crop = crop                   # 256
        self.k = crops_per_image           # 4
        self.clean_prob = clean_prob       # chance of a "no reflection" example

    def __len__(self):
        return len(self.rows) * self.k     # 5,000 x 4 = 20,000

    def __getitem__(self, i):
        row = self.rows[i % len(self.rows)]
        x = load_image(row["input"])       # blended (with reflection)
        y = load_image(row["target"])      # clean
        c = self.crop

        # Pad photos smaller than the crop: same padding for both
        _, h, w = x.shape
        if h < c or w < c:
            pad = (0, max(0, c - w), 0, max(0, c - h))   # (left, right, top, bottom)
            x = F.pad(x[None], pad, mode="replicate")[0]
            y = F.pad(y[None], pad, mode="replicate")[0]
            _, h, w = x.shape

        # ONE random window for both                    (Parts 4.3 + 4.4)
        top = random.randint(0, h - c)
        left = random.randint(0, w - c)
        x = x[:, top:top + c, left:left + c]
        y = y[:, top:top + c, left:left + c]

        # ONE flip decision for both                    (Part 4.4)
        if random.random() < 0.5:
            x = x.flip(-1)
            y = y.flip(-1)

        # Sometimes show a clean photo: the correct output is "no change"
        if random.random() < self.clean_prob:
            x = y.clone()
        return x, y

        return x, y



class ValImages(Dataset):
    """Whole validation images: no crop, no flip, no randomness."""

    def __init__(self, csv_path, limit=None):
        self.rows = read_csv(csv_path)[:limit]    # [:None] keeps all 300

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        row = self.rows[i]
        x = load_image(row["input"])      # blended
        y = load_image(row["target"])     # clean
        return x, y, row["input"]         # also return the filename
