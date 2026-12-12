import torch
import torch.nn as nn
from model import DoubleConv

# --- 1) torch.cat glues tensors along the channel axis (dim=1) ---
a = torch.zeros(1, 2, 4, 4)      # 2 channels
b = torch.ones(1, 3, 4, 4)       # 3 channels
c = torch.cat([a, b], dim=1)
print("a:", tuple(a.shape), " b:", tuple(b.shape), " -> cat:", tuple(c.shape))

# --- 2) One decoder level WITH a skip connection ---
bottom = torch.rand(2, 512, 16, 16)    # from the bottleneck (coarse: "what")
skip = torch.rand(2, 256, 32, 32)      # saved from encoder level 3 (sharp: "where")

up = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2)
conv = DoubleConv(256 + 256, 256)

x = up(bottom)
print("\nafter up:         ", tuple(x.shape))
x = torch.cat([x, skip], dim=1)
print("after cat skip:   ", tuple(x.shape))
x = conv(x)
print("after DoubleConv: ", tuple(x.shape))
