import torch
import torch.nn as nn
from model import DoubleConv

relu = nn.ReLU()
v = torch.tensor([-2.0, -0.5, 0.0, 0.5, 2.0])
print("ReLU of", v.tolist(), "=", relu(v).tolist())

block = DoubleConv(3, 32)
print(block)

x = torch.rand(8, 3, 256, 256)        # a batch of 8 random "images"
out = block(x)
print("input: ", tuple(x.shape))
print("output:", tuple(out.shape))
print("smallest output value:", out.min().item())

n = sum(p.numel() for p in block.parameters())
print("learnable numbers in this block:", n)
