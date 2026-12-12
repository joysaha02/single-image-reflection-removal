import torch
import torch.nn as nn

x = torch.rand(1, 3, 256, 256)   # one random "image": 1 image, 3 colors, 256 x 256

conv_nopad = nn.Conv2d(in_channels=3, out_channels=32, kernel_size=3, padding=0)
conv_pad = nn.Conv2d(in_channels=3, out_channels=32, kernel_size=3, padding=1)

print("input:       ", tuple(x.shape))
print("padding=0:   ", tuple(conv_nopad(x).shape))
print("padding=1:   ", tuple(conv_pad(x).shape))

print("filter weights:", tuple(conv_pad.weight.shape))
print("biases:        ", tuple(conv_pad.bias.shape))

n = sum(p.numel() for p in conv_pad.parameters())
print("learnable numbers in this layer:", n)
