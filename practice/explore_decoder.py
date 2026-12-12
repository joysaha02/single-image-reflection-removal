import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.utils import save_image
from data import load_image

# --- 1) Transposed convolution on a tiny 2 x 2 grid ---
g = torch.tensor([[1., 2.],
                  [3., 4.]])[None, None]            # shape (1, 1, 2, 2)

w_copy = torch.ones(1, 1, 2, 2)                       # stamp: all 1s
w_fade = torch.tensor([[1.0, 0.5],
                       [0.5, 0.25]])[None, None]      # stamp: fades to the bottom-right

for name, w in [("copy stamp", w_copy), ("fade stamp", w_fade)]:
    out = F.conv_transpose2d(g, w, stride=2)
    print(f"\n{name}, output shape {tuple(out.shape[2:])}:")
    print(out[0, 0])

# --- 2) The decoder's up-steps: double the size, halve the channels ---
chs = [512, 256, 128, 64, 32]
ups = [nn.ConvTranspose2d(chs[i], chs[i + 1], kernel_size=2, stride=2) for i in range(4)]

x = torch.rand(2, 512, 16, 16)        # what the encoder's bottleneck gives us
print("\nbottleneck:", tuple(x.shape))
for i, up in enumerate(ups):
    x = up(x)
    print(f"up {i + 1}       -> {tuple(x.shape)}")

# --- 3) What is lost going down and back up (WITHOUT skip connections) ---
img = load_image("data/raw/train/trian_5k/blended/train_0001.jpg")[:, 300:556, 100:356]
small = img[None]
for _ in range(4):
    small = F.max_pool2d(small, 2)                                  # 256 -> 16
back = F.interpolate(small, scale_factor=16, mode="nearest")        # 16 -> 256
save_image(torch.cat([img[None], back]), "down_up.png", nrow=2)
print("\nsaved down_up.png (left: original crop, right: down to 16x16 and back up)")
