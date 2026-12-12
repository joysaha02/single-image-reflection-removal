import torch
import torch.nn.functional as F
from model import DoubleConv

# --- 1) Max pooling on a tiny 4 x 4 grid ---
g = torch.tensor([[1., 3., 2., 0.],
                  [4., 2., 1., 5.],
                  [0., 1., 7., 2.],
                  [2., 6., 3., 1.]])
print("grid:")
print(g)
print("after 2x2 max pooling:")
print(F.max_pool2d(g[None, None], 2)[0, 0])

# --- 2) The encoder: DoubleConv, then pool, repeated ---
chs = [32, 64, 128, 256, 512]
blocks = [DoubleConv(3, 32)] + [DoubleConv(chs[i], chs[i + 1]) for i in range(4)]

x = torch.rand(2, 3, 256, 256)
print("\ninput:          ", tuple(x.shape))
skips = []
for i, block in enumerate(blocks):
    if i > 0:
        x = F.max_pool2d(x, 2)
        print(f"  pool        -> {tuple(x.shape)}")
    x = block(x)
    print(f"level {i} block  -> {tuple(x.shape)}")
    skips.append(x)

print("\nsaved", len(skips), "feature maps for the skip connections")
