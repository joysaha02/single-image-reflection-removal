import torch
import torch.nn.functional as F

# A tiny 5 x 6 "image": dark (0) on the left, bright (1) on the right
img = torch.tensor([[0, 0, 0, 1, 1, 1]] * 5, dtype=torch.float32)
print("image:")
print(img)

# conv2d wants the shape (batch, channels, H, W) -> (1, 1, 5, 6)
x = img[None, None]

# Filter 1: blur = average of the 3 x 3 neighbourhood
blur = torch.full((3, 3), 1 / 9)

# Filter 2: edge = right column minus left column (a d/dx stencil)
edge = torch.tensor([[-1., 0., 1.],
                     [-1., 0., 1.],
                     [-1., 0., 1.]])

for name, k in [("blur", blur), ("edge", edge)]:
    out = F.conv2d(x, k[None, None])        # slide the filter over the image
    print(f"\n{name} filter, output shape {tuple(out.shape[2:])}:")
    print(out[0, 0])
