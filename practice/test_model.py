import torch
from model import PlainUNet
from data import load_image


def main():
    model = PlainUNet()
    n = sum(p.numel() for p in model.parameters())
    print(f"learnable numbers: {n:,}")

    # 1) A training-sized batch
    x = torch.rand(2, 3, 256, 256)
    print("crop batch:      ", tuple(x.shape), "->", tuple(model(x).shape))

    # 2) A real, full-size validation photo, on the GPU
    img = load_image("data/raw/val/val_300/blended/val_0001.jpg")[None]
    model = model.to("cuda").eval()
    with torch.no_grad():
        out = model(img.to("cuda"))
    print("full val image:  ", tuple(img.shape), "->", tuple(out.shape))


if __name__ == "__main__":
    main()
