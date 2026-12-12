import torch
from torchvision.utils import save_image
from data import TrainCrops
from model import PlainUNet, ResidualUNet


def main():
    ds = TrainCrops("data/train.csv")
    x, y = ds[0]
    x, y = x[None], y[None]                  # make it a batch of 1

    d = y - x                                # the correction the model must learn
    print("average size of the image values:    ", round(x.abs().mean().item(), 4))
    print("average size of the correction y - x:", round(d.abs().mean().item(), 4))

    # Picture: blended | clean | correction (amplified 5x; grey = 0)
    save_image(torch.cat([x, y, (0.5 + 5 * d).clamp(0, 1)]), "residual.png", nrow=3)

    plain = PlainUNet().eval()
    res = ResidualUNet().eval()
    with torch.no_grad():
        p = plain(x)
        r = res(x)

    print("\nPlainUNet at start:    output == input?", torch.allclose(p, x))
    print("ResidualUNet at start: output == input?", torch.allclose(r, x))

    print("\nerror of 'just copy the input':", round((x - y).abs().mean().item(), 4))
    print("error of PlainUNet at start:   ", round((p - y).abs().mean().item(), 4))
    print("error of ResidualUNet at start:", round((r - y).abs().mean().item(), 4))


if __name__ == "__main__":
    main()
