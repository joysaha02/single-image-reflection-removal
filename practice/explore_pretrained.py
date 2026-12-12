import torch
from model import PlainUNet, ResidualUNet, PretrainedResUNet


def count(m):
    return sum(p.numel() for p in m.parameters())


def main():
    for name, m in [("PlainUNet", PlainUNet()),
                    ("ResidualUNet", ResidualUNet()),
                    ("PretrainedResUNet", PretrainedResUNet())]:
        print(f"{name:18s} {count(m):>12,} learnable numbers")

    model = PretrainedResUNet().to("cuda").eval()
    print()
    for shape in [(2, 3, 256, 256), (1, 3, 1000, 750)]:
        x = torch.rand(*shape, device="cuda")
        with torch.no_grad():
            out = model(x)
        print(f"{str(shape):20s} -> {tuple(out.shape)}   output == input? {torch.allclose(out, x)}")

    w = model.net.encoder.conv1.weight
    print("\nfirst pretrained layer:", tuple(w.shape),
          "| values from", round(w.min().item(), 3), "to", round(w.max().item(), 3))


if __name__ == "__main__":
    main()
