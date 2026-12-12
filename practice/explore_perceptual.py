import torch
from data import TrainCrops
from losses import l1_loss, PerceptualLoss, TotalLoss


def main():
    ds = TrainCrops("data/train.csv")
    _, clean = ds[0]
    _, other = ds[1]
    clean, other = clean[None].cuda(), other[None].cuda()

    shifted = clean + 0.05            # whole image slightly brighter: no new structure
    ghost = clean + 0.1 * other       # faint copy of another scene: like a reflection

    perc = PerceptualLoss().cuda()
    with torch.no_grad():
        for name, img in [("brighter by 0.05", shifted), ("faint ghost added", ghost)]:
            print(f"{name:18s}  L1 = {l1_loss(img, clean).item():.4f}"
                  f"   perceptual = {perc(img, clean).item():.4f}")

        total = TotalLoss(0.1).cuda()
        print("\nTotalLoss for the ghost image:", round(total(ghost, clean).item(), 4))


if __name__ == "__main__":
    main()
