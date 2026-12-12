import torch
from torch.utils.data import DataLoader
from torchvision.utils import save_image
from data import TrainCrops


def main():
    train = TrainCrops("data/train.csv")
    print("items per epoch:", len(train))

    x, y = train[0]
    print("item 0:", tuple(x.shape), tuple(y.shape))

    loader = DataLoader(train, batch_size=8, shuffle=True, num_workers=4)
    xb, yb = next(iter(loader))
    print("one batch:", tuple(xb.shape), tuple(yb.shape))

    # Top row: 8 blended crops. Bottom row: their 8 clean partners.
    save_image(torch.cat([xb, yb]), "check_batch.png", nrow=8)
    print("saved check_batch.png")


if __name__ == "__main__":
    main()
