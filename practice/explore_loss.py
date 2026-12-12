import torch
import torch.nn.functional as F
from losses import l1_loss
from data import TrainCrops


def main():
    # --- 1) The worked example by hand ---
    out = torch.tensor([[0.2, 0.5], [0.9, 0.4]])
    tgt = torch.tensor([[0.3, 0.5], [0.6, 0.4]])
    print("L1  :", round(l1_loss(out, tgt).item(), 4))
    print("MSE :", round(F.mse_loss(out, tgt).item(), 4))
    print("PyTorch's own L1 agrees:", round(F.l1_loss(out, tgt).item(), 4))

    # --- 2) Real training crops: how wrong are some simple 'models'? ---
    ds = TrainCrops("data/train.csv")
    x, y = ds[0]
    print("\nL1 if the model outputs a black image:", round(l1_loss(torch.zeros_like(y), y).item(), 4))
    print("L1 if the model just copies the input:", round(l1_loss(x, y).item(), 4))
    print("L1 if the model were perfect:         ", round(l1_loss(y, y).item(), 4))


if __name__ == "__main__":
    main()
