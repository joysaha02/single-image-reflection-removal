import torch
from torch.utils.data import DataLoader
from data import TrainCrops
from model import ResidualUNet
from losses import l1_loss


def toy():
    x = torch.tensor([1.0, 2.0, 3.0, 4.0])
    y = torch.tensor([3.0, 6.0, 9.0, 12.0])            # the true rule: y = 3x

    w = torch.tensor(0.0, requires_grad=True)          # one learnable number, starts at 0
    lr = 0.2                                           # learning rate: the step size

    for step in range(8):
        out = w * x                                    # 1) forward
        loss = (out - y).abs().mean()                  # 2) loss (L1)
        loss.backward()                                # 3) backward: d(loss)/dw -> w.grad
        print(f"step {step}: loss = {loss.item():.3f}   grad = {w.grad.item():+.3f}", end="")
        with torch.no_grad():
            w -= lr * w.grad                           # 4) update: step against the gradient
        print(f"   ->  w = {w.item():.3f}")
        w.grad.zero_()                                 # 5) reset for the next step


def real_unet():
    model = ResidualUNet().cuda().train()
    loader = DataLoader(TrainCrops("data/train.csv"), batch_size=8, shuffle=True, num_workers=4)
    x, y = next(iter(loader))
    x, y = x.cuda(), y.cuda()

    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)   # does step 4 for ALL numbers (8.2)

    print(f"\n'just copy' loss on this batch: {l1_loss(x, y).item():.4f}")
    for step in range(31):
        out = model(x)                     # 1) forward
        loss = l1_loss(out, y)             # 2) loss
        opt.zero_grad()                    # 5) reset old gradients
        loss.backward()                    # 3) backward
        opt.step()                         # 4) update all 7.8 million numbers
        if step % 5 == 0:
            print(f"step {step:2d}: loss = {loss.item():.4f}")


def main():
    toy()
    real_unet()


if __name__ == "__main__":
    main()
