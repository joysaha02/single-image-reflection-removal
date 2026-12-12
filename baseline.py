import torch
from torch.utils.data import DataLoader
from data import ValImages
from metrics import OfficialMetrics


def main():
    val = ValImages("data/val.csv")
    loader = DataLoader(val, batch_size=1, num_workers=2)
    metrics = OfficialMetrics("cuda")

    psnr_sum = ssim_sum = 0.0
    for i, (x, y, _) in enumerate(loader):
        x, y = x.cuda(), y.cuda()
        p, s = metrics(x, y)                       # "model" = just copy the input
        psnr_sum += p
        ssim_sum += s
        if i == 0:                                 # check PSNR by hand on the first image
            mse = ((x - y) ** 2)[..., 4:-4, 4:-4].mean()
            print(f"image 0: PSNR by hand = {(10 * torch.log10(1 / mse)).item():.3f}   pyiqa = {p:.3f}")

    n = len(val)
    print(f"\nIDENTITY BASELINE on {n} val images:   PSNR = {psnr_sum / n:.3f} dB   SSIM = {ssim_sum / n:.4f}")


if __name__ == "__main__":
    main()
