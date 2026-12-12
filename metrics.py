import torch
import pyiqa


class OfficialMetrics:
    """PSNR and SSIM computed the same way as official/evaluate.py."""

    def __init__(self, device="cuda"):
        self.psnr = pyiqa.create_metric("psnr", test_y_channel=False, device=device)
        self.ssim = pyiqa.create_metric("ssim", test_y_channel=False, device=device)

    @torch.no_grad()
    def __call__(self, out, target):
        out = (out.clamp(0, 1) * 255).round() / 255                  # like saving an 8-bit image
        out, target = out[..., 4:-4, 4:-4], target[..., 4:-4, 4:-4]  # official: crop 4-px border
        return self.psnr(out, target).mean().item(), self.ssim(out, target).mean().item()
