import torch
import torch.nn.functional as F


def l1_loss(out, target):
    """Average absolute pixel error: mean |out - target|."""
    return (out - target).abs().mean()



from torchvision.models import vgg19, VGG19_Weights

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


class PerceptualLoss(torch.nn.Module):
    """Compare VGG-19 features of output and target (L1 between feature maps)."""

    LAYERS = [3, 8, 17, 26]        # after relu1_2, relu2_2, relu3_4, relu4_4

    def __init__(self):
        super().__init__()
        vgg = vgg19(weights=VGG19_Weights.IMAGENET1K_V1).features[:27].eval()
        for p in vgg.parameters():
            p.requires_grad_(False)          # a fixed measuring tool, never trained
        self.vgg = vgg

    def forward(self, out, target):
        a = (out - IMAGENET_MEAN.to(out)) / IMAGENET_STD.to(out)
        b = (target - IMAGENET_MEAN.to(out)) / IMAGENET_STD.to(out)
        loss = 0.0
        for i, layer in enumerate(self.vgg):
            a, b = layer(a), layer(b)
            if i in self.LAYERS:
                loss = loss + l1_loss(a, b)
        return loss / len(self.LAYERS)


class TotalLoss(torch.nn.Module):
    """L1 + weight * perceptual. With weight = 0 it is plain L1."""

    def __init__(self, perceptual_weight=0.1):
        super().__init__()
        self.w = perceptual_weight
        self.perc = PerceptualLoss() if perceptual_weight > 0 else None

    def forward(self, out, target):
        loss = l1_loss(out, target)
        if self.perc is not None:
            loss = loss + self.w * self.perc(out, target)
        return loss
