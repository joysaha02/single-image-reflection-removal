import torch
import torch.nn as nn
import torch.nn.functional as F
import segmentation_models_pytorch as smp


class DoubleConv(nn.Sequential):
    """(Conv 3x3 -> BatchNorm -> ReLU) twice. The basic brick of the U-Net."""

    def __init__(self, cin, cout):
        super().__init__(
            nn.Conv2d(cin, cout, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(cout),
            nn.ReLU(inplace=True),
            nn.Conv2d(cout, cout, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(cout),
            nn.ReLU(inplace=True),
        )


class PlainUNet(nn.Module):
    """U-Net: 4 steps down, 4 steps up, skip connections by concatenation."""

    def __init__(self, base=32):
        super().__init__()
        chs = [base, base * 2, base * 4, base * 8, base * 16]    # 32, 64, 128, 256, 512

        # Encoder: 5 DoubleConv blocks (the pooling happens in forward)
        self.downs = nn.ModuleList([DoubleConv(3, chs[0])] +
                                   [DoubleConv(chs[i], chs[i + 1]) for i in range(4)])

        # Decoder: 4 up-steps, and 4 DoubleConvs that mix in the skips
        self.ups = nn.ModuleList([nn.ConvTranspose2d(chs[i + 1], chs[i], kernel_size=2, stride=2)
                                  for i in reversed(range(4))])
        self.up_convs = nn.ModuleList([DoubleConv(chs[i] * 2, chs[i])
                                       for i in reversed(range(4))])

        # Final 1x1 convolution: 32 feature maps -> 3 color channels (the output image)
        self.head = nn.Conv2d(chs[0], 3, kernel_size=1)

    def forward(self, x):
        # --- Going down (5.3): save each level's output for the skips ---
        skips = []
        for i, down in enumerate(self.downs):
            if i > 0:
                x = F.max_pool2d(x, 2)
            x = down(x)
            skips.append(x)

        # --- Going up (5.4 + 5.5): up, glue the skip, mix ---
        x = skips.pop()                      # the bottleneck: 512 channels, 1/16 size
        for up, conv in zip(self.ups, self.up_convs):
            x = up(x)
            x = torch.cat([x, skips.pop()], dim=1)
            x = conv(x)

        return self.head(x)


class ResidualUNet(nn.Module):
    """output = input + correction. The correction starts at exactly zero."""

    def __init__(self, base=32):
        super().__init__()
        self.net = PlainUNet(base)
        nn.init.zeros_(self.net.head.weight)     # start: correction = 0
        nn.init.zeros_(self.net.head.bias)

    def forward(self, x):
        return x + self.net(x)


IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


class PretrainedResUNet(nn.Module):
    """U-Net with an ImageNet-pretrained ResNet-34 encoder, plus the residual trick."""

    def __init__(self, encoder="resnet34", pretrained=True):
        super().__init__()
        self.net = smp.Unet(encoder, encoder_weights="imagenet" if pretrained else None,
                            in_channels=3, classes=3, activation=None)
        head = self.net.segmentation_head[0]       # the final convolution
        nn.init.zeros_(head.weight)                # start: correction = 0
        nn.init.zeros_(head.bias)

    def forward(self, x):
        h, w = x.shape[-2:]
        ph, pw = (32 - h % 32) % 32, (32 - w % 32) % 32           # pad to a multiple of 32
        xp = F.pad(x, (0, pw, 0, ph), mode="reflect") if (ph or pw) else x
        z = (xp - IMAGENET_MEAN.to(x)) / IMAGENET_STD.to(x)       # ImageNet normalization
        correction = self.net(z)[..., :h, :w]                     # crop the padding off
        return x + correction
