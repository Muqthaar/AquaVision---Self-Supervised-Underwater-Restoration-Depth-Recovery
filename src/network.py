import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models


class SharedEncoder(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        weights = "IMAGENET1K_V1" if pretrained else None
        r = models.resnet18(weights=weights)
        self.layer0 = nn.Sequential(r.conv1, r.bn1, r.relu)
        self.pool = r.maxpool
        self.layer1 = r.layer1
        self.layer2 = r.layer2
        self.layer3 = r.layer3
        self.layer4 = r.layer4

    def forward(self, x):
        f0 = self.layer0(x)
        f1 = self.layer1(self.pool(f0))
        f2 = self.layer2(f1)
        f3 = self.layer3(f2)
        f4 = self.layer4(f3)
        return [f0, f1, f2, f3, f4]


class UpBlock(nn.Module):
    def __init__(self, in_ch, skip_ch, out_ch):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch + skip_ch, out_ch, 3, padding=1)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.act = nn.ELU(inplace=True)

    def forward(self, x, skip=None):
        x = F.interpolate(x, scale_factor=2, mode="nearest")
        if skip is not None:
            if x.shape[-2:] != skip.shape[-2:]:
                x = F.interpolate(x, size=skip.shape[-2:], mode="nearest")
            x = torch.cat([x, skip], dim=1)
        x = self.act(self.conv1(x))
        x = self.act(self.conv2(x))
        return x


class DecoderHead(nn.Module):
    def __init__(self, out_channels, final_activation=None):
        super().__init__()
        self.up4 = UpBlock(512, 256, 256)
        self.up3 = UpBlock(256, 128, 128)
        self.up2 = UpBlock(128, 64, 64)
        self.up1 = UpBlock(64, 64, 32)
        self.up0 = UpBlock(32, 0, 16)
        self.out_conv = nn.Conv2d(16, out_channels, 3, padding=1)
        self.final_activation = final_activation

    def forward(self, features):
        f0, f1, f2, f3, f4 = features
        x = self.up4(f4, f3)
        x = self.up3(x, f2)
        x = self.up2(x, f1)
        x = self.up1(x, f0)
        x = self.up0(x, None)
        x = self.out_conv(x)
        if self.final_activation is not None:
            x = self.final_activation(x)
        return x


class AquaVisionNet(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        self.encoder = SharedEncoder(pretrained=pretrained)
        self.depth_head = DecoderHead(out_channels=1, final_activation=nn.Sigmoid())
        self.restore_head = DecoderHead(out_channels=3, final_activation=nn.Sigmoid())

    def forward(self, x):
        feats = self.encoder(x)
        return self.depth_head(feats), self.restore_head(feats)
