import torch
import torch.nn as nn
import torch.nn.functional as F

#  báic block

class ConvBNSiLU(nn.Module):
    def __init__(self, in_ch, out_ch, kernel=3, stride=1, padding=1, dilation=1):
        super().__init__()
        if dilation > 1:
            padding = dilation
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel, stride=stride,
                      padding=padding, dilation=dilation, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.SiLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class ResidualBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv1 = ConvBNSiLU(channels, channels)
        self.conv2 = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.silu = nn.SiLU(inplace=True)

    def forward(self, x):
        residual = x
        out = self.conv1(x)
        out = self.conv2(out)
        out = out + residual
        return self.silu(out)

#  backbone

class Backbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.stage1 = nn.Sequential(
            ConvBNSiLU(3, 32, stride=2),
            ConvBNSiLU(32, 32),
            *[ResidualBlock(32) for _ in range(1)],
        )
        self.stage2 = nn.Sequential(
            ConvBNSiLU(32, 64, stride=2),
            *[ResidualBlock(64) for _ in range(2)],
        )
        self.stage3 = nn.Sequential(
            ConvBNSiLU(64, 128, stride=2),
            *[ResidualBlock(128) for _ in range(3)],
        )
        self.stage4 = nn.Sequential(
            ConvBNSiLU(128, 256, stride=2),
            *[ResidualBlock(256) for _ in range(4)],
        )
        self.stage5 = nn.Sequential(
            ConvBNSiLU(256, 512, stride=2),
            *[ResidualBlock(512) for _ in range(2)],
        )
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        x  = self.stage1(x)
        x  = self.stage2(x)
        p3 = self.stage3(x)   # 80×80×128
        p4 = self.stage4(p3)  # 40×40×256
        p5 = self.stage5(p4)  # 20×20×512
        return p3, p4, p5

#  fpn


class FPN(nn.Module):
    def __init__(self):
        super().__init__()
        self.lateral_p5 = ConvBNSiLU(512, 256, kernel=1, padding=0)
        self.lateral_p4 = ConvBNSiLU(256, 256, kernel=1, padding=0)
        self.lateral_p3 = ConvBNSiLU(128, 256, kernel=1, padding=0)
        self.out_f5     = ConvBNSiLU(256, 256)
        self.out_f4     = ConvBNSiLU(256, 256)
        self.out_f3     = ConvBNSiLU(256, 256)

    def forward(self, p3, p4, p5):
        f5 = self.lateral_p5(p5)
        f4 = self.lateral_p4(p4) + F.interpolate(f5, size=p4.shape[-2:], mode='nearest')
        f3 = self.lateral_p3(p3) + F.interpolate(f4, size=p3.shape[-2:], mode='nearest')
        return self.out_f3(f3), self.out_f4(f4), self.out_f5(f5)


# conv with dilation


class SnakeAwareModule(nn.Module):
    def __init__(self, channels=256):
        super().__init__()
        mid = channels // 4
        self.d1       = ConvBNSiLU(channels, mid, dilation=1)
        self.d2       = ConvBNSiLU(channels, mid, dilation=2)
        self.d4       = ConvBNSiLU(channels, mid, dilation=4)
        self.identity = ConvBNSiLU(channels, mid, kernel=1, padding=0)
        self.fuse     = ConvBNSiLU(channels, channels, kernel=1, padding=0)

    def forward(self, x):
        out = torch.cat([self.d1(x), self.d2(x), self.d4(x), self.identity(x)], dim=1)
        return self.fuse(out) + x


#  pooling

class ChannelAttention(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()
        mid = max(channels // reduction, 4)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.mlp = nn.Sequential(
            nn.Flatten(),
            nn.Linear(channels, mid),
            nn.ReLU(inplace=True),
            nn.Linear(mid, channels),
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        scale = self.sigmoid(self.mlp(self.avg_pool(x)) + self.mlp(self.max_pool(x)))
        return x * scale.unsqueeze(-1).unsqueeze(-1)


class SpatialAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv    = nn.Conv2d(2, 1, kernel_size=7, padding=3, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg = x.mean(dim=1, keepdim=True)
        mx, _ = x.max(dim=1, keepdim=True)
        return x * self.sigmoid(self.conv(torch.cat([avg, mx], dim=1)))


class CBAM(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.channel = ChannelAttention(channels)
        self.spatial = SpatialAttention()

    def forward(self, x):
        return self.spatial(self.channel(x))


#  aspp


class ASPP(nn.Module):
    def __init__(self, in_ch=256, out_ch=256):
        super().__init__()
        mid = out_ch // 5
        self.d1   = ConvBNSiLU(in_ch, mid, kernel=1, padding=0)
        self.d6   = ConvBNSiLU(in_ch, mid, dilation=6)
        self.d12  = ConvBNSiLU(in_ch, mid, dilation=12)
        self.d18  = ConvBNSiLU(in_ch, mid, dilation=18)
        self.glb  = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_ch, mid, 1, bias=False),
            nn.BatchNorm2d(mid),
            nn.SiLU(inplace=True),
        )
        self.fuse = ConvBNSiLU(mid * 5, out_ch, kernel=1, padding=0)

    def forward(self, x):
        glb = F.interpolate(self.glb(x), size=x.shape[-2:],
                            mode='bilinear', align_corners=False)
        out = torch.cat([self.d1(x), self.d6(x), self.d12(x), self.d18(x), glb], dim=1)
        return self.fuse(out)



#  detect


class DetectionHead(nn.Module):
    def __init__(self, in_ch=256, num_classes=1):
        super().__init__()
        self.shared   = nn.Sequential(ConvBNSiLU(in_ch, 256), ConvBNSiLU(256, 256))
        self.box_det = nn.Conv2d(256, 4,           kernel_size=1)
        self.obj_det = nn.Conv2d(256, 1,           kernel_size=1)
        self.cls_det = nn.Conv2d(256, num_classes, kernel_size=1)

    def forward(self, x):
        feat = self.shared(x)
        return self.box_det(feat), self.obj_det(feat), self.cls_det(feat)


#  model

class SnakeNetDetector(nn.Module):
    def __init__(self, num_classes=1):
        super().__init__()
        self.num_classes = num_classes
        self.backbone = Backbone()
        self.fpn      = FPN()

        self.snake_f3 = SnakeAwareModule(256)
        self.snake_f4 = SnakeAwareModule(256)
        self.snake_f5 = SnakeAwareModule(256)

        self.cbam_f3  = CBAM(256)
        self.cbam_f4  = CBAM(256)
        self.cbam_f5  = CBAM(256)

        self.aspp_f3  = ASPP(256, 256)
        self.aspp_f4  = ASPP(256, 256)
        self.aspp_f5  = ASPP(256, 256)

        self.det_f3  = DetectionHead(256, num_classes)
        self.det_f4  = DetectionHead(256, num_classes)
        self.det_f5  = DetectionHead(256, num_classes)

    def forward(self, x):
        p3, p4, p5 = self.backbone(x)
        f3, f4, f5 = self.fpn(p3, p4, p5)

        f3 = self.aspp_f3(self.cbam_f3(self.snake_f3(f3)))
        f4 = self.aspp_f4(self.cbam_f4(self.snake_f4(f4)))
        f5 = self.aspp_f5(self.cbam_f5(self.snake_f5(f5)))

        return [self.det_f3(f3), self.det_f4(f4), self.det_f5(f5)]