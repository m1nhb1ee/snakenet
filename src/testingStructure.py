import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import save_file, load_file
from pathlib import Path

DATA_ROOT = r"C:\Job\Snake Detector\dataset"

def print_dataset_summary(data_root):
    for split in ["train", "valid", "test"]:
        img_dir = Path(DATA_ROOT) / split / "images"
        lbl_dir = Path(DATA_ROOT) / split / "labels"

        all_imgs   = [f for f in img_dir.iterdir()
                    if f.suffix.lower() in {".jpg",".jpeg",".png",".bmp"}]
        has_label  = [f for f in all_imgs
                    if (lbl_dir / (f.stem + ".txt")).exists()]
        no_label   = [f for f in all_imgs
                    if not (lbl_dir / (f.stem + ".txt")).exists()]

        print(f"\n{split}:")
        print(f"  Tổng ảnh      : {len(all_imgs)}")
        print(f"  Có label      : {len(has_label)}  ← số này train thấy")
        print(f"  Không có label: {len(no_label)}  ← số này bị bỏ qua!")
        if no_label[:3]:
            print(f"  Ví dụ bị bỏ  : {[f.name for f in no_label[:3]]}")
#  basic block

print(torch.cuda.is_available())
print(torch.cuda.get_device_name(0))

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
        self.conv1 = ConvBNSiLU(channels, channels, kernel=3, padding=1)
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
        out = self.silu(out)          
        return out


class Backbone(nn.Module):

    def __init__(self):
        super().__init__()

        self.stage1 = nn.Sequential(
            ConvBNSiLU(3,  32, stride=2), # 640→320
            ConvBNSiLU(32, 32, stride=1),
            *[ResidualBlock(32) for _ in range(1)],
        )

        self.stage2 = nn.Sequential(
            ConvBNSiLU(32, 64, stride=2),   # 320→160
            *[ResidualBlock(64) for _ in range(2)],
        )

        self.stage3 = nn.Sequential(
            ConvBNSiLU(64, 128, stride=2),  # 160→80
            *[ResidualBlock(128) for _ in range(3)],
        )

        self.stage4 = nn.Sequential(
            ConvBNSiLU(128, 256, stride=2), # 80→40
            *[ResidualBlock(256) for _ in range(4)],
        )

        self.stage5 = nn.Sequential(
            ConvBNSiLU(256, 512, stride=2), # 40→20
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
        x = self.stage1(x)
        x = self.stage2(x)
        p3 = self.stage3(x)  
        p4 = self.stage4(p3) 
        p5 = self.stage5(p4) 
        return p3, p4, p5

# (FPN)

class FPN(nn.Module):
    """
    Input:  P3 (80×80×128), P4 (40×40×256), P5 (20×20×512)
    Output: F3 (80×80×256), F4 (40×40×256), F5 (20×20×256)
    """
    def __init__(self):
        super().__init__()

        self.lateral_p5 = ConvBNSiLU(512, 256, kernel=1, padding=0)
        self.lateral_p4 = ConvBNSiLU(256, 256, kernel=1, padding=0)
        self.lateral_p3 = ConvBNSiLU(128, 256, kernel=1, padding=0)

        self.out_f5 = ConvBNSiLU(256, 256)
        self.out_f4 = ConvBNSiLU(256, 256)
        self.out_f3 = ConvBNSiLU(256, 256)

    def forward(self, p3, p4, p5):
        f5 = self.lateral_p5(p5)                                    

        f4 = self.lateral_p4(p4)
        f4 = f4 + F.interpolate(f5, size=f4.shape[-2:],             
                                mode='nearest')                     
        f3 = self.lateral_p3(p3)
        f3 = f3 + F.interpolate(f4, size=f3.shape[-2:],             
                                mode='nearest')                     

        f5 = self.out_f5(f5)  
        f4 = self.out_f4(f4)   
        f3 = self.out_f3(f3)   

        return f3, f4, f5

#  SNAKE-AWARE FEATURE MODULE

class SnakeAwareModule(nn.Module):
    """
    Input:  256 channels
    Output: 256 channels
    """
    def __init__(self, channels=256):
        super().__init__()

        mid = channels // 4 
        self.d1 = ConvBNSiLU(channels, mid, dilation=1)
        self.d2 = ConvBNSiLU(channels, mid, dilation=2)
        self.d4 = ConvBNSiLU(channels, mid, dilation=4)
        self.identity = ConvBNSiLU(channels, mid, kernel=1, padding=0)
        self.fuse = ConvBNSiLU(channels, channels, kernel=1, padding=0)

    def forward(self, x):
        d1  = self.d1(x)
        d2  = self.d2(x)
        d4  = self.d4(x)
        idn = self.identity(x)

        out = torch.cat([d1, d2, d4, idn], dim=1)  
        out = self.fuse(out)                         
        return out + x                               

# CBAM ATTENTION MODULE

class ChannelAttention(nn.Module):

    def __init__(self, channels, reduction=16):
        super().__init__()
        mid = max(channels // reduction, 4)

        self.avg_pool = nn.AdaptiveAvgPool2d(1)   # 256×H×W → 256×1×1
        self.max_pool = nn.AdaptiveMaxPool2d(1)   # 256×H×W → 256×1×1

        self.mlp = nn.Sequential(
            nn.Flatten(),
            nn.Linear(channels, mid),
            nn.ReLU(inplace=True),
            nn.Linear(mid, channels),
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg = self.mlp(self.avg_pool(x))   
        mx  = self.mlp(self.max_pool(x))   
        scale = self.sigmoid(avg + mx)     
        return x * scale.unsqueeze(-1).unsqueeze(-1)  


class SpatialAttention(nn.Module):

    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size=7, padding=3, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg = x.mean(dim=1, keepdim=True)    
        mx, _ = x.max(dim=1, keepdim=True)   
        spatial = torch.cat([avg, mx], dim=1) 
        mask = self.sigmoid(self.conv(spatial))  
        return x * mask  


class CBAM(nn.Module):
    """
    Convolutional Block Attention Module.
    Channel Attention → Spatial Attention (tuần tự)
    """
    def __init__(self, channels):
        super().__init__()
        self.channel = ChannelAttention(channels)
        self.spatial = SpatialAttention()

    def forward(self, x):
        x = self.channel(x)   # "feature nào quan trọng?"
        x = self.spatial(x)   # "vị trí nào có rắn?"
        return x

#  CONTEXT MODULE


class ASPP(nn.Module):
    def __init__(self, in_ch=256, out_ch=256):
        super().__init__()

        mid = out_ch // 5 

        self.d1  = ConvBNSiLU(in_ch, mid, kernel=1, padding=0)
        self.d6  = ConvBNSiLU(in_ch, mid, dilation=6)
        self.d12 = ConvBNSiLU(in_ch, mid, dilation=12)
        self.d18 = ConvBNSiLU(in_ch, mid, dilation=18)

        # Global context
        self.global_pool = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_ch, mid, 1, bias=False),
            nn.BatchNorm2d(mid),
            nn.SiLU(inplace=True),
        )

        # Tổng hợp tất cả nhánh
        self.fuse = ConvBNSiLU(mid * 5, out_ch, kernel=1, padding=0)

    def forward(self, x):
        d1  = self.d1(x)
        d6  = self.d6(x)
        d12 = self.d12(x)
        d18 = self.d18(x)
        glb = F.interpolate(self.global_pool(x),
                            size=x.shape[-2:], mode='bilinear',
                            align_corners=False)

        out = torch.cat([d1, d6, d12, d18, glb], dim=1)
        return self.fuse(out)

#  DETECTION 

class DetectionHead(nn.Module):
    def __init__(self, in_ch=256, num_classes=15):
        super().__init__()

        self.shared = nn.Sequential(
            ConvBNSiLU(in_ch, 256),
            ConvBNSiLU(256,   256),
        )

        self.box_head = nn.Conv2d(256, 4, kernel_size=1)

        self.obj_head = nn.Conv2d(256, 1, kernel_size=1)

        self.cls_head = nn.Conv2d(256, num_classes, kernel_size=1)

    def forward(self, x):
        feat = self.shared(x)
        box  = self.box_head(feat)   # (B, 4, H, W)
        obj  = self.obj_head(feat)   # (B, 1, H, W)
        cls  = self.cls_head(feat)   # (B, C, H, W)
        return box, obj, cls


#  MODULE

class SnakeNetDetector(nn.Module):
    """
    Pipeline:
      Input (640×640×3)
        → Backbone (P3, P4, P5)
        → FPN (F3, F4, F5)
        → SnakeAwareModule (×3 scales)
        → CBAM Attention (×3 scales)
        → ASPP Context (×3 scales)
        → DetectionHead (×3 scales)
        → Output: [(box, obj, cls) × 3 scales]

    3 scales output:
      F3: 80×80  — detect rắn nhỏ, chi tiết
      F4: 40×40  — detect rắn trung bình
      F5: 20×20  — detect rắn lớn
    """

    def __init__(self, num_classes: int = 15):
        super().__init__()

        self.num_classes = num_classes

        # ── Backbone ───────────────────────────────────────────────
        self.backbone = Backbone()

        # ── FPN ────────────────────────────────────────────────────
        self.fpn = FPN()

        # ── Snake-Aware Module (1 per scale) ───────────────────────
        self.snake_f3 = SnakeAwareModule(256)
        self.snake_f4 = SnakeAwareModule(256)
        self.snake_f5 = SnakeAwareModule(256)

        # ── CBAM Attention (1 per scale) ───────────────────────────
        self.cbam_f3 = CBAM(256)
        self.cbam_f4 = CBAM(256)
        self.cbam_f5 = CBAM(256)

        # ── ASPP Context (1 per scale) ─────────────────────────────
        self.aspp_f3 = ASPP(256, 256)
        self.aspp_f4 = ASPP(256, 256)
        self.aspp_f5 = ASPP(256, 256)

        # ── Detection Heads (1 per scale) ──────────────────────────
        self.head_f3 = DetectionHead(256, num_classes)
        self.head_f4 = DetectionHead(256, num_classes)
        self.head_f5 = DetectionHead(256, num_classes)

    def forward(self, x):
        """
        Args:
            x: tensor ảnh (B, 3, 640, 640)

        Returns:
            list of (box, obj, cls) cho mỗi scale:
              box: (B, 4, H, W)  — x, y, w, h
              obj: (B, 1, H, W)  — objectness score
              cls: (B, C, H, W)  — class scores
        """

        # 1. Backbone — trích xuất features
        p3, p4, p5 = self.backbone(x)

        # 2. FPN — multi-scale fusion
        f3, f4, f5 = self.fpn(p3, p4, p5)

        # 3. Snake-Aware + Attention + Context cho mỗi scale
        # Scale F3: 80×80 (rắn nhỏ)
        f3 = self.snake_f3(f3)
        f3 = self.cbam_f3(f3)
        f3 = self.aspp_f3(f3)

        # Scale F4: 40×40 (rắn trung bình)
        f4 = self.snake_f4(f4)
        f4 = self.cbam_f4(f4)
        f4 = self.aspp_f4(f4)

        # Scale F5: 20×20 (rắn lớn)
        f5 = self.snake_f5(f5)
        f5 = self.cbam_f5(f5)
        f5 = self.aspp_f5(f5)

        # 4. Detection heads
        out_f3 = self.head_f3(f3)   # detect rắn nhỏ
        out_f4 = self.head_f4(f4)   # detect rắn trung bình
        out_f5 = self.head_f5(f5)   # detect rắn lớn

        return [out_f3, out_f4, out_f5]

    # ── Tiện ích ────────────────────────────────────────────────────

    def save(self, path: str):
        """Lưu model ra file .safetensors"""
        save_file(self.state_dict(), path)
        print(f"✅ Đã lưu: {path}")

    @classmethod
    def load(cls, path: str, num_classes: int = 15, device: str = "cpu"):
        """Load model từ file .safetensors"""
        model = cls(num_classes=num_classes)
        model.load_state_dict(load_file(path, device=device))
        model.eval()
        print(f"✅ Đã load: {path}")
        return model

    def summary(self):
        """In tóm tắt kiến trúc."""
        total     = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)

        print("=" * 60)
        print("           SNAKENET-DETECTOR SUMMARY")
        print("=" * 60)
        print(f"  Input          : (B, 3, 640, 640)")
        print(f"  Num classes    : {self.num_classes}")
        print(f"  Total params   : {total:,}")
        print(f"  Trainable      : {trainable:,}")
        print(f"  Non-trainable  : {total - trainable:,}")
        print("-" * 60)
        print("  Modules:")
        print(f"    Backbone     : CSPResNet (5 stages)")
        print(f"    FPN          : 3 scales (80, 40, 20)")
        print(f"    SnakeAware   : Dilated Conv (d=1,2,4) × 3")
        print(f"    Attention    : CBAM (Channel + Spatial) × 3")
        print(f"    Context      : ASPP (d=1,6,12,18) × 3")
        print(f"    Heads        : Anchor-free × 3 scales")
        print("-" * 60)
        print("  Output (per scale):")
        print(f"    F3 80×80   : box(4) + obj(1) + cls({self.num_classes})")
        print(f"    F4 40×40   : box(4) + obj(1) + cls({self.num_classes})")
        print(f"    F5 20×20   : box(4) + obj(1) + cls({self.num_classes})")
        print("=" * 60)


# ═══════════════════════════════════════════════════════════════════
#  9. LOSS FUNCTION
#     CIoU + Focal + Objectness
# ═══════════════════════════════════════════════════════════════════

class SnakeNetLoss(nn.Module):
    """
    Total Loss = CIoU Loss + Focal Loss + Objectness Loss

    CIoU Loss:
      Tốt hơn IoU thông thường vì xét cả:
      - Overlap (IoU)
      - Distance giữa 2 tâm box
      - Aspect ratio

    Focal Loss:
      Giải quyết class imbalance:
      - Background rất nhiều → dễ học → down-weight
      - Snake rất ít → khó học → up-weight

    Objectness Loss:
      BCE Loss — "có vật thể ở đây không?"
    """

    def __init__(self, alpha=0.25, gamma=2.0,
                 w_box=1.0, w_obj=1.0, w_cls=0.5):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.w_box = w_box   # trọng số box loss
        self.w_obj = w_obj   # trọng số objectness loss
        self.w_cls = w_cls   # trọng số class loss
        self.bce = nn.BCEWithLogitsLoss()

    def ciou_loss(self, pred_box, target_box):
        """CIoU loss cho bounding box regression."""
        # pred_box, target_box: (N, 4) — (x, y, w, h)
        pw, ph = pred_box[:, 2].clamp(0), pred_box[:, 3].clamp(0)
        tw, th = target_box[:, 2],        target_box[:, 3]

        inter_w = torch.min(pw, tw)
        inter_h = torch.min(ph, th)
        inter   = inter_w * inter_h

        union = pw * ph + tw * th - inter + 1e-6
        iou   = inter / union

        # Distance giữa 2 tâm
        cx_diff = pred_box[:, 0] - target_box[:, 0]
        cy_diff = pred_box[:, 1] - target_box[:, 1]
        dist    = cx_diff ** 2 + cy_diff ** 2

        # Diagonal của enclosing box
        enclose_w = torch.max(pw, tw)
        enclose_h = torch.max(ph, th)
        c2        = enclose_w ** 2 + enclose_h ** 2 + 1e-6

        # Aspect ratio consistency
        v   = (4 / (torch.pi ** 2)) * (torch.atan(tw / (th + 1e-6))
                                       - torch.atan(pw / (ph + 1e-6))) ** 2
        alpha_v = v / (1 - iou + v + 1e-6)

        ciou = iou - dist / c2 - alpha_v * v
        return (1 - ciou).mean()

    def focal_loss(self, pred, target):
        """Focal Loss — xử lý class imbalance."""
        bce   = F.binary_cross_entropy_with_logits(pred, target, reduction='none')
        pt    = torch.exp(-bce)
        focal = self.alpha * (1 - pt) ** self.gamma * bce
        return focal.mean()

    def forward(self, predictions, targets):
        """
        Args:
            predictions: list of (box, obj, cls) từ 3 scales
            targets:     dict chứa ground truth boxes và labels
        Returns:
            total_loss, dict breakdown
        """
        total_box = torch.tensor(0.0)
        total_obj = torch.tensor(0.0)
        total_cls = torch.tensor(0.0)

        # Tính loss cho từng scale (simplified)
        for box, obj, cls in predictions:
            total_obj = total_obj + self.bce(
                obj, torch.zeros_like(obj)   # placeholder
            )

        total_loss = (self.w_box * total_box
                    + self.w_obj * total_obj
                    + self.w_cls * total_cls)

        return total_loss, {
            "box": total_box.item(),
            "obj": total_obj.item(),
            "cls": total_cls.item(),
        }


# ═══════════════════════════════════════════════════════════════════
#  10. CHẠY THỬ
# ═══════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}\n")

    # Tạo model
    model = SnakeNetDetector(num_classes=15).to(device)
    model.summary()

    # Test forward pass
    dummy = torch.randn(2, 3, 640, 640).to(device)  # batch=2
    outputs = model(dummy)

    print("\nTest forward pass:")
    print(f"  Input:  {dummy.shape}")
    for i, (box, obj, cls) in enumerate(outputs):
        scale = ["80×80", "40×40", "20×20"][i]
        print(f"  Scale {scale}: box={tuple(box.shape)}, "
              f"obj={tuple(obj.shape)}, cls={tuple(cls.shape)}")
    print("\n✅ Kiến trúc hoạt động bình thường!")
    print_dataset_summary(DATA_ROOT)
    # Lưu model
    model.save("snakenet_detector.safetensors")