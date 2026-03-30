import os
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from pathlib import Path
from tqdm import tqdm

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
        out = self.conv1(x)
        out = self.conv2(out)
        return self.silu(out + x)


class Backbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.stage1 = nn.Sequential(
            ConvBNSiLU(3, 32, stride=2), ConvBNSiLU(32, 32),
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
                nn.init.ones_(m.weight); nn.init.zeros_(m.bias)

    def forward(self, x):
        x  = self.stage1(x)
        x  = self.stage2(x)
        p3 = self.stage3(x)
        p4 = self.stage4(p3)
        p5 = self.stage5(p4)
        return p3, p4, p5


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


class ChannelAttention(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()
        mid = max(channels // reduction, 4)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.mlp = nn.Sequential(
            nn.Flatten(), nn.Linear(channels, mid),
            nn.ReLU(inplace=True), nn.Linear(mid, channels),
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


class ASPP(nn.Module):
    def __init__(self, in_ch=256, out_ch=256):
        super().__init__()
        mid = out_ch // 5
        self.d1  = ConvBNSiLU(in_ch, mid, kernel=1, padding=0)
        self.d6  = ConvBNSiLU(in_ch, mid, dilation=6)
        self.d12 = ConvBNSiLU(in_ch, mid, dilation=12)
        self.d18 = ConvBNSiLU(in_ch, mid, dilation=18)
        self.glb = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_ch, mid, 1, bias=False),
            nn.BatchNorm2d(mid), nn.SiLU(inplace=True),
        )
        self.fuse = ConvBNSiLU(mid * 5, out_ch, kernel=1, padding=0)

    def forward(self, x):
        glb = F.interpolate(self.glb(x), size=x.shape[-2:], mode='bilinear', align_corners=False)
        return self.fuse(torch.cat([self.d1(x), self.d6(x), self.d12(x), self.d18(x), glb], dim=1))


class DetectionHead(nn.Module):
    def __init__(self, in_ch=256, num_classes=1):
        super().__init__()
        self.shared  = nn.Sequential(ConvBNSiLU(in_ch, 256), ConvBNSiLU(256, 256))
        self.box_det = nn.Conv2d(256, 4,           kernel_size=1)
        self.obj_det = nn.Conv2d(256, 1,           kernel_size=1)
        self.cls_det = nn.Conv2d(256, num_classes, kernel_size=1)

    def forward(self, x):
        feat = self.shared(x)
        return self.box_det(feat), self.obj_det(feat), self.cls_det(feat)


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
        self.det_f3   = DetectionHead(256, num_classes)
        self.det_f4   = DetectionHead(256, num_classes)
        self.det_f5   = DetectionHead(256, num_classes)

    def forward(self, x):
        p3, p4, p5 = self.backbone(x)
        f3, f4, f5 = self.fpn(p3, p4, p5)
        f3 = self.aspp_f3(self.cbam_f3(self.snake_f3(f3)))
        f4 = self.aspp_f4(self.cbam_f4(self.snake_f4(f4)))
        f5 = self.aspp_f5(self.cbam_f5(self.snake_f5(f5)))
        return [self.det_f3(f3), self.det_f4(f4), self.det_f5(f5)]


# ── HELPER ────────────────────────────────────────────────
def save_model(model, path):
    m = model.module if isinstance(model, nn.DataParallel) else model
    torch.save(m.state_dict(), path)

def load_model(path, device):
    model = SnakeNetDetector(num_classes=NUM_CLASSES).to(device)
    model.load_state_dict(torch.load(path, map_location=device, weights_only=False))
    return model

ON_KAGGLE = os.path.exists("/kaggle/working")

# ── CONFIG ────────────────────────────────────────────────
if ON_KAGGLE:
    DATA_ROOT   = "/kaggle/input/datasets/minhngtrb1e/snake-detection/dataset"
    SAVE_DIR    = "/kaggle/working/checkpoints"
    RESUME_FROM = None
else:
    DATA_ROOT   = r"C:\Job\Snake Detector\dataset"
    SAVE_DIR    = r"C:\Job\Snake Detector\checkpoints"
    RESUME_FROM = None

NUM_CLASSES  = 2
CLASS_NAMES  = ["snake", "non_snake"]

IMG_SIZE     = 640
BATCH_SIZE   = 16
NUM_EPOCHS   = 100
LR           = 1e-4
WEIGHT_DECAY = 1e-4
SAVE_EVERY   = 10


# ── DATASET ───────────────────────────────────────────────

class SnakeDataset(Dataset):
    def __init__(self, data_dir, img_size=640, augment=False):
        self.img_size = img_size
        self.augment  = augment

        img_dir   = Path(data_dir) / "images"
        label_dir = Path(data_dir) / "labels"

        self.samples = []
        for img_path in sorted(img_dir.iterdir()):
            if img_path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp"}:
                continue
            label_path = label_dir / (img_path.stem + ".txt")
            if label_path.exists():
                self.samples.append((img_path, label_path))

        self.normalize = transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std =[0.229, 0.224, 0.225]
        )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label_path = self.samples[idx]

        img = cv2.imread(str(img_path))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (self.img_size, self.img_size))

        if self.augment:
            if np.random.random() < 0.5:
                img = cv2.flip(img, 1)
            if np.random.random() < 0.5:
                alpha = np.random.uniform(0.7, 1.3)
                beta  = np.random.randint(-30, 30)
                img   = np.clip(alpha * img + beta, 0, 255).astype(np.uint8)
            if np.random.random() < 0.3:
                k   = np.random.choice([3, 5])
                img = cv2.GaussianBlur(img, (k, k), 0)

        img_tensor = torch.from_numpy(img).permute(2, 0, 1).float() / 255.0
        img_tensor = self.normalize(img_tensor)

        boxes, labels = [], []
        with open(label_path) as f:
            for line in f.read().strip().splitlines():
                parts = line.split()
                if len(parts) < 5:
                    continue
                class_id = int(parts[0])
                box      = list(map(float, parts[1:5]))
                labels.append(class_id)
                boxes.append(box)

        if boxes:
            boxes_t  = torch.tensor(boxes,  dtype=torch.float32)
            labels_t = torch.tensor(labels, dtype=torch.long)
        else:
            boxes_t  = torch.zeros((0, 4), dtype=torch.float32)
            labels_t = torch.zeros((0,),   dtype=torch.long)

        return img_tensor, {"boxes": boxes_t, "labels": labels_t}


def collate_fn(batch):
    images  = torch.stack([b[0] for b in batch])
    targets = [b[1] for b in batch]
    return images, targets


# ── LOSS ──────────────────────────────────────────────────

class ObjFocalLoss(nn.Module):
    def __init__(self, alpha=0.75, gamma=2.0, neg_weight=0.5):
        super().__init__()
        self.alpha      = alpha
        self.gamma      = gamma
        self.neg_weight = neg_weight

    def forward(self, pred, target):
        bce     = F.binary_cross_entropy_with_logits(pred, target, reduction='none')
        pt      = torch.exp(-bce)
        alpha_t = self.alpha * target + (1 - self.alpha) * (1 - target)
        focal_w = (1 - pt) ** self.gamma
        focal_loss = alpha_t * focal_w * bce

        pos_mask = target == 1
        neg_mask = target == 0
        n_pos    = pos_mask.sum().clamp(min=1)

        pos_loss = focal_loss[pos_mask].sum() / n_pos
        neg_loss = focal_loss[neg_mask].mean()

        return pos_loss + self.neg_weight * neg_loss


def ciou_loss(pred, target):
    def to_xyxy(box):
        x1 = box[:, 0] - box[:, 2] / 2
        y1 = box[:, 1] - box[:, 3] / 2
        x2 = box[:, 0] + box[:, 2] / 2
        y2 = box[:, 1] + box[:, 3] / 2
        return torch.stack([x1, y1, x2, y2], dim=1)

    pb = to_xyxy(pred)
    tb = to_xyxy(target)

    inter_x1 = torch.max(pb[:, 0], tb[:, 0])
    inter_y1 = torch.max(pb[:, 1], tb[:, 1])
    inter_x2 = torch.min(pb[:, 2], tb[:, 2])
    inter_y2 = torch.min(pb[:, 3], tb[:, 3])

    inter   = (inter_x2 - inter_x1).clamp(0) * (inter_y2 - inter_y1).clamp(0)
    area_p  = (pb[:, 2] - pb[:, 0]) * (pb[:, 3] - pb[:, 1])
    area_t  = (tb[:, 2] - tb[:, 0]) * (tb[:, 3] - tb[:, 1])
    iou     = inter / (area_p + area_t - inter + 1e-7)

    center_dist2 = ((pred[:, 0] - target[:, 0]) ** 2
                  + (pred[:, 1] - target[:, 1]) ** 2)
    enc_x1    = torch.min(pb[:, 0], tb[:, 0])
    enc_y1    = torch.min(pb[:, 1], tb[:, 1])
    enc_x2    = torch.max(pb[:, 2], tb[:, 2])
    enc_y2    = torch.max(pb[:, 3], tb[:, 3])
    enc_diag2 = ((enc_x2 - enc_x1) ** 2
               + (enc_y2 - enc_y1) ** 2 + 1e-7)
    dist_penalty = center_dist2 / enc_diag2

    v = (4 / (torch.pi ** 2)) * (
        torch.atan(target[:, 2].clamp(min=1e-4) / target[:, 3].clamp(min=1e-4))
        - torch.atan(pred[:, 2].clamp(min=1e-4)   / pred[:, 3].clamp(min=1e-4))
    ) ** 2
    with torch.no_grad():
        alpha_v = v / (1 - iou + v + 1e-7)

    ciou = iou - dist_penalty - alpha_v * v
    return (1 - ciou).mean()


class SnakeLoss(nn.Module):
    def __init__(self, w_obj=1.0, w_box=0.5, w_cls=0.5):
        super().__init__()
        self.w_obj    = w_obj
        self.w_box    = w_box
        self.w_cls    = w_cls
        self.obj_loss = ObjFocalLoss(alpha=0.75, gamma=2.0, neg_weight=0.5)
        self.ce       = nn.CrossEntropyLoss()

    def forward(self, predictions, targets):
        device   = predictions[0][0].device
        obj_loss = torch.tensor(0.0, device=device)
        box_loss = torch.tensor(0.0, device=device)
        cls_loss = torch.tensor(0.0, device=device)

        for box_pred, obj_pred, cls_pred in predictions:
            B, _, H, W = obj_pred.shape

            obj_target = torch.zeros_like(obj_pred)
            box_target = torch.zeros_like(box_pred)
            cls_target = torch.full((B, H, W), -1, dtype=torch.long, device=device)

            for b in range(B):
                if len(targets[b]["boxes"]) == 0:
                    continue
                for box, label in zip(targets[b]["boxes"], targets[b]["labels"]):
                    x_c, y_c, bw, bh = box
                    class_id = label.item()
                    gx = min(int(x_c * W), W - 1)
                    gy = min(int(y_c * H), H - 1)
                    obj_target[b, 0, gy, gx] = 1.0
                    cls_target[b,    gy, gx] = class_id
                    if class_id == 0:
                        box_target[b, 0, gy, gx] = x_c
                        box_target[b, 1, gy, gx] = y_c
                        box_target[b, 2, gy, gx] = bw
                        box_target[b, 3, gy, gx] = bh

            ol = self.obj_loss(obj_pred, obj_target)

            snake_mask = (cls_target == 0)
            if snake_mask.sum() > 0:
                pred_boxes = box_pred.permute(0,2,3,1)[snake_mask]
                tgt_boxes  = box_target.permute(0,2,3,1)[snake_mask]
                bl = ciou_loss(pred_boxes, tgt_boxes)
            else:
                bl = torch.tensor(0.0, device=device)

            cls_pred_flat = cls_pred.permute(0,2,3,1).reshape(-1, cls_pred.shape[1])
            cls_tgt_flat  = cls_target.reshape(-1)
            valid         = cls_tgt_flat >= 0
            if valid.sum() > 0:
                cl = self.ce(cls_pred_flat[valid], cls_tgt_flat[valid])
            else:
                cl = torch.tensor(0.0, device=device)

            obj_loss = obj_loss + ol
            box_loss = box_loss + bl
            cls_loss = cls_loss + cl

        n = len(predictions)
        total_loss = (self.w_obj * obj_loss / n
                    + self.w_box * box_loss / n
                    + self.w_cls * cls_loss / n)

        return total_loss, {
            "obj": obj_loss.item() / n,
            "box": box_loss.item() / n,
            "cls": cls_loss.item() / n,
        }


# ── TRAINING LOOP ─────────────────────────────────────────

def main():
    import torch.backends.cudnn as cudnn
    cudnn.benchmark = True

    print("=" * 55)
    env_label = "KAGGLE" if ON_KAGGLE else "LOCAL"
    print(f"      SNAKENET-DETECTOR — {env_label} TRAINING (2 CLASS)")
    print("=" * 55)
    print(f"\n  ENV       : {env_label}")
    print(f"  DATA_ROOT : {DATA_ROOT}")
    print(f"  SAVE_DIR  : {SAVE_DIR}")

    # ── Device ────────────────────────────────────────────
    device   = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n_gpu    = torch.cuda.device_count() if device.type == "cuda" else 0
    use_amp  = device.type == "cuda"
    use_ddp  = n_gpu > 1  

    print(f"\n  Device : {device}")
    if device.type == "cuda":
        print(f"  GPU    : {n_gpu}x — {torch.cuda.get_device_name(0)}")
        if use_ddp:
            print(f"  Multi-GPU : DataParallel ({n_gpu} GPUs)")
            # Tăng batch size theo số GPU
            global BATCH_SIZE
            BATCH_SIZE = BATCH_SIZE * n_gpu
            print(f"  Batch size tự động tăng: {BATCH_SIZE // n_gpu} × {n_gpu} = {BATCH_SIZE}")
    else:
        print("  Không có GPU!")

    # ── Dataset ───────────────────────────────────────────
    print("\n  Đang load dataset...")

    train_ds = SnakeDataset(
        os.path.join(DATA_ROOT, "train"),
        img_size=IMG_SIZE, augment=True
    )
    valid_ds = SnakeDataset(
        os.path.join(DATA_ROOT, "valid"),
        img_size=IMG_SIZE, augment=False
    )

    print(f"  Train : {len(train_ds)} ảnh")
    print(f"  Valid : {len(valid_ds)} ảnh")

    n_snake, n_non = 0, 0
    for _, target in train_ds:
        for lbl in target["labels"]:
            if lbl.item() == 0: n_snake += 1
            else:               n_non   += 1
    print(f"  Train  →  snake: {n_snake} | non_snake: {n_non}")

    if len(train_ds) == 0:
        print(f"\n  Không tìm thấy ảnh! Kiểm tra lại DATA_ROOT: {DATA_ROOT}")
        return

    train_loader = DataLoader(
        train_ds, batch_size=BATCH_SIZE, shuffle=True,
        num_workers=2 if ON_KAGGLE else 4,
        pin_memory=True,
        persistent_workers=True,
        collate_fn=collate_fn,
    )
    valid_loader = DataLoader(
        valid_ds, batch_size=BATCH_SIZE, shuffle=False,
        num_workers=2 if ON_KAGGLE else 4,
        pin_memory=True,
        persistent_workers=True,
        collate_fn=collate_fn,
    )

    # ── Model ─────────────────────────────────────────────
    print("\n  Khởi tạo model...")
    model = SnakeNetDetector(num_classes=NUM_CLASSES).to(device)

    # Wrap DataParallel nếu có nhiều GPU
    if use_ddp:
        model = nn.DataParallel(model)
        print(f"  DataParallel enabled trên {n_gpu} GPUs")

    params = sum(p.numel() for p in model.parameters())
    print(f"  Parameters: {params:,}")

    # ── Optimizer + Scheduler ─────────────────────────────
    # Scale LR theo số GPU (linear scaling rule)
    effective_lr = LR * n_gpu if use_ddp else LR
    print(f"  LR: {LR} × {n_gpu} GPU = {effective_lr}" if use_ddp else f"  LR: {LR}")

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=effective_lr, weight_decay=WEIGHT_DECAY
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=NUM_EPOCHS, eta_min=1e-6
    )
    loss_fn = SnakeLoss()

    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    # ── Checkpoint folder ─────────────────────────────────
    Path(SAVE_DIR).mkdir(parents=True, exist_ok=True)
    state_path = os.path.join(SAVE_DIR, "training_state.pt")

    # ── Resume ────────────────────────────────────────────
    start_epoch   = 1
    best_val_loss = float("inf")

    if RESUME_FROM and os.path.exists(RESUME_FROM):
        print(f"\n  Resume từ: {RESUME_FROM}")
        model_loaded = load_model(RESUME_FROM, device)
        if use_ddp:
            model = nn.DataParallel(model_loaded)
        else:
            model = model_loaded
        model.to(device)
        print(f"  Đã load model weights")

        if os.path.exists(state_path):
            state = torch.load(state_path, map_location=device)
            optimizer.load_state_dict(state["optimizer"])
            scheduler.load_state_dict(state["scheduler"])
            start_epoch   = state["epoch"] + 1
            best_val_loss = state["best_val_loss"]
            if "scaler" in state:
                scaler.load_state_dict(state["scaler"])
            print(f"  Tiếp tục từ epoch {start_epoch}/{NUM_EPOCHS}")
            print(f"  Best val loss trước đó: {best_val_loss:.4f}")
        else:
            fname = Path(RESUME_FROM).stem
            if fname.startswith("epoch_"):
                try:
                    start_epoch = int(fname.split("_")[1]) + 1
                except:
                    start_epoch = 1
            print(f"  Không có training_state.pt — optimizer reset")
    else:
        print(f"\n  Train từ đầu (epoch 1)")

    if start_epoch > NUM_EPOCHS:
        print(f"\n  Đã train đủ {NUM_EPOCHS} epochs!")
        return

    # ── Training Loop ─────────────────────────────────────
    remaining = NUM_EPOCHS - start_epoch + 1
    print(f"\n{'=' * 55}")
    print(f"  BẮT ĐẦU TRAIN — còn {remaining} epochs")
    print(f"{'=' * 55}\n")

    for epoch in range(start_epoch, NUM_EPOCHS + 1):

        # ── Train ─────────────────────────────────────────
        model.train()
        train_loss = 0.0
        train_obj = train_box = train_cls = 0.0

        pbar = tqdm(
            train_loader,
            desc=f"Epoch {epoch:03d}/{NUM_EPOCHS} [Train]",
            ncols=90
        )
        for images, targets in pbar:
            images = images.to(device)

            with torch.amp.autocast("cuda", enabled=use_amp):
                preds        = model(images)
                loss, detail = loss_fn(preds, targets)

            optimizer.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            scaler.step(optimizer)
            scaler.update()

            train_loss += loss.item()
            train_obj  += detail["obj"]
            train_box  += detail["box"]
            train_cls  += detail["cls"]
            pbar.set_postfix(
                loss=f"{loss.item():.4f}",
                cls=f"{detail['cls']:.4f}"
            )

        n_batch    = len(train_loader)
        train_loss /= n_batch
        train_obj  /= n_batch
        train_box  /= n_batch
        train_cls  /= n_batch
        scheduler.step()

        # ── Validate ──────────────────────────────────────
        model.eval()
        val_loss = val_obj = val_box = val_cls = 0.0

        with torch.no_grad():
            for images, targets in valid_loader:
                images = images.to(device)
                with torch.amp.autocast("cuda", enabled=use_amp):
                    preds        = model(images)
                    loss, detail = loss_fn(preds, targets)
                val_loss += loss.item()
                val_obj  += detail["obj"]
                val_box  += detail["box"]
                val_cls  += detail["cls"]

        n_val     = len(valid_loader)
        val_loss /= n_val
        val_obj  /= n_val
        val_box  /= n_val
        val_cls  /= n_val

        # ── Log ───────────────────────────────────────────
        print(f"  Epoch {epoch:03d} │ "
              f"loss={train_loss:.4f}→{val_loss:.4f} │ "
              f"obj={val_obj:.3f} box={val_box:.3f} cls={val_cls:.3f} │ "
              f"lr={optimizer.param_groups[0]['lr']:.2e}")

        # ── Lưu best ──────────────────────────────────────
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            save_model(model, os.path.join(SAVE_DIR, "best.pt"))
            import shutil
            shutil.copy(os.path.join(SAVE_DIR, "best.pt"), "/kaggle/working/best.pt")
            print(f"  ✓ Best model saved! val={val_loss:.4f}")

        # ── Lưu checkpoint định kỳ ────────────────────────
        if epoch % SAVE_EVERY == 0:
            ckpt_path = os.path.join(SAVE_DIR, f"epoch_{epoch:03d}.pt")
            save_model(model, ckpt_path)
            torch.save({
                "epoch"         : epoch,
                "best_val_loss" : best_val_loss,
                "optimizer"     : optimizer.state_dict(),
                "scheduler"     : scheduler.state_dict(),
                "train_loss"    : train_loss,
                "val_loss"      : val_loss,
                "scaler"        : scaler.state_dict(),
            }, state_path)
            print(f"  Checkpoint saved: epoch_{epoch:03d}")

    # ── Final ─────────────────────────────────────────────
    save_model(model, os.path.join(SAVE_DIR, "final.pt"))
    import shutil
    shutil.copy(os.path.join(SAVE_DIR, "final.pt"), "/kaggle/working/final.pt")
    shutil.copy(state_path, "/kaggle/working/training_state.pt")
    torch.save({
        "epoch"         : NUM_EPOCHS,
        "best_val_loss" : best_val_loss,
        "optimizer"     : optimizer.state_dict(),
        "scheduler"     : scheduler.state_dict(),
        "scaler"        : scaler.state_dict(),
    }, state_path)

    print(f"\n{'=' * 55}")
    print(f"  Best val loss : {best_val_loss:.4f}")
    print(f"  Saved tại     : {SAVE_DIR}")
    print(f"{'=' * 55}")


if __name__ == "__main__":
    main()