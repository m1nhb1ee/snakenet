import os
import warnings
warnings.filterwarnings("ignore")         
os.environ["OPENCV_LOG_LEVEL"] = "SILENT"  

import cv2
cv2.setLogLevel(0)                         

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from pathlib import Path
from tqdm import tqdm
from torch import amp
from model_structure import SnakeNetDetector


RESUME_FROM  = None
DATA_ROOT    = r"C:\Job\Snake Detector\dataset"
SAVE_DIR     = r"C:\Job\Snake Detector\checkpoints"

NUM_CLASSES  = 2
CLASS_NAMES  = ["snake", "non_snake"]

IMG_SIZE     = 640
BATCH_SIZE   = 8
NUM_EPOCHS   = 100
LR           = 1e-4
WEIGHT_DECAY = 1e-4
SAVE_EVERY   = 10


def save_model(model, path):
    torch.save(model.state_dict(), path)

def load_model(path, device):
    model = SnakeNetDetector(num_classes=NUM_CLASSES).to(device)
    state_dict = torch.load(path, map_location=device, weights_only=True)
    model.load_state_dict(state_dict)
    return model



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
            if np.random.random() < 0.3:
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




class ObjFocalLoss(nn.Module):
    def __init__(self, alpha=0.75, gamma=2.0, neg_weight=0.5):
        super().__init__()
        self.alpha      = alpha       
        self.gamma      = gamma
        self.neg_weight = neg_weight

    def forward(self, pred, target):
        bce        = F.binary_cross_entropy_with_logits(pred, target, reduction='none')
        pt         = torch.exp(-bce)
        alpha_t    = self.alpha * target + (1 - self.alpha) * (1 - target)
        focal_w    = (1 - pt) ** self.gamma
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
    enc_diag2 = (enc_x2 - enc_x1) ** 2 + (enc_y2 - enc_y1) ** 2 + 1e-7
    dist_penalty = center_dist2 / enc_diag2

    v = (4 / (torch.pi ** 2)) * (
        torch.atan(target[:, 2] / (target[:, 3] + 1e-7))
      - torch.atan(pred[:, 2]   / (pred[:, 3]   + 1e-7))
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


def main():
    import torch.backends.cudnn as cudnn
    cudnn.benchmark = True
    print("=" * 55)
    print("      SNAKENET-DETECTOR — LOCAL TRAINING (2 CLASS)")
    print("=" * 55)

    device  = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"

    print(f"\n  Device : {device}")
    if device.type == "cuda":
        print(f"  GPU    : {torch.cuda.get_device_name(0)}")
        print(f"  AMP    : enabled (Mixed Precision FP16)")
    else:
        print("  Không có GPU — AMP disabled")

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
        train_ds,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=4,
        pin_memory=True,
        persistent_workers=True,
        collate_fn=collate_fn,
    )

    valid_loader = DataLoader(
        valid_ds,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=4,
        pin_memory=True,
        persistent_workers=True,
        collate_fn=collate_fn,
    )

    print("\n  Khởi tạo model...")
    model  = SnakeNetDetector(num_classes=NUM_CLASSES).to(device)
    params = sum(p.numel() for p in model.parameters())
    print(f"  Parameters: {params:,}")


    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=NUM_EPOCHS, eta_min=1e-6
    )
    loss_fn = SnakeLoss()

    scaler = amp.GradScaler("cuda", enabled=use_amp)

    Path(SAVE_DIR).mkdir(parents=True, exist_ok=True)
    state_path = os.path.join(SAVE_DIR, "training_state.pt")


    start_epoch   = 1
    best_val_loss = float("inf")

    if RESUME_FROM and os.path.exists(RESUME_FROM):
        print(f"\n  Resume từ: {RESUME_FROM}")
        model = load_model(RESUME_FROM, device)
        model.to(device)
        print(f"  Đã load model weights")

        if os.path.exists(state_path):
            state         = torch.load(state_path, map_location=device, weights_only=True)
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

    remaining = NUM_EPOCHS - start_epoch + 1
    print(f"\n{'=' * 55}")
    print(f"  BẮT ĐẦU TRAIN — còn {remaining} epochs")
    print(f"{'=' * 55}\n")

    for epoch in range(start_epoch, NUM_EPOCHS + 1):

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

            with amp.autocast("cuda", enabled=use_amp):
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

        model.eval()
        val_loss = val_obj = val_box = val_cls = 0.0

        with torch.no_grad():
            for images, targets in valid_loader:
                images = images.to(device)
                with amp.autocast("cuda", enabled=use_amp):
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

        print(f"  Epoch {epoch:03d} │ "
              f"loss={train_loss:.4f}→{val_loss:.4f} │ "
              f"obj={val_obj:.3f} box={val_box:.3f} cls={val_cls:.3f} │ "
              f"lr={optimizer.param_groups[0]['lr']:.2e}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            save_model(model, os.path.join(SAVE_DIR, "best.pt"))
            print(f"  ✓ Best model saved! val={val_loss:.4f}")

        if epoch % SAVE_EVERY == 0:
            ckpt_path = os.path.join(SAVE_DIR, f"epoch_{epoch:03d}.pt")
            save_model(model, ckpt_path)
            torch.save({
                "epoch"         : epoch,
                "best_val_loss" : best_val_loss,
                "optimizer"     : optimizer.state_dict(),
                "scheduler"     : scheduler.state_dict(),
                "scaler"        : scaler.state_dict(),
                "train_loss"    : train_loss,
                "val_loss"      : val_loss,
            }, state_path)
            print(f"  Checkpoint saved: epoch_{epoch:03d}")

    save_model(model, os.path.join(SAVE_DIR, "final.pt"))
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