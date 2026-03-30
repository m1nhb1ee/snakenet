import os
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from pathlib import Path
from torchvision import transforms
from torchvision.ops import nms
from tqdm import tqdm
from collections import defaultdict
from model_structure import SnakeNetDetector


TEST_DIR      = r"C:\Job\Snake Detector\dataset\test"
MODEL_PATH    = r"C:\Job\Snake Detector\checkpoints\best.pt"
OUTPUT_DIR    = r"C:\Job\Snake Detector\results"

NUM_CLASSES   = 2
CLASS_NAMES   = ["snake", "non_snake"]
IMG_SIZE      = 640


OBJ_THRESHOLD = 0.7
IOU_THRESHOLD = 0.01
IOU_MATCH     = 0.1

MAP_RECALL_STEPS = 101

K_NEIGHBORS = 3



def load_model(model_path: str, device: torch.device, num_classes: int) -> nn.Module:
    path = Path(model_path)
    ext  = path.suffix.lower()
    model = SnakeNetDetector(num_classes=num_classes).to(device)

    if ext == ".safetensors":
        try:
            from safetensors.torch import load_file
        except ImportError:
            raise ImportError("Cài safetensors: pip install safetensors")
        state_dict = load_file(model_path, device=str(device))
        model.load_state_dict(state_dict, strict=True)
        print("  → Loaded via safetensors")

    elif ext in (".pt", ".pth"):
        import model_structure as _ms
        import sys
        for _attr in dir(_ms):
            if not _attr.startswith("_"):
                sys.modules["__main__"].__dict__.setdefault(_attr, getattr(_ms, _attr))

        ckpt = torch.load(model_path, map_location=device, weights_only=False)

        if isinstance(ckpt, nn.Module):
            model = ckpt.to(device)
            print("  → Loaded full model object (.pt)")
        elif isinstance(ckpt, dict) and not _is_training_ckpt(ckpt):
            model.load_state_dict(ckpt, strict=True)
            print("  → Loaded state_dict (.pt)")
        else:
            sd = (ckpt.get("model_state_dict")
                  or ckpt.get("model")
                  or ckpt.get("state_dict")
                  or ckpt)
            if isinstance(sd, nn.Module):
                model = sd.to(device)
            else:
                model.load_state_dict(sd, strict=True)
            print(f"Loaded training checkpoint (.pt), keys: {list(ckpt.keys())[:6]}")
    else:
        raise ValueError(f"Định dạng không hỗ trợ: '{ext}'")

    model.eval()
    return model


def _is_training_ckpt(d: dict) -> bool:
    training_keys = {"epoch", "optimizer", "optimizer_state_dict",
                     "model_state_dict", "model", "state_dict", "loss"}
    return bool(training_keys & d.keys())


def postprocess(predictions, obj_thresh=0.5, iou_thresh=0.45, img_size=640, k=3):
    boxes_per_cls  = defaultdict(list)
    scores_per_cls = defaultdict(list)
    snake_patches  = []

    for box_pred, obj_pred, cls_pred in predictions:
        _, _, H, W = obj_pred.shape
        half = k // 2
        
        obj_score = torch.sigmoid(obj_pred[0, 0])
        cls_prob  = torch.softmax(cls_pred[0], dim=0)

        obj_flat  = obj_score.flatten().argmax().item()
        oy, ox    = obj_flat // W, obj_flat % W
        r0, r1    = max(0, oy - half), min(H, oy + half + 1)
        c0, c1    = max(0, ox - half), min(W, ox + half + 1)

        neighbor_mean = cls_prob[0, r0:r1, c0:c1].mean()
        if cls_prob[0, oy, ox] < neighbor_mean:
            cls_prob[0, oy, ox] = neighbor_mean

        conf_snake_map = obj_score * cls_prob[0]

        snake_patch = conf_snake_map[r0:r1, c0:c1]
        snake_patches.append(snake_patch.mean().item())
        # snake_patch_last = snake_patch
        # cls_predict = cls_pred[0, :, r0:r1, c0:c1]

        max_cls_score, max_cls_id = cls_prob.max(dim=0)
        confidence = obj_score * max_cls_score

        mask = confidence > obj_thresh
        if mask.sum() == 0:
            continue

        scores_at = confidence[mask]
        cls_id_at = max_cls_id[mask]
        raw_boxes = box_pred[0][:, mask].T

        cx = raw_boxes[:, 0] * img_size
        cy = raw_boxes[:, 1] * img_size
        bw = raw_boxes[:, 2] * img_size
        bh = raw_boxes[:, 3] * img_size
        x1 = cx - bw / 2;  y1 = cy - bh / 2
        x2 = cx + bw / 2;  y2 = cy + bh / 2
        decoded = torch.stack([x1, y1, x2, y2], dim=1)

        for c in range(2):
            c_mask = cls_id_at == c
            if c_mask.sum() == 0:
                continue
            boxes_per_cls[c].append(decoded[c_mask])
            scores_per_cls[c].append(scores_at[c_mask])

    results = []
    for c in range(2):
        if not boxes_per_cls[c]:
            continue
        all_b = torch.cat(boxes_per_cls[c],  dim=0).float()
        all_s = torch.cat(scores_per_cls[c], dim=0).float()
        keep  = nms(all_b, all_s, iou_thresh)
        for idx in keep:
            results.append({
                "box"       : all_b[idx].tolist(),
                "confidence": all_s[idx].item(),
                "class_id"  : c,
            })
    results.sort(key=lambda x: x["confidence"], reverse=True)

    conf_snake    = float(np.mean(snake_patches)) if snake_patches else 0.0
    conf_nonsnake = 1.0 - conf_snake

    return results, conf_snake, conf_nonsnake



def compute_iou(box1, box2):
    x1 = max(box1[0], box2[0]); y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2]); y2 = min(box1[3], box2[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area1 = max(0.0, (box1[2]-box1[0]) * (box1[3]-box1[1]))
    area2 = max(0.0, (box2[2]-box2[0]) * (box2[3]-box2[1]))
    union = area1 + area2 - inter
    return inter / (union + 1e-6)


def read_gt_boxes(label_path):
    items = []
    if not label_path.exists():
        return items
    with open(label_path) as f:
        for line in f.read().strip().splitlines():
            parts = line.split()
            if len(parts) >= 5:
                class_id = int(parts[0])
                box      = list(map(float, parts[1:5]))
                items.append((class_id, box))
    return items


class APAccumulator:
    def __init__(self, num_classes):
        self.nc   = num_classes
        self.data = defaultdict(list)
        self.n_gt = defaultdict(int)

    def add_image(self, pred_boxes, gt_items, iou_match, img_size):
        gt_by_cls = defaultdict(list)
        for cls_id, (xc, yc, w, h) in gt_items:
            gx1 = (xc - w/2) * img_size;  gy1 = (yc - h/2) * img_size
            gx2 = (xc + w/2) * img_size;  gy2 = (yc + h/2) * img_size
            gt_by_cls[cls_id].append([gx1, gy1, gx2, gy2])
            self.n_gt[cls_id] += 1

        matched_gt = defaultdict(set)
        for pred in sorted(pred_boxes, key=lambda x: -x["confidence"]):
            c    = int(pred["class_id"])
            pbox = pred["box"]
            gts  = gt_by_cls.get(c, [])
            best_iou = 0.0
            best_j   = -1
            for j, gbox in enumerate(gts):
                if j in matched_gt[c]:
                    continue
                iou = compute_iou(pbox, gbox)
                if iou > best_iou:
                    best_iou = iou
                    best_j   = j
            is_tp = (best_iou >= iou_match and best_j >= 0)
            if is_tp:
                matched_gt[c].add(best_j)
            self.data[c].append((pred["confidence"], is_tp))

    def compute_ap(self, class_id, recall_steps=101):
        entries = sorted(self.data.get(class_id, []), key=lambda x: -x[0])
        n_gt    = self.n_gt.get(class_id, 0)
        if n_gt == 0 or not entries:
            return 0.0, [], []
        tp_cum = np.cumsum([1 if tp else 0 for _, tp in entries]).astype(float)
        fp_cum = np.cumsum([0 if tp else 1 for _, tp in entries]).astype(float)
        precisions = tp_cum / (tp_cum + fp_cum + 1e-9)
        recalls    = tp_cum / (n_gt + 1e-9)
        ap = 0.0
        for thr in np.linspace(0, 1, recall_steps):
            p_at_thr = precisions[recalls >= thr]
            ap += (p_at_thr.max() if len(p_at_thr) > 0 else 0.0)
        ap /= recall_steps
        return float(ap), precisions.tolist(), recalls.tolist()

    def summary(self):
        return {c: self.compute_ap(c)[0] for c in range(self.nc)}

# vẽ box 

def draw_boxes(img, pred_boxes, gt_items, class_names, img_size, show_label=True):
    h_orig, w_orig = img.shape[:2]
    sx = w_orig / img_size
    sy = h_orig / img_size

    for class_id, (xc, yc, w, h) in gt_items:
        if class_id != 0:
            continue
        x1 = int((xc - w/2) * img_size * sx)
        y1 = int((yc - h/2) * img_size * sy)
        x2 = int((xc + w/2) * img_size * sx)
        y2 = int((yc + h/2) * img_size * sy)
        cv2.rectangle(img, (x1,y1), (x2,y2), (0,200,0), 2)
        cv2.putText(img, f"GT:{class_names[class_id]}", (x1, y1-6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,200,0), 1)

    for pred in pred_boxes:
        if pred["box"] is None:
            continue
        cls_id = int(pred["class_id"])
        if cls_id != 0:          # luôn bỏ qua non_snake box
            continue
        px1, py1, px2, py2 = pred["box"]
        conf  = pred["confidence"]
        px1i = int(px1 * sx); py1i = int(py1 * sy)
        px2i = int(px2 * sx); py2i = int(py2 * sy)
        cv2.rectangle(img, (px1i, py1i), (px2i, py2i), (0, 200, 0), 2)

        if show_label:
            label = f"{class_names[cls_id]} {conf:.0%}"
            (tw, th), bl = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            lx = max(0, min(px1i + 2, w_orig - tw - 4))
            ly = max(th + 2, min(py1i + th + 6, h_orig - 2))
            cv2.rectangle(img, (lx - 1, ly - th - 3), (lx + tw + 2, ly + bl), (0, 0, 0), -1)
            cv2.putText(img, label, (lx, ly), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 0), 1)

    return img


def main():
    print("=" * 65)
    print("   SNAKENET-DETECTOR — EVALUATE (2 CLASS + mAP@50)")
    print("=" * 65)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n  Device : {device}")

    print(f"\n  Loading model: {MODEL_PATH}")
    if not os.path.exists(MODEL_PATH):
        print("Không tìm thấy model!")
        return
    try:
        model = load_model(MODEL_PATH, device, NUM_CLASSES)
    except Exception as e:
        print(f"Load model thất bại: {e}")
        return

    img_dir   = Path(TEST_DIR) / "images"
    label_dir = Path(TEST_DIR) / "labels"
    img_paths = sorted([
        p for p in img_dir.iterdir()
        if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}
    ])
    if not img_paths:
        print(f"  Không tìm thấy ảnh trong {img_dir}")
        return
    print(f"  Tìm thấy {len(img_paths)} ảnh test\n")

    out_img_dir    = Path(OUTPUT_DIR) / "images"
    out_img_dir.mkdir(parents=True, exist_ok=True)
    out_missed_dir = Path(OUTPUT_DIR) / "missed"
    out_missed_dir.mkdir(parents=True, exist_ok=True)
    report_path    = Path(OUTPUT_DIR) / "report.txt"

    normalize = transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std =[0.229, 0.224, 0.225]
    )

    stats = {
        cls: {"tp": 0, "fp": 0, "fn": 0, "gt": 0, "pred": 0}
        for cls in range(NUM_CLASSES)
    }
    ap_acc = APAccumulator(NUM_CLASSES)
    results_per_image = []

    HDR = f"  {'Tên ảnh':<32} {'GT':<10} {'Pred':<10} {'TP':>3} {'FP':>3} {'FN':>3}  {'snake':>7} {'non':>7} {'MaxConf':>7}"
    SEP = "─" * 90
    print(SEP); print(HDR); print(SEP)
    minmax_snake = [0,0]
    minmax_non = [0,0]
    dem_snake = 0
    dem_non = 0 
    for img_path in tqdm(img_paths, desc="  Evaluating", ncols=65):
        label_path = label_dir / (img_path.stem + ".txt")

        img_orig    = cv2.imread(str(img_path))
        if img_orig is None:
            continue
        img_rgb     = cv2.cvtColor(img_orig, cv2.COLOR_BGR2RGB)
        img_resized = cv2.resize(img_rgb, (IMG_SIZE, IMG_SIZE))

        img_tensor = (torch.from_numpy(img_resized)
                      .permute(2,0,1).float() / 255.0)
        img_tensor = normalize(img_tensor).unsqueeze(0).to(device)

        with torch.no_grad():
            predictions = model(img_tensor)

        pred_boxes, conf_snake, conf_nonsnake = postprocess(
            predictions,
            obj_thresh=OBJ_THRESHOLD,
            iou_thresh=IOU_THRESHOLD,
            img_size=IMG_SIZE,
            k=K_NEIGHBORS,
        )

        gt_items = read_gt_boxes(label_path)

        ap_acc.add_image(pred_boxes, gt_items, IOU_MATCH, IMG_SIZE)

        img_gt_cls = gt_items[0][0] if gt_items else -1

        if conf_snake > OBJ_THRESHOLD:
            img_pred_cls = 0
            max_conf     = conf_snake
        else:
            img_pred_cls = 1
            max_conf     = conf_nonsnake

        tp = fp = fn = 0
        gt_by_cls = defaultdict(list)
        for cls_id, (xc, yc, w, h) in gt_items:
            gx1 = (xc - w/2)*IMG_SIZE;  gy1 = (yc - h/2)*IMG_SIZE
            gx2 = (xc + w/2)*IMG_SIZE;  gy2 = (yc + h/2)*IMG_SIZE
            gt_by_cls[cls_id].append({"box": [gx1,gy1,gx2,gy2], "matched": False})
            stats[cls_id]["gt"] += 1

        if img_pred_cls != img_gt_cls:
            fp += 1
            fn += 1
            stats[img_pred_cls]["fp"] += 1
            if img_gt_cls >= 0:
                stats[img_gt_cls]["fn"] += 1

        elif img_pred_cls == 1:
            tp += 1
            stats[1]["tp"] += 1

        else:
            snake_preds = [p for p in pred_boxes if int(p["class_id"]) == 0]
            for pred in sorted(snake_preds, key=lambda x: -x["confidence"]):
                pbox = pred["box"]
                gts  = gt_by_cls.get(0, [])
                best_iou = 0.0
                best_j   = -1
                for j, gt in enumerate(gts):
                    if gt["matched"]:
                        continue
                    iou = compute_iou(pbox, gt["box"])
                    if iou > best_iou:
                        best_iou = iou
                        best_j   = j
                if best_iou >= IOU_MATCH and best_j >= 0:
                    gts[best_j]["matched"] = True
                    tp += 1
                    stats[0]["tp"] += 1
                else:
                    fp += 1
                    stats[0]["fp"] += 1
                stats[0]["pred"] += 1

            for gt in gt_by_cls.get(0, []):
                if not gt["matched"]:
                    fn += 1
                    stats[0]["fn"] += 1

        is_wrong = (img_pred_cls != img_gt_cls)

        results_per_image.append({
            "name"         : img_path.name,
            "n_gt"         : len(gt_items),
            "n_pred"       : len(pred_boxes),
            "tp"           : tp,
            "fp"           : fp,
            "fn"           : fn,
            "max_conf"     : max_conf,
            "conf_snake"   : conf_snake,
            "conf_nonsnake": conf_nonsnake,
            "img_gt_cls"   : img_gt_cls,
            "img_pred_cls" : img_pred_cls,
            "pred_boxes"   : pred_boxes,
            "gt_items"     : gt_items,
        })

        img_draw = img_orig.copy()
        img_draw = draw_boxes(img_draw, pred_boxes, gt_items, CLASS_NAMES, IMG_SIZE, show_label=(img_pred_cls == 0))

        gt_label   = CLASS_NAMES[img_gt_cls]   if img_gt_cls   >= 0 else "?"
        pred_label = CLASS_NAMES[img_pred_cls] if img_pred_cls >= 0 else "none"

        info_lines = [
            f"File       : {img_path.name}",
            f"GT         : {gt_label}   Pred : {pred_label}",
            f"conf_snake : {conf_snake:.4f}   conf_non : {conf_nonsnake:.4f}",
            f"MaxConf    : {max_conf:.4f}",
        ]
        padding_h = 22 * len(info_lines) + 10
        padded    = cv2.copyMakeBorder(img_draw, 0, padding_h, 0, 0,
                                       cv2.BORDER_CONSTANT, value=(255, 255, 255))
        h_img = img_draw.shape[0]
        for i, line in enumerate(info_lines):
            cv2.putText(padded, line, (8, h_img + 18 + i * 22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1)

        if is_wrong:
            cv2.imwrite(str(out_missed_dir / img_path.name), padded)
        else:
            cv2.imwrite(str(out_img_dir / img_path.name), padded)

        short_name = (img_path.name[:29] + "…") if len(img_path.name) > 30 else img_path.name
        # if snake_patch_log is not None:
        #     patch_str = " ".join(f"{v:.2f}" for v in snake_patch_log.flatten().tolist())
        # else:
        #     patch_str = "N/A"
        # snake_str = " ".join(f"{v.item():.2f}" for v in cls_log[0].flatten())
        # non_str   = " ".join(f"{v.item():.2f}" for v in cls_log[1].flatten())
        # score = (cls_log[0] + cls_log[1]).sum().item()

        # if (pred_label == "snake"):
        #     minmax_snake[0] = min(minmax_snake[0], score)
        #     minmax_snake[1] = max(minmax_snake[1], score)
        #     if score > 0.0: dem_snake += 1
        # else:
        #     minmax_non[0] = min(minmax_non[0], score)
        #     minmax_non[1] = max(minmax_non[1], score)
        #     if score <= 0.0: dem_non += 1
        tqdm.write(
            f"  {short_name:<32} "
            f"{gt_label:<10} {pred_label:<10} "
            f"{tp:>3} {fp:>3} {fn:>3}  "
            f"{conf_snake:>7.3f} {conf_nonsnake:>7.3f} {max_conf:>7.3f}  "
            # f"snake_patch=[{patch_str}]"
            # f"\nsnake_pred=[{snake_str}]"
            # f"\nnon_pred=[{non_str}]"
            # f"\nScore: {score:.2f}"
        )


    total_tp = sum(s["tp"] for s in stats.values())
    total_fp = sum(s["fp"] for s in stats.values())
    total_fn = sum(s["fn"] for s in stats.values())
    total_gt = sum(s["gt"] for s in stats.values())

    precision = total_tp / (total_tp + total_fp + 1e-9)
    recall    = total_tp / (total_tp + total_fn + 1e-9)
    f1        = 2 * precision * recall / (precision + recall + 1e-9)

    ap_per_cls = ap_acc.summary()
    valid_aps  = [v for v in ap_per_cls.values() if v is not None]
    mAP50      = float(np.mean(valid_aps)) if valid_aps else 0.0

    n_missed = sum(1 for r in results_per_image if r["img_pred_cls"] != r["img_gt_cls"])

    print(f"\n{'─'*65}")
    print(f"  KẾT QUẢ TỔNG KẾT")
    print(f"  {'─'*50}")
    print(f"  Tổng ảnh test   : {len(results_per_image)}")
    print(f"  Tổng GT boxes   : {total_gt}")
    print(f"  Predict sai     : {n_missed} ảnh → saved to results/missed/")

    print(f"\n  Per-class (P/R/F1/AP@50):")
    for cls_id, cls_name in enumerate(CLASS_NAMES):
        s  = stats[cls_id]
        p  = s["tp"] / (s["tp"] + s["fp"] + 1e-9)
        r  = s["tp"] / (s["tp"] + s["fn"] + 1e-9)
        f  = 2*p*r / (p+r+1e-9)
        ap = ap_per_cls.get(cls_id, 0.0)
        print(f"    [{cls_id}] {cls_name:<12} "
              f"GT={s['gt']:>4} Pred={s['pred']:>4} "
              f"TP={s['tp']:>4} FP={s['fp']:>4} FN={s['fn']:>4} "
              f"P={p:.1%} R={r:.1%} F1={f:.1%} AP@50={ap:.1%}")

    print(f"\n  Overall:")
    print(f"    Precision : {precision:.2%}")
    print(f"    Recall    : {recall:.2%}")
    print(f"    F1 Score  : {f1:.2%}")
    print(f"    mAP@50    : {mAP50:.2%}")

    fn_cases = [r for r in results_per_image
                if r["img_gt_cls"] == 0 and r["img_pred_cls"] == 1]
    fp_cases = [r for r in results_per_image
                if r["img_gt_cls"] == 1 and r["img_pred_cls"] == 0]
    avg_conf_fn = np.mean([r["conf_snake"] for r in fn_cases]) if fn_cases else 0.0
    avg_conf_fp = np.mean([r["conf_snake"] for r in fp_cases]) if fp_cases else 0.0

    with open(report_path, "w", encoding="utf-8") as f:
        f.write("SNAKENET-DETECTOR — EVALUATE REPORT (2 CLASS)\n")
        f.write("=" * 65 + "\n\n")
        f.write(f"Model    : {MODEL_PATH}\n")
        f.write(f"Test dir : {TEST_DIR}\n")
        f.write(f"Classes  : {CLASS_NAMES}\n")
        f.write(f"OBJ_THR  : {OBJ_THRESHOLD}  IOU_NMS: {IOU_THRESHOLD}  IOU_MATCH: {IOU_MATCH}\n\n")

        f.write(f"{'─'*100}\n")
        f.write(f"{'Tên ảnh':<28} {'GT':<10} {'Pred':<11} "
                f"{'TP':>3} {'FP':>3} {'FN':>3}  "
                f"{'snake':>7} {'non':>7} {'MaxConf':>7}\n")
        f.write(f"{'─'*100}\n")

        for r in results_per_image:
            gt_label   = CLASS_NAMES[r['img_gt_cls']]   if r['img_gt_cls']   >= 0 else "?"
            pred_label = CLASS_NAMES[r['img_pred_cls']] if r['img_pred_cls'] >= 0 else "none"
            f.write(f"{r['name']:<28} {gt_label:<10} {pred_label:<11} "
                    f"{r['tp']:>3} {r['fp']:>3} {r['fn']:>3}  "
                    f"{r['conf_snake']:>7.3f} {r['conf_nonsnake']:>7.3f} {r['max_conf']:>7.3f}\n")

        f.write(f"\nPer-class (P / R / F1 / AP@50):\n")
        for cls_id, cls_name in enumerate(CLASS_NAMES):
            s  = stats[cls_id]
            p  = s["tp"] / (s["tp"] + s["fp"] + 1e-9)
            r  = s["tp"] / (s["tp"] + s["fn"] + 1e-9)
            ff = 2*p*r / (p+r+1e-9)
            ap = ap_per_cls.get(cls_id, 0.0)
            f.write(f"  [{cls_id}] {cls_name}: P={p:.2%} R={r:.2%} F1={ff:.2%} AP@50={ap:.2%}\n")

        f.write(f"\nOverall:\n")
        f.write(f"  Precision : {precision:.2%}\n")
        f.write(f"  Recall    : {recall:.2%}\n")
        f.write(f"  F1 Score  : {f1:.2%}\n")
        f.write(f"  mAP@50    : {mAP50:.2%}\n")
        f.write(f"  Missed    : {n_missed} ảnh\n")
        f.write(f"\nPhân tích predict sai:\n")
        f.write(f"  GT=snake     → Pred=non_snake : {len(fn_cases):>4} ảnh  |  avg conf_snake = {avg_conf_fn:.4f}\n")
        f.write(f"  GT=non_snake → Pred=snake     : {len(fp_cases):>4} ảnh  |  avg conf_snake = {avg_conf_fp:.4f}\n")

    print(f"\n  Phân tích predict sai:")
    print(f"    GT=snake   → Pred=non_snake : {len(fn_cases):>4} ảnh  |  avg conf_snake = {avg_conf_fn:.4f}")
    print(f"    GT=non_snake → Pred=snake   : {len(fp_cases):>4} ảnh  |  avg conf_snake = {avg_conf_fp:.4f}")

    print(f"\n  Output : {OUTPUT_DIR}")
    print(f"  Report : {report_path}")
    print("=" * 65)

abs = "render"
print(f"{abs.__len__()}")

if __name__ == "__main__":
    main()