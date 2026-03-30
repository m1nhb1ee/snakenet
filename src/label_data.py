import os
import shutil
import random
from pathlib import Path
from collections import defaultdict

# Cấu hình
IMAGE_FOLDER  = r"C:\Job\Snake Detector\dataset\non_snake\images"
LABEL_FOLDER  = r"C:\Job\Snake Detector\dataset\non_snake\labels"
OUTPUT_FOLDER = r"C:\Job\Snake Detector\dataset\non_snake"
LABEL_CONTENT = "1.0 0.5 0.5 1.0 1.0"
PREFIX_LENGTH = 20
SPLIT_RATIO   = (0.80, 0.15, 0.05)  # train / valid / test
RANDOM_SEED   = 42

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def deduplicate_images(image_folder, prefix_length):
    image_files = [
        f for f in image_folder.iterdir()
        if f.suffix.lower() in IMAGE_EXTENSIONS
    ]

    groups = defaultdict(list)
    for img in image_files:
        prefix = img.stem[:prefix_length]
        groups[prefix].append(img)

    kept, deleted = [], []
    for prefix, files in groups.items():
        files.sort(key=lambda f: f.name)
        kept.append(files[0])
        for duplicate in files[1:]:
            duplicate.unlink()
            deleted.append(duplicate.name)

    return kept, deleted


def create_labels(image_files, label_folder, content):
    label_folder.mkdir(parents=True, exist_ok=True)
    for img_path in image_files:
        label_path = label_folder / (img_path.stem + ".txt")
        with open(label_path, "w") as f:
            f.write(content + "\n")


def split_dataset(image_files, output_folder, label_folder, ratio, seed):
    """Chia dataset và copy ảnh + label vào các folder train/valid/test."""
    random.seed(seed)
    files = image_files.copy()
    random.shuffle(files)

    total = len(files)
    n_train = int(total * ratio[0])
    n_valid = int(total * ratio[1])

    splits = {
        "train": files[:n_train],
        "valid": files[n_train:n_train + n_valid],
        "test" : files[n_train + n_valid:],
    }

    counts = {}
    for split_name, split_files in splits.items():
        img_out = output_folder / split_name / "images"
        lbl_out = output_folder / split_name / "labels"
        img_out.mkdir(parents=True, exist_ok=True)
        lbl_out.mkdir(parents=True, exist_ok=True)

        for img_path in split_files:
            # Copy ảnh
            shutil.copy2(img_path, img_out / img_path.name)

            # Copy label tương ứng
            lbl_path = label_folder / (img_path.stem + ".txt")
            if lbl_path.exists():
                shutil.copy2(lbl_path, lbl_out / lbl_path.name)

        counts[split_name] = len(split_files)

    return counts


def main():
    image_folder  = Path(IMAGE_FOLDER)
    label_folder  = Path(LABEL_FOLDER)
    output_folder = Path(OUTPUT_FOLDER)

    if not image_folder.exists():
        print(f"Không tìm thấy folder: {image_folder}")
        return

    # Bước 1: Xóa ảnh trùng
    print("=" * 45)
    print("BƯỚC 1: Loại bỏ ảnh trùng lặp")
    print("=" * 45)
    kept, deleted = deduplicate_images(image_folder, PREFIX_LENGTH)
    if deleted:
        print(f"Đã xóa {len(deleted)} ảnh trùng:")
        for name in deleted:
            print(f"  ✗ {name}")
    else:
        print("Không có ảnh nào bị trùng.")
    print(f"Giữ lại: {len(kept)} ảnh")

    # Bước 2: Tạo labels
    print()
    print("=" * 45)
    print("BƯỚC 2: Tạo file labels")
    print("=" * 45)
    create_labels(kept, label_folder, LABEL_CONTENT)
    print(f"Đã tạo {len(kept)} file .txt tại '{label_folder}'")

    # Bước 3: Chia dataset
    print()
    print("=" * 45)
    print("BƯỚC 3: Chia train / valid / test")
    print("=" * 45)
    counts = split_dataset(kept, output_folder, label_folder, SPLIT_RATIO, RANDOM_SEED)
    for split_name, count in counts.items():
        print(f"  {split_name:<6}: {count} ảnh")

    # Thống kê tổng kết
    print()
    print("=" * 45)
    print("THỐNG KÊ")
    print("=" * 45)
    total_before = len(kept) + len(deleted)
    print(f"  Tổng ảnh ban đầu : {total_before}")
    print(f"  Ảnh bị xóa (trùng): {len(deleted)}")
    print(f"  Tỉ lệ trùng lặp  : {len(deleted)/total_before*100:.1f}%")
    print(f"  Ảnh đưa vào split : {len(kept)}")
    print(f"    ├─ train  (80%) : {counts['train']}")
    print(f"    ├─ valid  (15%) : {counts['valid']}")
    print(f"    └─ test    (5%) : {counts['test']}")


main()
