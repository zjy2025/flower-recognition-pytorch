"""数据整理：从五分类花卉数据集（2671 张）按标注清单整理并划分 train/val/test。

- 固定随机种子 seed=42，保证可复现
- 按文件 SHA-256 去重，同一图片不跨集合（防数据泄漏）
-  stratification 分层划分 7:1.5:1.5
- 输出 dataset_manifest.csv 与每类 2 张共 10 张样例图
"""
import csv
import hashlib
import random
import shutil
from collections import defaultdict
from pathlib import Path

# 数据集原始标注编号 -> 本项目统一类别名
LABEL2CLASS = {0: "daisy", 1: "dandelion", 2: "roses", 3: "sunflowers", 4: "tulips"}
CLASSES = ["daisy", "dandelion", "roses", "sunflowers", "tulips"]
SEED = 42
SPLIT = {"train": 0.70, "val": 0.15, "test": 0.15}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    random.seed(SEED)
    root = Path(__file__).resolve().parents[1]
    src_dir = root / "_data" / "flower_ds" / "extracted" / "flowers"
    list_file = root / "_data" / "flower_ds" / "extracted" / "list.txt"
    ds = root / "dataset"
    for split in SPLIT:
        for c in CLASSES:
            (ds / split / c).mkdir(parents=True, exist_ok=True)
    (ds / "samples").mkdir(parents=True, exist_ok=True)

    # 按类别分组
    by_class = defaultdict(list)
    for line in list_file.read_text(encoding="utf-8").strip().splitlines():
        parts = line.split()
        if len(parts) != 2:
            continue
        fname, label = parts[0], int(parts[1])
        p = src_dir / fname
        if p.exists():
            by_class[LABEL2CLASS[label]].append(p)

    manifest = []
    seen = {}
    for c in CLASSES:
        files = by_class[c][:]
        random.shuffle(files)
        n = len(files)
        n_train = int(n * SPLIT["train"])
        n_val = int(n * SPLIT["val"])
        for i, p in enumerate(files):
            digest = sha256(p)
            if digest in seen:
                continue
            seen[digest] = p
            split = "train" if i < n_train else ("val" if i < n_train + n_val else "test")
            dst = ds / split / c / p.name
            shutil.copy2(p, dst)
            manifest.append([split, c, p.name, digest, str(p.relative_to(root))])

    with open(ds / "dataset_manifest.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["split", "class", "filename", "sha256", "source_path"])
        w.writerows(manifest)

    # 每类取 2 张样例（共 10 张）
    idx = 0
    for c in CLASSES:
        pics = sorted((ds / "train" / c).glob("*.jpg"))[:2]
        for p in pics:
            idx += 1
            shutil.copy2(p, ds / "samples" / f"{idx:02d}_{c}_{p.name}")

    counts = defaultdict(int)
    for row in manifest:
        counts[(row[0], row[1])] += 1
    print("=== 划分统计 ===")
    for split in SPLIT:
        line = [f"{c}={counts[(split, c)]}" for c in CLASSES]
        total = sum(counts[(split, c)] for c in CLASSES)
        print(f"{split}: " + ", ".join(line) + f" | total={total}")
    print(f"总计唯一图片: {len(manifest)}")


if __name__ == "__main__":
    main()
