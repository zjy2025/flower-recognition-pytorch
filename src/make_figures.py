"""从真实训练日志和结果生成报告用图表（类别分布、Loss/Accuracy 曲线、混淆矩阵）。"""
import csv
import json
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from torch.utils.tensorboard import SummaryWriter

plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei"]
plt.rcParams["axes.unicode_minus"] = False

CLASSES = ["daisy", "dandelion", "roses", "sunflowers", "tulips"]
CLASSES_CN = ["雏菊", "蒲公英", "玫瑰", "向日葵", "郁金香"]


def read_tb_scalars(run_dir):
    """从 TensorBoard event 文件读取标量，返回 dict[tag] = [(step, value)]。"""
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    ea = EventAccumulator(str(run_dir))
    ea.Reload()
    out = {}
    for tag in ea.Tags().get("scalars", []):
        out[tag] = [(e.step, e.value) for e in ea.Scalars(tag)]
    return out


def fig_class_distribution(root):
    counts = Counter()
    with open(root / "dataset" / "dataset_manifest.csv", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            counts[(row["split"], row["class"])] += 1
    x = np.arange(len(CLASSES))
    w = 0.25
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for i, (split, color) in enumerate([("train", "#2c7a4b"), ("val", "#66bb6a"), ("test", "#a5d6a7")]):
        vals = [counts[(split, c)] for c in CLASSES]
        ax.bar(x + (i - 1) * w, vals, w, label=split, color=color)
    ax.set_xticks(x); ax.set_xticklabels(CLASSES_CN)
    ax.set_ylabel("图片数量"); ax.set_title("各类别样本数量与训练/验证/测试划分")
    ax.legend()
    for c in ax.containers:
        ax.bar_label(c, padding=2, fontsize=8)
    fig.tight_layout()
    fig.savefig(root / "docs" / "figures" / "class_distribution.png", dpi=150)
    plt.close(fig)


def fig_curves(root, exps):
    """三组实验的 Loss/Accuracy 对比曲线。"""
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    colors = {"E1": "#e53935", "E2": "#1e88e5", "E3": "#2c7a4b"}
    for exp, label in exps:
        run = root / "runs" / exp
        if not run.exists():
            continue
        d = read_tb_scalars(run)
        c = colors.get(label, "#333")
        for tag, ax, title in [
            ("Loss/train", axes[0, 0], "训练 Loss"),
            ("Loss/val", axes[0, 1], "验证 Loss"),
            ("Accuracy/train", axes[1, 0], "训练准确率"),
            ("Accuracy/val", axes[1, 1], "验证准确率"),
        ]:
            if tag in d:
                steps, vals = zip(*d[tag])
                ax.plot(steps, vals, label=label, color=c, marker="o", markersize=3, linewidth=1.6)
                ax.set_title(title); ax.set_xlabel("Epoch"); ax.set_ylabel(tag.split("/")[0])
                ax.grid(alpha=0.3); ax.legend()
    fig.suptitle("三组实验训练曲线对比（真实 TensorBoard 日志）", fontsize=14)
    fig.tight_layout()
    fig.savefig(root / "docs" / "figures" / "training_curves.png", dpi=150)
    plt.close(fig)


def fig_confusion(root):
    res = json.loads((root / "models" / "eval_results.json").read_text(encoding="utf-8"))
    cm = np.array(res["confusion_matrix"])
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(CLASSES))); ax.set_xticklabels(CLASSES_CN, rotation=30, ha="right")
    ax.set_yticks(range(len(CLASSES))); ax.set_yticklabels(CLASSES_CN)
    ax.set_xlabel("预测类别"); ax.set_ylabel("真实类别")
    ax.set_title(f"测试集混淆矩阵（Top-1 {res['top1_accuracy']*100:.2f}%）")
    for i in range(len(CLASSES)):
        for j in range(len(CLASSES)):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.colorbar(im, ax=ax, shrink=0.8)
    fig.tight_layout()
    fig.savefig(root / "docs" / "figures" / "confusion_matrix.png", dpi=150)
    plt.close(fig)


def main():
    root = Path(__file__).resolve().parents[1]
    fig_class_distribution(root)
    exps = [
        ("E1_baseline_cnn", "E1"),
        ("E2_resnet18_frozen", "E2"),
        ("E3_resnet18_finetune", "E3"),
    ]
    fig_curves(root, exps)
    fig_confusion(root)
    print("图表已生成：class_distribution.png / training_curves.png / confusion_matrix.png")


if __name__ == "__main__":
    main()
