"""绘制系统总体架构与离线训练流程图（matplotlib）。"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei"]
plt.rcParams["axes.unicode_minus"] = False


def box(ax, x, y, w, h, text, fc, fs=10):
    p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.06",
                       linewidth=1.2, edgecolor="#333", facecolor=fc)
    ax.add_patch(p)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs)


def arrow(ax, x1, y1, x2, y2):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="->",
                                 mutation_scale=14, linewidth=1.4, color="#333"))


def main():
    root = Path(__file__).resolve().parents[1]
    fig, ax = plt.subplots(figsize=(12, 6.5))
    ax.set_xlim(0, 12); ax.set_ylim(0, 7); ax.axis("off")

    ax.text(6, 6.7, "离线训练链路", ha="center", fontsize=13, fontweight="bold", color="#2c7a4b")
    box(ax, 0.3, 5.2, 1.9, 1.0, "真实花卉数据集\n(2671张/5类)", "#e8f5e9")
    box(ax, 2.7, 5.2, 1.9, 1.0, "划分 + 去重\nDataset/DataLoader", "#e8f5e9")
    box(ax, 5.1, 5.2, 1.9, 1.0, "transforms\n增强/归一化", "#e8f5e9")
    box(ax, 7.5, 5.2, 1.9, 1.0, "PyTorch 模型\nResNet18/CNN", "#c8e6c9")
    box(ax, 9.9, 5.2, 1.8, 1.0, "TensorBoard\nLoss/Acc/LR", "#c8e6c9")
    arrow(ax, 2.2, 5.7, 2.7, 5.7)
    arrow(ax, 4.6, 5.7, 5.1, 5.7)
    arrow(ax, 7.0, 5.7, 7.5, 5.7)
    arrow(ax, 9.4, 5.7, 9.9, 5.7)
    box(ax, 7.5, 3.9, 1.9, 0.8, "best_model.pth", "#a5d6a7")

    ax.text(6, 3.4, "在线推理链路", ha="center", fontsize=13, fontweight="bold", color="#1565c0")
    box(ax, 0.3, 1.6, 2.0, 1.0, "用户上传图片\n(浏览器前端)", "#e3f2fd")
    box(ax, 2.9, 1.6, 2.0, 1.0, "Flask /predict\n格式与大小校验", "#e3f2fd")
    box(ax, 5.5, 1.6, 2.0, 1.0, "加载 best_model.pth\n预处理+推理", "#bbdefb")
    box(ax, 8.1, 1.6, 2.0, 1.0, "返回类别/Top-3\n置信度/耗时", "#bbdefb")
    box(ax, 10.3, 1.6, 1.4, 1.0, "页面渲染", "#90caf9")
    arrow(ax, 2.3, 2.1, 2.9, 2.1)
    arrow(ax, 4.9, 2.1, 5.5, 2.1)
    arrow(ax, 7.5, 2.1, 8.1, 2.1)
    arrow(ax, 10.1, 2.1, 10.3, 2.1)
    arrow(ax, 8.45, 3.9, 6.4, 2.6)  # 模型文件供给推理
    ax.text(8.0, 3.3, "加载权重", fontsize=9, color="#555")

    fig.tight_layout()
    out = root / "docs" / "figures" / "architecture.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"架构图已生成: {out}")


if __name__ == "__main__":
    main()
