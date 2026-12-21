"""评估脚本：独立测试集指标、混淆矩阵、错误案例。"""
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix

from dataset import FlowerDataset, CLASSES, NORM_MEAN, NORM_STD, eval_transform
from model import build_model


def load_model(root: Path):
    cfg = json.loads((root / "models" / "model_config.json").read_text(encoding="utf-8"))
    ckpt = torch.load(root / "models" / "best_model.pth", map_location="cpu")
    model = build_model(cfg["model_name"], len(CLASSES), pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, cfg, ckpt


def main():
    root = Path(__file__).resolve().parents[1]
    model, cfg, ckpt = load_model(root)
    test_ds = FlowerDataset(root / "dataset", "test", eval_transform)
    loader = DataLoader(test_ds, batch_size=32, shuffle=False)

    y_true, y_pred, y_prob = [], [], []
    with torch.no_grad():
        for x, y in loader:
            out = model(x)
            prob = F.softmax(out, dim=1)
            y_true.extend(y.tolist())
            y_pred.extend(out.argmax(1).tolist())
            y_prob.extend(prob.tolist())

    acc = accuracy_score(y_true, y_pred)
    prec, rec, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="macro")
    cm = confusion_matrix(y_true, y_pred, labels=range(len(CLASSES)))

    result = {
        "experiment": "E3_resnet18_finetune",
        "checkpoint_best_epoch": ckpt["best_epoch"],
        "test_size": len(y_true),
        "top1_accuracy": round(acc, 4),
        "macro_precision": round(prec, 4),
        "macro_recall": round(rec, 4),
        "macro_f1": round(f1, 4),
        "confusion_matrix": cm.tolist(),
        "classes": CLASSES,
    }
    (root / "models" / "eval_results.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    # 正确/错误案例（含概率、Top-3）
    samples = []
    for idx, (p, _) in enumerate(test_ds.samples):
        prob = y_prob[idx]
        top3 = sorted(zip(CLASSES, prob), key=lambda t: -t[1])[:3]
        samples.append({
            "file": str(p.relative_to(root)),
            "true": CLASSES[y_true[idx]],
            "pred": CLASSES[y_pred[idx]],
            "correct": y_true[idx] == y_pred[idx],
            "confidence": round(max(prob), 4),
            "top3": [[c, round(float(s), 4)] for c, s in top3],
        })
    correct = [s for s in samples if s["correct"]][:5]
    wrong = [s for s in samples if not s["correct"]][:5]
    (root / "models" / "case_studies.json").write_text(
        json.dumps({"correct": correct, "wrong": wrong}, ensure_ascii=False, indent=2),
        encoding="utf-8")

    print("=== 测试指标 ===")
    for k, v in result.items():
        if k != "confusion_matrix":
            print(f"{k}: {v}")
    print("混淆矩阵:")
    print(cm)
    print(f"正确案例 {len(correct)} 个，错误案例 {len(wrong)} 个（已写入 case_studies.json）")


if __name__ == "__main__":
    main()
