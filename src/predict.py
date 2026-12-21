"""单张图片推理：加载 best_model.pth，返回类别/置信度/Top-3/耗时。"""
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

from model import build_model, CLASS_NAMES, CLASS_NAMES_CN
from dataset import NORM_MEAN, NORM_STD


def load_model(root):
    cfg = json.loads((root / "models" / "model_config.json").read_text(encoding="utf-8"))
    ckpt = torch.load(root / "models" / "best_model.pth", map_location="cpu")
    model = build_model(cfg["model_name"], len(CLASS_NAMES), pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, cfg


def predict_image(model, cfg, image: Image.Image):
    tf = transforms.Compose([
        transforms.Resize((cfg["img_size"], cfg["img_size"])),
        transforms.ToTensor(),
        transforms.Normalize(cfg["norm_mean"], cfg["norm_std"]),
    ])
    t0 = time.time()
    x = tf(image.convert("RGB")).unsqueeze(0)
    with torch.no_grad():
        prob = F.softmax(model(x), dim=1)[0].tolist()
    top3 = sorted(zip(CLASS_NAMES, prob), key=lambda t: -t[1])[:3]
    pred = top3[0][0]
    return {
        "prediction": pred,
        "category_cn": CLASS_NAMES_CN[CLASS_NAMES.index(pred)],
        "confidence": round(max(prob), 4),
        "top3": [{"class": c, "score": round(float(s), 4)} for c, s in top3],
        "latency_ms": round((time.time() - t0) * 1000, 1),
        "model_name": cfg["model_name"],
    }


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    model, cfg = load_model(root)
    img_path = Path(sys.argv[1]) if len(sys.argv) > 1 else root / "dataset" / "samples" / "01_daisy_xxx.jpg"
    with Image.open(img_path) as img:
        print(json.dumps(predict_image(model, cfg, img), ensure_ascii=False, indent=2))
