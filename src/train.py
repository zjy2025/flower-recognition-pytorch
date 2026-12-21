"""训练脚本：三组对照实验，TensorBoard 记录，保存最佳模型。

用法：
  python src/train.py --exp E1_baseline_cnn --model simplecnn --img 128 --epochs 12 --lr 1e-3 --pretrained 0
  python src/train.py --exp E2_resnet18_frozen --model resnet18 --img 224 --epochs 12 --lr 1e-3 --freeze 1
  python src/train.py --exp E3_resnet18_finetune --model resnet18 --img 224 --epochs 15 --lr 3e-4 --freeze 0
"""
import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from torchvision import transforms

from dataset import FlowerDataset, CLASSES, NORM_MEAN, NORM_STD
from model import build_model, count_parameters


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def make_transforms(img_size, augment):
    base = [
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(NORM_MEAN, NORM_STD),
    ]
    if augment:
        train = transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.RandomHorizontalFlip(0.5),
            transforms.RandomRotation(15),
            transforms.ColorJitter(0.2, 0.2, 0.2),
            transforms.ToTensor(),
            transforms.Normalize(NORM_MEAN, NORM_STD),
        ])
    else:
        train = transforms.Compose(base)
    return train, transforms.Compose(base)


def run(args):
    set_seed(args.seed)
    root = Path(__file__).resolve().parents[1]
    device = torch.device("cpu")
    train_tf, eval_tf = make_transforms(args.img, bool(args.augment))
    train_ds = FlowerDataset(root / "dataset", "train", train_tf)
    val_ds = FlowerDataset(root / "dataset", "val", eval_tf)
    train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=args.batch, shuffle=False, num_workers=0)

    model = build_model(args.model, len(CLASSES), pretrained=bool(args.pretrained))
    if args.freeze and hasattr(model, "backbone"):
        for name, p in model.backbone.named_parameters():
            if not name.startswith("fc"):
                p.requires_grad = False
    model.to(device)

    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=1e-4
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    run_dir = root / "runs" / args.exp
    run_dir.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(str(run_dir))
    best_acc = 0.0
    t0 = time.time()

    for epoch in range(1, args.epochs + 1):
        model.train()
        tl, tc, tn = 0.0, 0, 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            out = model(x)
            loss = criterion(out, y)
            loss.backward()
            optimizer.step()
            tl += loss.item() * y.size(0)
            tc += (out.argmax(1) == y).sum().item()
            tn += y.size(0)
        train_loss, train_acc = tl / tn, tc / tn

        model.eval()
        vl, vc, vn = 0.0, 0, 0
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                out = model(x)
                loss = criterion(out, y)
                vl += loss.item() * y.size(0)
                vc += (out.argmax(1) == y).sum().item()
                vn += y.size(0)
        val_loss, val_acc = vl / vn, vc / vn
        current_lr = scheduler.get_last_lr()[0]
        scheduler.step()

        writer.add_scalar("Loss/train", train_loss, epoch)
        writer.add_scalar("Loss/val", val_loss, epoch)
        writer.add_scalar("Accuracy/train", train_acc, epoch)
        writer.add_scalar("Accuracy/val", val_acc, epoch)
        writer.add_scalar("LearningRate", current_lr, epoch)

        if val_acc > best_acc:
            best_acc = val_acc
            ckpt = {
                "model_name": args.model,
                "state_dict": model.state_dict(),
                "classes": CLASSES,
                "img_size": args.img,
                "norm_mean": NORM_MEAN,
                "norm_std": NORM_STD,
                "best_epoch": epoch,
                "val_acc": val_acc,
            }
            torch.save(ckpt, root / "models" / "best_model.pth")
            (root / "models" / "model_config.json").write_text(
                json.dumps({
                    "model_name": args.model, "classes": CLASSES, "img_size": args.img,
                    "norm_mean": NORM_MEAN, "norm_std": NORM_STD,
                    "pretrained": bool(args.pretrained), "freeze_backbone": bool(args.freeze),
                    "params": count_parameters(model), "best_epoch": epoch,
                }, ensure_ascii=False, indent=2), encoding="utf-8")

        print(f"[{args.exp}] epoch {epoch:02d} | train {train_loss:.4f}/{train_acc:.3f} | "
              f"val {val_loss:.4f}/{val_acc:.3f} | lr {current_lr:.2e}", flush=True)

    writer.close()
    print(f"[{args.exp}] 完成，最佳验证准确率 {best_acc:.4f}，耗时 {time.time()-t0:.1f}s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True)
    ap.add_argument("--model", default="resnet18")
    ap.add_argument("--img", type=int, default=224)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--pretrained", type=int, default=1)
    ap.add_argument("--freeze", type=int, default=0)
    ap.add_argument("--augment", type=int, default=1)
    run(ap.parse_args())
