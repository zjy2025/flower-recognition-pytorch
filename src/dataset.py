"""Dataset 与 transforms 定义（Dataset + DataLoader 环节）。"""
from pathlib import Path
from torch.utils.data import Dataset
from torchvision import transforms
from PIL import Image


CLASSES = ["daisy", "dandelion", "roses", "sunflowers", "tulips"]
CLS2IDX = {c: i for i, c in enumerate(CLASSES)}

# ImageNet 标准化参数，与预训练权重输入分布一致
NORM_MEAN = [0.485, 0.456, 0.406]
NORM_STD = [0.229, 0.224, 0.225]

train_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(15),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
    transforms.ToTensor(),
    transforms.Normalize(NORM_MEAN, NORM_STD),
])

eval_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(NORM_MEAN, NORM_STD),
])


class FlowerDataset(Dataset):
    def __init__(self, root, split, transform=None):
        self.root = Path(root) / split
        self.transform = transform
        self.samples = []
        for c in CLASSES:
            for p in sorted((self.root / c).glob("*.jpg")):
                self.samples.append((p, CLS2IDX[c]))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        with Image.open(path) as img:
            img = img.convert("RGB")
            if self.transform:
                img = self.transform(img)
        return img, label
