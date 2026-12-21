"""把 dataset/samples/ 的 10 张样例图拼成一张 5x2 图版，供报告插入。"""
from pathlib import Path
from PIL import Image, ImageDraw

CLASSES_CN = {"daisy": "雏菊", "dandelion": "蒲公英", "roses": "玫瑰",
              "sunflowers": "向日葵", "tulips": "郁金香"}


def main():
    root = Path(__file__).resolve().parents[1]
    samples = sorted((root / "dataset" / "samples").glob("*.jpg"))
    cell_w, cell_h = 220, 200
    cols, rows = 5, 2
    canvas = Image.new("RGB", (cell_w * cols, cell_h * rows), "white")
    draw = ImageDraw.Draw(canvas)
    for i, p in enumerate(samples[:10]):
        img = Image.open(p).convert("RGB")
        img.thumbnail((cell_w - 10, cell_h - 30))
        x = (i % cols) * cell_w + (cell_w - img.width) // 2
        y = (i // cols) * cell_h + 5
        canvas.paste(img, (x, y))
        name = p.stem.split("_")
        cls = name[1] if len(name) > 1 else ""
        label = f"{CLASSES_CN.get(cls, cls)} / {p.name}"
        draw.text(((i % cols) * cell_w + 6, (i // cols) * cell_h + cell_h - 22), label, fill="black")
    out = root / "docs" / "figures" / "samples_grid.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out)
    print(f"样例图版已生成: {out} ({len(samples)} 张)")


if __name__ == "__main__":
    main()
