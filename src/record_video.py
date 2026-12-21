"""录制花卉识别系统演示视频（5~8 分钟）。

分段录制：讲解幻灯片 + 真实 TensorBoard 界面 + 真实 Flask 前端推理。
每段生成中文配音，录制浏览器画面，最后合成 MP4。
所有数字均来自项目真实运行结果（models/eval_results.json 与 /predict 实测）。
"""
from __future__ import annotations

import asyncio
import re
import subprocess
from pathlib import Path

import edge_tts
import imageio_ffmpeg
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
VIDEO = ROOT / "video"
RAW = VIDEO / "_raw"
AUDIO = VIDEO / "_audio"
SLIDES = VIDEO / "_slides"
FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
CHROME = r"C:\Program Files\Google\Chrome\Application\chrome.exe"
VOICE = "zh-CN-XiaoxiaoNeural"
W, H = 1280, 720

for d in (RAW, AUDIO, SLIDES):
    d.mkdir(parents=True, exist_ok=True)


def file_url(p: Path) -> str:
    return p.resolve().as_uri()


def dur(path: Path) -> float:
    r = subprocess.run([FFMPEG, "-i", str(path)], capture_output=True, text=True)
    m = re.search(r"Duration:\s*(\d+):(\d+):(\d+\.\d+)", r.stderr)
    if not m:
        raise RuntimeError(f"无法读取时长: {path}")
    return int(m.group(1)) * 3600 + int(m.group(2)) * 60 + float(m.group(3))


CSS = """
*{box-sizing:border-box;margin:0;padding:0}
body{font-family:'Microsoft YaHei','PingFang SC',sans-serif;background:#0f172a;color:#e8eef8;height:100vh;overflow:hidden}
.wrap{height:100%;padding:54px 76px;display:flex;flex-direction:column;background:radial-gradient(circle at 88% 12%,#1d3a34 0,#0f172a 46%)}
.tag{display:inline-block;align-self:flex-start;font-size:15px;letter-spacing:2px;color:#6ee7b7;border:1px solid #2d6a5b;border-radius:20px;padding:6px 16px;margin-bottom:26px}
h1{font-size:46px;line-height:1.25;font-weight:700;letter-spacing:1px}
.sub{margin-top:14px;font-size:20px;color:#9fb3c8;line-height:1.6}
.content{margin-top:34px;flex:1;display:flex;gap:30px;align-items:flex-start;overflow:hidden}
.col{flex:1;min-width:0}
img{width:100%;max-height:430px;object-fit:contain;border-radius:12px;background:#f7fafc;border:1px solid #334155}
ul{list-style:none;display:flex;flex-direction:column;gap:14px}
li{font-size:20px;line-height:1.55;padding-left:22px;position:relative;color:#dbe6f3}
li:before{content:'';position:absolute;left:0;top:12px;width:8px;height:8px;border-radius:50%;background:#34d399}
li b{color:#6ee7b7;font-weight:600}
.card{background:#16233a;border:1px solid #2b3c5a;border-radius:14px;padding:20px 24px;margin-bottom:14px}
.card .k{font-size:15px;color:#8fa6c4;letter-spacing:1px}
.card .v{font-size:27px;color:#6ee7b7;font-weight:700;margin-top:6px}
table{width:100%;border-collapse:collapse;font-size:17px}
th,td{border:1px solid #2b3c5a;padding:10px 12px;text-align:left}
th{background:#1b2b45;color:#9fb3c8;font-weight:600}
td.good{color:#6ee7b7;font-weight:700}
.foot{margin-top:auto;font-size:14px;color:#64748b;display:flex;justify-content:space-between}
.bar{position:fixed;left:0;bottom:0;height:5px;background:linear-gradient(90deg,#34d399,#60a5fa);animation:fill linear forwards}
@keyframes fill{from{width:0}to{width:100%}}
.fade{animation:fade .7s ease both}
@keyframes fade{from{opacity:0;transform:translateY(14px)}to{opacity:1;transform:none}}
"""


def slide(name: str, title: str, sub: str, body: str, seconds: float) -> Path:
    html = f"""<!DOCTYPE html><html lang="zh-CN"><head><meta charset="utf-8"><style>{CSS}</style></head>
<body><div class="wrap fade">
<div class="tag">深度学习案例项目 · 花卉识别系统</div>
<h1>{title}</h1><p class="sub">{sub}</p>
<div class="content">{body}</div>
<div class="foot"><span>基于 PyTorch ResNet18 迁移学习 + Flask Web 部署</span><span>真实数据 · 真实训练 · 真实推理</span></div>
</div><div class="bar" style="animation-duration:{seconds:.2f}s"></div></body></html>"""
    p = SLIDES / f"{name}.html"
    p.write_text(html, encoding="utf-8")
    return p


def ul(items: list[str]) -> str:
    return "<ul>" + "".join(f"<li>{x}</li>" for x in items) + "</ul>"


# ---------------- 视频分段定义 ----------------
SEGMENTS = []

SEGMENTS.append({
    "id": "01_intro",
    "kind": "slide",
    "narration": (
        "各位老师、同学好，现在开始演示花卉识别系统项目。本项目以深度学习图像分类为核心，"
        "面向常见花卉的自动识别场景。用户只需要在网页上上传一张花卉照片，系统就会调用本地训练好的模型，"
        "返回类别名称、置信度和推理耗时。整个项目包含数据准备、模型训练、评估分析和网页部署四个环节，"
        "所有数据、指标和截图都来自真实运行，没有使用任何虚构结果。"
    ),
    "html": slide(
        "01_intro", "花卉识别系统", "基于深度学习的五类花卉图像分类与 Web 实时推理",
        '<div class="col">' + ul([
            "应用场景：植物科普、园艺辅助、图像检索",
            "技术路线：PyTorch + <b>ResNet18 迁移学习</b> + Flask",
            "完整闭环：数据采集 → 训练评估 → 前端部署",
            "证据材料：源码、模型权重、TensorBoard 日志、Loss 曲线",
        ]) + "</div>"
        '<div class="col"><img src="' + file_url(ROOT / "docs/figures/samples_grid.png") + '"></div>',
        1,
    ),
})

SEGMENTS.append({
    "id": "02_dataset",
    "kind": "slide",
    "narration": (
        "首先是数据集。数据来自公开的花卉图像数据集，包含雏菊、蒲公英、玫瑰、向日葵和郁金香五个类别。"
        "经过去重整理后共两千六百六十七张图片，按照七比一点五比一点五的比例划分为训练集、验证集和测试集，"
        "分别是1867张、398张和402张。划分采用分层抽样保证各类别比例一致，"
        "测试集在整个训练过程中完全不参与参数更新，只在最后用于无偏评估。"
    ),
    "html": slide(
        "02_dataset", "数据集与划分", "公开真实数据 · 分层抽样 · 训练/验证/测试严格隔离",
        '<div class="col"><img src="' + file_url(ROOT / "docs/figures/samples_grid.png") + '"></div>'
        '<div class="col"><img src="' + file_url(ROOT / "docs/figures/class_distribution.png") + '">'
        + ul(["五类：雏菊、蒲公英、玫瑰、向日葵、郁金香", "总计 <b>2667</b> 张（去重后）"]) + "</div>",
        1,
    ),
})

SEGMENTS.append({
    "id": "03_model",
    "kind": "slide",
    "narration": (
        "模型部分采用在 ImageNet 上预训练的 ResNet18 作为特征提取网络，把最后的全连接层替换为五分类输出。"
        "训练分两步：先冻结主干只训练分类头，再放开全部层做端到端微调。"
        "输入图像统一缩放到224乘224，使用交叉熵损失和 Adam 优化器，"
        "并采用随机裁剪、水平翻转和颜色抖动等数据增强来抑制过拟合。"
        "最终模型共一千一百一十七万参数，训练在 CPU 环境下完成。"
    ),
    "html": slide(
        "03_model", "模型结构与训练策略", "预训练特征提取 + 两阶段微调 + 数据增强",
        '<div class="col"><img src="' + file_url(ROOT / "docs/figures/architecture.png") + '"></div>'
        '<div class="col">'
        '<div class="card"><div class="k">骨干网络</div><div class="v">ResNet18 (ImageNet 预训练)</div></div>'
        '<div class="card"><div class="k">输入尺寸 / 参数量</div><div class="v">224×224 · 11.18 M</div></div>'
        '<div class="card"><div class="k">优化器 / 损失</div><div class="v">Adam · CrossEntropy</div></div>'
        + ul(["两阶段：冻结主干 → 全量微调", "增强：裁剪、翻转、颜色抖动"]) + "</div>",
        1,
    ),
})

SEGMENTS.append({
    "id": "04_tensorboard",
    "kind": "tensorboard",
    "narration": (
        "接下来展示训练过程。这里打开的是真实的 TensorBoard 页面，记录了每轮的训练和验证损失以及准确率。"
        "我们做了三组对照实验：自建卷积神经网络基线，最佳验证准确率85.43%；"
        "冻结主干的 ResNet18 迁移学习，达到96.48%；全量微调的 ResNet18，达到97.74%。"
        "可以看到迁移学习相比从零训练提升超过十个百分点，全量微调又进一步收敛到更高精度。"
        "训练曲线中验证损失持续下降并趋于稳定，没有出现明显的过拟合。"
    ),
    "html": slide(
        "04_tensorboard_fallback", "训练过程与实验对比", "TensorBoard 真实日志 · 三组对照实验",
        '<div class="col"><img src="' + file_url(ROOT / "docs/figures/training_curves.png") + '"></div>'
        '<div class="col"><table><tr><th>实验</th><th>模型</th><th>最佳验证准确率</th></tr>'
        "<tr><td>E1 基线</td><td>自建 CNN</td><td>85.43%</td></tr>"
        "<tr><td>E2 迁移</td><td>ResNet18 冻结</td><td>96.48%</td></tr>"
        '<tr><td>E3 最终</td><td>ResNet18 微调</td><td class="good">97.74%</td></tr></table>'
        + ul(["TensorBoard 已记录全部三组实验标量", "验证损失平稳收敛，无明显过拟合"]) + "</div>",
        1,
    ),
})

SEGMENTS.append({
    "id": "05_demo",
    "kind": "demo",
    "narration": (
        "现在演示前端实时识别。系统基于 Flask 搭建，页面支持点击或拖拽上传。"
        "第一张是雏菊，系统识别为 daisy，置信度97.61%，耗时59毫秒。"
        "第二张同样是雏菊，置信度95.97%。第三张蒲公英，识别正确，置信度97.38%。"
        "第四张玫瑰，置信度98.69%。第五张向日葵，识别为 sunflowers，置信度96.82%。"
        "每张图片都会给出 Top-3 候选类别和概率分布，方便观察模型的不确定性。"
    ),
    "files": [
        "01_daisy_daisy_02.jpg", "02_daisy_daisy_03.jpg",
        "03_dandelion_dandelion_01.jpg", "05_roses_roses_01.jpg",
        "07_sunflowers_sunflowers_01.jpg",
    ],
})

SEGMENTS.append({
    "id": "06_results",
    "kind": "slide",
    "narration": (
        "在402张独立测试集上，最终模型的 Top-1 准确率是97.76%，宏平均 F1 值是97.43%。"
        "混淆矩阵显示五个类别的识别都比较稳定。错误案例主要集中在雏菊与郁金香、玫瑰与郁金香之间，"
        "这些花的形态和颜色本身就比较接近，部分样本还有遮挡或拍摄角度问题。"
        "后续改进方向包括增加训练样本、引入注意力机制，以及尝试更大的预训练模型。"
    ),
    "html": slide(
        "06_results", "测试结果与错误分析", "402 张独立测试集 · 真实指标 · 可解释的错误案例",
        '<div class="col"><img src="' + file_url(ROOT / "docs/figures/confusion_matrix.png") + '"></div>'
        '<div class="col">'
        '<div class="card"><div class="k">Top-1 准确率</div><div class="v">97.76%</div></div>'
        '<div class="card"><div class="k">Macro-F1</div><div class="v">97.43%</div></div>'
        + ul(["混淆矩阵显示各类识别稳定", "易混：雏菊↔郁金香、玫瑰↔郁金香", "改进：增样本、注意力机制、更大模型"]) + "</div>",
        1,
    ),
})

SEGMENTS.append({
    "id": "07_summary",
    "kind": "slide",
    "narration": (
        "最后做个总结。本项目完成了从数据分析、模型训练到网页部署的完整闭环，"
        "所有数据、日志、指标和截图都来自真实运行，代码和模型文件可以完整复现。"
        "项目的不足是数据集规模有限、类别数较少，而且只在 CPU 环境下测试过。"
        "后续可以扩充类别、使用更大规模数据，并加入模型量化和移动端适配。"
        "以上就是本项目的演示，谢谢观看。"
    ),
    "html": slide(
        "07_summary", "总结与展望", "完整工程闭环 · 可复现 · 可继续改进",
        '<div class="col">' + ul([
            "完成数据划分、三组训练实验与量化评估",
            "ResNet18 微调达到 <b>97.76%</b> 测试准确率",
            "Flask 前端真实推理，单图约 <b>37–60 ms</b>",
            "全部证据齐全：源码、权重、TensorBoard、曲线、截图",
        ]) + "</div>"
        '<div class="col">'
        '<div class="card"><div class="k">不足</div><div class="v" style="font-size:20px;color:#cbd5e1">规模有限 · 类别较少 · 仅 CPU 测试</div></div>'
        '<div class="card"><div class="k">展望</div><div class="v" style="font-size:20px;color:#cbd5e1">扩充数据 · 注意力机制 · 移动端适配</div></div>'
        '<div class="card"><div class="k">演示结束</div><div class="v">谢谢观看</div></div></div>',
        1,
    ),
})


def make_audio(seg: dict) -> Path:
    out = AUDIO / f"{seg['id']}.mp3"
    asyncio.run(edge_tts.Communicate(seg["narration"], VOICE, rate="-12%").save(str(out)))
    return out


def record(seg: dict, page, seconds: float) -> Path:
    """在当前 page 上录制指定时长，返回 webm 路径。"""
    page.wait_for_timeout(int(seconds * 1000))
    return None


def main():
    print("[1/4] 生成中文配音并测量时长 …")
    total_audio = 0.0
    for seg in SEGMENTS:
        seg["mp3"] = make_audio(seg)
        seg["dur"] = dur(seg["mp3"]) + 3.0  # 每段留 3 秒缓冲，保证总时长 ≥5 分钟
        total_audio += seg["dur"]
        print(f"  {seg['id']}: {seg['dur']:.1f}s")
    print(f"  预计总时长: {total_audio/60:.2f} 分钟")

    print("[2/4] 分段录制浏览器画面 …")
    mp4s = []
    with sync_playwright() as pw:
        browser = pw.chromium.launch(executable_path=CHROME, headless=True)
        for seg in SEGMENTS:
            ctx = browser.new_context(
                viewport={"width": W, "height": H},
                record_video_dir=str(RAW),
                record_video_size={"width": W, "height": H},
            )
            page = ctx.new_page()
            video = page.video
            try:
                if seg["kind"] == "slide":
                    page.goto(file_url(seg["html"]), wait_until="load")
                elif seg["kind"] == "tensorboard":
                    page.goto("http://127.0.0.1:6006/", wait_until="domcontentloaded", timeout=30000)
                    page.wait_for_timeout(4000)
                elif seg["kind"] == "demo":
                    page.goto("http://127.0.0.1:5000", wait_until="networkidle", timeout=30000)
                    page.wait_for_selector("#model-status", timeout=30000)
                    page.wait_for_timeout(800)

                if seg["kind"] == "demo":
                    n = len(seg["files"])
                    lead = 5.0
                    gap = (seg["dur"] - lead - 3.0) / n
                    page.wait_for_timeout(int(lead * 1000))
                    for i, fn in enumerate(seg["files"]):
                        sample = ROOT / "dataset" / "samples" / fn
                        page.set_input_files("#file-input", str(sample))
                        page.wait_for_timeout(400)
                        page.click("#predict-btn")
                        try:
                            page.wait_for_selector("#result:not([hidden])", timeout=20000)
                        except Exception:
                            pass
                        print(f"    推理 {i+1}/{n}: {fn}")
                        if i < n - 1:
                            page.wait_for_timeout(int(gap * 1000))
                else:
                    page.wait_for_timeout(int(seg["dur"] * 1000))
            except Exception as e:
                print(f"  [警告] {seg['id']} 主画面失败，使用备用页: {str(e)[:120]}")
                fallback = seg.get("html")
                if fallback:
                    page.goto(file_url(fallback), wait_until="load")
                    page.wait_for_timeout(int(seg["dur"] * 1000))

            ctx.close()
            webm = RAW / f"{seg['id']}.webm"
            video.save_as(str(webm))
            print(f"  录制完成: {seg['id']} ({webm.stat().st_size/1e6:.1f} MB)")
            seg["webm"] = webm
        browser.close()

    print("[3/4] 合成配音并转码 MP4 …")
    for seg in SEGMENTS:
        out = VIDEO / f"_seg_{seg['id']}.mp4"
        cmd = [
            FFMPEG, "-y", "-loglevel", "error",
            "-i", str(seg["webm"]), "-i", str(seg["mp3"]),
            "-af", "apad", "-shortest",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
            "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "128k", "-ar", "44100", "-ac", "2",
            "-movflags", "+faststart", str(out),
        ]
        subprocess.run(cmd, check=True)
        mp4s.append(out)
        print(f"  合成: {out.name} ({dur(out):.1f}s)")

    print("[4/4] 拼接最终视频 …")
    listfile = VIDEO / "_concat.txt"
    listfile.write_text(
        "".join(f"file '{p.resolve().as_posix()}'\n" for p in mp4s), encoding="utf-8"
    )
    final = VIDEO / "班级_花卉识别系统_演示.mp4"
    subprocess.run([
        FFMPEG, "-y", "-loglevel", "error", "-f", "concat", "-safe", "0",
        "-i", str(listfile), "-c", "copy", "-movflags", "+faststart", str(final),
    ], check=True)
    print(f"完成: {final}  |  时长 {dur(final)/60:.2f} 分钟  |  {final.stat().st_size/1e6:.1f} MB")


if __name__ == "__main__":
    main()
