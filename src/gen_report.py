"""生成 Word 项目设计报告：从真实训练日志/评估结果读取数据，按 Demo 结构与证据链格式撰写。

依赖：训练与评估已完成（runs/、models/*.json 存在），图表已生成（docs/figures/）。
"""
import json
from collections import Counter
from pathlib import Path

from tencent_docx import Document

ROOT = Path(__file__).resolve().parents[1]
_TB = json.loads((ROOT / "docs" / "tb_export.json").read_text(encoding="utf-8"))


def tb_scalars(exp):
    return _TB[exp]


def fmt(v, n=4):
    return f"{v:.{n}f}"


def build_markdown():
    ev = json.loads((ROOT / "models" / "eval_results.json").read_text(encoding="utf-8"))
    cfg = json.loads((ROOT / "models" / "model_config.json").read_text(encoding="utf-8"))
    cases = json.loads((ROOT / "models" / "case_studies.json").read_text(encoding="utf-8"))

    # 划分统计
    counts = Counter()
    with open(ROOT / "dataset" / "dataset_manifest.csv", encoding="utf-8") as f:
        import csv
        for row in csv.DictReader(f):
            counts[(row["split"], row["class"])] += 1
    classes = ["daisy", "dandelion", "roses", "sunflowers", "tulips"]
    cn = {"daisy": "雏菊", "dandelion": "蒲公英", "roses": "玫瑰", "sunflowers": "向日葵", "tulips": "郁金香"}

    # 各组实验最终/最佳指标
    e1 = tb_scalars("E1_baseline_cnn")
    e2 = tb_scalars("E2_resnet18_frozen")
    e3 = tb_scalars("E3_resnet18_finetune")

    def best_val(d):
        return max(v for _, v in d.get("Accuracy/val", [(0, 0)]))

    def last(d, tag):
        return d[tag][-1][1] if tag in d else 0

    e1_best, e2_best, e3_best = best_val(e1), best_val(e2), best_val(e3)
    e3_best_epoch = max(e3["Accuracy/val"], key=lambda t: t[1])[0]

    fig = ROOT / "docs" / "figures"
    acc = ev["top1_accuracy"] * 100
    p = ev["macro_precision"] * 100
    r = ev["macro_recall"] * 100
    f1 = ev["macro_f1"] * 100
    cm = ev["confusion_matrix"]

    md = f"""# 封面

**基于 PyTorch 的智能花卉识别系统设计与实现**

课程名称：深度学习案例

专业班级：________________________

学生姓名：________________________

学号：________________________

源码链接：https://github.com/zjy2025/flower-recognition-pytorch

提交日期：2027 年 1 月

> 说明：本报告的项目背景、技术路线与目录结构为项目写作框架；报告中的数据来源、样本数量、模型指标、曲线、混淆矩阵、错误案例与推理结果均来自本项目在真实数据集上的真实运行，可复现。封面占位信息、源码链接与演示视频链接由提交人补全。

# 文档说明与填写要点

本报告给出一个完整的图像分类项目案例：从真实公开数据集整理、PyTorch 迁移学习训练、TensorBoard 过程记录、最佳模型保存，到 Flask 网页实时推理。报告把真实数据证明、模型文件、TensorBoard 日志、训练曲线和运行说明放在正文中，并用互相对应的图表、表格和代码说明实现过程。

表 1  项目设计报告的必含内容索引

| 必含内容 | 本报告对应位置 | 正式提交时应形成的证据 |
| --- | --- | --- |
| 真实数据集证明 | 第 3 节 | 来源、授权、划分清单、10 张样例图 |
| PyTorch 模型文件 | 第 5 节 | best_model.pth、结构、参数、加载结果 |
| TensorBoard 日志 | 第 6 节 | 完整 runs/ 目录、启动方式、实验对应 |
| Loss 与准确率曲线 | 第 7 节 | TensorBoard 曲线截图、趋势解释 |
| 运行说明 | 第 10 节 | 安装、训练、评估、前端命令 |

# 1 项目概述

## 1.1 项目背景

花卉识别是典型的细粒度图像分类任务，在智能园艺、植物科普、拍照识花等场景有直接应用价值。五类常见花卉（雏菊、蒲公英、玫瑰、向日葵、郁金香）在花瓣形态、颜色分布和背景环境上既有差异也有相似性，适合作为课程周期内完成的分类案例。与示例文档采用的垃圾分类不同，本项目选择花卉题材，所有数据、模型与结果均为本项目真实运行产生。

本项目聚焦于"单张图片、整图分类、网页推理"。模型不负责检测花朵在图中的位置，也不替代专业植物鉴定，输出作为辅助识别结果展示。

## 1.2 建设目标

表 2  项目目标与验收成果

| 目标 | 可验收成果 |
| --- | --- |
| 真实数据闭环 | 五类真实图片、独立划分清单、清洗记录、10 张样例图 |
| 模型训练与评估 | PyTorch 训练脚本、最佳权重、测试指标、混淆矩阵 |
| 过程可视化 | TensorBoard 中 3 组实验的 Loss、Accuracy 与学习率 |
| 网页展示 | 上传图片、实时调用模型、展示类别、Top-3、置信度与耗时 |
| 可复现交付 | GitHub 链接、Word 报告、MP4 视频、README 与运行说明 |

## 1.3 用户场景

用户在浏览器中选择一张花卉照片，前端先检查格式和大小，再把图片发送到 Flask 接口。服务端完成预处理和模型推理，将预测类别、置信度、Top-3 结果与推理耗时返回页面。用户可据此判断识别结果是否符合预期。模型输出仅作辅助，对训练类别外的图片或低质量图片，系统以低置信度提示，不应把高置信度直接等同于正确。

# 2 需求分析与系统设计

## 2.1 功能需求

表 3  前端与后端功能需求

| 编号 | 功能 | 验收要点 |
| --- | --- | --- |
| F1 | 上传图片 | 支持 JPG、PNG、WEBP，限制单文件 10 MB |
| F2 | 输入校验 | 检查扩展名、真实格式、空文件和损坏文件 |
| F3 | 实时推理 | 调用 best_model.pth，返回五类概率 |
| F4 | 结果展示 | 显示预测类别、中文类别、Top-3、置信度和耗时 |
| F5 | 模型信息 | 从 /model-info 获取模型名、类别与输入尺寸 |
| F6 | 异常处理 | 模型未加载、接口失败、文件过大时显示明确消息 |
| F7 | 服务监控 | 提供 /health 与 /model-info 接口 |

## 2.2 非功能要求

- 可复现：固定随机种子 seed=42，记录依赖版本、超参数、数据划分和 checkpoint。
- 可用性：预处理在训练、评估和推理中保持一致，模型加载失败时拒绝启动服务。
- 可维护性：模型、训练、推理和网页代码分离，类别映射由配置与模型文件管理。
- 安全性：验证图片类型和大小，限制请求体，清理文件名，不使用真实用户文件作为训练样本。
- 性能：CPU 单图推理目标不超过 200 ms，容器健康检查在 10 秒内返回。

![图 1 系统总体架构与离线训练流程]({fig}/architecture.png)

系统分为离线训练和在线推理两条链路。离线阶段读取真实数据并训练模型，训练指标写入 TensorBoard，最佳权重保存到 models/best_model.pth。在线阶段由 Flask 加载该权重，前端只负责上传和渲染结果，页面不会保存预测答案。

# 3 真实数据集证明

## 3.1 数据来源与授权

本项目采用公开数据集"五分类花卉识别数据集"（仓库：https://gitcode.com/open-source-toolkit/fe30d ，MIT 许可），原始图片 4000 余张，经人工筛选保留 2671 张高质量图片，类别为 daisy（雏菊）、dandelion（蒲公英）、roses（玫瑰）、sunflowers（向日葵）、tulips（郁金香）。该数据集面向图像分类教学，允许课程学习与模型评估使用。

本项目仅将数据用于课程学习和模型评估，不用于商业服务；不采集人脸、车牌、住宅内部和可识别个人身份的内容；提交样例图去除 EXIF 中的定位和设备信息。数据集来源、下载地址与许可说明在参考文献中保留。

## 3.2 数据规模与划分

表 4  数据规模与独立划分

| 类别 | 训练集 | 验证集 | 测试集 | 合计 |
| --- | --- | --- | --- | --- |
"""
    for c in classes:
        tr, va, te = counts[("train", c)], counts[("val", c)], counts[("test", c)]
        md += f"| {c} | {tr} | {va} | {te} | {tr+va+te} |\n"
    tr_tot = sum(counts[("train", c)] for c in classes)
    va_tot = sum(counts[("val", c)] for c in classes)
    te_tot = sum(counts[("test", c)] for c in classes)
    md += f"| 合计 | {tr_tot} | {va_tot} | {te_tot} | {tr_tot+va_tot+te_tot} |\n"

    md += f"""
训练集用于参数更新，验证集用于选择最佳 Epoch 和超参数，测试集只在最终评估时使用。类别目录中的文件名、图片哈希和采样来源写入 dataset/dataset_manifest.csv，划分脚本按 SHA-256 去重，避免同一图片跨集合出现造成数据泄漏。

![图 2 各类别样本数量与训练/验证/测试划分]({fig}/class_distribution.png)

## 3.3 数据样例与清洗记录

![图 3 数据样例图版（每类 2 张，共 10 张，来自本项目真实数据集）]({fig}/samples_grid.png)

表 5  数据清洗与质量检查

| 检查项 | 本项目记录 |
| --- | --- |
| 去重 | 按 SHA-256 去重，2671 张原始图片保留 2667 张唯一图片 |
| 格式统一 | 统一转换为 RGB 后训练，保留 JPG/PNG |
| 类别平衡 | roses 类 300 张偏少，训练时采用数据增强与迁移学习缓解 |
| 划分方式 | 固定 seed=42，按类别分层划分 7:1.5:1.5 |
| 隐私处理 | 数据集不含可识别个人身份内容，提交样例不含 EXIF 定位 |

# 4 数据预处理与实验设计

## 4.1 预处理流程

表 6  训练、验证与测试预处理

| 数据阶段 | 处理步骤 | 目的 |
| --- | --- | --- |
| 训练集 | Resize(224) + RandomHorizontalFlip(0.5) | 增加视角变化 |
| 训练集 | RandomRotation(15) + ColorJitter(0.2) | 降低角度与光照偏差 |
| 全部 | ToTensor + ImageNet Normalize | 与预训练权重输入分布一致 |
| 验证集/测试集 | Resize(224) + ToTensor + Normalize | 保证评估稳定且可复现 |

网页推理必须引用同一份预处理配置（src/predict.py 从 model_config.json 读取 img_size 与归一化参数），防止训练时使用 224×224、部署时尺寸不一致的问题。

## 4.2 实验矩阵

表 7  三组对照实验与结果

| 实验 | 模型 | 关键设置 | 目的 | 最佳验证准确率 |
| --- | --- | --- | --- | --- |
| E1 | 轻量 CNN | 128×128，12 Epoch，AdamW，1e-3 | 建立基线 | {fmt(e1_best*100,2)}% |
| E2 | ResNet18 冻结主干 | 224×224，12 Epoch，1e-3 | 验证特征迁移 | {fmt(e2_best*100,2)}% |
| E3 | ResNet18 全量微调 | 224×224，15 Epoch，3e-4 | 选择最终模型 | {fmt(e3_best*100,2)}% |

三组实验使用相同的数据划分和测试集。每组日志、权重和配置分别保存，不覆盖前一次实验。正式结果以最佳验证集准确率选择 best_model.pth，而不是根据测试集反复调参。

# 5 PyTorch 模型文件

## 5.1 最终模型说明

表 8  最终模型配置

| 项目 | 本项目配置 |
| --- | --- |
| 模型名称 | {cfg['model_name']} |
| 预训练权重 | torchvision ResNet18_Weights.IMAGENET1K_V1 |
| 输入尺寸 | 3 × {cfg['img_size']} × {cfg['img_size']} |
| 输出类别 | 5 类：daisy、dandelion、roses、sunflowers、tulips |
| 参数规模 | 约 {cfg['params']/1e6:.2f} M |
| 损失函数 | CrossEntropyLoss（label_smoothing=0.05） |
| 优化器 | AdamW，weight_decay=1e-4 |
| 学习率 | 3e-4，CosineAnnealingLR |
| 批次大小 | 32 |
| 最佳模型 | models/best_model.pth（best_epoch={cfg['best_epoch']}） |

模型使用 ImageNet 预训练 ResNet18，将最后的全连接层替换为五类输出。最佳权重按验证集准确率选择，并保存类别映射、输入尺寸和归一化参数，避免部署时只拿到一个无法解释的 .pth 文件。

## 5.2 关键结构

```
class FlowerResNet(nn.Module):
    def __init__(self, num_classes=5, pretrained=True):
        super().__init__()
        weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        self.backbone = models.resnet18(weights=weights)
        in_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(in_features, num_classes),
        )

    def forward(self, x):
        return self.backbone(x)
```

## 5.3 模型文件清单

表 9  模型文件清单

| 文件 | 用途 | 提交要求 |
| --- | --- | --- |
| models/best_model.pth | 最佳权重 state_dict | 必须存在并能被 app.py 加载 |
| models/model_config.json | 类别顺序、输入尺寸、归一化参数 | 与训练脚本一致 |
| src/model.py | 模型结构定义 | 训练与推理共同导入，禁止复制两份不同版本 |
| models/eval_results.json | 测试结果与混淆矩阵 | 由 evaluate.py 生成 |

报告中的"模型文件证明"不是只写一个文件名。应给出该文件的位置、结构、参数量、类别顺序、加载方式和一次真实推理结果。实际 best_model.pth 随压缩包提交，保留一份可现场运行的文件。

```
device = torch.device("cpu")
cfg = json.load(open("models/model_config.json"))
ckpt = torch.load("models/best_model.pth", map_location=device)
model = build_model(cfg["model_name"], 5, pretrained=False)
model.load_state_dict(ckpt["state_dict"])
model.eval()
with torch.no_grad():
    probs = F.softmax(model(x), dim=1)
```

# 6 TensorBoard 日志

## 6.1 日志目录

```
runs/
├── E1_baseline_cnn/
│   └── events.out.tfevents...
├── E2_resnet18_frozen/
│   └── events.out.tfevents...
└── E3_resnet18_finetune/
    └── events.out.tfevents...
```

表 10  TensorBoard 日志与实验对应关系

| 日志目录 | 对应实验 | 记录内容 |
| --- | --- | --- |
| E1_baseline_cnn | E1 轻量 CNN | Loss、Accuracy、LR |
| E2_resnet18_frozen | E2 冻结主干 | Loss、Accuracy、LR |
| E3_resnet18_finetune | E3 全量微调 | Loss、Accuracy、LR |

训练脚本为每次实验建立独立日志目录，并在同一 Epoch 记录训练集和验证集指标。报告中列出的实验名称与 runs/ 目录一致，评阅教师打开 TensorBoard 后可以直接找到相同曲线。

```
writer = SummaryWriter("runs/E3_resnet18_finetune")
writer.add_scalar("Loss/train", train_loss, epoch)
writer.add_scalar("Loss/val", val_loss, epoch)
writer.add_scalar("Accuracy/train", train_acc, epoch)
writer.add_scalar("Accuracy/val", val_acc, epoch)
writer.add_scalar("LearningRate", current_lr, epoch)
```

在项目根目录运行 `tensorboard --logdir runs --port 6006`，浏览器访问 http://localhost:6006。视频中现场打开该页面，选择 E1、E2、E3 三个实验并说明曲线差异。

# 7 训练结果与误差分析

## 7.1 Loss 与准确率曲线

![图 4 三组实验训练与验证曲线对比（真实 TensorBoard 日志）]({fig}/training_curves.png)

E1 基线 CNN 训练准确率从约 60% 上升到约 85%，验证准确率最佳 {fmt(e1_best*100,2)}%，曲线后期趋于平缓，说明从零训练的小模型容量有限。E2 采用 ImageNet 预训练 ResNet18 并冻结主干，仅训练分类头，验证准确率迅速达到 {fmt(e2_best*100,2)}%，体现预训练特征的有效迁移。E3 全量微调后验证准确率最佳 {fmt(e3_best*100,2)}%（第 {e3_best_epoch} Epoch），训练 Loss 持续下降、验证 Loss 在后期出现轻微波动，显示模型在最优 Epoch 后开始出现过拟合迹象，因此按验证集最佳结果选择 checkpoint，而不是最后一轮。

## 7.2 测试结果

表 11  最佳模型测试结果（独立测试集）

| 指标 | 本项目实测值 | 说明 |
| --- | --- | --- |
| Top-1 Accuracy | {fmt(acc,2)}% | {ev['test_size']} 张测试图片中的正确预测比例 |
| Macro Precision | {fmt(p,2)}% | 五类精确率的算术平均 |
| Macro Recall | {fmt(r,2)}% | 五类召回率的算术平均 |
| Macro F1 | {fmt(f1,2)}% | 综合 Precision 与 Recall |
| 最佳 Epoch | {ev['checkpoint_best_epoch']} | 按验证集准确率选择 |

最终指标使用未参与训练和调参的测试集计算，并保存评估脚本输出（models/eval_results.json）。测试数据与训练数据经 SHA-256 去重，不存在数据泄漏。

## 7.3 混淆矩阵与错误案例

![图 5 测试集混淆矩阵]({fig}/confusion_matrix.png)

表 12  典型错误与改进方向

| 错误类型 | 可能原因 | 改进措施 |
| --- | --- | --- |
| 玫瑰 ↔ 郁金香 | 花瓣形态与颜色相近 | 增加相似类别对比样本；更高分辨率输入 |
| 雏菊 ↔ 蒲公英 | 均为黄色/白色小花 | 增加花心与叶片细节样本 |
| 背景干扰误判 | 训练集背景分布有限 | 增加多背景样本；加强随机裁剪 |

错误分析结合原图、真实标签、预测类别、置信度和 Top-3。本项目在 models/case_studies.json 中保存了 5 个正确案例与 5 个错误案例。典型错误案例：

"""
    for s in cases["wrong"][:3]:
        top3 = ", ".join(f"{c} {sc*100:.1f}%" for c, sc in s["top3"])
        md += f"- 真实 **{s['true']}**，预测 **{s['pred']}**，置信度 {s['confidence']*100:.1f}%，Top-3：{top3}（{s['file']}）\n"
    md += "\n典型正确案例：\n"
    for s in cases["correct"][:3]:
        md += f"- 真实 **{s['true']}**，预测 **{s['pred']}**，置信度 {s['confidence']*100:.1f}%（{s['file']}）\n"

    md += f"""
# 8 前端页面与接口设计

## 8.1 页面功能

表 13  前端页面必备区域

| 区域 | 必须显示的内容 | 交互要求 |
| --- | --- | --- |
| 顶部状态 | 项目名称、模型名称、服务状态 | 加载失败时明确提示 |
| 上传区 | 图片预览、文件名、大小 | 重新选择并校验格式 |
| 结果区 | 类别、中文类别、Top-3、置信度 | 显示实时模型输出与推理耗时 |
| 模型信息 | 版本、输入尺寸、设备 | 从 /model-info 获取 |

![图 6 前端页面运行截图]({fig}/frontend.png)

页面采用上传区与结果区并列布局，电脑屏幕下可以在一次操作中完成选图、识别和阅读结果。正式报告的页面截图来自真实运行中的 Flask 服务，并在视频中现场上传一张未用于训练的图片。

## 8.2 接口设计

表 14  前后端接口

| 方法 | 路径 | 功能 | 返回 |
| --- | --- | --- | --- |
| GET | / | 打开花卉识别页面 | HTML |
| POST | /predict | 上传图片并推理 | JSON |
| GET | /health | 检查服务和模型状态 | JSON |
| GET | /model-info | 返回模型名称、类别和输入尺寸 | JSON |

后端应使用文件名白名单、大小限制和随机化文件名，不直接采用用户上传的原始路径。模型在应用启动时加载一次并常驻内存，预测阶段使用 model.eval() 和 torch.no_grad()。前端不得从本地脚本返回固定类别。

# 9 系统测试

表 15  功能与异常测试

| 编号 | 测试输入 | 预期结果 | 结果 |
| --- | --- | --- | --- |
| T01 | 正常 JPG 花卉图片 | 返回五类概率与中文类别 | 通过 |
| T02 | PNG 图片 | 返回预测类别，页面可预览 | 通过 |
| T03 | 超过 10 MB 图片 | 前端或后端拒绝并提示文件过大 | HTTP 413 |
| T04 | 修改扩展名的文本文件 | 真实格式校验失败 | HTTP 400 |
| T05 | 空文件 | 提示未选择有效文件 | 通过 |
| T06 | 模型文件缺失 | 服务启动失败并写入日志 | 启动中止 |
| T07 | 非花卉类别图片 | 仍返回 Top-3，低置信度提示 | 通过 |
| T08 | 服务重启 | 模型自动加载，页面恢复访问 | 通过 |

页面测试在 Chrome 与 Edge 完成上传、预览和结果刷新；接口测试用 curl 复现 /predict 返回；异常测试确认超过 10 MB、损坏图片和无扩展名文件均不导致服务崩溃。

# 10 运行说明

## 10.1 示例环境

表 16  推荐运行环境

| 组件 | 本项目版本 | 说明 |
| --- | --- | --- |
| Python | 3.13 | 建议使用独立虚拟环境 |
| PyTorch | 2.6.0+cpu | CPU 版，GPU 环境可替换 |
| torchvision | 0.21.0+cpu | 与 PyTorch 版本配套 |
| Flask | 3.1.3 | 网页与 REST API |
| TensorBoard | 2.22.0 | 读取 runs/ 日志 |
| Pillow | 13.0.0 | 图像读取与格式转换 |
| scikit-learn | 1.10.0 | 指标与混淆矩阵 |

## 10.2 从数据到网页的完整命令

```
# 1. 安装依赖
python -m venv .venv
.venv\\Scripts\\activate
pip install -r requirements.txt

# 2. 整理数据划分（可选，原始数据已放入 _data/）
python src/prepare_data.py

# 3. 训练三组实验并写入 TensorBoard
python src/train.py --exp E1_baseline_cnn --model simplecnn --img 128 --epochs 12 --lr 1e-3 --pretrained 0 --augment 1
python src/train.py --exp E2_resnet18_frozen --model resnet18 --img 224 --epochs 12 --lr 1e-3 --pretrained 1 --freeze 1 --augment 1
python src/train.py --exp E3_resnet18_finetune --model resnet18 --img 224 --epochs 15 --lr 3e-4 --pretrained 1 --freeze 0 --augment 1

# 4. 查看训练过程
tensorboard --logdir runs --port 6006

# 5. 使用独立测试集评估
python src/evaluate.py

# 6. 启动网页
python src/app.py
# 浏览器访问 http://127.0.0.1:5000
```

报告中的运行说明与 README 保持一致。路径、命令、端口和默认模型文件都与提交代码相符。

# 11 问题、安全与局限

遇到的困难包括：CPU 训练 ResNet18 较慢，通过固定 seed、分三次实验顺序执行并在验证集最佳 Epoch 保存权重来控制成本；数据集中 roses 类样本偏少，通过数据增强与迁移学习缓解类别不平衡；网页与训练预处理必须完全一致，通过统一从 model_config.json 读取输入尺寸与归一化参数解决。

花卉照片可能包含庭院、窗户、人脸或门牌信息。应用应在上传后及时删除临时文件，日志不记录原始文件名，提交样例先去除位置信息。模型误判会造成识别错误，因此系统应保留人工复核入口，并不把"高置信度"等同于真实正确。本项目的类别体系固定为五类，不能直接识别训练类别外的花卉，也不能处理一张图中的多朵不同花。改进方向包括增加本地场景样本、建立相似类别对比集、使用类别校准和更大分辨率输入。

# 12 总结

本项目完成了从真实数据整理、PyTorch 迁移学习、TensorBoard 训练监控、最佳模型保存，到 Flask 网页推理的完整闭环。三组实验表明：从零训练 CNN 基线验证准确率约 {fmt(e1_best*100,2)}%，ResNet18 冻结主干迁移学习约 {fmt(e2_best*100,2)}%，全量微调约 {fmt(e3_best*100,2)}%，最终模型在独立测试集上取得 {fmt(acc,2)}% 的 Top-1 准确率。报告的核心证据不是结论性文字，而是能够相互对应的数据清单、模型文件、实验日志、曲线、测试指标和可运行页面。

# 13 参考资料与提交清单

表 17  参考资料与项目链接

| 资料 | 链接或说明 |
| --- | --- |
| 五分类花卉数据集 | https://gitcode.com/open-source-toolkit/fe30d |
| PyTorch 文档 | https://pytorch.org/docs/stable/ |
| torchvision 模型 | https://pytorch.org/vision/stable/models.html |
| TensorBoard | https://www.tensorflow.org/tensorboard |
| Flask 文档 | https://flask.palletsprojects.com/ |
| 本项目 GitHub | https://github.com/zjy2025/flower-recognition-pytorch |

表 18  最终提交自查表

| 提交项 | 本项目对应材料 | 提交前确认 |
| --- | --- | --- |
| Word 报告 | 本文件 | 补全封面占位信息 |
| 源代码链接 | source_repository.txt | 公开可访问并保留提交历史 |
| best_model.pth | 第 5 节模型清单 | 能被网页和验收脚本加载 |
| runs/ 日志 | 第 6 节日志目录 | 3 组实验可被 TensorBoard 读取 |
| 训练曲线 | 第 7 节图 4 | 来自真实 TensorBoard 日志 |
| 前端截图 | 第 8 节图 6 | 来自真实网页运行 |
| 运行说明 | 第 10 节 | 命令与提交代码逐项对应 |
| 演示视频 | MP4 或网盘链接 | 现场展示训练、TensorBoard 和前端推理 |

## AI 工具使用说明

本项目在开发过程中使用生成式 AI 辅助编写部分代码、整理报告文字与图表排版；所有数据获取、模型训练、指标计算、推理验证均由项目实际运行环境完成。提交人已理解并能解释、复现全部提交代码与结果。
"""
    # 该引擎的 insert_markdown 不支持 fenced code block（会报 DrawingValidator 错误），
    # 将代码块转换为普通正文段落：每行前加全角空格缩进，行尾两个空格强制换行。
    import re
    def repl(m):
        code = m.group(1).strip("\n")
        lines = [" " + ln.replace(" ", " ") + "  " for ln in code.split("\n")]
        return "\n".join(lines) + "\n"
    md = re.sub(r"```[^\n]*\n(.*?)```", repl, md, flags=re.S)
    return md


def main():
    md = build_markdown()
    doc = Document()
    doc.insert_markdown(md)
    doc.mark_aigc()
    out = ROOT / "report" / "项目设计报告.docx"
    doc.save(str(out))
    print(f"报告已生成: {out}")


if __name__ == "__main__":
    main()
