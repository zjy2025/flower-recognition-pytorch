# 花卉识别系统（基于 PyTorch 的智能视觉应用）

一个完整的图像分类项目：使用真实公开花卉数据集，以 PyTorch 训练 ResNet18 迁移学习模型，通过 TensorBoard 记录训练过程，并用 Flask + 原生前端实现上传图片的实时推理展示。

## 项目简介

- **任务**：五类花卉图像分类（雏菊 daisy、蒲公英 dandelion、玫瑰 roses、向日葵 sunflowers、郁金香 tulips）
- **数据**：五分类花卉识别数据集，2671 张真实图片，按 SHA-256 去重后 2667 张，分层划分 train/val/test = 7:1.5:1.5
- **模型**：E1 自建轻量 CNN 基线；E2 ResNet18 冻结主干迁移学习；E3 ResNet18 全量微调（最终模型）
- **可视化**：TensorBoard 记录 Loss / Accuracy / LearningRate，三组独立实验对比
- **前端**：上传图片 → 后端调用 best_model.pth 实时推理 → 返回类别、置信度、Top-3 与耗时

## 开源平台项目链接

> 待本人上传 GitHub / Gitee / GitLab 后填写（见 source_repository.txt）。
> 链接：https://github.com/<你的用户名>/flower-classification-pytorch

## 环境安装

```bash
# Python 3.10+（本项目实测 Python 3.13）
python -m venv .venv
# Windows: .venv\Scripts\activate    Linux/Mac: source .venv/bin/activate
pip install -r requirements.txt
```

主要依赖：torch 2.6.0、torchvision 0.21.0、tensorboard、flask、pillow、scikit-learn、matplotlib、numpy、pandas。

## 数据集获取与整理

数据集来源：AtomGit / GitCode 开源数据集「五分类花卉识别数据集」（2671 张，MIT 许可）。
链接：https://gitcode.com/open-source-toolkit/fe30d

```bash
# 若需从原始数据重建划分（原始 flower.zip 放于 _data/flower_ds/ 下）
python src/prepare_data.py
```

整理结果位于 `dataset/`：

```
dataset/
├─ train/<class>/*.jpg
├─ val/<class>/*.jpg
├─ test/<class>/*.jpg
├─ samples/           # 10 张样例图
└─ dataset_manifest.csv   # 划分清单（含 SHA-256 去重依据）
```

## 模型训练

```bash
# E1 基线 CNN
python src/train.py --exp E1_baseline_cnn --model simplecnn --img 128 --epochs 12 --lr 1e-3 --pretrained 0 --augment 1
# E2 ResNet18 冻结主干
python src/train.py --exp E2_resnet18_frozen --model resnet18 --img 224 --epochs 12 --lr 1e-3 --pretrained 1 --freeze 1 --augment 1
# E3 ResNet18 全量微调（最佳模型）
python src/train.py --exp E3_resnet18_finetune --model resnet18 --img 224 --epochs 15 --lr 3e-4 --pretrained 1 --freeze 0 --augment 1
```

最佳权重按验证集准确率保存为 `models/best_model.pth`。

## 模型评估

```bash
python src/evaluate.py
```

输出测试集 Top-1 准确率、Macro P/R/F1、混淆矩阵（`models/eval_results.json`）与正确/错误案例（`models/case_studies.json`）。

## TensorBoard

```bash
tensorboard --logdir runs --port 6006
# 浏览器打开 http://localhost:6006
```

三组日志目录：`E1_baseline_cnn`、`E2_resnet18_frozen`、`E3_resnet18_finetune`。

## 单张图片推理

```bash
python src/predict.py dataset/samples/01_daisy_daisy_01.jpg
```

## 前端启动

```bash
python src/app.py
# 浏览器打开 http://127.0.0.1:5000
```

接口：`GET /`、`POST /predict`、`GET /health`、`GET /model-info`。

## 模型文件说明

- `models/best_model.pth`：最佳权重（state_dict + 类别映射 + 预处理参数 + best_epoch）
- `models/model_config.json`：模型名称、类别顺序、输入尺寸、归一化参数、参数量
- `src/model.py`：模型结构唯一定义，训练与推理共同导入
- 加载方式见 `src/predict.py` 的 `load_model()`

## 生成报告图表

```bash
python src/make_figures.py
```

从 TensorBoard 日志与评估结果生成 `docs/figures/` 下的类别分布图、训练曲线、混淆矩阵。

## 已知问题

- 类别分布不完全均衡（roses 300 张，其余 400~650 张），已通过数据增强与迁移学习缓解。
- CPU 训练较慢，若有 GPU 可将 `device` 改为 cuda 并增大 batch。
- 预训练权重首次训练需联网下载 ResNet18_Weights，之后走本地缓存。

## AI 工具使用说明

本项目在开发过程中使用生成式 AI 辅助编写部分代码与撰写报告文字；所有数据获取、模型训练、指标计算、推理验证均由项目实际运行环境完成，作者已理解并能解释与复现全部提交代码。
