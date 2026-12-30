# 花卉图像分类系统（PyTorch 迁移学习与多模型实验对比）

深度学习案例课程项目：基于真实公开数据集 **CIFAR-100 官方 `flowers` 超类子集**（5 类、3000 张真实图像），完成数据清洗与无泄漏划分、PyTorch 迁移学习训练（ResNet18 与 MobileNetV2 对照）、TensorBoard 实验对比、按验证集准确率选择最佳权重、单图推理、Flask 后端与原生 HTML/CSS/JS 前端实时预测。

> **开源仓库链接**：https://github.com/dragonlonggg/flower-image-classification-pytorch.git （公开，含完整源码与提交历史；同时见 `source_repository.txt`）。

## 1. 项目简介

- **输入**：单张 JPG/PNG/WEBP/BMP 花卉图片（≤10 MB）。
- **输出**：预测类别（兰花 orchid / 罂粟花 poppy / 玫瑰 rose / 向日葵 sunflower / 郁金香 tulip）、置信度、Top-3 结果、推理耗时、模型名称与版本。
- **真实性**：前端只负责上传与渲染，所有预测结果均由本机保存的 `models/best_model.pth` 通过 Flask `/predict` 接口实时推理得到，不写死结果、不调用在线大模型接口。
- **实验对照**：3 组独立训练日志位于 `runs/`，均来自真实训练。

## 2. 环境安装

本机实测环境（CPU 训练，无可用 CUDA）：

| 组件 | 版本 |
|---|---|
| OS | Windows（Python 3.11） |
| Python | 3.11 |
| PyTorch | 2.16.0+cpu |
| torchvision | 0.29.2+cpu |
| TensorBoard | 2.22.0 |
| Flask | 3.1.3 |
| Pillow / NumPy / scikit-learn / matplotlib / pandas / requests | 12.2.0 / 2.4.4 / 1.8.0 / 3.10.8 / 3.0.2 / 2.33.1 |

```bash
# Windows（PowerShell）
python -m venv .venv
.venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt

# Linux / macOS
python3 -m venv .venv
source .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

若机器具备匹配的 NVIDIA 驱动，可去掉 `--index-url` 安装 CUDA 版 PyTorch；代码会自动优先使用 `cuda`。

## 3. 数据集获取与清洗

官方来源：University of Toronto, https://www.cs.toronto.edu/~kriz/cifar.html
下载地址：https://cave.cs.toronto.edu/kriz/cifar-100-python.tar.gz （161 MB，MD5 `eb9058c3a382ffc7106e4002c42a8d85`）
引用：Alex Krizhevsky, *Learning Multiple Layers of Features from Tiny Images*, 2009。
授权与使用限制：官网未提供 SPDX 许可证，要求引用上述技术报告，限学术研究使用；母集 80M Tiny Images 已于 2020 年被 MIT 下架，故本项目仅用于课程非商业研究，不二次分发全量原始归档。

筛选范围与依据：仅取官方 coarse label `flowers` 对应的 5 个 fine label（54 orchid、62 poppy、70 rose、82 sunflower、92 tulip），每类 600 张，共 3000 张 32×32 RGB 真实图像。

```bash
python src/prepare_data.py --download
```

脚本完成：MD5 校验 → 解析官方 pickle → RGB 统一与解码检查 → SHA-256 精确去重 + dHash（Hamming ≤ 2）近重复全局聚类去重 → **先去重再划分**（官方 train 500/类分层 80/20 为 train/val；官方 test 100/类为独立 test）→ 断言三集合无 SHA-256 与近重复交叉 → 输出 `dataset/dataset_manifest.csv`、`dataset/dataset_stats.json`、`dataset/splits/`、`dataset/samples/`（15 张带类别标注样例及拼图）。

**现场验收用独立图片**：`dataset/demo_images/` 提供 3 张来自 Pixabay / Pexels 的真实花卉照片（玫瑰、向日葵、郁金香各 1 张），完全不参与训练、验证与测试；已校验与 manifest 2990 张样本 SHA-256 零重复、dHash 最小汉明距离 ≥15（近重复阈值为 2）。详见该目录 `现场验证图片说明.txt`、`demo_images_meta.json` 与 `demo_contact_sheet.png`。现场可直接上传这 3 张图片验证本地模型实时推理。

## 4. 模型训练（3 组独立实验）

```bash
python src/train.py --exp resnet18_lr001_aug
python src/train.py --exp resnet18_lr001_noaug
python src/train.py --exp mobilenet_lr0005
```

| 实验名（与 `runs/` 目录一致） | 模型 | 预训练 | 学习率 | 数据增强 | Epoch / Batch |
|---|---|---|---|---|---|
| `resnet18_lr001_aug` | ResNet18 | ImageNet | 1e-3 | 开 | 15 / 32 |
| `resnet18_lr001_noaug` | ResNet18 | ImageNet | 1e-3 | 关 | 15 / 32 |
| `mobilenet_lr0005` | MobileNetV2 | ImageNet | 5e-4 | 开 | 15 / 32 |

统一配置：`seed=42`、`CrossEntropyLoss(label_smoothing=0.05)`、`AdamW(weight_decay=1e-4)`、`CosineAnnealingLR`、输入 `3×224×224`、ImageNet 归一化。按验证集准确率（并列取更低 val_loss）保存 `models/best_model.pth`，并保留每组实验最优权重与 `runs/<exp>/history.csv`。

## 5. 模型评估与单图推理

```bash
python src/evaluate.py --checkpoint models/best_model.pth
python src/predict.py --image dataset/samples/orchid_train_00167.png --checkpoint models/best_model.pth
```

评估输出测试集 Accuracy、Top-3、Macro-P/R/F1、混淆矩阵、正确与错误案例，图表保存于 `report/figures/`。样例文件名请按 `dataset/samples/` 实际文件调整。

## 6. TensorBoard

```bash
tensorboard --logdir runs --port 6006
# 浏览器打开 http://127.0.0.1:6006
```

每个实验记录：`Loss/train`、`Loss/val`、`Accuracy/train`、`Accuracy/val`、`LearningRate`，以及超参数文本。

## 7. 后端与前端启动

```bash
python src/app.py --host 127.0.0.1 --port 5000
# 浏览器打开 http://127.0.0.1:5000
```

接口：

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/` | 前端页面 |
| GET | `/health` | 服务与模型加载状态 |
| GET | `/model-info` | 模型名称、版本、类别与输入尺寸 |
| POST | `/predict` | `multipart/form-data` 字段 `file`，返回类别、置信度、Top-3、耗时、模型信息 |

```bash
curl http://127.0.0.1:5000/health
curl -F "file=@dataset/samples/tulip_train_00070.png" http://127.0.0.1:5000/predict
```

前端支持文件上传/拖拽/摄像头采集、预览、格式与 10 MB 大小校验、加载/成功/失败状态、Top-3、推理耗时与“重新选择/再次预测”。异常输入（空文件、超大文件、改扩展名的非图片、损坏图片）返回 400/413/415 JSON 错误信息；模型缺失时 `/health` 与 `/predict` 返回明确 503 错误。

## 8. 模型说明

- `models/best_model.pth`：3 组实验中验证集准确率最高的 checkpoint（本次为 `mobilenet_lr0005` 第 15 Epoch，MobileNetV2，`flower-classifier-v1.0`），含 `state_dict` 与 `arch`、`class_names`、`input_size`、归一化参数、`epoch`、指标与版本信息；每组实验各自的最优权重另存为 `models/<exp>_best.pth`。
- `models/model_config.json`：类别顺序与预处理参数；`src/model.py` 为训练/评估/推理/后端共用的唯一模型定义与加载入口。
- 加载示例：

```python
from src.model import BEST_MODEL_PATH, load_checkpoint
model, ckpt = load_checkpoint(BEST_MODEL_PATH, device="cpu")
```

## 9. 已知问题

1. CIFAR-100 原图仅 32×32，训练时经插值放大到 224×224；对高分辨率、复杂背景或训练类别之外的真实花卉照片，泛化能力有限，低置信度时页面会提示人工复核。
2. 数据集存在近重复图片，已通过 SHA-256 + dHash 全局去重并在划分后断言零交叉；实际剔除数量见 `dataset/dataset_stats.json`。
3. 原始 161 MB 归档保存在 `dataset/raw/`，体积较大，提交压缩包时可排除该目录；运行 `python src/prepare_data.py --download` 可重新下载并复现划分。
4. `video/花卉图像分类系统_演示.mp4`（5 分 43 秒，1920×1200，已合入本人配音的真实运行演示，画面与口播逐段对齐）已备好，把成片上传课程平台或网盘后，将真实链接填入 `video/演示视频链接.txt` 第一行。
5. `source_repository.txt` 已填写真实公开仓库地址；如需改名或迁移仓库，请同步更新本文件、报告与 Git 远程地址。
