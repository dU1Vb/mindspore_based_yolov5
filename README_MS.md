# YOLOv5 MindSpore 版本

<div align="center">
  <p>
    <strong>基于 MindSpore 框架的 YOLOv5 目标检测实现</strong>
  </p>
</div>

## 📋 简介

本项目是 YOLOv5 的 **MindSpore 版本实现**，将原 PyTorch 版本的 YOLOv5 迁移到 MindSpore 框架。本项目保持了与 PyTorch 版本相同的模型架构和训练流程，同时充分利用 MindSpore 的特性。

### 主要特性

- ✅ **完整的训练流程**：支持从零开始训练和迁移学习
- ✅ **验证和评估**：完整的验证流程，包括 mAP 计算和可视化
- ✅ **兼容性**：与 PyTorch 版本共享数据集配置和模型配置文件
- ✅ **纯 MindSpore 实现**：不依赖 PyTorch，完全基于 MindSpore 框架
- ✅ **易于使用**：简洁的 API 和命令行接口

### 与 PyTorch 版本的区别

| 特性 | PyTorch 版本 | MindSpore 版本 |
|------|-------------|---------------|
| 框架 | PyTorch | MindSpore |
| 训练脚本 | `train.py` | `train_ms.py` |
| 验证脚本 | `val.py` | `val_utils_ms.py` |
| 模型目录 | `models/` | `models_ms/` |
| 工具目录 | `utils/` | `utils_ms/` |
| 检查点格式 | `.pt` | `.ckpt` |
| 设备支持 | CUDA/CPU | GPU/CPU/Ascend |

## 🚀 快速开始

### 环境要求

- Python >= 3.7
- MindSpore >= 2.0.0
- 其他依赖见 `requirements.txt`

### 安装

#### 1. 安装 MindSpore

根据您的硬件平台选择对应的安装方式：

**CPU 版本：**
```bash
pip install https://ms-release.obs.cn-north-4.myhuaweicloud.com/2.0.0/MindSpore/cpu/x86_64/mindspore-2.0.0-cp39-cp39-linux_x86_64.whl --trusted-host ms-release.obs.cn-north-4.myhuaweicloud.com -i https://pypi.tuna.tsinghua.edu.cn/simple
```

**GPU 版本（CUDA 11.1）：**
```bash
pip install https://ms-release.obs.cn-north-4.myhuaweicloud.com/2.0.0/MindSpore/gpu/x86_64/cu111/mindspore_gpu-2.0.0-cp39-cp39-linux_x86_64.whl --trusted-host ms-release.obs.cn-north-4.myhuaweicloud.com -i https://pypi.tuna.tsinghua.edu.cn/simple
```

**Ascend 版本：**
请参考 [MindSpore 官方安装指南](https://www.mindspore.cn/install)

#### 2. 安装其他依赖

```bash
# 克隆仓库
git clone <repository-url>
cd msbased_yolov5

# 安装依赖（注意：会安装 PyTorch 相关依赖，但 MindSpore 版本不需要）
pip install numpy opencv-python pillow pyyaml matplotlib pandas seaborn
```

### 验证安装

运行测试脚本验证模型创建：

```bash
python test_model_ms.py
```

## 📖 使用指南

### 训练

使用 `train_ms.py` 进行模型训练：

```bash
# 基本训练（使用默认参数）
python train_ms.py

# 自定义参数训练
python train_ms.py \
    --cfg models/yolov5s.yaml \
    --data data/coco128.yaml \
    --hyp data/hyps/hyp.scratch-low.yaml \
    --epochs 100 \
    --batch-size 16 \
    --imgsz 640 \
    --device GPU \
    --project runs/train_ms \
    --name exp
```

#### 训练参数说明

| 参数 | 说明 | 默认值 |
|------|------|--------|
| `--cfg` | 模型配置文件路径 | `models/yolov5s.yaml` |
| `--data` | 数据集配置文件路径 | `data/coco128.yaml` |
| `--hyp` | 超参数配置文件路径 | `data/hyps/hyp.scratch-low.yaml` |
| `--epochs` | 训练轮数 | `1` |
| `--batch-size` | 批次大小 | `2` |
| `--imgsz` | 图像尺寸 | `640` |
| `--device` | 设备类型（CPU/GPU/Ascend） | `CPU` |
| `--project` | 项目保存目录 | `runs/train_ms` |
| `--name` | 实验名称 | `exp` |
| `--exist-ok` | 允许覆盖已存在的实验目录 | `False` |
| `--nosave` | 仅保存最终检查点 | `False` |
| `--val-batch-size` | 验证批次大小 | `1` |

### 验证

训练过程中会自动进行验证。也可以单独运行验证：

```bash
python val_ms.py \
    --weights runs/train_ms/exp/weights/best.ckpt \
    --data data/coco128.yaml \
    --imgsz 640 \
    --device GPU
```

### 测试模型

测试模型创建和前向传播：

```bash
python test_model_ms.py
```

## 📁 项目结构

```
msbased_yolov5/
├── train_ms.py              # MindSpore 训练脚本
├── val_ms.py                # MindSpore 验证脚本
├── val_utils_ms.py          # MindSpore 验证工具函数
├── test_model_ms.py         # 模型测试脚本
│
├── models_ms/                # MindSpore 模型定义
│   ├── __init__.py
│   ├── yolo.py              # YOLO 模型主文件
│   └── common.py            # 通用模型组件
│
├── utils_ms/                 # MindSpore 工具函数
│   ├── __init__.py
│   ├── loss.py              # 损失函数
│   └── dataloaders.py       # 数据加载器
│
├── models/                   # 模型配置文件（与 PyTorch 版本共享）
│   ├── yolov5s.yaml
│   ├── yolov5m.yaml
│   └── ...
│
├── data/                     # 数据集配置（与 PyTorch 版本共享）
│   ├── coco128.yaml
│   ├── coco.yaml
│   └── hyps/
│       └── hyp.scratch-low.yaml
│
└── runs/                     # 训练结果
    └── train_ms/            # MindSpore 训练结果
        └── exp/
            ├── weights/
            │   ├── best.ckpt
            │   └── last.ckpt
            ├── results.csv
            └── results.png
```

## 🔧 核心组件

### 模型架构

- **`models_ms/yolo.py`**: 实现 YOLOv5 模型架构
  - `Model`: 主模型类
  - `DetectionModel`: 检测模型
  - `Detect`: 检测头

### 训练组件

- **`train_ms.py`**: 训练主脚本
  - 支持单设备训练（CPU/GPU/Ascend）
  - 自动保存检查点（last.ckpt 和 best.ckpt）
  - 训练过程中自动验证
  - 生成训练曲线（results.csv 和 results.png）

### 验证组件

- **`val_utils_ms.py`**: 验证工具函数
  - mAP 计算（mAP@0.5 和 mAP@0.5:0.95）
  - 混淆矩阵生成
  - PR 曲线绘制
  - F1 曲线绘制

### 数据加载

- **`utils_ms/dataloaders.py`**: MindSpore 数据加载器
  - 支持图像增强（mosaic, mixup 等）
  - 自动数据预处理
  - 支持多种数据集格式

### 损失函数

- **`utils_ms/loss.py`**: YOLOv5 损失函数
  - 边界框损失（IoU, GIoU, DIoU, CIoU）
  - 目标损失
  - 分类损失

## 📊 训练输出

训练完成后，在 `runs/train_ms/exp/` 目录下会生成：

- **`weights/`**: 模型检查点
  - `last.ckpt`: 最后一个 epoch 的检查点
  - `best.ckpt`: 最佳性能的检查点
- **`results.csv`**: 训练指标 CSV 文件
- **`results.png`**: 训练曲线图
- **验证结果**:
  - `confusion_matrix.png`: 混淆矩阵
  - `F1_curve.png`: F1 曲线
  - `PR_curve.png`: PR 曲线
  - `P_curve.png`: Precision 曲线
  - `R_curve.png`: Recall 曲线

## ⚙️ 配置说明

### 数据集配置

数据集配置文件（如 `data/coco128.yaml`）格式：

```yaml
# 数据集路径
path: ./data/coco128
train: images/train2017
val: images/val2017

# 类别数量
nc: 80

# 类别名称
names:
  0: person
  1: bicycle
  # ...
```

### 模型配置

模型配置文件（如 `models/yolov5s.yaml`）与 PyTorch 版本完全兼容，可直接使用。

### 超参数配置

超参数配置文件（如 `data/hyps/hyp.scratch-low.yaml`）与 PyTorch 版本完全兼容。

## 🔍 常见问题

### 1. 内存不足（OOM）

- 减小 `--batch-size`
- 减小 `--imgsz`
- 减小 `--val-batch-size`

### 2. 训练速度慢

- 使用 GPU 设备：`--device GPU`
- 增大批次大小（如果内存允许）
- 使用 Ascend 设备（如果有）

### 3. 检查点加载失败

- 确保检查点路径正确
- 检查 MindSpore 版本兼容性
- 验证检查点文件完整性

### 4. 验证时内存不足

- 减小 `--val-batch-size`（默认已设为 1）
- 在验证前释放训练缓存

## 📝 注意事项

1. **设备选择**：根据硬件平台选择合适的设备（CPU/GPU/Ascend）
2. **批次大小**：MindSpore 版本建议使用较小的批次大小，特别是验证时
3. **检查点格式**：MindSpore 使用 `.ckpt` 格式，与 PyTorch 的 `.pt` 格式不兼容
4. **数据格式**：数据集格式与 PyTorch 版本完全兼容
5. **配置文件**：模型和数据集配置文件与 PyTorch 版本共享

## 🤝 贡献

欢迎提交 Issue 和 Pull Request！

## 📄 许可证

本项目遵循与原 YOLOv5 项目相同的许可证（AGPL-3.0）。

## 🙏 致谢

- [Ultralytics YOLOv5](https://github.com/ultralytics/yolov5) - 原始 PyTorch 实现
- [MindSpore](https://www.mindspore.cn/) - 深度学习框架

## 📚 相关资源

- [MindSpore 官方文档](https://www.mindspore.cn/docs)
- [YOLOv5 官方文档](https://docs.ultralytics.com/yolov5/)
- [MindSpore 模型迁移指南](https://www.mindspore.cn/docs/zh-CN/r2.0/migration_guide/overview.html)

---

<div align="center">
  <p>如有问题，请提交 Issue 或联系维护者</p>
</div>
