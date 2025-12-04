本项目对 **InstructPix2Pix** 模型进行微调，实现根据历史帧序列和文本指令预测未来视频帧。模型在 **Something-Something V2** 数据集的筛选子集上进行训练。

## 🎯 任务概述

**目标**：给定 20 帧历史帧（t₁ 到 t₂₀）和一条文本指令（例如："从左向右推动某物"），预测第 21 帧（t₂₁）。

**核心思路**：将 InstructPix2Pix 的图像到图像转换能力适配为视频未来帧预测：
1. 将历史帧的潜在表示拼接作为条件输入
2. 使用文本指令进行动作条件生成
3. 仅微调 UNet，冻结 VAE 和文本编码器

## 📁 项目结构

```
./
├── src/                          # 源代码
│   ├── dataset.py                # 视频帧加载的 Dataset 类
│   ├── model.py                  # FutureFramePredictor 模型定义
│   ├── train.py                  # 训练脚本（支持分布式训练）
│   ├── inference.py              # 评估脚本（计算 SSIM/PSNR 指标）
│   └── preprocess/               # 数据预处理工具
│       ├── preprocess_data.py    # 将 SSv2 JSON 转换为 JSONL 格式
│       ├── split_data.py         # 按任务类别划分数据
│       └── select_video.py       # 按帧长度筛选视频
├── data/                         # 处理后的数据集标签
│   ├── classified_data/          # 按任务分类的 JSONL 文件
│   │   ├── train/
│   │   └── validation/
│   └── frame_select/             # 筛选后的有效样本
├── dataset/                      # 原始 Something-Something V2 数据
│   ├── something-something-v2-*.json
│   └── 20bn-something-something-v2/  # 视频文件 (.webm)
├── models/                       # 预训练模型权重
│   ├── instruct-pix2pix/         # InstructPix2Pix 模型
│   ├── MAE/                      # MAE ViT 权重（可选）
│   └── t5-base/                  # T5 文本编码器（可选）
├── checkpoints/                  # 训练检查点
│   ├── best.pt/                  # 最佳模型（验证损失最低）
│   └── last.pt/                  # 最新模型检查点
└── results/                      # 评估输出和可视化结果
```

## 🚀 快速开始

### 1. 数据预处理

首先运行预处理脚本准备数据集：

```bash
# 步骤 1：将原始 SSv2 JSON 转换为 JSONL 格式
python src/preprocess/preprocess_data.py

# 步骤 2：按任务类别划分数据
python src/preprocess/split_data.py

# 步骤 3：按帧长度筛选视频（确保 >= 21 帧）
python src/preprocess/select_video.py --task move_object --min_length 21
python src/preprocess/select_video.py --task drop_object --min_length 21
python src/preprocess/select_video.py --task cover_object --min_length 21
```

### 2. 训练

使用默认设置训练模型：

```bash
python src/train.py \
    --pretrained_model_path models/instruct-pix2pix \
    --data_dir data/frame_select \
    --video_dir dataset/20bn-something-something-v2 \
    --tasks move_object drop_object cover_object \
    --batch_size 4 \
    --num_epochs 20 \
    --learning_rate 1e-5 \
    --mixed_precision fp16 \
    --output_dir checkpoints
```

**主要训练参数：**

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--batch_size` | 4 | 每个 GPU 的批次大小 |
| `--num_epochs` | 20 | 训练轮数 |
| `--learning_rate` | 1e-5 | 学习率（若不稳定可降至 1e-6） |
| `--mixed_precision` | fp16 | 启用 FP16 混合精度训练 |
| `--gradient_accumulation_steps` | 1 | 梯度累积步数 |
| `--num_history_frames` | 20 | 使用的历史帧数量 |
| `--resolution` | 256 | 图像分辨率 |
| `--warmup_steps` | 500 | 学习率预热步数 |

### 3. 评估

评估训练好的模型并计算指标：

```bash
python src/inference.py \
    --checkpoint_path checkpoints/best.pt \
    --pretrained_model_path models/instruct-pix2pix \
    --data_dir data/frame_select \
    --video_dir dataset/20bn-something-something-v2 \
    --split validation \
    --output_dir results \
    --num_visualize 50
```

**评估指标：**
- **SSIM**（结构相似性指数）：衡量预测帧与真实帧之间的结构相似度
- **PSNR**（峰值信噪比）：衡量像素级重建质量

## 🏗️ 模型架构

### FutureFramePredictor (`src/model.py`)

模型基于 InstructPix2Pix，进行了以下修改：

1. **输入修改**：UNet 输入通道从 8 扩展到 (4 + 20×4 = 84) 个通道，以处理拼接的历史帧潜在表示
2. **条件输入**：
   - **视觉条件**：20 帧历史帧通过冻结的 VAE 编码
   - **文本条件**：指令通过冻结的 CLIP 文本编码器编码
3. **训练策略**：仅微调 UNet；VAE 和文本编码器保持冻结

```
输入: [历史帧 (T=20)] + [文本指令]
       ↓
   VAE 编码器 → 历史帧潜在表示 (20 × 4 通道)
       ↓
   与带噪声的目标潜在表示拼接
       ↓
   UNet (修改版) + 文本嵌入
       ↓
   VAE 解码器 → 预测帧 (t₂₁)
```

## 📊 数据集详情

### Something-Something V2 子集

本项目使用三个任务类别：

| 任务 | 描述 | 示例标签 |
|------|------|----------|
| `move_object` | 移动/推动物体 | "从左向右推动某物" |
| `drop_object` | 放下/扔下物体 | "把某物放入某处" |
| `cover_object` | 覆盖物体 | "用某物盖住某物" |

### 数据格式

JSONL 文件中的每个样本包含：

```json
{
  "id": "12345",
  "label": "从左向右推动一本书",
  "template": "Pushing [something] from left to right",
  "placeholders": ["a book"],
  "label_id": 94,
  "task": "move_object",
  "split": "train"
}
```

## ⚙️ 配置说明

训练配置保存在 `checkpoints/config.json`：

```json
{
  "pretrained_model_path": "models/instruct-pix2pix",
  "num_history_frames": 20,
  "resolution": 256,
  "batch_size": 4,
  "num_epochs": 20,
  "learning_rate": 1e-5,
  "mixed_precision": "fp16",
  "tasks": ["move_object", "drop_object", "cover_object"]
}
```

## 📝 输出文件

训练和评估完成后：

```
checkpoints/
├── config.json           # 训练配置
├── best.pt/              # 最佳检查点
│   ├── model.pt          # 模型权重
│   └── training_state.pt # 优化器和调度器状态
├── last.pt/              # 最新检查点
└── loss_curve.png        # 训练/验证损失曲线图

results/
├── metrics.json          # SSIM 和 PSNR 分数
├── predictions/          # 生成的帧
└── visualizations/       # 对比图 (输入 | 真实 | 预测)
```

## 🔧 环境依赖

- Python 3.8+
- PyTorch 2.0+
- diffusers
- transformers
- accelerate
- scikit-image（用于 SSIM/PSNR）
- OpenCV (cv2)
- tqdm, matplotlib

## 📚 参考文献

- [InstructPix2Pix](https://arxiv.org/abs/2211.09800) - 基于指令的图像编辑
- [Something-Something V2](https://developer.qualcomm.com/software/ai-datasets/something-something) - 视频理解数据集
- [GR-MG](https://github.com/bytedance/GR-MG) - 多目标学习的目标达成
