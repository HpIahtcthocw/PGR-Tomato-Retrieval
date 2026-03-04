# PGR-Tomato-Retrieval

**PGR-Tomato-Retrieval** 是一个基于深度学习的跨模态检索系统，专注于图文检索任务。该项目结合了视觉和语言模型，实现图像与文本之间的精确匹配和检索。

## 📋 目录

- [PGR-Tomato-Retrieval](#pgr-tomato-retrieval)
  - [📋 目录](#-目录)
  - [项目简介](#项目简介)
  - [功能特点](#功能特点)
  - [技术架构](#技术架构)
  - [环境依赖](#环境依赖)
  - [安装指南](#安装指南)
  - [使用方法](#使用方法)
- [安装依赖](#安装依赖)
    - [训练模型](#训练模型)
    - [评估模型](#评估模型)
    - [预训练](#预训练)
    - [支持的任务类型](#支持的任务类型)
  - [配置说明](#配置说明)
    - [关键配置参数](#关键配置参数)
  - [📊 Tomato-2k 基准测试表现](#-tomato-2k-基准测试表现)
  - [模型架构](#模型架构)
  - [项目结构](#项目结构)
  - [创新点与贡献](#创新点与贡献)
  - [应用场景](#应用场景)
  - [相关论文与引用](#相关论文与引用)
  - [致谢](#致谢)
  - [未来优化方向](#未来优化方向)
  - [贡献者](#贡献者)
  - [许可证](#许可证)

## 项目简介

PGR-Tomato-Retrieval 旨在解决图像与文本之间的跨模态语义对齐问题，支持：

- 图像到文本检索（给定图像搜索相关文本描述）
- 文本到图像检索（给定文本搜索相关图像）
- 高效的跨模态特征表示学习

尽管项目名称专注于番茄相关的检索，但该系统实际上是一个通用的跨模态检索框架，可以应用于各种图文匹配任务。

## 功能特点

- **双向检索**：支持图像到文本和文本到图像的双向检索
- **多种视觉模型**：集成Swin Transformer、ResNet、ViT等先进视觉模型
- **语言模型集成**：采用BERT作为文本编码器
- **多尺度数据增强**：内置RandAugment等高级数据增强技术
- **分布式训练**：支持多GPU分布式训练
- **灵活配置**：通过YAML和JSON文件灵活控制模型结构和训练参数
- **模块化设计**：数据加载、模型定义、训练流程高度解耦

## 技术架构

- **深度学习框架**: PyTorch
- **视觉模型**:
  - Swin Transformer
  - ResNet
  - ViT
- **语言模型**: BERT
- **配置管理**: YAML/JSON
- **评估指标**: CIDEr等文本生成评价指标

## 环境依赖

- Python >= 3.7
- PyTorch == 2.0.1+cu118
- torchvision == 0.15.2+cu118
- torchaudio == 2.0.2+cu118
- transformers >= 4.12.5
- timm >= 0.4.9
- opencv-python >= 4.5.1
- numpy >= 1.18.5
- matplotlib >= 3.2.1
- PyYAML >= 5.3.1
- jieba >= 0.42.1

## 安装指南

1. **克隆项目**

   ```bash
   git clone https://github.com/your-repo/PGR-Tomato-Retrieval.git
   cd PGR-Tomato-Retrieval
   ```

2. **创建虚拟环境**

   ```bash
   python -m venv venv
   source venv/bin/activate  # Linux/Mac
   # 或 venv\Scripts\activate  # Windows
   ```

3. **安装依赖**

   ```bash
   pip install -r requirements.txt
   ```

4. **手动安装PyTorch（带CUDA支持）**
   ```bash
   pip install torch==2.0.1+cu118 torchvision==0.15.2+cu118 torchaudio==2.0.2+cu118 --index-url https://download.pytorch.org/whl/cu118
   ```

## 使用方法

# 安装依赖

pip install -r requirements.txt

### 训练模型

1. **使用run.py启动训练**
   ```bash
   python run.py --task itr_coco --dist f2 --bs 32
   ```
2. **直接使用Retrieval.py启动**
   ```bash
   python Retrieval.py --config configs/Retrieval_coco.yaml --output_dir checkpoints/retrieval_coco --bs 32
   ```

### 评估模型

```bash
python run.py --task itr_coco --dist f2 --bs 32 --evaluate --checkpoint path/to/checkpoint
```

### 预训练

```bash
python Pretrain.py --config configs/config_swinT_224.json
```

### 支持的任务类型

- `itr_plant`: 植物数据集上的图像-文本检索

## 配置说明

项目使用YAML和JSON文件管理配置，主要配置文件位于[configs](./configs/)目录：

- `Retrieval_*.yaml`: 包含数据集路径、训练参数、模型设置等
- `config_swinT_224.json`: Swin Transformer模型配置
- `config_bert.json`: BERT模型配置

### 关键配置参数

- `image_res`: 图像分辨率
- `batch_size_train`: 训练批次大小
- `batch_size_test`: 测试批次大小
- `embed_dim`: 嵌入维度
- `temp1`, `temp2`: 温度参数

## 📊 Tomato-2k 基准测试表现

在自研的 Tomato-2k 数据集上，本文提出的 PGR 框架取得当前最优性能，显著优于通用基线模型及此前的遥感图像检索相关框架。

| Method         |  mR (%)   |  I2T R@1  | T2I R@1  |
| :------------- | :-------: | :-------: | :------: |
| CLIP-ZeroShot  |   12.58   |   4.00    |   3.50   |
| PIR (Baseline) |   24.13   |   7.93    |   7.49   |
| **PGR (Ours)** | **29.07** | **13.66** | **9.25** |

---

## 模型架构

项目采用先进的PGR（Plant Growth Regulation-inspired Representation Learning）模型架构，主要包括：

1. **视觉编码器**: 处理输入图像，提取视觉特征
2. **文本编码器**: 处理输入文本，提取语义特征
3. **跨模态融合层**: 对齐视觉和文本特征
4. **对比学习模块**: 学习跨模态相似性

## 项目结构

```
PGR-Tomato-Retrieval/
├── LICENSE                    # 许可证文件
├── README.md                  # 项目说明文档
├── Pretrain.py                # 预训练脚本
├── Retrieval.py               # 检索任务主脚本
├── run.py                     # 主运行脚本
├── mytools.py                 # 工具函数
├── optim.py                   # 优化器相关
├── scheduler.py               # 学习率调度器
├── requirements.txt           # 项目依赖
├── configs/                   # 配置文件目录
│   ├── Retrieval_vg.yaml      # VG数据集检索配置
│   ├── Retrieval_vg_baseline.yaml # VG基线检索配置
│   ├── config_bert.json       # BERT模型配置
│   └── config_swinT_224.json  # Swin Transformer配置
├── data/                      # 数据目录
├── dataset/                   # 数据集处理模块
├── models/                    # 模型定义目录
│   ├── __init__.py            # 初始化文件
│   ├── bert.py                # BERT模型实现
│   ├── model_retrieval.py     # 检索模型定义
│   ├── mytools.py             # 模型相关工具
│   ├── pgr.py                 # PGR模型基础类
│   ├── resnet.py              # ResNet实现
│   ├── swin_transformer.py    # Swin Transformer实现
│   ├── tokenization_bert.py   # BERT分词器
│   └── vit.py                 # Vision Transformer实现
└── utils/                     # 工具函数目录

```

## 创新点与贡献

1. **PGR模型架构**：提出了一种受植物生长调节启发的表示学习框架，有效提升了跨模态检索的准确性。
2. **多模块融合**：创新性地融合了视觉指令表示（VIR）和语言循环注意（LCA）模块，增强了特征表示能力。
3. **针对农业领域的优化**：特别优化了在农业和植物识别领域的性能，对复杂背景下的植物识别具有更强的鲁棒性。
4. **高效训练策略**：设计了高效的对比学习策略，加速模型收敛并提高检索精度。

## 应用场景

1. **农业智能化**：用于作物品种识别、病虫害检测、生长状态监测等
2. **植物学研究**：辅助植物分类、形态学分析、生态调查等科研工作
3. **智能农业系统**：集成到智慧农场、温室管理系统中
4. **教育科普**：用于植物识别APP、智能教学系统等

## 相关论文与引用

如果您在研究中使用了PGR-Tomato-Retrieval，请引用我们的工作：暂空

## 致谢

- Basic code to thank [X-VLM](https://github.com/zengyan-97/X-VLM) by Zeng et al.

## 未来优化方向

我们计划对项目进行以下优化，以改善代码结构和可维护性：

1. **模块化重构**:
   - 将[model_retrieval.py](./models/model_retrieval.py)和[pgr.py](./models/pgr.py)中的功能按职责分离
   - 统一工具函数位置，避免重复

2. **配置管理优化**:
   - 将配置文件分类管理
   - 使用统一的配置加载机制

3. **数据管理优化**:
   - 建立标准的数据处理流程
   - 使用相对路径代替硬编码路径

4. **实验管理**:
   - 添加实验跟踪机制
   - 统一日志和检查点管理

## 贡献者

- Basic code to thank [X-VLM](https://github.com/zengyan-97/X-VLM) by Zeng et al.

## 许可证

本项目采用 [LICENSE](./LICENSE) 许可证 - 查看此文件了解更多详情。
