# 基于 Florence 3D 数据集的改进版 ST-GCN

本仓库包含一个针对 Florence 3D 数据集进行优化的 **ST-GCN（时空图卷积网络）** 实现。

本项目不仅实现了基础的 ST-GCN，还引入了 **通道注意力机制（SE-Block）**，并对原始代码架构进行了深度重构，使其更易于扩展和维护。

## 🚀 核心特性

*   **模块化架构**：使用标准的 PyTorch `Dataset` 和 `DataLoader` 重构了数据流水线，代码逻辑更清晰。
*   **注意力机制**：在 GCN 层（`layer_CA.py`）中集成了 **Squeeze-and-Excitation (SE) 模块**，增强了模型对关键特征通道的提取能力。
*   **动态支持**：模型定义（`model.py`）支持动态 Batch Size，适配不同的硬件环境。
*   **可视化分析**：内置了自动生成 Loss/准确率曲线及**混淆矩阵**的功能，方便直观分析模型表现。

## 📊 性能表现与说明

*   **平均准确率**：约 85%（验证集/测试集）。
*   **关于数据集的讨论**：
    *   由于 Florence 3D 数据集规模较小，准确率对样本分布非常敏感。
    *   单个样本的预测结果往往会对最终准确率产生较大波动。建议在实验时参考多次运行的平均值，或使用 K 折交叉验证。

## 📂 文件结构

*   `main.py`：训练与评估的入口脚本。
*   `model.py`：支持动态批次处理的 GGCN 模型定义。
*   `dataset.py`：自定义 PyTorch 数据加载器。
*   `layer_CA.py`：带有 SE 注意力机制的图卷积层。
*   `config.py`：超参数统一管理文件。

## 🏃 运行指南

1.  **数据准备**：
    将 Florence 3D 数据集放入 `./dataset/` 文件夹，运行 `preprocess.py` 进行预处理。
2.  **开始训练**：
    ```bash
    python main.py --batch_size 16 --learning_rate 0.001 --dropout 0.1
    ```

## 👏 致谢与声明

本项目参考了社区内多种 ST-GCN 的开源实现，并遵循以下原始论文的理论基础：
> **Spatial Temporal Graph Convolutional Networks for Skeleton-Based Action Recognition**, Sijie Yan, Yuanjun Xiong, and Dahua Lin, AAAI 2018.

感谢开源社区提供的图卷积基础代码逻辑与灵感。