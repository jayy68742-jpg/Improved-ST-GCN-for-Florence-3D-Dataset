# Improved ST-GCN for Florence 3D Dataset

This repository provides an optimized implementation of **ST-GCN (Spatial Temporal Graph Convolutional Networks)** for action recognition, specifically adapted for the Florence 3D dataset. 

This project goes beyond the standard ST-GCN by integrating **Channel Attention (SE-Block)** and refactoring the pipeline for better modularity.

## 🚀 Key Features

*   **Modular Architecture**: Re-organized code structure with standard PyTorch `Dataset` and `DataLoader`.
*   **Attention Mechanism**: Integrated **Squeeze-and-Excitation (SE) blocks** into the GCN layers (`layer_CA.py`) to adaptively recalibrate channel-wise feature responses.
*   **Dynamic Support**: The model (`model.py`) now supports dynamic batch sizes and provides more stable forward passes.
*   **Visual Analytics**: Built-in scripts to generate Loss/Accuracy curves and Confusion Matrices for detailed error analysis.

## 📊 Performance & Discussion

*   **Average Accuracy**: ~85% (Validation/Test).
*   **Dataset Characteristics**: 
    *   The Florence 3D dataset is relatively small, which leads to high sensitivity in performance metrics. 
    *   Small changes in data splits or a few correctly/incorrectly predicted samples can cause significant fluctuations in accuracy. 
    *   Users are encouraged to use K-fold cross-validation for more stable evaluations.

## 📂 File Structure

*   `main.py`: Main entry for training and evaluation.
*   `model.py`: GGCN model definition with dynamic batch support.
*   `dataset.py`: Custom PyTorch data loading logic.
*   `layer_CA.py`: GCN layers enhanced with SE-Attention.
*   `config.py`: Centralized hyperparameter management.

## 🛠️ Usage

1.  **Data Prep**: 
    Place Florence 3D dataset in `./dataset/` and run `preprocess.py`.
2.  **Training**:
    ```bash
    python main.py --batch_size 16 --learning_rate 0.001 --dropout 0.1
    ```

## 👏 Acknowledgements & Credits

This implementation is inspired by various open-source ST-GCN projects and is based on the original paper:
> **Spatial Temporal Graph Convolutional Networks for Skeleton-Based Action Recognition**, Sijie Yan, Yuanjun Xiong, and Dahua Lin, AAAI 2018.

Special thanks to the open-source community for providing the foundational logic for graph convolutions.