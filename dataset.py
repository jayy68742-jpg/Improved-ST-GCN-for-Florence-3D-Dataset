import torch
from torch.utils.data import Dataset


class FlorenceDataset(Dataset):
    def __init__(self, data_path,augment=False):
        """
        初始化函数：负责把数据从硬盘读到内存
        """
        # 根据你原本的 main.py，torch.load 加载出来直接就是 (data, label) 的元组
        # 所以我们需要在这里解包
        self.data, self.label = torch.load(data_path)
        self.augment = augment

    def __getitem__(self, index):
        """
        魔术方法：每次 DataLoader 要拿数据，就会自动调用这个方法
        index: 第几个样本
        """
        # 取出第 index 个样本的数据
        x = self.data[index].clone()
        # 取出第 index 个样本的标签
        y = self.label[index]
        if self.augment:
            noise = torch.randn_like(x)*0.01
            x = x + noise

        # 返回一对 (数据, 标签)
        return x, y

    def __len__(self):
        """
        魔术方法：告诉 DataLoader 一共有多少数据
        """
        return len(self.data)