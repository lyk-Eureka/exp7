import torch
import cv2
import os
import numpy as np
from torch.utils.data import Dataset, DataLoader

class DIV2KDataset(Dataset):
    def __init__(self, img_dir, sigma=25, color=False):
        """
        Args:
            img_dir: 裁剪后的 Patch 目录
            sigma: 噪声标准差 (如 25)
            color: 是否使用彩色模式 (True 为 RGB, False 为灰度)
        """
        self.img_dir = img_dir
        # 过滤出所有 png 图片
        self.img_names = [f for f in os.listdir(img_dir) if f.endswith('.png')]
        self.sigma = sigma / 255.0
        self.color = color

    def __len__(self):
        return len(self.img_names)

    def __getitem__(self, idx):
        img_path = os.path.join(self.img_dir, self.img_names[idx])
        
        if self.color:
            # 读取彩色图 (OpenCV 默认是 BGR，我们需要转成 RGB)
            img = cv2.imread(img_path, cv2.IMREAD_COLOR)
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        else:
            # 读取灰度图
            img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
            # 灰度图需要增加一个维度变成 (H, W, 1) 方便统一处理
            img = np.expand_dims(img, axis=2)

        # 1. 归一化 [0, 255] -> [0, 1]
        img_clean = img.astype(np.float32) / 255.0
        
        # 2. 生成并添加高斯噪声
        noise = np.random.normal(0, self.sigma, img_clean.shape).astype(np.float32)
        img_noisy = img_clean + noise
        
        # 3. 转置维度: (H, W, C) -> (C, H, W) 符 PyTorch 输入要求
        img_clean_tensor = torch.from_numpy(img_clean).permute(2, 0, 1)
        img_noisy_tensor = torch.from_numpy(img_noisy).permute(2, 0, 1)
        
        return img_noisy_tensor, img_clean_tensor

# --- 测试脚本 ---
if __name__ == "__main__":
    # 请确保你已经运行过 preprocess.py 并且路径正确
    path = r'D:\AAAlyk\experiment\exp7\train_patches'
    
    # 测试彩色模式
    test_ds = DIV2KDataset(path, sigma=25, color=True)
    loader = DataLoader(test_ds, batch_size=4, shuffle=True)
    
    noisy, clean = next(iter(loader))
    print(f"模式: {'彩色' if test_ds.color else '灰度'}")
    print(f"张量尺寸: {noisy.shape}") # 彩色应输出 [4, 3, 256, 256]
    print(f"数值范围: {noisy.min().item():.2f} ~ {noisy.max().item():.2f}")