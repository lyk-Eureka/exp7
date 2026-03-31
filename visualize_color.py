import torch
import cv2
import os
import numpy as np
import matplotlib.pyplot as plt
from model import UNet

def visualize_color_result(img_path, model_path, sigma=25):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # 1. 加载模型：in_nc 和 out_nc 必须设为 3
    model = UNet(in_nc=3, out_nc=3).to(device)
    model.load_state_dict(torch.load(model_path))
    model.eval()
    
    # 2. 读取并预处理彩色图片
    # 移除 cv2.IMREAD_GRAYSCALE，使用默认的 BGR 模式读取
    img_bgr = cv2.imread(img_path)
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB) # 转为 RGB 方便显示
    img_clean = img_rgb.astype(np.float32) / 255.0
    
    # 生成与原图形状一致的彩色噪声
    noise = np.random.normal(0, sigma/255.0, img_clean.shape).astype(np.float32)
    img_noisy = img_clean + noise
    
    # 转为 Tensor 推理 (维度顺序需从 [H, W, C] 转为 [Batch, C, H, W])
    # 采用 .transpose(2, 0, 1) 实现
    input_tensor = torch.from_numpy(img_noisy).permute(2, 0, 1).unsqueeze(0).to(device)
    
    with torch.no_grad():
        output = model(input_tensor)
        # 将结果从 [Batch, C, H, W] 转回 [H, W, C] 供显示
        img_denoised = output.squeeze().permute(1, 2, 0).cpu().numpy()
        img_denoised = np.clip(img_denoised, 0, 1)

    # 3. 绘图展示
    plt.figure(figsize=(15, 5))
    titles = ['Original (GT)', f'Noisy ($\sigma$={sigma})', 'Color U-Net Denoised']
    # 裁剪一下显示用的噪图，防止由于加噪导致的显示越界
    img_noisy_disp = np.clip(img_noisy, 0, 1)
    imgs = [img_clean, img_noisy_disp, img_denoised]
    
    for i in range(3):
        plt.subplot(1, 3, i+1)
        plt.imshow(imgs[i]) # 移除 cmap='gray'
        plt.title(titles[i])
        plt.axis('off')
    
    plt.show()

if __name__ == "__main__":
    # 使用彩色训练保存的最优权重
    test_img = r'D:\AAAlyk\experiment\exp7\val_patches\0802_p0.png'
    weight = r'D:\AAAlyk\experiment\exp7\checkpoints_color\unet_sigma25_best.pth'
    visualize_color_result(test_img, weight)