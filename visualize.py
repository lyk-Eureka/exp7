import torch
import cv2
import os
import numpy as np
import matplotlib.pyplot as plt
from model import UNet

def visualize_result(img_path, model_path, sigma=25):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # 1. 加载模型
    model = UNet(in_nc=1, out_nc=1).to(device)
    model.load_state_dict(torch.load(model_path))
    model.eval()
    
    # 2. 读取并预处理图片
    img_clean = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255.0
    noise = np.random.normal(0, sigma/255.0, img_clean.shape).astype(np.float32)
    img_noisy = img_clean + noise
    
    # 转为 Tensor 推理
    input_tensor = torch.from_numpy(img_noisy).unsqueeze(0).unsqueeze(0).to(device)
    with torch.no_grad():
        output = model(input_tensor)
        img_denoised = output.squeeze().cpu().numpy()
        img_denoised = np.clip(img_denoised, 0, 1)

    # 3. 绘图展示
    plt.figure(figsize=(15, 5))
    titles = ['Original (GT)', f'Noisy ($\sigma$={sigma})', 'U-Net Denoised']
    imgs = [img_clean, img_noisy, img_denoised]
    
    for i in range(3):
        plt.subplot(1, 3, i+1)
        plt.imshow(imgs[i], cmap='gray')
        plt.title(titles[i])
        plt.axis('off')
    
    plt.show()

if __name__ == "__main__":
    # 训练完后运行这个
    test_img = r'D:\AAAlyk\experiment\exp7\val_patches\0882_p4.png'
    weight = r'D:\AAAlyk\experiment\exp7\checkpoints\unet_sigma25_best.pth'
    visualize_result(test_img, weight)