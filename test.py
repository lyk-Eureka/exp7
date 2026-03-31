import torch
import os
import numpy as np
from model import UNet
from dataSet import DIV2KDataset
from torch.utils.data import DataLoader
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim

def test_generalization():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    is_color = False
    in_nc = 3 if is_color else 1
    
    # 1. 加载模型
    model = UNet(in_nc=in_nc, out_nc=in_nc).to(device)
    model.load_state_dict(torch.load(r'D:\AAAlyk\experiment\exp7\checkpoints\unet_sigma25_best.pth'))
    model.eval()

    test_sigmas = [15, 25, 35, 50] # 作业要求的四个强度 [cite: 9]
    val_dir = r'D:\AAAlyk\experiment\exp7\val_patches'
    
    print(f"{'Test Sigma':<12} | {'Avg PSNR':<10} | {'Avg SSIM':<10}")
    print("-" * 40)

    for s in test_sigmas:
        dataset = DIV2KDataset(val_dir, sigma=s, color=is_color)
        loader = DataLoader(dataset, batch_size=1, shuffle=False)
        
        psnr_list = []
        ssim_list = []
        
        with torch.no_grad():
            for noisy, clean in loader:
                noisy, clean = noisy.to(device), clean.to(device)
                output = model(noisy)
                
                # 转回 numpy 计算指标
                out_np = output.squeeze().cpu().numpy()
                clean_np = clean.squeeze().cpu().numpy()
                
                # 限制范围在 [0, 1] 之间防止计算 PSNR 报错
                out_np = np.clip(out_np, 0, 1)
                
                psnr_list.append(psnr(clean_np, out_np, data_range=1.0))
                ssim_list.append(ssim(clean_np, out_np, data_range=1.0, channel_axis=None))
        
        print(f"{s:<12} | {np.mean(psnr_list):<10.2f} | {np.mean(ssim_list):<10.4f}")

if __name__ == "__main__":
    test_generalization()