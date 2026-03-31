import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import os
import time
from model import UNet
from dataSet import DIV2KDataset

def train():
    # 1. 配置参数
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    batch_size = 12         # 4060 推荐设为 16
    lr = 1e-4                
    epochs = 50              
    sigma = 25               # 训练固定噪声强度
    is_color = True      # 基础任务为灰度图 (需与模型/Dataset一致)
    
    save_path = r'D:\AAAlyk\experiment\exp7\checkpoints_color'
    train_dir = r'D:\AAAlyk\experiment\exp7\train_patches'
    val_dir = r'D:\AAAlyk\experiment\exp7\val_patches'
    
    if not os.path.exists(save_path):
        os.makedirs(save_path)

    # 2. 数据准备
    train_ds = DIV2KDataset(train_dir, sigma=sigma, color=is_color)
    val_ds = DIV2KDataset(val_dir, sigma=sigma, color=is_color)
    
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=4)

    # 3. 模型、损失函数、优化器
    in_nc = 3 if is_color else 1
    model = UNet(in_nc=in_nc, out_nc=in_nc).to(device)
    
    criterion = nn.L1Loss() # 也可以换成 nn.MSELoss() 
    optimizer = optim.Adam(model.parameters(), lr=lr) # [cite: 4]
    
    # 混合精度训练加速
    scaler = torch.cuda.amp.GradScaler()

    print(f"开始训练: Sigma={sigma}, Device={device}")

    # 4. 训练循环
    best_loss = float('inf')
    for epoch in range(epochs):
        model.train()
        train_loss = 0
        for i, (noisy, clean) in enumerate(train_loader):
            noisy, clean = noisy.to(device), clean.to(device)
            
            optimizer.zero_grad()
            
            # 使用混合精度
            with torch.cuda.amp.autocast():
                output = model(noisy)
                loss = criterion(output, clean)
            
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            
            train_loss += loss.item()
            
        # 5. 简单的验证逻辑
        model.eval()
        val_loss = 0
        with torch.no_grad():
            for noisy, clean in val_loader:
                noisy, clean = noisy.to(device), clean.to(device)
                output = model(noisy)
                val_loss += criterion(output, clean).item()
        
        avg_train = train_loss / len(train_loader)
        avg_val = val_loss / len(val_loader)
        
        print(f"Epoch [{epoch+1}/{epochs}] - Train Loss: {avg_train:.4f}, Val Loss: {avg_val:.4f}")

        # 保存最优模型 
        if avg_val < best_loss:
            best_loss = avg_val
            torch.save(model.state_dict(), os.path.join(save_path, 'unet_sigma25_best.pth'))
            print("--- 已保存当前最优模型 ---")

if __name__ == "__main__":
    train()