import os
import cv2
import numpy as np
from tqdm import tqdm

def extract_patches(src_dir, save_dir, patch_size=256, patches_per_img=20):
    """
    从大图随机裁剪 Patch 并保存
    """
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
        
    img_list = [f for f in os.listdir(src_dir) if f.endswith('.png')]
    print(f"正在处理目录: {src_dir}, 目标: {save_dir}")

    for img_name in tqdm(img_list):
        img = cv2.imread(os.path.join(src_dir, img_name))
        h, w, _ = img.shape
        
        for i in range(patches_per_img):
            # 随机选择左上角坐标
            y = np.random.randint(0, h - patch_size)
            x = np.random.randint(0, w - patch_size)
            
            patch = img[y:y+patch_size, x:x+patch_size]
            
            # 保存命名格式：原图名_序号.png
            save_name = f"{os.path.splitext(img_name)[0]}_p{i}.png"
            cv2.imwrite(os.path.join(save_dir, save_name), patch)

if __name__ == "__main__":
    # 配置路径
    base_src = r'D:\AAAlyk\expData'
    base_save = r'D:\AAAlyk\experiment\exp7'
    
    # 处理训练集 (800张)
    extract_patches(
        src_dir=os.path.join(base_src, 'DIV2K_train_HR'),
        save_dir=os.path.join(base_save, 'train_patches'),
        patch_size=256,
        patches_per_img=20 # 每张图切20个块，共16000个训练样本
    )
    
    # 处理验证集 (100张)
    extract_patches(
        src_dir=os.path.join(base_src, 'DIV2K_valid_HR'),
        save_dir=os.path.join(base_save, 'val_patches'),
        patch_size=256,
        patches_per_img=5 # 每张图切5个块，共500个验证样本
    )
    
    print("预处理完成！")