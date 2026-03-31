import torch
import torch.nn as nn

class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.double_conv(x)

class UNet(nn.Module):
    # 这里的 in_nc 默认为 1 (灰度)，如果做彩色图任务，传入 3 即可
    def __init__(self, in_nc=1, out_nc=1):
        super(UNet, self).__init__()
        
        # Encoder (下采样路径)
        self.inc = DoubleConv(in_nc, 64)
        self.down1 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(64, 128))
        self.down2 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(128, 256))
        self.down3 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(256, 512))
        
        # Decoder (上采样路径)
        self.up1 = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2)
        self.conv_up1 = DoubleConv(512, 256) # 256 (up1) + 256 (skip)
        
        self.up2 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.conv_up2 = DoubleConv(256, 128) # 128 (up2) + 128 (skip)
        
        self.up3 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.conv_up3 = DoubleConv(128, 64)   # 64 (up3) + 64 (skip)
        
        # 输出层：通道数设为 out_nc，确保与输入一致
        self.outc = nn.Conv2d(64, out_nc, kernel_size=1)

    def forward(self, x):
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        
        x = self.up1(x4)
        x = torch.cat([x, x3], dim=1) 
        x = self.conv_up1(x)
        
        x = self.up2(x)
        x = torch.cat([x, x2], dim=1)
        x = self.conv_up2(x)
        
        x = self.up3(x)
        x = torch.cat([x, x1], dim=1)
        x = self.conv_up3(x)
        
        return self.outc(x)

# --- 验证测试 ---
if __name__ == "__main__":
    # 1. 测试灰度图模式 (in_nc=1, out_nc=1)
    model_gray = UNet(in_nc=1, out_nc=1)
    input_gray = torch.randn(1, 1, 256, 256)
    print(f"灰度图输出尺寸: {model_gray(input_gray).shape}") # torch.Size([1, 1, 256, 256])

    # 2. 测试彩色图模式 (in_nc=3, out_nc=3)
    model_color = UNet(in_nc=3, out_nc=3)
    input_color = torch.randn(1, 3, 256, 256)
    print(f"彩色图输出尺寸: {model_color(input_color).shape}") # torch.Size([1, 3, 256, 256])