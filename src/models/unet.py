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
    def __init__(self, in_channels, out_channels, hidden_dim):
        super().__init__()
        
        # Encoder
        self.enc1 = DoubleConv(in_channels, hidden_dim)
        self.enc2 = DoubleConv(hidden_dim, hidden_dim * 2)
        self.enc3 = DoubleConv(hidden_dim * 2, hidden_dim * 4)
        self.enc4 = DoubleConv(hidden_dim * 4, hidden_dim * 8)
        
        # Decoder
        self.dec4 = DoubleConv(hidden_dim * 8 + hidden_dim * 4, hidden_dim * 4)
        self.dec3 = DoubleConv(hidden_dim * 4 + hidden_dim * 2, hidden_dim * 2)
        self.dec2 = DoubleConv(hidden_dim * 2 + hidden_dim, hidden_dim)
        self.dec1 = nn.Conv2d(hidden_dim, out_channels, kernel_size=1)
        
        # Pooling and upsampling
        self.pool = nn.MaxPool2d(2)
        self.upsample = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        
    def forward(self, x):
        # Encoder
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))
        
        # Decoder with skip connections
        d4 = self.dec4(torch.cat([self.upsample(e4), e3], dim=1))
        d3 = self.dec3(torch.cat([self.upsample(d4), e2], dim=1))
        d2 = self.dec2(torch.cat([self.upsample(d3), e1], dim=1))
        out = self.dec1(d2)
        
        return out
