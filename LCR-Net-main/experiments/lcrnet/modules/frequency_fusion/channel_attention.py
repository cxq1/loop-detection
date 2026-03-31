"""
通道注意力机制
Channel Attention Mechanism
"""

import torch
import torch.nn as nn


class ChannelAttention(nn.Module):
    """
    通道注意力机制
    
    通过学习不同通道的重要性权重，动态调整特征表示
    
    Args:
        channels: int, 输入特征的通道数
        reduction: int, MLP中间层的压缩比例，默认为4
        
    Input:
        x: (B, N, C) 输入特征
        
    Output:
        out: (B, N, C) 注意力增强后的特征
    """
    
    def __init__(self, channels, reduction=4):
        super(ChannelAttention, self).__init__()
        
        self.channels = channels
        self.reduction = reduction
        
        # 全局平均池化
        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        
        # 全局最大池化
        self.max_pool = nn.AdaptiveMaxPool1d(1)
        
        # 共享MLP
        # 压缩-激活-恢复结构
        self.mlp = nn.Sequential(
            nn.Linear(channels, channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels, bias=False)
        )
        
    def forward(self, x):
        """
        前向传播
        
        流程：
        1. 全局平均池化和最大池化
        2. 通过共享MLP
        3. 相加后Sigmoid得到注意力权重
        4. 逐通道加权
        """
        B, N, C = x.shape
        
        # 转置以适应池化操作: (B, N, C) -> (B, C, N)
        x_transposed = x.transpose(1, 2)
        
        # 全局平均池化: (B, C, N) -> (B, C, 1) -> (B, C)
        avg_out = self.avg_pool(x_transposed).squeeze(-1)
        
        # 全局最大池化: (B, C, N) -> (B, C, 1) -> (B, C)
        max_out = self.max_pool(x_transposed).squeeze(-1)
        
        # 通过MLP
        avg_out = self.mlp(avg_out)  # (B, C)
        max_out = self.mlp(max_out)  # (B, C)
        
        # 相加并通过Sigmoid得到注意力权重
        attention = torch.sigmoid(avg_out + max_out)  # (B, C)
        
        # 扩展维度并应用注意力: (B, C) -> (B, 1, C)
        attention = attention.unsqueeze(1)  # (B, 1, C)
        
        # 逐通道加权
        out = x * attention  # (B, N, C) * (B, 1, C) = (B, N, C)
        
        return out


class SpatialAttention(nn.Module):
    """
    空间注意力机制（可选的扩展版本）
    
    学习不同空间位置的重要性
    
    Args:
        kernel_size: int, 卷积核大小
    """
    
    def __init__(self, kernel_size=7):
        super(SpatialAttention, self).__init__()
        
        padding = kernel_size // 2
        
        self.conv = nn.Conv1d(
            2, 1, 
            kernel_size=kernel_size, 
            padding=padding, 
            bias=False
        )
        
    def forward(self, x):
        """
        前向传播
        
        流程：
        1. 沿通道维度进行平均和最大池化
        2. 拼接后通过卷积
        3. Sigmoid得到空间注意力权重
        4. 逐位置加权
        """
        B, N, C = x.shape
        
        # 转置: (B, N, C) -> (B, C, N)
        x_transposed = x.transpose(1, 2)
        
        # 沿通道维度池化: (B, C, N) -> (B, 1, N)
        avg_out = torch.mean(x_transposed, dim=1, keepdim=True)
        max_out, _ = torch.max(x_transposed, dim=1, keepdim=True)
        
        # 拼接: (B, 2, N)
        concat = torch.cat([avg_out, max_out], dim=1)
        
        # 卷积: (B, 2, N) -> (B, 1, N)
        attention = torch.sigmoid(self.conv(concat))
        
        # 转置回来: (B, 1, N) -> (B, N, 1)
        attention = attention.transpose(1, 2)
        
        # 逐位置加权
        out = x * attention  # (B, N, C) * (B, N, 1) = (B, N, C)
        
        return out


class CBAM(nn.Module):
    """
    CBAM: Convolutional Block Attention Module
    
    结合通道注意力和空间注意力
    
    Args:
        channels: int, 输入通道数
        reduction: int, 通道注意力的压缩比例
        kernel_size: int, 空间注意力的卷积核大小
    """
    
    def __init__(self, channels, reduction=4, kernel_size=7):
        super(CBAM, self).__init__()
        
        self.channel_attention = ChannelAttention(channels, reduction)
        self.spatial_attention = SpatialAttention(kernel_size)
        
    def forward(self, x):
        """
        前向传播：先通道注意力，再空间注意力
        """
        x = self.channel_attention(x)
        x = self.spatial_attention(x)
        return x


if __name__ == '__main__':
    # 测试代码
    print("测试通道注意力模块...")
    
    # 创建测试数据
    B, N, C = 2, 100, 256
    x = torch.randn(B, N, C)
    
    # 通道注意力
    channel_attn = ChannelAttention(C, reduction=4)
    out = channel_attn(x)
    
    print(f"输入形状: {x.shape}")
    print(f"输出形状: {out.shape}")
    print(f"输入范围: [{x.min():.3f}, {x.max():.3f}]")
    print(f"输出范围: [{out.min():.3f}, {out.max():.3f}]")
    
    # 空间注意力
    print("\n测试空间注意力模块...")
    spatial_attn = SpatialAttention(kernel_size=7)
    out = spatial_attn(x)
    
    print(f"输出形状: {out.shape}")
    
    # CBAM
    print("\n测试CBAM模块...")
    cbam = CBAM(C, reduction=4, kernel_size=7)
    out = cbam(x)
    
    print(f"输出形状: {out.shape}")
    
    print("\n✓ 注意力模块测试通过！")
