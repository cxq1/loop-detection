"""
空间-频域自适应融合模块
Spatial-Frequency Adaptive Fusion Module

这是本文的核心创新模块
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .wavelet_transform import HaarWaveletTransform
from .channel_attention import ChannelAttention


class SpatialFrequencyFusion(nn.Module):
    """
    空间-频域自适应融合模块
    
    核心创新：
    1. Haar小波变换提取频域信息
    2. 通道注意力增强频域特征
    3. 自适应门控学习最优融合比例
    4. 残差连接保持训练稳定性
    
    Args:
        channels: int, 输入特征通道数
        reduction: int, 注意力机制的压缩比例
        
    Input:
        x: (B, N, C) 空间域特征
        
    Output:
        out: (B, N, C) 融合后的特征
    """
    
    def __init__(self, channels, reduction=4, beta=0.1):
        super(SpatialFrequencyFusion, self).__init__()
        
        self.channels = channels
        
        # 1. Haar小波变换
        self.wavelet = HaarWaveletTransform()
        
        # 2. 频域特征处理
        # 将拼接的低频和高频特征(2C)压缩回C维
        self.freq_mlp = nn.Sequential(
            nn.Linear(channels * 2, channels),
            nn.ReLU(inplace=True),
            nn.Linear(channels, channels)
        )
        
        # 3. 通道注意力（用于频域特征）
        self.channel_attention = ChannelAttention(channels, reduction)
        
        # 4. 空间特征增强
        # 轻量级MLP，保持空间域特征的表达能力
        self.spatial_mlp = nn.Sequential(
            nn.Linear(channels, channels),
            nn.ReLU(inplace=True),
            nn.Linear(channels, channels)
        )
        
        # 5. 自适应融合门控
        # 学习空间域和频域的最优融合权重
        self.fusion_gate = nn.Sequential(
            nn.Linear(channels * 2, 2),
            nn.Softmax(dim=-1)  # 确保权重和为1
        )
        
        # 残差连接系数（可配置）
        self.alpha = 0.1  # 空间特征增强系数
        self.beta = beta  # 融合特征系数（可配置，默认0.5）
        
        print(f"  ✓ SpatialFrequencyFusion初始化: beta={self.beta}")
        
    def forward(self, x):
        """
        前向传播
        
        流程：
        1. 频域信息提取（Haar小波）
        2. 频域特征处理（上采样+MLP）
        3. 通道注意力增强
        4. 空间特征增强
        5. 自适应融合
        6. 残差连接
        """
        B, N, C = x.shape
        
        # ========== 步骤1: 频域信息提取 ==========
        LL, LH = self.wavelet(x)  # (B, N/2, C), (B, N/2, C)
        
        # ========== 步骤2: 频域特征处理 ==========
        # 上采样回原始长度
        # 使用线性插值保持平滑性
        LL_up = F.interpolate(
            LL.transpose(1, 2),  # (B, C, N/2)
            size=N, 
            mode='linear', 
            align_corners=False
        ).transpose(1, 2)  # (B, N, C)
        
        LH_up = F.interpolate(
            LH.transpose(1, 2),  # (B, C, N/2)
            size=N, 
            mode='linear', 
            align_corners=False
        ).transpose(1, 2)  # (B, N, C)
        
        # 拼接低频和高频分量
        freq_concat = torch.cat([LL_up, LH_up], dim=-1)  # (B, N, 2C)
        
        # 通过MLP处理
        freq_feat = self.freq_mlp(freq_concat)  # (B, N, C)
        
        # ========== 步骤3: 通道注意力增强 ==========
        freq_feat_enhanced = self.channel_attention(freq_feat)  # (B, N, C)
        
        # ========== 步骤4: 空间特征增强 ==========
        # 使用残差连接，保持原始空间信息
        spatial_feat_enhanced = x + self.alpha * self.spatial_mlp(x)  # (B, N, C)
        
        # ========== 步骤5: 自适应融合 ==========
        # 全局池化获取整体特征
        spatial_global = spatial_feat_enhanced.mean(dim=1)  # (B, C)
        freq_global = freq_feat_enhanced.mean(dim=1)  # (B, C)
        
        # 拼接并通过融合门控
        fusion_input = torch.cat([spatial_global, freq_global], dim=-1)  # (B, 2C)
        weights = self.fusion_gate(fusion_input)  # (B, 2)
        
        # 提取权重
        w_spatial = weights[:, 0].unsqueeze(1).unsqueeze(2)  # (B, 1, 1)
        w_freq = weights[:, 1].unsqueeze(1).unsqueeze(2)  # (B, 1, 1)
        
        # 加权融合
        fused = w_spatial * spatial_feat_enhanced + w_freq * freq_feat_enhanced  # (B, N, C)
        
        # ========== 步骤6: 残差连接 ==========
        # 以增量方式添加融合特征，保持与预训练权重的兼容性
        out = x + self.beta * fused  # (B, N, C)
        
        return out
    
    def get_fusion_weights(self, x):
        """
        获取融合权重（用于分析和可视化）
        
        Returns:
            w_spatial: (B,) 空间域权重
            w_freq: (B,) 频域权重
        """
        B, N, C = x.shape
        
        # 提取频域特征
        LL, LH = self.wavelet(x)
        LL_up = F.interpolate(LL.transpose(1, 2), size=N, mode='linear').transpose(1, 2)
        LH_up = F.interpolate(LH.transpose(1, 2), size=N, mode='linear').transpose(1, 2)
        freq_concat = torch.cat([LL_up, LH_up], dim=-1)
        freq_feat = self.freq_mlp(freq_concat)
        freq_feat_enhanced = self.channel_attention(freq_feat)
        
        # 空间特征
        spatial_feat_enhanced = x + self.alpha * self.spatial_mlp(x)
        
        # 计算融合权重
        spatial_global = spatial_feat_enhanced.mean(dim=1)
        freq_global = freq_feat_enhanced.mean(dim=1)
        fusion_input = torch.cat([spatial_global, freq_global], dim=-1)
        weights = self.fusion_gate(fusion_input)
        
        return weights[:, 0], weights[:, 1]


if __name__ == '__main__':
    # 测试代码
    print("测试空间-频域融合模块...")
    
    # 创建测试数据
    B, N, C = 2, 100, 256
    x = torch.randn(B, N, C)
    
    # 创建融合模块
    fusion = SpatialFrequencyFusion(C, reduction=4)
    
    # 前向传播
    out = fusion(x)
    
    print(f"输入形状: {x.shape}")
    print(f"输出形状: {out.shape}")
    print(f"输入范围: [{x.min():.3f}, {x.max():.3f}]")
    print(f"输出范围: [{out.min():.3f}, {out.max():.3f}]")
    
    # 获取融合权重
    w_spatial, w_freq = fusion.get_fusion_weights(x)
    print(f"\n融合权重:")
    print(f"空间域权重: {w_spatial.mean():.3f} ± {w_spatial.std():.3f}")
    print(f"频域权重: {w_freq.mean():.3f} ± {w_freq.std():.3f}")
    
    # 检查梯度
    print("\n检查梯度...")
    loss = out.sum()
    loss.backward()
    
    print("✓ 梯度计算正常")
    
    # 统计参数量
    total_params = sum(p.numel() for p in fusion.parameters())
    trainable_params = sum(p.numel() for p in fusion.parameters() if p.requires_grad)
    
    print(f"\n参数统计:")
    print(f"总参数量: {total_params:,}")
    print(f"可训练参数: {trainable_params:,}")
    print(f"参数占比: {trainable_params/total_params*100:.1f}%")
    
    print("\n✓ 空间-频域融合模块测试通过！")
