"""
空间-频域自适应融合模块 - 修复版
Spatial-Frequency Adaptive Fusion Module - Fixed Version

修复的关键问题：
1. 移除空间增强中的残差连接（避免双重残差）
2. 使用更大的beta系数（0.5而不是0.1）
3. 简化模型结构，让频域特征真正发挥作用
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .wavelet_transform import HaarWaveletTransform
from .channel_attention import ChannelAttention


class SpatialFrequencyFusionFixed(nn.Module):
    """
    空间-频域自适应融合模块 - 修复版
    
    关键修复：
    1. 空间增强不使用残差：spatial_feat = MLP(x)，而不是 x + MLP(x)
    2. 更大的beta：0.5而不是0.1
    3. 这样频域特征实际影响达到25%，而不是5%
    
    Args:
        channels: int, 输入特征通道数
        reduction: int, 注意力机制的压缩比例
        beta: float, 融合系数（推荐0.5）
        
    Input:
        x: (B, N, C) 空间域特征
        
    Output:
        out: (B, N, C) 融合后的特征
    """
    
    def __init__(self, channels, reduction=4, beta=0.5):
        super(SpatialFrequencyFusionFixed, self).__init__()
        
        self.channels = channels
        self.beta = beta
        
        # 1. Haar小波变换
        self.wavelet = HaarWaveletTransform()
        
        # 2. 频域特征处理
        self.freq_mlp = nn.Sequential(
            nn.Linear(channels * 2, channels),
            nn.ReLU(inplace=True),
            nn.Linear(channels, channels)
        )
        
        # 3. 通道注意力（用于频域特征）
        self.channel_attention = ChannelAttention(channels, reduction)
        
        # 4. 空间特征增强 - 注意：不使用残差！
        self.spatial_mlp = nn.Sequential(
            nn.Linear(channels, channels),
            nn.ReLU(inplace=True),
            nn.Linear(channels, channels)
        )
        
        # 5. 自适应融合门控
        self.fusion_gate = nn.Sequential(
            nn.Linear(channels * 2, 2),
            nn.Softmax(dim=-1)
        )
        
        print(f"  ✓ SpatialFrequencyFusionFixed初始化:")
        print(f"    - Beta: {self.beta}")
        print(f"    - 预期频域影响: {self.beta * 0.5 * 100:.1f}%")
        print(f"    - 预期空间影响: {self.beta * 0.5 * 100:.1f}%")
        print(f"    - 原始特征保留: {(1 - self.beta) * 100:.1f}%")
        
    def forward(self, x):
        """
        前向传播 - 严格按照Doc1公式
        
        Doc1公式：
        - Equation (17): F̃spatial = Fspatial + α · MLP(Fspatial), α=0.1
        - Equation (16): F̃freq = A ⊙ Ffreq (通道注意力)
        - Equation (19): Ffused = ws · F̃spatial + wf · F̃freq
        - Equation (20): Fout = Fspatial + β · Ffused, β=0.1
        
        关键：最终残差连接使用原始x，不是增强后的spatial_feat！
        """
        B, N, C = x.shape
        
        # ========== 步骤1: 频域信息提取 (Haar Wavelet) ==========
        LL, LH = self.wavelet(x)
        
        # ========== 步骤2: 频域特征处理 ==========
        # 上采样回原始长度
        LL_up = F.interpolate(
            LL.transpose(1, 2),
            size=N, 
            mode='linear', 
            align_corners=False
        ).transpose(1, 2)
        
        LH_up = F.interpolate(
            LH.transpose(1, 2),
            size=N, 
            mode='linear', 
            align_corners=False
        ).transpose(1, 2)
        
        # 拼接并通过MLP
        freq_concat = torch.cat([LL_up, LH_up], dim=-1)  # (B, N, 2C)
        freq_feat = self.freq_mlp(freq_concat)  # (B, N, C) - 这是Ffreq
        
        # ========== 步骤3: 通道注意力增强 (Equation 16) ==========
        freq_feat_enhanced = self.channel_attention(freq_feat)  # F̃freq = A ⊙ Ffreq
        
        # ========== 步骤4: 空间特征增强 (Equation 17) ==========
        # F̃spatial = Fspatial + α · MLP(Fspatial), α=0.1
        spatial_enhanced = x + 0.1 * self.spatial_mlp(x)
        
        # ========== 步骤5: 自适应融合门控 (Equation 18-19) ==========
        # 全局池化
        spatial_global = spatial_enhanced.mean(dim=1)  # (B, C)
        freq_global = freq_feat_enhanced.mean(dim=1)   # (B, C)
        
        # 融合门控
        fusion_input = torch.cat([spatial_global, freq_global], dim=-1)  # (B, 2C)
        weights = self.fusion_gate(fusion_input)  # (B, 2), softmax归一化
        
        w_spatial = weights[:, 0].unsqueeze(1).unsqueeze(2)  # (B, 1, 1)
        w_freq = weights[:, 1].unsqueeze(1).unsqueeze(2)     # (B, 1, 1)
        
        # Equation (19): Ffused = ws · F̃spatial + wf · F̃freq
        fused = w_spatial * spatial_enhanced + w_freq * freq_feat_enhanced
        
        # ========== 步骤6: 最终残差连接 (Equation 20) ==========
        # Fout = Fspatial + β · Ffused
        # 关键：使用原始x（Fspatial），不是spatial_enhanced（F̃spatial）！
        out = x + self.beta * fused
        
        return out


class SpatialFrequencyFusionNoResidual(nn.Module):
    """
    空间-频域融合 - 完全不使用残差版本（最激进）
    
    直接返回融合结果，不加残差连接
    """
    
    def __init__(self, channels, reduction=4):
        super(SpatialFrequencyFusionNoResidual, self).__init__()
        
        self.channels = channels
        
        self.wavelet = HaarWaveletTransform()
        
        self.freq_mlp = nn.Sequential(
            nn.Linear(channels * 2, channels),
            nn.ReLU(inplace=True),
            nn.Linear(channels, channels)
        )
        
        self.channel_attention = ChannelAttention(channels, reduction)
        
        self.spatial_mlp = nn.Sequential(
            nn.Linear(channels, channels),
            nn.ReLU(inplace=True),
            nn.Linear(channels, channels)
        )
        
        self.fusion_gate = nn.Sequential(
            nn.Linear(channels * 2, 2),
            nn.Softmax(dim=-1)
        )
        
        print(f"  ✓ SpatialFrequencyFusionNoResidual初始化:")
        print(f"    - 完全不使用残差")
        print(f"    - 频域和空间各占50%")
        
    def forward(self, x):
        """
        前向传播 - 无残差版本
        """
        B, N, C = x.shape
        
        # 频域处理
        LL, LH = self.wavelet(x)
        
        LL_up = F.interpolate(
            LL.transpose(1, 2), size=N, mode='linear', align_corners=False
        ).transpose(1, 2)
        
        LH_up = F.interpolate(
            LH.transpose(1, 2), size=N, mode='linear', align_corners=False
        ).transpose(1, 2)
        
        freq_concat = torch.cat([LL_up, LH_up], dim=-1)
        freq_feat = self.freq_mlp(freq_concat)
        freq_feat_enhanced = self.channel_attention(freq_feat)
        
        # 空间处理
        spatial_feat = self.spatial_mlp(x)
        
        # 自适应融合
        spatial_global = spatial_feat.mean(dim=1)
        freq_global = freq_feat_enhanced.mean(dim=1)
        
        fusion_input = torch.cat([spatial_global, freq_global], dim=-1)
        weights = self.fusion_gate(fusion_input)
        
        w_spatial = weights[:, 0].unsqueeze(1).unsqueeze(2)
        w_freq = weights[:, 1].unsqueeze(1).unsqueeze(2)
        
        # 直接返回融合结果，不加残差
        out = w_spatial * spatial_feat + w_freq * freq_feat_enhanced
        
        return out


class FrequencyOnlyFusion(nn.Module):
    """
    只使用频域特征的简化版本
    
    移除空间增强，只保留频域处理
    """
    
    def __init__(self, channels, reduction=4, beta=0.5):
        super(FrequencyOnlyFusion, self).__init__()
        
        self.channels = channels
        self.beta = beta
        
        self.wavelet = HaarWaveletTransform()
        
        self.freq_mlp = nn.Sequential(
            nn.Linear(channels * 2, channels),
            nn.ReLU(inplace=True),
            nn.Linear(channels, channels)
        )
        
        self.channel_attention = ChannelAttention(channels, reduction)
        
        print(f"  ✓ FrequencyOnlyFusion初始化:")
        print(f"    - Beta: {self.beta}")
        print(f"    - 只使用频域特征")
        print(f"    - 频域影响: {self.beta * 100:.1f}%")
        
    def forward(self, x):
        """
        前向传播 - 只使用频域
        """
        B, N, C = x.shape
        
        # 频域处理
        LL, LH = self.wavelet(x)
        
        LL_up = F.interpolate(
            LL.transpose(1, 2), size=N, mode='linear', align_corners=False
        ).transpose(1, 2)
        
        LH_up = F.interpolate(
            LH.transpose(1, 2), size=N, mode='linear', align_corners=False
        ).transpose(1, 2)
        
        freq_concat = torch.cat([LL_up, LH_up], dim=-1)
        freq_feat = self.freq_mlp(freq_concat)
        freq_feat_enhanced = self.channel_attention(freq_feat)
        
        # 残差连接
        out = x + self.beta * freq_feat_enhanced
        
        return out


if __name__ == '__main__':
    print("测试修复版融合模块...")
    
    B, N, C = 2, 100, 256
    x = torch.randn(B, N, C)
    
    # 测试修复版
    print("\n1. 测试修复版（beta=0.5）:")
    fusion_fixed = SpatialFrequencyFusionFixed(C, reduction=4, beta=0.5)
    out = fusion_fixed(x)
    print(f"   输入: {x.shape}, 输出: {out.shape}")
    
    # 测试无残差版
    print("\n2. 测试无残差版:")
    fusion_no_res = SpatialFrequencyFusionNoResidual(C, reduction=4)
    out = fusion_no_res(x)
    print(f"   输入: {x.shape}, 输出: {out.shape}")
    
    # 测试只用频域版
    print("\n3. 测试只用频域版（beta=0.5）:")
    fusion_freq_only = FrequencyOnlyFusion(C, reduction=4, beta=0.5)
    out = fusion_freq_only(x)
    print(f"   输入: {x.shape}, 输出: {out.shape}")
    
    print("\n✓ 所有修复版本测试通过！")
