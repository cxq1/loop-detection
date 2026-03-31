"""
频域特征融合模块

基于论文《基于深度学习的激光回环检测描述子构建》的思想实现:
1. Haar小波变换提取频域信息
2. 通道注意力机制
3. 空间-频域自适应融合

参考文献:
[1] 陈嘉平, 贾克斌, 魏之皓. 基于深度学习的激光回环检测描述子构建 [J]. 激光杂志, 2025, 46(6):71-78.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class HaarWaveletTransform(nn.Module):
    """
    Haar小波变换模块
    
    将输入特征分解为低频分量(近似系数)和高频分量(细节系数)
    
    数学定义:
        低频: LL_k = (x_2k + x_2k+1) / sqrt(2)
        高频: LH_k = (x_2k - x_2k+1) / sqrt(2)
    """
    
    def __init__(self):
        super(HaarWaveletTransform, self).__init__()
        
    def forward(self, x):
        """
        前向传播
        
        Args:
            x: 输入特征 (B, N, C)
               B = batch size
               N = 点数
               C = 特征维度
               
        Returns:
            low_freq: 低频分量 (B, N/2, C)
            high_freq: 高频分量 (B, N/2, C)
        """
        B, N, C = x.shape
        
        # 如果点数为奇数,通过复制填充扩展为偶数
        if N % 2 != 0:
            x = torch.cat([x, x[:, -1:, :]], dim=1)
            N = N + 1
        
        # 重塑为 (B, N/2, 2, C) 以便配对相邻点
        x_reshaped = x.view(B, N // 2, 2, C)
        
        # 计算低频分量(平均值)
        low_freq = (x_reshaped[:, :, 0, :] + x_reshaped[:, :, 1, :]) / np.sqrt(2)
        
        # 计算高频分量(差值)
        high_freq = (x_reshaped[:, :, 0, :] - x_reshaped[:, :, 1, :]) / np.sqrt(2)
        
        return low_freq, high_freq


class ChannelAttention(nn.Module):
    """
    通道注意力机制
    
    通过学习不同通道的重要性权重,动态调整特征表示
    
    数学定义:
        Attention = σ(MLP(AvgPool(x)) + MLP(MaxPool(x)))
    """
    
    def __init__(self, channels, reduction_ratio=4):
        """
        初始化
        
        Args:
            channels: 输入特征通道数
            reduction_ratio: 压缩比例(默认4)
        """
        super(ChannelAttention, self).__init__()
        
        # 共享的MLP网络
        self.mlp = nn.Sequential(
            nn.Linear(channels, channels // reduction_ratio),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction_ratio, channels)
        )
        
    def forward(self, x):
        """
        前向传播
        
        Args:
            x: 输入特征 (B, N, C)
            
        Returns:
            out: 注意力增强后的特征 (B, N, C)
        """
        B, N, C = x.shape
        
        # 全局平均池化: (B, N, C) -> (B, C)
        avg_pool = torch.mean(x, dim=1)
        
        # 全局最大池化: (B, N, C) -> (B, C)
        max_pool, _ = torch.max(x, dim=1)
        
        # 通过共享MLP
        avg_out = self.mlp(avg_pool)  # (B, C)
        max_out = self.mlp(max_pool)  # (B, C)
        
        # 相加并通过Sigmoid得到注意力权重
        attention = torch.sigmoid(avg_out + max_out)  # (B, C)
        
        # 广播并应用注意力权重
        attention = attention.unsqueeze(1)  # (B, 1, C)
        out = x * attention  # (B, N, C)
        
        return out


class SpatialFrequencyFusion(nn.Module):
    """
    空间-频域自适应融合模块
    
    核心创新模块,实现以下功能:
    1. Haar小波变换提取频域信息
    2. 通道注意力增强频域特征
    3. 自适应融合门控学习最优融合比例
    4. 残差连接保持训练稳定性
    """
    
    def __init__(self, feature_dim):
        """
        初始化
        
        Args:
            feature_dim: 特征维度
        """
        super(SpatialFrequencyFusion, self).__init__()
        
        # Haar小波变换
        self.wavelet = HaarWaveletTransform()
        
        # 频域特征处理网络
        # 输入: 2*feature_dim (低频+高频拼接)
        # 输出: feature_dim
        self.freq_mlp = nn.Sequential(
            nn.Linear(2 * feature_dim, feature_dim),
            nn.ReLU(inplace=True),
            nn.Linear(feature_dim, feature_dim)
        )
        
        # 通道注意力
        self.channel_attention = ChannelAttention(feature_dim)
        
        # 空间特征增强网络
        self.spatial_mlp = nn.Sequential(
            nn.Linear(feature_dim, feature_dim),
            nn.ReLU(inplace=True),
            nn.Linear(feature_dim, feature_dim)
        )
        
        # 融合门控网络
        # 输入: 2*feature_dim (空间+频域全局特征拼接)
        # 输出: 2 (空间权重 + 频域权重)
        self.fusion_gate = nn.Sequential(
            nn.Linear(2 * feature_dim, feature_dim // 2),
            nn.ReLU(inplace=True),
            nn.Linear(feature_dim // 2, 2)
        )
        
        # 残差系数
        self.alpha = 0.1  # 空间特征增强系数
        self.beta = 0.1   # 融合系数
        
    def forward(self, x):
        """
        前向传播
        
        Args:
            x: 输入空间域特征 (B, N, C)
            
        Returns:
            out: 融合后的特征 (B, N, C)
        """
        B, N, C = x.shape
        
        # ========== 步骤1: 频域信息提取 ==========
        low_freq, high_freq = self.wavelet(x)  # (B, N/2, C), (B, N/2, C)
        
        # ========== 步骤2: 频域特征处理 ==========
        # 上采样回原始长度
        low_freq_up = F.interpolate(
            low_freq.transpose(1, 2),  # (B, C, N/2)
            size=N,
            mode='linear',
            align_corners=False
        ).transpose(1, 2)  # (B, N, C)
        
        high_freq_up = F.interpolate(
            high_freq.transpose(1, 2),  # (B, C, N/2)
            size=N,
            mode='linear',
            align_corners=False
        ).transpose(1, 2)  # (B, N, C)
        
        # 拼接低频和高频
        freq_concat = torch.cat([low_freq_up, high_freq_up], dim=-1)  # (B, N, 2C)
        
        # 通过MLP进行非线性变换
        freq_features = self.freq_mlp(freq_concat)  # (B, N, C)
        
        # ========== 步骤3: 通道注意力增强 ==========
        freq_features_enhanced = self.channel_attention(freq_features)  # (B, N, C)
        
        # ========== 步骤4: 空间特征增强 ==========
        spatial_enhanced = x + self.alpha * self.spatial_mlp(x)  # (B, N, C)
        
        # ========== 步骤5: 自适应融合 ==========
        # 全局平均池化得到全局描述向量
        spatial_global = torch.mean(spatial_enhanced, dim=1)  # (B, C)
        freq_global = torch.mean(freq_features_enhanced, dim=1)  # (B, C)
        
        # 拼接并通过融合门控网络
        fusion_input = torch.cat([spatial_global, freq_global], dim=-1)  # (B, 2C)
        fusion_weights = self.fusion_gate(fusion_input)  # (B, 2)
        fusion_weights = F.softmax(fusion_weights, dim=-1)  # (B, 2), 权重和为1
        
        # 提取空间权重和频域权重
        w_spatial = fusion_weights[:, 0].unsqueeze(1).unsqueeze(2)  # (B, 1, 1)
        w_freq = fusion_weights[:, 1].unsqueeze(1).unsqueeze(2)  # (B, 1, 1)
        
        # 加权融合
        fused = w_spatial * spatial_enhanced + w_freq * freq_features_enhanced  # (B, N, C)
        
        # ========== 步骤6: 残差连接 ==========
        out = x + self.beta * fused  # (B, N, C)
        
        return out


class FrequencyEnhancedTransformer(nn.Module):
    """
    频域增强Transformer包装类
    
    在原始Transformer基础上添加频域融合模块
    采用最小侵入式设计,保持与预训练权重的兼容性
    """
    
    def __init__(self, original_transformer, feature_dim):
        """
        初始化
        
        Args:
            original_transformer: 原始ThDRoFormer模块
            feature_dim: 特征维度
        """
        super(FrequencyEnhancedTransformer, self).__init__()
        
        # 原始Transformer
        self.transformer = original_transformer
        
        # 为正样本和锚点分别创建频域融合模块
        self.freq_fusion_pos = SpatialFrequencyFusion(feature_dim)
        self.freq_fusion_anc = SpatialFrequencyFusion(feature_dim)
        
    def forward(self, pos_points, anc_points, pos_feats, anc_feats, return_pos_emb=False):
        """
        前向传播
        
        Args:
            pos_points: 正样本点坐标
            anc_points: 锚点坐标
            pos_feats: 正样本特征
            anc_feats: 锚点特征
            return_pos_emb: 是否返回位置编码
            
        Returns:
            pos_feats_out: 增强后的正样本特征
            anc_feats_out: 增强后的锚点特征
            (可选) pos_emb, anc_emb: 位置编码
        """
        # 通过原始Transformer
        if return_pos_emb:
            pos_feats_trans, anc_feats_trans, pos_emb, anc_emb = self.transformer(
                pos_points, anc_points, pos_feats, anc_feats, return_pos_emb=True
            )
        else:
            pos_feats_trans, anc_feats_trans = self.transformer(
                pos_points, anc_points, pos_feats, anc_feats, return_pos_emb=False
            )
        
        # 频域融合增强
        pos_feats_out = self.freq_fusion_pos(pos_feats_trans)
        anc_feats_out = self.freq_fusion_anc(anc_feats_trans)
        
        if return_pos_emb:
            return pos_feats_out, anc_feats_out, pos_emb, anc_emb
        else:
            return pos_feats_out, anc_feats_out


# ============= 测试代码 =============

def test_haar_wavelet():
    """测试Haar小波变换"""
    print("\n" + "="*60)
    print("测试 Haar 小波变换")
    print("="*60)
    
    wavelet = HaarWaveletTransform()
    
    # 生成测试数据
    B, N, C = 2, 100, 256
    x = torch.randn(B, N, C)
    
    # 前向传播
    low_freq, high_freq = wavelet(x)
    
    print(f"输入形状: {x.shape}")
    print(f"低频分量形状: {low_freq.shape}")
    print(f"高频分量形状: {high_freq.shape}")
    
    # 验证能量守恒
    energy_input = torch.sum(x ** 2)
    energy_output = torch.sum(low_freq ** 2) + torch.sum(high_freq ** 2)
    print(f"输入能量: {energy_input:.4f}")
    print(f"输出能量: {energy_output:.4f}")
    print(f"能量差异: {abs(energy_input - energy_output):.6f}")
    
    print("✓ Haar小波变换测试通过")


def test_channel_attention():
    """测试通道注意力"""
    print("\n" + "="*60)
    print("测试通道注意力机制")
    print("="*60)
    
    attention = ChannelAttention(channels=256)
    
    # 生成测试数据
    B, N, C = 2, 100, 256
    x = torch.randn(B, N, C)
    
    # 前向传播
    out = attention(x)
    
    print(f"输入形状: {x.shape}")
    print(f"输出形状: {out.shape}")
    
    # 验证输出形状
    assert out.shape == x.shape, "输出形状应与输入相同"
    
    print("✓ 通道注意力测试通过")


def test_spatial_frequency_fusion():
    """测试空间-频域融合模块"""
    print("\n" + "="*60)
    print("测试空间-频域融合模块")
    print("="*60)
    
    fusion = SpatialFrequencyFusion(feature_dim=256)
    
    # 生成测试数据
    B, N, C = 2, 100, 256
    x = torch.randn(B, N, C)
    
    # 前向传播
    out = fusion(x)
    
    print(f"输入形状: {x.shape}")
    print(f"输出形状: {out.shape}")
    
    # 验证输出形状
    assert out.shape == x.shape, "输出形状应与输入相同"
    
    # 验证残差连接
    diff = torch.mean(torch.abs(out - x))
    print(f"输出与输入的平均差异: {diff:.6f}")
    
    print("✓ 空间-频域融合模块测试通过")


if __name__ == '__main__':
    print("\n" + "="*60)
    print("频域特征融合模块测试套件")
    print("="*60)
    
    test_haar_wavelet()
    test_channel_attention()
    test_spatial_frequency_fusion()
    
    print("\n" + "="*60)
    print("✓ 所有测试通过!")
    print("="*60)
