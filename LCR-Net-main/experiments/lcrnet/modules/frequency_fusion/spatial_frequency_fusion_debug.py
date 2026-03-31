"""
空间-频域融合模块 - 调试版

在修复版基础上添加详细的调试输出，帮助诊断问题
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .wavelet_transform import HaarWaveletTransform
from .channel_attention import ChannelAttention


class SpatialFrequencyFusionDebug(nn.Module):
    """
    空间-频域融合模块 - 调试版
    
    在forward中保存中间结果，用于分析
    """
    
    def __init__(self, channels, reduction=4, beta=0.5):
        super(SpatialFrequencyFusionDebug, self).__init__()
        
        self.channels = channels
        self.beta = beta
        
        # 模块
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
        
        # 用于保存调试信息
        self.debug_info = {}
        
    def forward(self, x):
        """
        前向传播 - 带调试信息
        """
        B, N, C = x.shape
        
        # 清空上次的调试信息
        self.debug_info = {}
        
        # ========== 步骤1: 频域信息提取 ==========
        LL, LH = self.wavelet(x)
        
        # 保存小波系数统计
        self.debug_info['LL_mean'] = LL.mean().item()
        self.debug_info['LL_std'] = LL.std().item()
        self.debug_info['LH_mean'] = LH.mean().item()
        self.debug_info['LH_std'] = LH.std().item()
        
        # ========== 步骤2: 频域特征处理 ==========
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
        
        freq_concat = torch.cat([LL_up, LH_up], dim=-1)
        freq_feat = self.freq_mlp(freq_concat)
        
        # 保存频域特征统计
        self.debug_info['freq_feat_mean'] = freq_feat.mean().item()
        self.debug_info['freq_feat_std'] = freq_feat.std().item()
        self.debug_info['freq_feat_norm'] = freq_feat.norm().item()
        
        # ========== 步骤3: 通道注意力增强 ==========
        freq_feat_enhanced = self.channel_attention(freq_feat)
        
        # 保存注意力增强后的统计
        self.debug_info['freq_enhanced_mean'] = freq_feat_enhanced.mean().item()
        self.debug_info['freq_enhanced_std'] = freq_feat_enhanced.std().item()
        
        # ========== 步骤4: 空间特征增强 ==========
        spatial_feat = self.spatial_mlp(x)
        
        # 保存空间特征统计
        self.debug_info['spatial_feat_mean'] = spatial_feat.mean().item()
        self.debug_info['spatial_feat_std'] = spatial_feat.std().item()
        self.debug_info['spatial_feat_norm'] = spatial_feat.norm().item()
        
        # ========== 步骤5: 自适应融合 ==========
        spatial_global = spatial_feat.mean(dim=1)
        freq_global = freq_feat_enhanced.mean(dim=1)
        
        fusion_input = torch.cat([spatial_global, freq_global], dim=-1)
        weights = self.fusion_gate(fusion_input)
        
        w_spatial = weights[:, 0].unsqueeze(1).unsqueeze(2)
        w_freq = weights[:, 1].unsqueeze(1).unsqueeze(2)
        
        # 保存融合权重（关键！）
        self.debug_info['w_spatial'] = w_spatial.mean().item()
        self.debug_info['w_freq'] = w_freq.mean().item()
        
        # 加权融合
        fused = w_spatial * spatial_feat + w_freq * freq_feat_enhanced
        
        # 保存融合后的统计
        self.debug_info['fused_mean'] = fused.mean().item()
        self.debug_info['fused_std'] = fused.std().item()
        
        # ========== 步骤6: 残差连接 ==========
        out = x + self.beta * fused
        
        # 保存输出统计
        self.debug_info['output_mean'] = out.mean().item()
        self.debug_info['output_std'] = out.std().item()
        
        # 计算输出相对于输入的变化
        change = (out - x).norm() / x.norm()
        self.debug_info['output_change_ratio'] = change.item()
        
        return out
    
    def get_debug_info(self):
        """获取调试信息"""
        return self.debug_info.copy()
    
    def print_debug_info(self):
        """打印调试信息"""
        print("\n" + "="*60)
        print("频域融合模块调试信息")
        print("="*60)
        
        print("\n【小波系数】")
        print(f"  LL (低频): mean={self.debug_info.get('LL_mean', 0):.4f}, "
              f"std={self.debug_info.get('LL_std', 0):.4f}")
        print(f"  LH (高频): mean={self.debug_info.get('LH_mean', 0):.4f}, "
              f"std={self.debug_info.get('LH_std', 0):.4f}")
        
        print("\n【特征统计】")
        print(f"  频域特征: mean={self.debug_info.get('freq_feat_mean', 0):.4f}, "
              f"std={self.debug_info.get('freq_feat_std', 0):.4f}, "
              f"norm={self.debug_info.get('freq_feat_norm', 0):.4f}")
        print(f"  空间特征: mean={self.debug_info.get('spatial_feat_mean', 0):.4f}, "
              f"std={self.debug_info.get('spatial_feat_std', 0):.4f}, "
              f"norm={self.debug_info.get('spatial_feat_norm', 0):.4f}")
        
        print("\n【融合权重】（关键！）")
        w_s = self.debug_info.get('w_spatial', 0)
        w_f = self.debug_info.get('w_freq', 0)
        print(f"  空间权重: {w_s:.4f} ({w_s*100:.1f}%)")
        print(f"  频域权重: {w_f:.4f} ({w_f*100:.1f}%)")
        
        if w_f < 0.1:
            print(f"  ⚠ 警告：频域权重太小！")
            print(f"     融合门控可能学习失败，总是选择空间特征")
        elif w_f > 0.9:
            print(f"  ⚠ 警告：频域权重太大！")
            print(f"     可能过度依赖频域，忽略空间信息")
        else:
            print(f"  ✓ 权重平衡合理")
        
        print("\n【输出变化】")
        change = self.debug_info.get('output_change_ratio', 0)
        print(f"  输出变化比例: {change:.4f} ({change*100:.2f}%)")
        
        if change < 0.01:
            print(f"  ⚠ 警告：输出几乎没有变化！")
            print(f"     频域融合可能没有起作用")
        
        print("="*60 + "\n")


if __name__ == '__main__':
    print("测试调试版融合模块...")
    
    B, N, C = 2, 100, 256
    x = torch.randn(B, N, C)
    
    # 创建调试版模块
    fusion = SpatialFrequencyFusionDebug(C, reduction=4, beta=0.5)
    
    # 前向传播
    out = fusion(x)
    
    # 打印调试信息
    fusion.print_debug_info()
    
    print("✓ 调试版测试完成！")
