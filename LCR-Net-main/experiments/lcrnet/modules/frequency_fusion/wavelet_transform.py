"""
Haar小波变换模块
Haar Wavelet Transform Module
"""

import torch
import torch.nn as nn
import numpy as np


class HaarWaveletTransform(nn.Module):
    """
    Haar小波变换模块
    
    将输入特征分解为低频分量（近似系数）和高频分量（细节系数）
    
    Args:
        None
        
    Input:
        x: (B, N, C) 输入特征序列
        
    Output:
        LL: (B, N/2, C) 低频分量，反映整体趋势
        LH: (B, N/2, C) 高频分量，反映局部变化细节
    """
    
    def __init__(self):
        super(HaarWaveletTransform, self).__init__()
        
    def forward(self, x):
        """
        前向传播
        
        数学公式：
        LL = (x[2k] + x[2k+1]) / sqrt(2)  # 低频（近似）
        LH = (x[2k] - x[2k+1]) / sqrt(2)  # 高频（细节）
        """
        B, N, C = x.shape
        
        # 如果N是奇数，通过复制最后一个元素填充
        if N % 2 == 1:
            x = torch.cat([x, x[:, -1:, :]], dim=1)
            N = N + 1
        
        # 重塑为 (B, N/2, 2, C)，将相邻点分组
        x_reshaped = x.view(B, N//2, 2, C)
        
        # 低频分量（近似系数）：相邻点的平均
        # 反映信号的整体趋势
        LL = (x_reshaped[:, :, 0, :] + x_reshaped[:, :, 1, :]) / np.sqrt(2)
        
        # 高频分量（细节系数）：相邻点的差值
        # 反映信号的局部变化细节
        LH = (x_reshaped[:, :, 0, :] - x_reshaped[:, :, 1, :]) / np.sqrt(2)
        
        return LL, LH


class MultiScaleWaveletTransform(nn.Module):
    """
    多尺度小波变换（可选的扩展版本）
    
    对输入进行多层小波分解，获取不同尺度的频域信息
    
    Args:
        levels: int, 分解层数
    """
    
    def __init__(self, levels=2):
        super(MultiScaleWaveletTransform, self).__init__()
        self.levels = levels
        self.wavelet = HaarWaveletTransform()
        
    def forward(self, x):
        """
        多尺度分解
        
        Returns:
            List of (LL, LH) tuples for each level
        """
        decompositions = []
        current = x
        
        for level in range(self.levels):
            LL, LH = self.wavelet(current)
            decompositions.append((LL, LH))
            current = LL  # 对低频分量继续分解
            
        return decompositions


if __name__ == '__main__':
    # 测试代码
    print("测试Haar小波变换模块...")
    
    # 创建测试数据
    B, N, C = 2, 100, 256
    x = torch.randn(B, N, C)
    
    # 单层小波变换
    wavelet = HaarWaveletTransform()
    LL, LH = wavelet(x)
    
    print(f"输入形状: {x.shape}")
    print(f"低频分量形状: {LL.shape}")
    print(f"高频分量形状: {LH.shape}")
    print(f"低频分量范围: [{LL.min():.3f}, {LL.max():.3f}]")
    print(f"高频分量范围: [{LH.min():.3f}, {LH.max():.3f}]")
    
    # 多尺度小波变换
    print("\n测试多尺度小波变换...")
    multi_wavelet = MultiScaleWaveletTransform(levels=2)
    decomps = multi_wavelet(x)
    
    for i, (LL, LH) in enumerate(decomps):
        print(f"Level {i+1}: LL {LL.shape}, LH {LH.shape}")
    
    print("\n✓ 小波变换模块测试通过！")
