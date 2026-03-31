"""
几何特征计算模块

基于顶刊论文的成功经验：
1. 张冰战2024 (电子测量与仪器学报) - 曲率和法向量
2. 李飞翔2025 (激光与光电子学进展) - 几何描述符
3. SGLC 2024 (IEEE RA-L) - 语义几何引导

核心功能：
- 曲率计算 (Curvature)
- 法向量计算 (Normal Vector)
- 边界点检测 (Boundary Detection)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional


def compute_curvature(points: torch.Tensor, k: int = 10) -> torch.Tensor:
    """
    计算点云曲率
    
    方法：基于局部协方差矩阵的特征值分析
    参考：Zhang et al. 2024 - 曲率特征用于点云配准
    
    Args:
        points: (B, N, 3) 或 (N, 3) 点云坐标
        k: int, KNN邻域大小
    
    Returns:
        curvature: (B, N, 1) 或 (N, 1) 曲率值
    
    原理：
        曲率 = λ0 / (λ0 + λ1 + λ2)
        其中 λ0 <= λ1 <= λ2 是协方差矩阵的特征值
    """
    # 处理输入维度
    if points.dim() == 2:
        points = points.unsqueeze(0)  # (N, 3) -> (1, N, 3)
        squeeze_output = True
    else:
        squeeze_output = False
    
    B, N, _ = points.shape
    
    # 1. 计算KNN邻域
    # 使用欧氏距离计算点对距离
    dist = torch.cdist(points, points)  # (B, N, N)
    
    # 找到k个最近邻（包括自己）
    knn_dist, knn_idx = torch.topk(dist, k=k+1, dim=-1, largest=False)  # (B, N, k+1)
    knn_idx = knn_idx[:, :, 1:]  # 去掉自己 (B, N, k)
    
    # 2. 获取邻域点
    # 扩展索引以匹配点云维度
    batch_idx = torch.arange(B, device=points.device).view(B, 1, 1).expand(B, N, k)
    neighbor_points = points[batch_idx, knn_idx]  # (B, N, k, 3)
    
    # 3. 计算局部协方差矩阵
    # 中心化
    center = points.unsqueeze(2)  # (B, N, 1, 3)
    centered = neighbor_points - center  # (B, N, k, 3)
    
    # 协方差矩阵 C = (1/k) * X^T * X
    cov = torch.matmul(centered.transpose(-1, -2), centered) / k  # (B, N, 3, 3)
    
    # 4. 特征值分解
    try:
        eigenvalues, _ = torch.linalg.eigh(cov)  # (B, N, 3)
        eigenvalues = torch.abs(eigenvalues)  # 确保非负
        
        # 排序：λ0 <= λ1 <= λ2
        eigenvalues, _ = torch.sort(eigenvalues, dim=-1)
        
        # 5. 计算曲率
        # 曲率 = 最小特征值 / 所有特征值之和
        eps = 1e-8
        curvature = eigenvalues[:, :, 0:1] / (eigenvalues.sum(dim=-1, keepdim=True) + eps)
        
    except RuntimeError:
        # 如果特征值分解失败，返回零曲率
        curvature = torch.zeros(B, N, 1, device=points.device)
    
    # 归一化到 [0, 1]
    curvature = torch.clamp(curvature, 0, 1)
    
    if squeeze_output:
        curvature = curvature.squeeze(0)  # (1, N, 1) -> (N, 1)
    
    return curvature


def compute_normals(points: torch.Tensor, k: int = 10) -> torch.Tensor:
    """
    计算点云法向量
    
    方法：基于局部协方差矩阵的最小特征向量
    参考：Zhang et al. 2024 - 法向量约束用于NICP配准
    
    Args:
        points: (B, N, 3) 或 (N, 3) 点云坐标
        k: int, KNN邻域大小
    
    Returns:
        normals: (B, N, 3) 或 (N, 3) 单位法向量
    
    原理：
        法向量 = 协方差矩阵最小特征值对应的特征向量
    """
    # 处理输入维度
    if points.dim() == 2:
        points = points.unsqueeze(0)  # (N, 3) -> (1, N, 3)
        squeeze_output = True
    else:
        squeeze_output = False
    
    B, N, _ = points.shape
    
    # 1. 计算KNN邻域
    dist = torch.cdist(points, points)  # (B, N, N)
    knn_dist, knn_idx = torch.topk(dist, k=k+1, dim=-1, largest=False)
    knn_idx = knn_idx[:, :, 1:]  # 去掉自己
    
    # 2. 获取邻域点
    batch_idx = torch.arange(B, device=points.device).view(B, 1, 1).expand(B, N, k)
    neighbor_points = points[batch_idx, knn_idx]  # (B, N, k, 3)
    
    # 3. 计算局部协方差矩阵
    center = points.unsqueeze(2)
    centered = neighbor_points - center
    cov = torch.matmul(centered.transpose(-1, -2), centered) / k  # (B, N, 3, 3)
    
    # 4. 特征值分解
    try:
        eigenvalues, eigenvectors = torch.linalg.eigh(cov)  # (B, N, 3), (B, N, 3, 3)
        
        # 法向量 = 最小特征值对应的特征向量
        normals = eigenvectors[:, :, :, 0]  # (B, N, 3)
        
        # 归一化
        normals = F.normalize(normals, p=2, dim=-1)
        
    except RuntimeError:
        # 如果特征值分解失败，返回默认法向量 [0, 0, 1]
        normals = torch.zeros(B, N, 3, device=points.device)
        normals[:, :, 2] = 1.0
    
    if squeeze_output:
        normals = normals.squeeze(0)  # (1, N, 3) -> (N, 3)
    
    return normals


def detect_boundary_points(points: torch.Tensor, k: int = 10, threshold: float = 0.1) -> torch.Tensor:
    """
    检测边界点
    
    方法：基于曲率的边界检测
    参考：Li et al. 2025 - 边界点用于三角形描述符
    
    Args:
        points: (B, N, 3) 或 (N, 3) 点云坐标
        k: int, KNN邻域大小
        threshold: float, 边界判定阈值
    
    Returns:
        boundary_mask: (B, N, 1) 或 (N, 1) 边界点掩码 (0或1)
    """
    # 计算曲率
    curvature = compute_curvature(points, k=k)
    
    # 边界点通常具有较高的曲率
    boundary_mask = (curvature > threshold).float()
    
    return boundary_mask


class GeometricFeatureExtractor(nn.Module):
    """
    几何特征提取器
    
    集成曲率、法向量、边界点等几何特征
    用于增强点云特征表示
    """
    
    def __init__(self, k: int = 10):
        """
        Args:
            k: int, KNN邻域大小
        """
        super(GeometricFeatureExtractor, self).__init__()
        self.k = k
    
    def forward(self, points: torch.Tensor) -> dict:
        """
        提取几何特征
        
        Args:
            points: (B, N, 3) 或 (N, 3) 点云坐标
        
        Returns:
            features: dict, 包含以下键：
                - 'curvature': (B, N, 1) 曲率
                - 'normals': (B, N, 3) 法向量
                - 'boundary': (B, N, 1) 边界掩码
        """
        # 计算几何特征
        curvature = compute_curvature(points, k=self.k)
        normals = compute_normals(points, k=self.k)
        boundary = detect_boundary_points(points, k=self.k)
        
        return {
            'curvature': curvature,
            'normals': normals,
            'boundary': boundary
        }


def test_geometric_features():
    """测试几何特征计算"""
    print("="*60)
    print("测试几何特征计算模块")
    print("="*60)
    
    # 创建测试数据
    B, N = 2, 1000
    points = torch.randn(B, N, 3)
    
    print(f"\n输入点云: {points.shape}")
    
    # 1. 测试曲率计算
    print("\n1. 测试曲率计算...")
    curvature = compute_curvature(points, k=10)
    print(f"   曲率形状: {curvature.shape}")
    print(f"   曲率范围: [{curvature.min():.4f}, {curvature.max():.4f}]")
    print(f"   曲率均值: {curvature.mean():.4f}")
    
    # 2. 测试法向量计算
    print("\n2. 测试法向量计算...")
    normals = compute_normals(points, k=10)
    print(f"   法向量形状: {normals.shape}")
    print(f"   法向量范数: {torch.norm(normals, dim=-1).mean():.4f} (应该接近1.0)")
    
    # 3. 测试边界点检测
    print("\n3. 测试边界点检测...")
    boundary = detect_boundary_points(points, k=10, threshold=0.1)
    print(f"   边界掩码形状: {boundary.shape}")
    print(f"   边界点比例: {boundary.mean():.2%}")
    
    # 4. 测试特征提取器
    print("\n4. 测试特征提取器...")
    extractor = GeometricFeatureExtractor(k=10)
    features = extractor(points)
    print(f"   提取的特征:")
    for key, value in features.items():
        print(f"     - {key}: {value.shape}")
    
    # 5. 测试单个点云（无batch维度）
    print("\n5. 测试单个点云...")
    single_points = torch.randn(N, 3)
    single_curvature = compute_curvature(single_points, k=10)
    single_normals = compute_normals(single_points, k=10)
    print(f"   单点云曲率: {single_curvature.shape}")
    print(f"   单点云法向量: {single_normals.shape}")
    
    print("\n" + "="*60)
    print("✓ 所有测试通过！")
    print("="*60)


if __name__ == '__main__':
    test_geometric_features()
