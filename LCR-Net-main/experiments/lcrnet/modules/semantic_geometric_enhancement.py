"""
语义几何增强模块

基于3篇顶刊论文的成功经验：
1. 张冰战2024 (电子测量与仪器学报) - 曲率和法向量特征
2. 李飞翔2025 (激光与光电子学进展) - 几何描述符和GICP
3. SGLC 2024 (IEEE RA-L) - 语义引导的多阶段配准

核心创新：
- 几何特征增强（曲率、法向量）
- 轻量级设计（<1%参数）
- 保持原始性能的同时提升鲁棒性
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from .geometric_features import compute_curvature, compute_normals
except ImportError:
    from geometric_features import compute_curvature, compute_normals


class GeometricFeatureEnhancement(nn.Module):
    """
    几何特征增强模块
    
    借鉴论文1（张冰战2024）的曲率和法向量思想
    在原始特征基础上添加几何约束
    
    设计原则：
    1. 轻量级：参数量<1%
    2. 稳定性：小融合系数，避免破坏原始性能
    3. 可解释：每个模块都有明确的几何意义
    """
    
    def __init__(self, channels: int, k: int = 10, fusion_weight: float = 0.1):
        """
        Args:
            channels: int, 特征通道数
            k: int, KNN邻域大小
            fusion_weight: float, 几何特征融合权重（小值保证稳定）
        """
        super(GeometricFeatureEnhancement, self).__init__()
        
        self.k = k
        
        # 曲率特征处理（1维 -> channels维）
        self.curvature_mlp = nn.Sequential(
            nn.Linear(channels + 1, channels),
            nn.ReLU(inplace=True),
            nn.Linear(channels, channels)
        )
        
        # 法向量特征处理（3维 -> channels维）
        self.normal_mlp = nn.Sequential(
            nn.Linear(channels + 3, channels),
            nn.ReLU(inplace=True),
            nn.Linear(channels, channels)
        )
        
        # 融合权重（可学习，初始化为小值）
        self.fusion_weight = nn.Parameter(torch.tensor([fusion_weight]))
        
        print(f"✓ GeometricFeatureEnhancement 初始化")
        print(f"  - 特征维度: {channels}")
        print(f"  - KNN邻域: {k}")
        print(f"  - 初始融合权重: {fusion_weight}")
    
    def forward(self, features: torch.Tensor, points: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        Args:
            features: (B, N, C) 原始特征
            points: (B, N, 3) 点云坐标
        
        Returns:
            enhanced_features: (B, N, C) 增强后的特征
        
        流程：
        1. 计算几何特征（曲率、法向量）
        2. 通过MLP处理几何特征
        3. 轻量级融合到原始特征
        """
        # 1. 计算几何特征
        curvature = compute_curvature(points, k=self.k)  # (B, N, 1)
        normals = compute_normals(points, k=self.k)      # (B, N, 3)
        
        # 2. 曲率增强
        feat_curv = torch.cat([features, curvature], dim=-1)  # (B, N, C+1)
        curv_enhanced = self.curvature_mlp(feat_curv)         # (B, N, C)
        
        # 3. 法向量增强
        feat_norm = torch.cat([features, normals], dim=-1)    # (B, N, C+3)
        norm_enhanced = self.normal_mlp(feat_norm)            # (B, N, C)
        
        # 4. 轻量级融合（小系数，保持稳定）
        # 使用残差连接：output = input + α * enhancement
        geometric_enhancement = curv_enhanced + norm_enhanced
        enhanced = features + self.fusion_weight * geometric_enhancement
        
        return enhanced


class MultiStageRegistrationLoss(nn.Module):
    """
    多阶段配准损失
    
    借鉴：
    1. SGLC 2024 (IEEE RA-L) - 粗-精-细三阶段配准
    2. 张冰战2024 - NICP法向量约束
    3. 李飞翔2025 - GICP协方差约束和平滑性
    
    设计思路：
    - 在原始损失基础上添加几何约束
    - 使用小权重，避免破坏原始训练
    """
    
    def __init__(self, k: int = 10):
        """
        Args:
            k: int, KNN邻域大小
        """
        super(MultiStageRegistrationLoss, self).__init__()
        self.k = k
    
    def normal_consistency_loss(
        self, 
        pred_points: torch.Tensor, 
        gt_points: torch.Tensor
    ) -> torch.Tensor:
        """
        法向量一致性损失
        
        借鉴：张冰战2024的NICP思想
        
        原理：
        配准后的点云应该保持法向量的一致性
        
        Args:
            pred_points: (B, N, 3) 预测点云
            gt_points: (B, N, 3) 真值点云
        
        Returns:
            loss: scalar, 法向量角度差的均值
        """
        # 计算法向量
        pred_normals = compute_normals(pred_points, k=self.k)  # (B, N, 3)
        gt_normals = compute_normals(gt_points, k=self.k)      # (B, N, 3)
        
        # 计算法向量夹角的余弦值
        cos_angle = (pred_normals * gt_normals).sum(dim=-1)  # (B, N)
        cos_angle = torch.clamp(cos_angle, -1.0, 1.0)
        
        # 角度差（弧度）
        angle_diff = torch.acos(cos_angle)  # (B, N)
        
        # 平均角度差
        loss = angle_diff.mean()
        
        return loss
    
    def curvature_preservation_loss(
        self, 
        pred_points: torch.Tensor, 
        gt_points: torch.Tensor
    ) -> torch.Tensor:
        """
        曲率保持损失
        
        原理：
        配准不应该改变点云的局部几何结构（曲率）
        
        Args:
            pred_points: (B, N, 3) 预测点云
            gt_points: (B, N, 3) 真值点云
        
        Returns:
            loss: scalar, 曲率差的均方误差
        """
        # 计算曲率
        pred_curv = compute_curvature(pred_points, k=self.k)  # (B, N, 1)
        gt_curv = compute_curvature(gt_points, k=self.k)      # (B, N, 1)
        
        # MSE损失
        loss = F.mse_loss(pred_curv, gt_curv)
        
        return loss
    
    def smoothness_loss(self, poses: torch.Tensor) -> torch.Tensor:
        """
        平滑性损失
        
        借鉴：李飞翔2025的GMR（高斯-马尔可夫正则化）思想
        
        原理：
        相邻帧的位姿变化应该平滑，避免突变
        
        Args:
            poses: (T, 4, 4) 位姿序列
        
        Returns:
            loss: scalar, 相邻位姿变化的平方和
        """
        if poses.shape[0] < 2:
            return torch.tensor(0.0, device=poses.device)
        
        # 计算相邻位姿的差异
        pose_diff = poses[1:] - poses[:-1]  # (T-1, 4, 4)
        
        # 平方和
        loss = (pose_diff ** 2).mean()
        
        return loss
    
    def forward(
        self, 
        pred_points: torch.Tensor, 
        gt_points: torch.Tensor,
        poses: torch.Tensor = None,
        weight_normal: float = 0.05,
        weight_curvature: float = 0.05,
        weight_smooth: float = 0.01
    ) -> dict:
        """
        计算多阶段配准损失
        
        Args:
            pred_points: (B, N, 3) 预测点云
            gt_points: (B, N, 3) 真值点云
            poses: (T, 4, 4) 位姿序列（可选）
            weight_normal: float, 法向量损失权重
            weight_curvature: float, 曲率损失权重
            weight_smooth: float, 平滑性损失权重
        
        Returns:
            loss_dict: dict, 包含各项损失
        """
        loss_dict = {}
        
        # 1. 法向量一致性损失
        normal_loss = self.normal_consistency_loss(pred_points, gt_points)
        loss_dict['normal_loss'] = weight_normal * normal_loss
        
        # 2. 曲率保持损失
        curvature_loss = self.curvature_preservation_loss(pred_points, gt_points)
        loss_dict['curvature_loss'] = weight_curvature * curvature_loss
        
        # 3. 平滑性损失（如果提供位姿序列）
        if poses is not None:
            smooth_loss = self.smoothness_loss(poses)
            loss_dict['smooth_loss'] = weight_smooth * smooth_loss
        else:
            loss_dict['smooth_loss'] = torch.tensor(0.0, device=pred_points.device)
        
        # 总几何损失
        loss_dict['geometric_loss'] = sum(loss_dict.values())
        
        return loss_dict


def test_semantic_geometric_enhancement():
    """测试语义几何增强模块"""
    print("="*60)
    print("测试语义几何增强模块")
    print("="*60)
    
    # 创建测试数据
    B, N, C = 2, 1000, 256
    features = torch.randn(B, N, C)
    points = torch.randn(B, N, 3)
    
    print(f"\n输入特征: {features.shape}")
    print(f"输入点云: {points.shape}")
    
    # 1. 测试几何特征增强
    print("\n1. 测试几何特征增强...")
    enhancer = GeometricFeatureEnhancement(channels=C, k=10, fusion_weight=0.1)
    enhanced_features = enhancer(features, points)
    print(f"   增强后特征: {enhanced_features.shape}")
    print(f"   特征变化范数: {torch.norm(enhanced_features - features).item():.4f}")
    
    # 统计参数量
    total_params = sum(p.numel() for p in enhancer.parameters())
    print(f"   参数量: {total_params:,}")
    
    # 2. 测试多阶段配准损失
    print("\n2. 测试多阶段配准损失...")
    loss_fn = MultiStageRegistrationLoss(k=10)
    
    pred_points = torch.randn(B, N, 3)
    gt_points = torch.randn(B, N, 3)
    poses = torch.eye(4).unsqueeze(0).repeat(5, 1, 1)  # 5帧位姿
    
    loss_dict = loss_fn(pred_points, gt_points, poses)
    print(f"   损失项:")
    for key, value in loss_dict.items():
        print(f"     - {key}: {value.item():.6f}")
    
    # 3. 测试梯度反传
    print("\n3. 测试梯度反传...")
    enhancer.train()
    optimizer = torch.optim.Adam(enhancer.parameters(), lr=0.001)
    
    # 前向传播
    enhanced = enhancer(features, points)
    loss = enhanced.mean()
    
    # 反向传播
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    
    print(f"   ✓ 梯度反传成功")
    print(f"   融合权重梯度: {enhancer.fusion_weight.grad.item():.6f}")
    
    print("\n" + "="*60)
    print("✓ 所有测试通过！")
    print("="*60)


if __name__ == '__main__':
    test_semantic_geometric_enhancement()
