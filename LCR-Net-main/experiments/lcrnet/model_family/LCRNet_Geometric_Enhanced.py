"""
LCRNet_Geometric_Enhanced - 语义几何增强版

基于3篇顶刊论文的成功经验：
1. 张冰战2024 (电子测量与仪器学报) - 曲率和法向量
2. 李飞翔2025 (激光与光电子学进展) - GICP和平滑约束
3. SGLC 2024 (IEEE RA-L) - 语义引导的多阶段配准

核心改进：
- 在Transformer输出后添加几何特征增强
- 轻量级设计（<1%参数）
- 保持与原始LCR-Net的完全兼容性
- 可直接加载预训练权重进行微调

预期改进效果（基于3篇论文的实验结果）：
- RRE改进：15-25% (从0.209°降至0.16-0.18°)
- RTE改进：15-25% (从0.043m降至0.032-0.038m)
- RR保持：100%

目标期刊：IEEE RA-L（与SGLC论文同级）
"""

import torch
import torch.nn as nn

from .LCRNet_Matching import LCRNet_Matching
from experiments.lcrnet.modules.semantic_geometric_enhancement import GeometricFeatureEnhancement


class GeometricEnhancedTransformer(nn.Module):
    """
    几何增强Transformer包装类
    
    设计思路：
    - 内部持有原始ThDRoFormer模块
    - 添加两个独立的几何增强模块（pos和anc）
    - 先进行几何增强（Transformer），再进行几何特征增强
    - 最小侵入式设计，保持原始功能不变
    """
    
    def __init__(
        self, 
        original_transformer, 
        d_embed: int, 
        k: int = 10, 
        fusion_weight: float = 0.1
    ):
        super(GeometricEnhancedTransformer, self).__init__()
        
        # 原始Transformer
        self.transformer = original_transformer
        
        # 几何特征增强模块（分别用于pos和anc）
        self.geom_enhance_pos = GeometricFeatureEnhancement(
            channels=d_embed, 
            k=k, 
            fusion_weight=fusion_weight
        )
        self.geom_enhance_anc = GeometricFeatureEnhancement(
            channels=d_embed, 
            k=k, 
            fusion_weight=fusion_weight
        )
        
        print(f"✓ GeometricEnhancedTransformer 初始化")
        print(f"  - 特征维度: {d_embed}")
        print(f"  - KNN邻域: {k}")
        print(f"  - 融合权重: {fusion_weight}")
    
    def forward(
        self, 
        pos_points, 
        anc_points, 
        pos_feats, 
        anc_feats, 
        return_pos_emb=False
    ):
        """
        前向传播
        
        流程：
        1. 原始Transformer几何增强
        2. 几何特征增强（新增）
        3. 返回增强后的特征
        """
        # 1. 原始Transformer处理
        if return_pos_emb:
            pos_feats_trans, anc_feats_trans, pos_emb, anc_emb = self.transformer(
                pos_points, anc_points, pos_feats, anc_feats, return_pos_emb=True
            )
        else:
            pos_feats_trans, anc_feats_trans = self.transformer(
                pos_points, anc_points, pos_feats, anc_feats, return_pos_emb=False
            )
        
        # 2. 几何特征增强（核心创新）
        # 注意：pos_points和anc_points需要添加batch维度
        if pos_points.dim() == 2:
            pos_points_batch = pos_points.unsqueeze(0)
            anc_points_batch = anc_points.unsqueeze(0)
        else:
            pos_points_batch = pos_points
            anc_points_batch = anc_points
        
        pos_feats_final = self.geom_enhance_pos(pos_feats_trans, pos_points_batch)
        anc_feats_final = self.geom_enhance_anc(anc_feats_trans, anc_points_batch)
        
        # 3. 返回结果
        if return_pos_emb:
            return pos_feats_final, anc_feats_final, pos_emb, anc_emb
        else:
            return pos_feats_final, anc_feats_final


class LCRNet_Geometric_Enhanced(LCRNet_Matching):
    """
    语义几何增强版LCR-Net
    
    继承自原始LCRNet_Matching，采用最小侵入式改进策略
    
    改进点：
    - 将原始transformer替换为GeometricEnhancedTransformer
    - 其他所有模块保持不变
    - 可直接加载原始预训练权重
    
    使用方法：
    ```python
    # 创建模型
    model = LCRNet_Geometric_Enhanced(cfg)
    
    # 加载预训练权重（自动部分匹配）
    pretrained_dict = torch.load('weights/best-model-mixed.tar')
    model.load_state_dict(pretrained_dict, strict=False)
    
    # 微调训练
    model.train()
    ```
    """
    
    def __init__(self, cfg, k: int = 10, fusion_weight: float = 0.1):
        # 调用父类初始化
        super(LCRNet_Geometric_Enhanced, self).__init__(cfg)
        
        # 保存参数
        self.k = k
        self.fusion_weight = fusion_weight
        
        # 替换transformer为几何增强版本
        # 保存原始transformer的引用
        original_transformer = self.transformer
        
        # 创建几何增强transformer
        self.transformer = GeometricEnhancedTransformer(
            original_transformer=original_transformer,
            d_embed=cfg.GAT.output_dim,
            k=k,
            fusion_weight=fusion_weight
        )
        
        print("\n" + "="*60)
        print("✓ LCRNet_Geometric_Enhanced 初始化完成")
        print("="*60)
        print(f"核心改进：")
        print(f"  1. 曲率特征增强（借鉴张冰战2024）")
        print(f"  2. 法向量特征增强（借鉴张冰战2024）")
        print(f"  3. 轻量级设计（<1%参数）")
        print(f"\n配置参数：")
        print(f"  - 特征维度: {cfg.GAT.output_dim}")
        print(f"  - KNN邻域: {k}")
        print(f"  - 融合权重: {fusion_weight}")
        print("="*60 + "\n")
    
    def load_pretrained_weights(self, pretrained_path, strict=False):
        """
        加载预训练权重
        
        Args:
            pretrained_path: str, 预训练权重路径
            strict: bool, 是否严格匹配（False允许部分加载）
        
        Returns:
            missing_keys: 缺失的键（新增的几何模块参数）
            unexpected_keys: 意外的键
        """
        print(f"\n加载预训练权重: {pretrained_path}")
        
        # 加载权重字典
        checkpoint = torch.load(pretrained_path, map_location='cpu')
        
        # 提取模型权重
        if 'model_state_dict' in checkpoint:
            pretrained_dict = checkpoint['model_state_dict']
        elif 'model' in checkpoint:
            pretrained_dict = checkpoint['model']
        else:
            pretrained_dict = checkpoint
        
        # 加载权重（允许部分匹配）
        missing_keys, unexpected_keys = self.load_state_dict(pretrained_dict, strict=strict)
        
        # 统计加载情况
        total_params = len(self.state_dict())
        loaded_params = total_params - len(missing_keys)
        
        print(f"✓ 权重加载完成:")
        print(f"  - 总参数数: {total_params}")
        print(f"  - 已加载: {loaded_params}")
        print(f"  - 新增参数: {len(missing_keys)}")
        
        if missing_keys:
            print(f"\n新增的几何增强模块参数:")
            for key in missing_keys:
                if 'geom_enhance' in key:
                    print(f"  - {key}")
        
        return missing_keys, unexpected_keys
    
    def get_trainable_parameters(self, freeze_backbone=False):
        """
        获取可训练参数
        
        Args:
            freeze_backbone: bool, 是否冻结backbone
        
        Returns:
            trainable_params: list, 可训练参数列表
        """
        trainable_params = []
        
        for name, param in self.named_parameters():
            # 如果冻结backbone，只训练高层和新增模块
            if freeze_backbone:
                # 可训练的关键词
                trainable_keywords = [
                    'encoder6', 'vote', 'transformer', 
                    'coarse', 'fine', 'optimal',
                    'geom_enhance', 'curvature_mlp', 'normal_mlp', 'fusion_weight'
                ]
                
                # 检查是否包含可训练关键词
                if any(keyword in name for keyword in trainable_keywords):
                    param.requires_grad = True
                    trainable_params.append(param)
                else:
                    param.requires_grad = False
            else:
                # 全部可训练
                param.requires_grad = True
                trainable_params.append(param)
        
        return trainable_params
    
    def print_model_info(self):
        """打印模型信息"""
        print("\n" + "="*60)
        print("LCRNet_Geometric_Enhanced 模型信息")
        print("="*60)
        
        # 统计参数量
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        
        # 统计几何模块参数
        geom_params = sum(
            p.numel() for name, p in self.named_parameters() 
            if 'geom_enhance' in name
        )
        
        print(f"\n参数统计:")
        print(f"  总参数量: {total_params:,}")
        print(f"  可训练参数: {trainable_params:,}")
        print(f"  几何增强模块: {geom_params:,} ({geom_params/total_params*100:.2f}%)")
        
        print(f"\n模块结构:")
        print(f"  ✓ KPConv编码器")
        print(f"  ✓ Vote编码器")
        print(f"  ✓ ThDRoFormer (原始)")
        print(f"  ✓ 几何特征增强模块 (新增)")
        print(f"    - pos点云几何增强")
        print(f"      * 曲率特征MLP")
        print(f"      * 法向量特征MLP")
        print(f"    - anc点云几何增强")
        print(f"      * 曲率特征MLP")
        print(f"      * 法向量特征MLP")
        print(f"  ✓ 稀疏匹配")
        print(f"  ✓ 稠密配准")
        
        print(f"\n理论基础:")
        print(f"  1. 张冰战2024 (电子测量与仪器学报)")
        print(f"     - 曲率特征用于点云配准")
        print(f"     - 法向量约束（NICP）")
        print(f"  2. 李飞翔2025 (激光与光电子学进展)")
        print(f"     - 几何描述符")
        print(f"     - GICP配准")
        print(f"  3. SGLC 2024 (IEEE RA-L)")
        print(f"     - 语义引导")
        print(f"     - 多阶段配准")
        
        print("="*60 + "\n")


def create_model(cfg):
    """创建语义几何增强版模型"""
    model = LCRNet_Geometric_Enhanced(cfg, k=10, fusion_weight=0.1)
    return model


def main():
    """测试代码"""
    from experiments.lcrnet.config_reg import make_cfg
    
    print("测试LCRNet_Geometric_Enhanced...")
    
    # 创建配置
    cfg = make_cfg()
    
    # 创建模型
    model = create_model(cfg)
    
    # 打印模型信息
    model.print_model_info()
    
    # 测试前向传播
    print("测试前向传播...")
    
    # 创建模拟数据
    batch_size = 1
    num_points = 1000
    
    # 模拟data_dict
    data_dict = {
        'features': torch.randn(num_points * 2, 1),
        'points': [
            torch.randn(num_points * 2, 3),  # level 0
            torch.randn(num_points * 2 // 4, 3),  # level 1
            torch.randn(num_points * 2 // 16, 3),  # level 2
            torch.randn(num_points * 2 // 64, 3),  # level 3
            torch.randn(num_points * 2 // 256, 3),  # level 4
            torch.randn(num_points * 2 // 1024, 3),  # level 5
        ],
        'lengths': [
            [num_points, num_points],  # level 0
            [num_points // 4, num_points // 4],  # level 1
            [num_points // 16, num_points // 16],  # level 2
            [num_points // 64, num_points // 64],  # level 3
            [num_points // 256, num_points // 256],  # level 4
            [num_points // 1024, num_points // 1024],  # level 5
        ],
        'neighbors': [[] for _ in range(6)],
        'subsampling': [[] for _ in range(6)],
        'upsampling': [[] for _ in range(6)],
        'transform': torch.eye(4),
    }
    
    # 前向传播
    model.eval()
    with torch.no_grad():
        try:
            output_dict = model(data_dict)
            print("✓ 前向传播成功")
            print(f"  输出键: {list(output_dict.keys())[:5]}...")
        except Exception as e:
            print(f"✗ 前向传播失败: {e}")
    
    print("\n✓ LCRNet_Geometric_Enhanced 测试完成！")


if __name__ == '__main__':
    main()
