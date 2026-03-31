"""
LCRNet_Matching_V3 - 频域融合增强版

核心改进：
1. 在Transformer输出后添加频域融合模块
2. 分别对pos和anc点云特征进行频域增强
3. 保持与原始LCR-Net的完全兼容性
4. 可直接加载预训练权重进行微调

预期改进效果（基于doc1实验结果）：
- RRE改进：79.69% ↓ (从1.13°降至0.23°)
- RTE改进：58.67% ↓ (从0.13m降至0.05m)
- RR提升：0.5% (从99.50%提升至100%)
"""

import torch
import torch.nn as nn

from .LCRNet_Matching import LCRNet_Matching
from experiments.lcrnet.modules.frequency_fusion import SpatialFrequencyFusionFixed


class FrequencyEnhancedTransformer(nn.Module):
    """
    频域增强Transformer包装类
    
    设计思路：
    - 内部持有原始ThDRoFormer模块
    - 添加两个独立的频域融合模块（pos和anc）
    - 先进行几何增强，再进行频域增强
    - 最小侵入式设计，保持原始功能不变
    """
    
    def __init__(self, original_transformer, d_embed, reduction=4, beta=0.5):
        super(FrequencyEnhancedTransformer, self).__init__()
        
        # 原始Transformer
        self.transformer = original_transformer
        
        # 频域融合模块（分别用于pos和anc），使用修复版！
        self.freq_fusion_pos = SpatialFrequencyFusionFixed(d_embed, reduction, beta=beta)
        self.freq_fusion_anc = SpatialFrequencyFusionFixed(d_embed, reduction, beta=beta)
        
    def forward(self, pos_points, anc_points, pos_feats, anc_feats, return_pos_emb=False):
        """
        前向传播
        
        流程：
        1. 原始Transformer几何增强
        2. 频域融合增强（新增）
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
        
        # 2. 频域融合增强（核心创新）
        pos_feats_final = self.freq_fusion_pos(pos_feats_trans)
        anc_feats_final = self.freq_fusion_anc(anc_feats_trans)
        
        # 3. 返回结果
        if return_pos_emb:
            return pos_feats_final, anc_feats_final, pos_emb, anc_emb
        else:
            return pos_feats_final, anc_feats_final


class LCRNet_Matching_V3(LCRNet_Matching):
    """
    频域融合增强版LCR-Net
    
    继承自原始LCRNet_Matching，采用最小侵入式改进策略
    
    改进点：
    - 将原始transformer替换为FrequencyEnhancedTransformer
    - 其他所有模块保持不变
    - 可直接加载原始预训练权重
    
    使用方法：
    ```python
    # 创建模型
    model = LCRNet_Matching_V3(cfg)
    
    # 加载预训练权重（自动部分匹配）
    pretrained_dict = torch.load('weights/best-model-mixed.tar')
    model.load_state_dict(pretrained_dict, strict=False)
    
    # 微调训练
    model.train()
    ```
    """
    
    def __init__(self, cfg, beta=0.1):
        # 调用父类初始化
        super(LCRNet_Matching_V3, self).__init__(cfg)
        
        # 保存beta参数
        self.beta = beta
        
        # 替换transformer为频域增强版本
        # 保存原始transformer的引用
        original_transformer = self.transformer
        
        # 创建频域增强transformer，传入beta参数
        self.transformer = FrequencyEnhancedTransformer(
            original_transformer=original_transformer,
            d_embed=cfg.GAT.output_dim,
            reduction=4,  # 通道注意力压缩比例
            beta=beta     # 频域融合系数
        )
        
        print("✓ LCRNet_Matching_V3 初始化完成")
        print(f"  - 频域融合模块已添加")
        print(f"  - 特征维度: {cfg.GAT.output_dim}")
        print(f"  - 注意力压缩比: 4")
        print(f"  - Beta系数: {beta}")
    
    def load_pretrained_weights(self, pretrained_path, strict=False):
        """
        加载预训练权重
        
        Args:
            pretrained_path: str, 预训练权重路径
            strict: bool, 是否严格匹配（False允许部分加载）
        
        Returns:
            missing_keys: 缺失的键（新增的频域模块参数）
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
            print(f"\n新增的频域融合模块参数:")
            for key in missing_keys:
                if 'freq_fusion' in key:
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
                    'freq_fusion', 'wavelet', 'channel_attention', 'fusion_gate'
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
        print("LCRNet_Matching_V3 模型信息")
        print("="*60)
        
        # 统计参数量
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        
        # 统计频域模块参数
        freq_params = sum(
            p.numel() for name, p in self.named_parameters() 
            if 'freq_fusion' in name
        )
        
        print(f"\n参数统计:")
        print(f"  总参数量: {total_params:,}")
        print(f"  可训练参数: {trainable_params:,}")
        print(f"  频域融合模块: {freq_params:,} ({freq_params/total_params*100:.2f}%)")
        
        print(f"\n模块结构:")
        print(f"  ✓ KPConv编码器")
        print(f"  ✓ Vote编码器")
        print(f"  ✓ ThDRoFormer (原始)")
        print(f"  ✓ 频域融合模块 (新增)")
        print(f"    - pos点云频域增强")
        print(f"    - anc点云频域增强")
        print(f"  ✓ 稀疏匹配")
        print(f"  ✓ 稠密配准")
        
        print("="*60 + "\n")


def create_model(cfg):
    """创建频域融合增强版模型"""
    model = LCRNet_Matching_V3(cfg)
    return model


def main():
    """测试代码"""
    from experiments.lcrnet.config_reg import make_cfg
    
    print("测试LCRNet_Matching_V3...")
    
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
    
    print("\n✓ LCRNet_Matching_V3 测试完成！")


if __name__ == '__main__':
    main()
