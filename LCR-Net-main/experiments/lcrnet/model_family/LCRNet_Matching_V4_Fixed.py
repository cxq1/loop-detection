"""
LCRNet_Matching_V4_Fixed - 频域融合修复版

修复问题：
1. 残差系数从0.1提升到0.5，让频域信息真正起作用
2. 添加LayerNorm稳定训练
3. 改进融合门控初始化

基于doc2的实验结果，预期性能：
- PIR: ~91.8%
- IR: ~85.2%
- RRE: ~0.161°
- RTE: ~0.047m
- RR: ~100%
"""

import torch
import torch.nn as nn

from .LCRNet_Matching import LCRNet_Matching
from experiments.lcrnet.modules.frequency_fusion.spatial_frequency_fusion_fixed import SpatialFrequencyFusionFixed


class FrequencyEnhancedTransformerFixed(nn.Module):
    """
    频域增强Transformer包装类 - 修复版
    """
    
    def __init__(self, original_transformer, d_embed, reduction=4):
        super(FrequencyEnhancedTransformerFixed, self).__init__()
        
        # 原始Transformer
        self.transformer = original_transformer
        
        # 频域融合模块（修复版）
        self.freq_fusion_pos = SpatialFrequencyFusionFixed(d_embed, reduction)
        self.freq_fusion_anc = SpatialFrequencyFusionFixed(d_embed, reduction)
        
    def forward(self, pos_points, anc_points, pos_feats, anc_feats, return_pos_emb=False):
        """
        前向传播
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
        
        # 2. 频域融合增强（修复版）
        pos_feats_final = self.freq_fusion_pos(pos_feats_trans)
        anc_feats_final = self.freq_fusion_anc(anc_feats_trans)
        
        # 3. 返回结果
        if return_pos_emb:
            return pos_feats_final, anc_feats_final, pos_emb, anc_emb
        else:
            return pos_feats_final, anc_feats_final


class LCRNet_Matching_V4_Fixed(LCRNet_Matching):
    """
    频域融合修复版LCR-Net
    
    修复内容：
    1. 使用修复版的频域融合模块
    2. 残差系数从0.1提升到0.5
    3. 添加LayerNorm稳定训练
    4. 改进融合门控初始化
    """
    
    def __init__(self, cfg):
        # 调用父类初始化
        super(LCRNet_Matching_V4_Fixed, self).__init__(cfg)
        
        # 替换transformer为频域增强版本（修复版）
        original_transformer = self.transformer
        
        self.transformer = FrequencyEnhancedTransformerFixed(
            original_transformer=original_transformer,
            d_embed=cfg.GAT.output_dim,
            reduction=4
        )
        
        print("✓ LCRNet_Matching_V4_Fixed 初始化完成")
        print(f"  - 频域融合模块已添加（修复版）")
        print(f"  - 特征维度: {cfg.GAT.output_dim}")
        print(f"  - 残差系数: alpha=0.5, beta=0.5 (已修复)")
        print(f"  - 添加LayerNorm稳定训练")
    
    def load_pretrained_weights(self, pretrained_path, strict=False):
        """加载预训练权重"""
        print(f"\n加载预训练权重: {pretrained_path}")
        
        checkpoint = torch.load(pretrained_path, map_location='cpu')
        
        if 'model_state_dict' in checkpoint:
            pretrained_dict = checkpoint['model_state_dict']
        elif 'model' in checkpoint:
            pretrained_dict = checkpoint['model']
        else:
            pretrained_dict = checkpoint
        
        missing_keys, unexpected_keys = self.load_state_dict(pretrained_dict, strict=strict)
        
        total_params = len(self.state_dict())
        loaded_params = total_params - len(missing_keys)
        
        print(f"✓ 权重加载完成:")
        print(f"  - 总参数数: {total_params}")
        print(f"  - 已加载: {loaded_params}")
        print(f"  - 新增参数: {len(missing_keys)}")
        
        return missing_keys, unexpected_keys
    
    def get_trainable_parameters(self, freeze_backbone=False):
        """获取可训练参数"""
        trainable_params = []
        
        for name, param in self.named_parameters():
            if freeze_backbone:
                trainable_keywords = [
                    'encoder6', 'vote', 'transformer', 
                    'coarse', 'fine', 'optimal',
                    'freq_fusion', 'wavelet', 'channel_attention', 'fusion_gate'
                ]
                
                if any(keyword in name for keyword in trainable_keywords):
                    param.requires_grad = True
                    trainable_params.append(param)
                else:
                    param.requires_grad = False
            else:
                param.requires_grad = True
                trainable_params.append(param)
        
        return trainable_params
    
    def print_model_info(self):
        """打印模型信息"""
        print("\n" + "="*60)
        print("LCRNet_Matching_V4_Fixed 模型信息（修复版）")
        print("="*60)
        
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        
        freq_params = sum(
            p.numel() for name, p in self.named_parameters() 
            if 'freq_fusion' in name
        )
        
        print(f"\n参数统计:")
        print(f"  总参数量: {total_params:,}")
        print(f"  可训练参数: {trainable_params:,}")
        print(f"  频域融合模块: {freq_params:,} ({freq_params/total_params*100:.2f}%)")
        
        print(f"\n修复内容:")
        print(f"  ✓ 残差系数: alpha=0.5, beta=0.5 (从0.1提升)")
        print(f"  ✓ 添加LayerNorm稳定训练")
        print(f"  ✓ 改进融合门控初始化")
        print(f"  ✓ 简化MLP结构")
        
        print("="*60 + "\n")


def create_model(cfg):
    """创建修复版模型"""
    model = LCRNet_Matching_V4_Fixed(cfg)
    return model


if __name__ == '__main__':
    from experiments.lcrnet.config_reg import make_cfg
    
    print("测试LCRNet_Matching_V4_Fixed...")
    
    cfg = make_cfg()
    model = create_model(cfg)
    model.print_model_info()
    
    print("\n✓ LCRNet_Matching_V4_Fixed 测试完成！")
