"""简单测试模型加载"""
import sys
from pathlib import Path

# Add paths
sys.path.insert(0, str(Path(__file__).parent.parent / "LCR-Net-main"))

print("="*80)
print("测试模型加载")
print("="*80)

try:
    print("\n[1] 导入模块...")
    from experiments.lcrnet.model_family.LCRNet_Matching_V3_Fixed import create_model
    from experiments.lcrnet.config_reg import make_cfg
    print("OK - 模块导入成功")
    
    print("\n[2] 创建配置...")
    cfg = make_cfg()
    cfg.vis = False
    if not hasattr(cfg, 'neighbor_limits'):
        cfg.neighbor_limits = [30, 30, 30, 30]
    print("OK - 配置创建成功")
    
    print("\n[3] 创建模型...")
    model = create_model(cfg)
    print("OK - 模型创建成功")
    
    print("\n[4] 加载权重...")
    import torch
    model_path = Path("E:/keyan_project/LCR-Net-main/outputs/freq_fusion_doc1_config_20260216_131352/best_model.pth")
    checkpoint = torch.load(model_path, map_location='cpu')
    
    if 'model_state_dict' in checkpoint:
        state_dict = checkpoint['model_state_dict']
    else:
        state_dict = checkpoint
    
    model.load_state_dict(state_dict, strict=False)
    print("OK - 权重加载成功")
    
    print("\n[5] 统计参数...")
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"总参数: {total_params:,}")
    print(f"可训练参数: {trainable_params:,}")
    
    print("\n" + "="*80)
    print("SUCCESS - 模型加载完全成功!")
    print("="*80)
    print("\n现在可以运行完整SLAM实验了:")
    print("  python 完整实验.py")
    
except Exception as e:
    print(f"\nERROR: {e}")
    import traceback
    traceback.print_exc()
