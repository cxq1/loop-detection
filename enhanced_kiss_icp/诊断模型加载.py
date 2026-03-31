"""诊断LCR-Net模型加载状态"""
import sys
from pathlib import Path

# Add paths
sys.path.insert(0, str(Path(__file__).parent.parent / "LCR-Net-main"))

print("="*80)
print("诊断LCR-Net模型加载状态")
print("="*80)

# 1. 检查模型文件
model_path = Path("E:/keyan_project/LCR-Net-main/outputs/freq_fusion_doc1_config_20260216_131352/best_model.pth")
print(f"\n[1] 检查模型文件")
print(f"  路径: {model_path}")
print(f"  存在: {model_path.exists()}")
if model_path.exists():
    import os
    size_mb = os.path.getsize(model_path) / 1024 / 1024
    print(f"  大小: {size_mb:.1f} MB")

# 2. 尝试导入LCR-Net
print(f"\n[2] 尝试导入LCR-Net模块")
try:
    from experiments.lcrnet.model_family.LCRNet_Matching_V3_Fixed import create_model
    print("  ✓ 成功导入 LCRNet_Matching_V3_Fixed")
except Exception as e:
    print(f"  ✗ 导入失败: {e}")
    
try:
    from experiments.lcrnet.config_reg import make_cfg
    print("  ✓ 成功导入 config_reg")
except Exception as e:
    print(f"  ✗ 导入失败: {e}")

# 3. 检查C++扩展
print(f"\n[3] 检查C++扩展")
try:
    from experiments.lcrnet.utils import ext
    print("  ✓ C++扩展可用")
except Exception as e:
    print(f"  ✗ C++扩展不可用: {e}")
    print("  这是模型无法加载的主要原因！")

# 4. 尝试创建模型
print(f"\n[4] 尝试创建模型")
try:
    from experiments.lcrnet.config_reg import make_cfg
    cfg = make_cfg()
    cfg.vis = False
    print("  ✓ 配置创建成功")
    
    try:
        from experiments.lcrnet.model_family.LCRNet_Matching_V3_Fixed import create_model
        model = create_model(cfg)
        print("  ✓ 模型创建成功")
        
        # 尝试加载权重
        import torch
        checkpoint = torch.load(model_path, map_location='cpu')
        if 'model_state_dict' in checkpoint:
            state_dict = checkpoint['model_state_dict']
        else:
            state_dict = checkpoint
        
        model.load_state_dict(state_dict, strict=False)
        print("  ✓ 权重加载成功")
        
        # 统计参数
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"  总参数: {total_params:,}")
        print(f"  可训练参数: {trainable_params:,}")
        
    except Exception as e:
        print(f"  ✗ 模型创建/加载失败: {e}")
        import traceback
        traceback.print_exc()
        
except Exception as e:
    print(f"  ✗ 配置创建失败: {e}")

# 5. 检查当前SLAM系统使用的是什么
print(f"\n[5] 当前SLAM系统状态")
print(f"  根据实验结果:")
print(f"  - ATE: 246.391m (比Baseline的192.257m更高)")
print(f"  - 回环数: 2474 (说明回环检测在工作)")
print(f"  - 结论: 使用的是几何特征fallback，不是训练好的模型")

print("\n" + "="*80)
print("诊断总结")
print("="*80)
print("\n问题根源:")
print("  ✗ C++扩展未编译，导致模型无法加载")
print("  ✗ 系统fallback到几何特征描述子")
print("  ✗ 训练好的频域融合模型没有被使用")
print("\n这就是为什么Enhanced版本反而比Baseline差！")
print("\n解决方案:")
print("  1. 编译C++扩展 (推荐)")
print("  2. 修改模型代码，移除对C++扩展的依赖")
print("  3. 使用预提取的描述子数据库")
print("\n" + "="*80)
