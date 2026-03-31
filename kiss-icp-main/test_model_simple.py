#!/usr/bin/env python3
"""
简单测试LCR-Net模型加载
"""

import os
import sys

# 添加路径
sys.path.insert(0, '/mnt/e/keyan_project/LCR-Net-main/LCR-Net-main')
sys.path.insert(0, '/mnt/e/keyan_project/LCR-Net-main/LCR-Net-main/experiments/lcrnet')
sys.path.insert(0, '/mnt/e/keyan_project/LCR-Net-main')

print("="*80)
print("简单测试LCR-Net模型")
print("="*80)

# 测试所有7个模型
MODELS = {
    "KITTI Baseline": "/mnt/e/keyan_project/LCR-Net-main/LCR-Net-main/weights/best-model-mixed.tar",
    "KITTI 频域融合": "/mnt/e/keyan_project/LCR-Net-main/outputs/freq_fusion_doc1_config_20260216_131352/best_model.pth",
    "KITTI360 Baseline": "/mnt/e/keyan_project/LCR-Net-main/outputs/baseline_kitti360_20260220_094947/checkpoint_epoch6.pth",
    "KITTI360 频域融合": "/mnt/e/keyan_project/LCR-Net-main/outputs/freq_fusion_kitti360_20260220_210805/checkpoint_epoch6.pth",
    "MulRan Baseline": "/mnt/e/keyan_project/LCR-Net-main/outputs/baseline_mulran_fast_20260222_095044/best_model.pth",
    "MulRan 频域融合": "/mnt/e/keyan_project/LCR-Net-main/outputs/freq_fusion_mulran_fast_20260222_165605/best_model.pth",
}

print(f"\n检查模型文件:")
for name, path in MODELS.items():
    if os.path.exists(path):
        size_mb = os.path.getsize(path) / (1024*1024)
        print(f"  ✓ {name}: {size_mb:.1f}MB")
    else:
        print(f"  ✗ {name}: 不存在")

print(f"\n测试模型加载:")
try:
    from enhanced_kiss_icp.loop_closure.lcrnet_wrapper import LCRNetWrapper
    import numpy as np
    
    # 测试KITTI频域融合模型
    model_path = MODELS["KITTI 频域融合"]
    print(f"\n  加载: KITTI 频域融合")
    wrapper = LCRNetWrapper(model_path=model_path, device='cuda')
    print(f"  ✓ 模型加载成功")
    
    # 测试特征提取
    test_pc = np.random.randn(1000, 3).astype(np.float32)
    desc = wrapper.extract_descriptor(test_pc)
    print(f"  ✓ 特征提取成功: {desc.shape}")
    
    # 测试配准
    test_pc2 = np.random.randn(1000, 3).astype(np.float32)
    transform, score = wrapper.register(test_pc, test_pc2)
    print(f"  ✓ 配准成功: score={score:.4f}")
    
except Exception as e:
    print(f"  ✗ 失败: {e}")
    import traceback
    traceback.print_exc()

print(f"\n{'='*80}")
print("测试完成")
print(f"{'='*80}")
