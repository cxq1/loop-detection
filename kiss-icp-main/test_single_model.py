#!/usr/bin/env python3
"""
测试单个模型的SLAM效果
"""

import os
import sys

# 添加路径
sys.path.insert(0, '/mnt/e/keyan_project/LCR-Net-main/LCR-Net-main')
sys.path.insert(0, '/mnt/e/keyan_project/LCR-Net-main/LCR-Net-main/experiments/lcrnet')
sys.path.insert(0, '/mnt/e/keyan_project/LCR-Net-main')  # enhanced_kiss_icp在这里

print("="*80)
print("测试单个模型SLAM效果")
print("="*80)

# 模型路径
MODEL_PATH = "/mnt/e/keyan_project/LCR-Net-main/outputs/freq_fusion_doc1_config_20260216_131352/best_model.pth"

print(f"\n[1/5] 检查模型文件...")
if os.path.exists(MODEL_PATH):
    size_mb = os.path.getsize(MODEL_PATH) / (1024*1024)
    print(f"  ✓ 模型存在: {size_mb:.1f}MB")
else:
    print(f"  ✗ 模型不存在: {MODEL_PATH}")
    sys.exit(1)

print(f"\n[2/5] 加载LCR-Net模型...")
try:
    from enhanced_kiss_icp.loop_closure.lcrnet_wrapper import LCRNetWrapper
    
    detector = LCRNetWrapper(
        model_path=MODEL_PATH,
        device='cuda'
    )
    print(f"  ✓ 模型加载成功")
except Exception as e:
    print(f"  ✗ 模型加载失败: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

print(f"\n[3/5] 测试特征提取...")
try:
    import numpy as np
    
    # 创建测试点云
    test_pc1 = np.random.randn(1000, 3).astype(np.float32)
    test_pc2 = np.random.randn(1000, 3).astype(np.float32)
    
    # 测试特征提取
    desc1 = detector.extract_descriptor(test_pc1)
    desc2 = detector.extract_descriptor(test_pc2)
    
    print(f"  ✓ 特征提取测试通过")
    print(f"    描述子维度: {desc1.shape}")
    
    # 测试配准
    transform, score = detector.register(test_pc1, test_pc2)
    print(f"  ✓ 配准测试通过")
    print(f"    置信度: {score:.4f}")
except Exception as e:
    print(f"  ✗ 特征提取/配准测试失败: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

print(f"\n[4/5] 检查KITTI数据...")
KITTI_ROOT = "/mnt/e/keyan_project/datasets/Kitti"
SEQUENCE = "00"

seq_dir = os.path.join(KITTI_ROOT, "sequences", SEQUENCE, "velodyne")
if os.path.exists(seq_dir):
    bin_files = [f for f in os.listdir(seq_dir) if f.endswith('.bin')]
    print(f"  ✓ KITTI数据存在: {len(bin_files)}帧")
else:
    print(f"  ✗ KITTI数据不存在: {seq_dir}")
    sys.exit(1)

print(f"\n[5/5] 测试数据加载...")
try:
    from enhanced_kiss_icp.utils.data_loader import load_kitti_sequence
    
    poses_gt, timestamps, point_clouds = load_kitti_sequence(KITTI_ROOT, SEQUENCE, max_frames=10)
    
    print(f"  ✓ 数据加载成功")
    print(f"    加载帧数: {len(point_clouds)}")
    print(f"    第一帧点数: {len(point_clouds[0])}")
except Exception as e:
    print(f"  ✗ 数据加载失败: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

print(f"\n{'='*80}")
print("✓ 所有测试通过！可以运行完整SLAM实验")
print(f"{'='*80}")
print(f"\n下一步:")
print(f"  python kiss-icp-main/run_slam_comparison.py")
