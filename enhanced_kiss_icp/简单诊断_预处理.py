"""简单诊断 - 测试预处理步骤"""
import sys
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent.parent / "LCR-Net-main"))

print("="*80)
print("测试预处理步骤")
print("="*80)

try:
    print("\n[1] 导入模块...")
    from experiments.lcrnet.modules.ops import grid_subsample, radius_search
    print("OK")
    
    print("\n[2] 创建测试数据...")
    # 创建简单点云
    points = torch.randn(100, 3).float()
    lengths = torch.tensor([50, 50], dtype=torch.long)
    print(f"points shape: {points.shape}, dtype: {points.dtype}")
    print(f"lengths shape: {lengths.shape}, dtype: {lengths.dtype}, values: {lengths}")
    
    print("\n[3] 测试grid_subsample...")
    voxel_size = 0.3
    s_points, s_lengths = grid_subsample(points, lengths, voxel_size)
    print(f"OK - s_points shape: {s_points.shape}, s_lengths: {s_lengths}")
    
    print("\n[4] 测试radius_search...")
    radius = 1.0
    neighbor_limit = 30
    neighbors = radius_search(points, points, lengths, lengths, radius, neighbor_limit)
    print(f"OK - neighbors shape: {neighbors.shape}")
    
    print("\n" + "="*80)
    print("SUCCESS - 所有预处理步骤正常!")
    print("="*80)
    
except Exception as e:
    print(f"\nERROR: {e}")
    import traceback
    traceback.print_exc()
