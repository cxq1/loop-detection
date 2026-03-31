"""测试grid_subsample处理零长度anchor"""
import sys
from pathlib import Path
import torch

sys.path.insert(0, str(Path(__file__).parent.parent / "LCR-Net-main"))

print("="*80)
print("测试grid_subsample处理零长度anchor")
print("="*80)

try:
    from experiments.lcrnet.modules.ops import grid_subsample
    
    print("\n[1] 创建测试数据 - 只有positive，anchor为空...")
    points = torch.randn(100, 3).float()
    lengths = torch.tensor([100, 0], dtype=torch.long)
    print(f"points shape: {points.shape}")
    print(f"lengths: {lengths}")
    
    print("\n[2] 测试grid_subsample...")
    voxel_size = 0.3
    s_points, s_lengths = grid_subsample(points, lengths, voxel_size)
    print(f"OK - s_points shape: {s_points.shape}")
    print(f"OK - s_lengths: {s_lengths}")
    
    print("\n[3] 检查lengths格式...")
    print(f"s_lengths type: {type(s_lengths)}")
    print(f"s_lengths shape: {s_lengths.shape}")
    print(f"s_lengths[0]: {s_lengths[0]}")
    print(f"s_lengths[1]: {s_lengths[1]}")
    
    print("\n" + "="*80)
    print("SUCCESS!")
    print("="*80)
    
except Exception as e:
    print(f"\nERROR: {e}")
    import traceback
    traceback.print_exc()
