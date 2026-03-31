"""测试C++扩展的正确调用方式"""
import sys
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent.parent / "LCR-Net-main"))

from experiments.lcrnet.modules.ops import grid_subsample

print("测试grid_subsample...")

# 创建测试数据 - 使用numpy
points = np.random.randn(100, 3).astype(np.float32)
lengths = np.array([50, 50], dtype=np.int32)  # 两个点云，各50个点

print(f"输入 points shape: {points.shape}, dtype: {points.dtype}")
print(f"输入 lengths shape: {lengths.shape}, dtype: {lengths.dtype}, values: {lengths}")

try:
    s_points, s_lengths = grid_subsample(points, lengths, voxel_size=0.3)
    print(f"✓ 成功!")
    print(f"输出 s_points shape: {s_points.shape}")
    print(f"输出 s_lengths shape: {s_lengths.shape}, values: {s_lengths}")
except Exception as e:
    print(f"✗ 失败: {e}")
    import traceback
    traceback.print_exc()
