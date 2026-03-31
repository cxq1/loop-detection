#!/usr/bin/env python3
"""
slam_03_overlapnet.py
OverlapNet (RangeImage) + KISS-ICP SLAM 集成
实验2：回环检测集成到SLAM系统后的效果评估

输出目录: /root/autodl-tmp/outputs/slam_exp2/overlapnet/{dataset}/
运行方式（云机）:
    python3 /root/LCR-Net-main/slam_03_overlapnet.py
    python3 /root/LCR-Net-main/slam_03_overlapnet.py --datasets kitti
"""
import os, sys, argparse
import numpy as np

REPO_ROOT = "/root/LCR-Net-main"
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)
from slam_base import SLAMRunner


# ─── OverlapNet RangeImage 描述符 ────────────────────────────
def pts_to_range_image(pts: np.ndarray,
                       H=64, W=512,
                       fov_up=3.0, fov_down=-25.0) -> np.ndarray:
    """点云 → Range Image，返回 (H*W,) float32 L2归一化"""
    fov_up_r   = np.radians(fov_up)
    fov_down_r = np.radians(fov_down)
    fov_range  = fov_up_r - fov_down_r

    x, y, z = pts[:, 0], pts[:, 1], pts[:, 2]
    r = np.sqrt(x**2 + y**2 + z**2)
    mask = r > 0.1
    x, y, z, r = x[mask], y[mask], z[mask], r[mask]

    yaw   = -np.arctan2(y, x)                              # [-pi, pi]
    pitch = np.arcsin(z / r)                               # [-pi/2, pi/2]

    u = ((yaw   / (2 * np.pi)) + 0.5) * W
    v = (1.0 - (pitch - fov_down_r) / fov_range) * H
    u = np.clip(u.astype(int), 0, W - 1)
    v = np.clip(v.astype(int), 0, H - 1)

    ri = np.zeros((H, W), dtype=np.float32)
    # 同格取最小距离（最近点优先）
    order = np.argsort(-r)   # 从远到近写，让近处覆盖远处
    ri[v[order], u[order]] = r[order]

    # 归一化
    rmax = ri.max()
    if rmax > 0:
        ri /= rmax
    vec = ri.flatten()
    n = np.linalg.norm(vec)
    return vec / n if n > 1e-6 else vec


# ─── SLAM Runner ─────────────────────────────────────────────
class OverlapNetSLAM(SLAMRunner):
    METHOD_NAME  = "overlapnet"
    VOXEL_SIZE   = 0.5
    KEYFRAME_GAP = 10
    LOOP_GAP     = 50
    LOOP_THRESH  = 20.0
    SIM_THRESH   = 0.75    # RangeImage cosine 相似度阈值
    MAP_VOXEL    = 1.0

    def extract_descriptor(self, pts: np.ndarray) -> np.ndarray:
        return pts_to_range_image(pts)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+",
                        default=["kitti", "kitti360", "mulran"],
                        choices=["kitti", "kitti360", "mulran"])
    args = parser.parse_args()
    runner = OverlapNetSLAM()
    runner.run_all(args.datasets)


if __name__ == "__main__":
    main()
