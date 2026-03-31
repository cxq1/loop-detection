#!/usr/bin/env python3
"""
slam_06_m2dp.py
M2DP + KISS-ICP SLAM 集成
实验2：回环检测集成到SLAM系统后的效果评估

M2DP（Multi-view 2D Projection）：将点云投影到多个平面，
提取 2D 极坐标直方图，SVD 压缩为紧凑描述符。
与 train_06 完全一致的 Python 实现。

输出目录: /root/autodl-tmp/outputs/slam_exp2/m2dp/{dataset}/
运行方式（云机）:
    python3 /root/LCR-Net-main/slam_06_m2dp.py
    python3 /root/LCR-Net-main/slam_06_m2dp.py --datasets kitti
"""
import os, sys, argparse
import numpy as np

REPO_ROOT = "/root/LCR-Net-main"
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)
from slam_base import SLAMRunner


# ─── M2DP 描述符（与 train_06 完全一致）────────────────────────
def m2dp_descriptor(pts: np.ndarray,
                    num_azimuth=4, num_elevation=16,
                    num_rings=8, num_sectors=16) -> np.ndarray:
    """
    M2DP: Multi-view 2D Projection
    1. 对 num_azimuth × num_elevation 个投影方向
    2. 将点云投影到法向量垂直的 2D 平面
    3. 每个平面建立极坐标直方图
    4. 所有直方图展平 → SVD 取第一奇异向量 → 描述符
    返回 L2 归一化的 (num_azimuth*num_elevation*num_rings*num_sectors,) 向量
    """
    if len(pts) < 10:
        dim = num_azimuth * num_elevation * num_rings * num_sectors
        return np.zeros(dim, dtype=np.float32)

    # 去均值
    pts_c = pts - pts.mean(axis=0)
    max_r = np.linalg.norm(pts_c, axis=1).max()
    if max_r < 1e-6:
        dim = num_azimuth * num_elevation * num_rings * num_sectors
        return np.zeros(dim, dtype=np.float32)
    pts_c /= max_r

    # 生成投影方向（球面均匀采样）
    azimuth_list   = np.linspace(0, np.pi, num_azimuth,   endpoint=False)
    elevation_list = np.linspace(-np.pi/2, np.pi/2, num_elevation, endpoint=False)

    all_hists = []
    for az in azimuth_list:
        for el in elevation_list:
            # 法向量
            nx = np.cos(el) * np.cos(az)
            ny = np.cos(el) * np.sin(az)
            nz = np.sin(el)
            n  = np.array([nx, ny, nz])
            # 构建投影平面的正交基
            if abs(nz) < 0.9:
                u = np.cross(n, [0, 0, 1])
            else:
                u = np.cross(n, [1, 0, 0])
            u /= np.linalg.norm(u)
            v  = np.cross(n, u)
            # 投影
            proj_u = pts_c @ u
            proj_v = pts_c @ v
            # 极坐标直方图
            r2d   = np.sqrt(proj_u**2 + proj_v**2).clip(0, 1)
            theta = np.arctan2(proj_v, proj_u) + np.pi  # [0, 2pi]
            ri = np.floor(r2d * num_rings).astype(int).clip(0, num_rings - 1)
            si = np.floor(theta / (2*np.pi) * num_sectors).astype(int).clip(0, num_sectors - 1)
            hist = np.zeros(num_rings * num_sectors, dtype=np.float32)
            np.add.at(hist, ri * num_sectors + si, 1.0)
            all_hists.append(hist)

    desc = np.concatenate(all_hists).astype(np.float32)
    n = np.linalg.norm(desc)
    return desc / n if n > 1e-6 else desc


# ─── SLAM Runner ─────────────────────────────────────────────
class M2DPSLAM(SLAMRunner):
    METHOD_NAME  = "m2dp"
    VOXEL_SIZE   = 0.5
    KEYFRAME_GAP = 10
    LOOP_GAP     = 50
    LOOP_THRESH  = 20.0
    SIM_THRESH   = 0.78
    MAP_VOXEL    = 1.0

    def extract_descriptor(self, pts: np.ndarray) -> np.ndarray:
        return m2dp_descriptor(pts)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+",
                        default=["kitti", "kitti360", "mulran"],
                        choices=["kitti", "kitti360", "mulran"])
    args = parser.parse_args()
    runner = M2DPSLAM()
    runner.run_all(args.datasets)


if __name__ == "__main__":
    main()
