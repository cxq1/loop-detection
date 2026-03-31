#!/usr/bin/env python3
"""
slam_02_scancontext.py
ScanContext (PyICP-SLAM) + KISS-ICP SLAM 集成
实验2：回环检测集成到SLAM系统后的效果评估

输出目录: /root/autodl-tmp/outputs/slam_exp2/scancontext/{dataset}/
  - *_odom_kitti.txt   里程计轨迹(KITTI格式)
  - *_opt_kitti.txt    优化后轨迹(KITTI格式)
  - *_gt_kitti.txt     真值轨迹
  - *_odom_tum.txt / *_opt_tum.txt
  - *_map_opt.pcd      回环修正后全局点云地图
  - *_posegraph.json   关键帧及位姿图
  - *_result.json      评估结果

运行方式（云机）:
    python3 /root/LCR-Net-main/slam_02_scancontext.py
    python3 /root/LCR-Net-main/slam_02_scancontext.py --datasets kitti mulran
"""
import os, sys, argparse
import numpy as np

REPO_ROOT = "/root/LCR-Net-main"
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)
from slam_base import SLAMRunner, OUTPUT_ROOT


# ─── ScanContext 描述符 ──────────────────────────────────────
def compute_scan_context(pts: np.ndarray,
                         num_rings=20, num_sectors=60,
                         max_length=80.0) -> np.ndarray:
    """
    ScanContext: 极坐标柱状图，每格取最大高度值
    返回 (num_rings * num_sectors,) float32 向量，已 L2 归一化
    """
    sc = np.zeros((num_rings, num_sectors), dtype=np.float32)
    if len(pts) == 0:
        return sc.flatten()
    xy   = pts[:, :2]
    z    = pts[:, 2].astype(np.float32)
    dist = np.linalg.norm(xy, axis=1)
    mask = dist < max_length
    dist = dist[mask]; z = z[mask]; pts_m = pts[mask]
    if len(dist) == 0:
        return sc.flatten()
    angle  = (np.arctan2(pts_m[:, 1], pts_m[:, 0]) + np.pi)  # [0, 2pi]
    ri = np.floor(dist / max_length * num_rings).astype(int).clip(0, num_rings - 1)
    si = np.floor(angle / (2 * np.pi) * num_sectors).astype(int).clip(0, num_sectors - 1)
    np.maximum.at(sc, (ri, si), z)
    # 列归一化
    col_max = sc.max(axis=0, keepdims=True)
    col_max[col_max == 0] = 1.0
    sc /= col_max
    vec = sc.flatten()
    n = np.linalg.norm(vec)
    return vec / n if n > 1e-6 else vec


# ─── SLAM Runner ─────────────────────────────────────────────
class ScanContextSLAM(SLAMRunner):
    METHOD_NAME  = "scancontext"
    VOXEL_SIZE   = 0.5
    KEYFRAME_GAP = 10
    LOOP_GAP     = 50
    LOOP_THRESH  = 20.0
    SIM_THRESH   = 0.72    # ScanContext 最优阈值（实验1 best-F1 对应）
    MAP_VOXEL    = 1.0

    def extract_descriptor(self, pts: np.ndarray) -> np.ndarray:
        return compute_scan_context(pts)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+",
                        default=["kitti", "kitti360", "mulran"],
                        choices=["kitti", "kitti360", "mulran"])
    args = parser.parse_args()
    runner = ScanContextSLAM()
    runner.run_all(args.datasets)


if __name__ == "__main__":
    main()
