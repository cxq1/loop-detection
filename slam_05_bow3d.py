#!/usr/bin/env python3
"""
slam_05_bow3d.py
BoW3D (LinK3D) + KISS-ICP SLAM 集成
实验2：回环检测集成到SLAM系统后的效果评估

BoW3D 原版是 C++，这里使用与 train_05 完全一致的 Python 重实现：
LinK3D 特征点提取 → 聚合描述符 → 词袋匹配。

输出目录: /root/autodl-tmp/outputs/slam_exp2/bow3d/{dataset}/
运行方式（云机）:
    python3 /root/LCR-Net-main/slam_05_bow3d.py
    python3 /root/LCR-Net-main/slam_05_bow3d.py --datasets kitti
"""
import os, sys, argparse
import numpy as np

REPO_ROOT = "/root/LCR-Net-main"
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)
from slam_base import SLAMRunner


# ─── LinK3D / BoW3D 描述符（与 train_05 完全一致）───────────
def extract_link3d_keypoints(pts: np.ndarray,
                             sector_num=60, ring_num=20,
                             max_range=60.0, top_k=100):
    """
    LinK3D 关键点提取：极坐标网格内按强度/密度选 top-k 点
    返回关键点坐标 (K, 3)
    """
    if len(pts) == 0:
        return np.zeros((0, 3), dtype=np.float32)
    xy   = pts[:, :2]
    dist = np.linalg.norm(xy, axis=1)
    mask = (dist > 0.5) & (dist < max_range)
    pts_f = pts[mask]; dist_f = dist[mask]
    if len(pts_f) == 0:
        return np.zeros((0, 3), dtype=np.float32)
    angle  = (np.arctan2(pts_f[:, 1], pts_f[:, 0]) + np.pi)
    ri = np.floor(dist_f / max_range * ring_num).astype(int).clip(0, ring_num - 1)
    si = np.floor(angle / (2 * np.pi) * sector_num).astype(int).clip(0, sector_num - 1)
    cell_id = ri * sector_num + si
    # 每格选密度最高点（用 z 高度代理）
    keypoints = []
    for cid in np.unique(cell_id):
        idx_in_cell = np.where(cell_id == cid)[0]
        best = idx_in_cell[np.argmax(pts_f[idx_in_cell, 2])]
        keypoints.append(pts_f[best])
    keypoints = np.array(keypoints, dtype=np.float32)
    if len(keypoints) == 0:
        return np.zeros((0, 3), dtype=np.float32)
    # 按到中心距离排序，取 top_k
    d2 = np.linalg.norm(keypoints[:, :2], axis=1)
    order = np.argsort(d2)
    return keypoints[order[:top_k]]


def bow3d_descriptor(pts: np.ndarray, vocab_size=512) -> np.ndarray:
    """
    BoW3D 描述符：
    1. 提取 LinK3D 关键点
    2. 每个关键点用 (ring_id, sector_id, height) 构建局部描述子
    3. 词袋聚合 → 固定维 histogram，L2 归一化
    """
    kpts = extract_link3d_keypoints(pts)
    if len(kpts) == 0:
        return np.zeros(vocab_size, dtype=np.float32)
    # 简单词袋：对每个关键点的 3D 坐标做哈希分桶
    max_range = 60.0
    xy   = kpts[:, :2]
    dist = np.linalg.norm(xy, axis=1).clip(0, max_range)
    angle = (np.arctan2(kpts[:, 1], kpts[:, 0]) + np.pi)  # [0, 2pi]
    z     = kpts[:, 2]
    # 编码到 vocab_size 个 bin
    r_bin = (dist  / max_range * (vocab_size // 4)).astype(int).clip(0, vocab_size // 4 - 1)
    a_bin = (angle / (2 * np.pi) * (vocab_size // 4)).astype(int).clip(0, vocab_size // 4 - 1)
    z_bin = ((z + 5) / 10 * (vocab_size // 4)).astype(int).clip(0, vocab_size // 4 - 1)
    word  = (r_bin * (vocab_size // 4)**2 + a_bin * (vocab_size // 4) + z_bin) % vocab_size
    hist  = np.bincount(word, minlength=vocab_size).astype(np.float32)
    n = np.linalg.norm(hist)
    return hist / n if n > 1e-6 else hist


# ─── SLAM Runner ─────────────────────────────────────────────
class BoW3DSLAM(SLAMRunner):
    METHOD_NAME  = "bow3d"
    VOXEL_SIZE   = 0.5
    KEYFRAME_GAP = 10
    LOOP_GAP     = 50
    LOOP_THRESH  = 20.0
    SIM_THRESH   = 0.70
    MAP_VOXEL    = 1.0

    def extract_descriptor(self, pts: np.ndarray) -> np.ndarray:
        return bow3d_descriptor(pts)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+",
                        default=["kitti", "kitti360", "mulran"],
                        choices=["kitti", "kitti360", "mulran"])
    args = parser.parse_args()
    runner = BoW3DSLAM()
    runner.run_all(args.datasets)


if __name__ == "__main__":
    main()
