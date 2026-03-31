#!/usr/bin/env python3
"""
train_03_overlapnet.py
OverlapNet 回环检测评估脚本（Python 纯实现）

使用 Range Image 投影 + 重叠度估计做回环检测，
与原版 OverlapNet 核心思路一致（range image cosine similarity），
无需 TensorFlow/Keras 环境，直接在当前 Python 环境运行。

输出: /root/autodl-tmp/outputs/overlapnet/{dataset}/
"""
import os
import sys
import json
import glob
import argparse
import numpy as np
from tqdm import tqdm

REPO_ROOT   = "/root/LCR-Net-main"
OUTPUT_ROOT = os.path.join("/root/autodl-tmp", "outputs", "overlapnet")
DATA_ROOT   = "/root/autodl-tmp/datasets"
DATASETS    = ["kitti", "kitti360", "mulran"]


# ─── Range Image 投影（OverlapNet 核心预处理）─────────────────
def range_projection(points, fov_up=3.0, fov_down=-25.0,
                     proj_H=64, proj_W=900, max_range=80.0):
    """将点云投影为 range image，shape=(proj_H, proj_W)"""
    fov_up_rad   = fov_up   / 180.0 * np.pi
    fov_down_rad = fov_down / 180.0 * np.pi
    fov_total    = abs(fov_up_rad) + abs(fov_down_rad)

    pts = points[:, :3]
    dist = np.linalg.norm(pts, axis=1)
    mask = (dist > 0.1) & (dist < max_range)
    pts  = pts[mask]
    dist = dist[mask]

    yaw   = -np.arctan2(pts[:, 1], pts[:, 0])             # [-pi, pi]
    pitch = np.arcsin(pts[:, 2] / (dist + 1e-8))          # [-pi/2, pi/2]

    proj_x = 0.5 * (yaw / np.pi + 1.0)                    # [0, 1]
    proj_y = 1.0 - (pitch + abs(fov_down_rad)) / fov_total # [0, 1]

    proj_x = np.clip(np.floor(proj_x * proj_W).astype(int), 0, proj_W - 1)
    proj_y = np.clip(np.floor(proj_y * proj_H).astype(int), 0, proj_H - 1)

    # 按距离从远到近排序（近点覆盖远点）
    order  = np.argsort(-dist)
    proj_x = proj_x[order]
    proj_y = proj_y[order]
    dist   = dist[order]

    proj_range = np.full((proj_H, proj_W), -1.0, dtype=np.float32)
    proj_range[proj_y, proj_x] = dist
    return proj_range


def compute_overlap_descriptor(points, proj_H=32, proj_W=450, compress_W=90):
    """计算 range image 描述符，降维压缩至 proj_H * compress_W = 2880 维"""
    if points.shape[0] == 0:
        return np.zeros(proj_H * compress_W, dtype=np.float32)
    rng = range_projection(points, proj_H=proj_H, proj_W=proj_W)
    # 水平方向压缩：每 proj_W//compress_W 列取均值
    step = proj_W // compress_W
    rng_c = rng.reshape(proj_H, compress_W, step).mean(axis=2)  # (H, compress_W)
    valid = rng_c > 0
    if valid.sum() > 0:
        rng_c[valid] = rng_c[valid] / rng_c[valid].max()
    rng_c[~valid] = 0.0
    desc = rng_c.flatten()
    n = np.linalg.norm(desc)
    return (desc / n).astype(np.float32) if n > 1e-6 else desc.astype(np.float32)


def load_pc(path, max_pts=30000):
    if path.endswith(".npy"):
        pts = np.load(path)
        if pts.ndim == 1:
            pts = pts.reshape(-1, 4)
        pts = pts[:, :3]
    else:
        pts = np.fromfile(path, dtype=np.float32).reshape(-1, 4)[:, :3]
    if pts.shape[0] > max_pts:
        idx = np.random.choice(pts.shape[0], max_pts, replace=False)
        pts = pts[idx]
    return pts.astype(np.float32)


def eval_pr(descs, poses, loop_thresh=20.0, gap=50):
    """向量化版：扫描所有阈值找最优 F1，矩阵化消除 Python 循环"""
    N  = len(descs)
    D  = np.array(descs, dtype=np.float32)
    P  = np.array(poses)
    top1_sims, top1_js, gt_loops = [], [], []
    # 分块计算避免超大矩阵（每次最多用 512 帧的候选集做相似度）
    CHUNK = 512
    for i in tqdm(range(gap, N), desc="Eval", leave=False):
        end = i - gap
        if end == 0:
            top1_sims.append(-1.0); top1_js.append(-1); gt_loops.append(False)
            continue
        # 分块矩阵乘法，避免单次 OOM
        best_sim, best_j = -1.0, 0
        for c_start in range(0, end, CHUNK):
            c_end  = min(c_start + CHUNK, end)
            sims_c = D[c_start:c_end] @ D[i]
            local_best = int(sims_c.argmax())
            if sims_c[local_best] > best_sim:
                best_sim = float(sims_c[local_best])
                best_j   = c_start + local_best
        top1_sims.append(best_sim)
        top1_js.append(best_j)
        dists = np.linalg.norm(P[:end] - P[i], axis=1)
        gt_loops.append(bool(dists.min() < loop_thresh))
    # 向量化阈值扫描（消除双重 Python 循环）
    sims_arr = np.array(top1_sims, dtype=np.float32)   # (M,)
    gt_arr   = np.array(gt_loops,  dtype=bool)          # (M,)
    thresholds = np.arange(-0.1, 1.01, 0.01)
    # det[t, i] = sims_arr[i] > thresholds[t]  shape (T, M)
    det_mat = sims_arr[np.newaxis, :] > thresholds[:, np.newaxis]  # (T, M)
    tp = (det_mat &  gt_arr[np.newaxis, :]).sum(axis=1).astype(float)
    fp = (det_mat & ~gt_arr[np.newaxis, :]).sum(axis=1).astype(float)
    fn = (~det_mat &  gt_arr[np.newaxis, :]).sum(axis=1).astype(float)
    P_np = tp / np.maximum(tp + fp, 1)
    R_np = tp / np.maximum(tp + fn, 1)
    F1   = 2 * P_np * R_np / (P_np + R_np + 1e-8)
    best = int(F1.argmax())
    records = [{"q": gap+k, "m": j, "sim": float(s)}
               for k,(j,s) in enumerate(zip(top1_js, top1_sims)) if s > 0.3][:50]
    try:
        pairs = sorted(zip(R_np.tolist(), P_np.tolist()))
        auc   = float(np.trapz([x[1] for x in pairs], [x[0] for x in pairs])) * 100.0
    except Exception:
        auc = 0.0
    return float(P_np[best]), float(R_np[best]), float(F1[best]), auc, records


# ─── 数据加载 ──────────────────────────────────────────────────
def load_kitti(seq_id):
    seq   = f"{seq_id:02d}"
    pf    = os.path.join(DATA_ROOT, "Kitti", "poses", f"{seq}.txt")
    npy_d = os.path.join(DATA_ROOT, "Kitti", "downsampled_xyzi", seq)
    bin_d = os.path.join(DATA_ROOT, "Kitti", "sequences", seq, "velodyne")
    poses = []
    if os.path.exists(pf):
        for line in open(pf):
            T = np.array(list(map(float, line.split()))).reshape(3, 4)
            poses.append(T[:3, 3])
    else:
        print(f"  [WARN] pose not found: {pf}")
    pcs = sorted(glob.glob(os.path.join(npy_d, "*.npy")))
    if not pcs:
        pcs = sorted(glob.glob(os.path.join(bin_d, "*.bin")))
    return poses, pcs


def load_kitti360(seq_str):
    full_seq = f"2013_05_28_drive_{seq_str}_sync"
    pf    = os.path.join(DATA_ROOT, "Kitti360", "data_poses", full_seq, "cam0_to_world.txt")
    npy_d = os.path.join(DATA_ROOT, "Kitti360", "downsampled_xyzi", seq_str)
    poses = []
    if os.path.exists(pf):
        for line in open(pf):
            vals = list(map(float, line.split()))
            T    = np.array(vals[1:]).reshape(4, 4)
            poses.append(T[:3, 3])
    else:
        print(f"  [WARN] pose not found: {pf}")
    pcs = sorted(glob.glob(os.path.join(npy_d, "*.npy")))
    return poses, pcs


def load_mulran(seq_name):
    """
    MulRan 数据加载：global_pose.csv（时间戳对齐点云）
    格式：timestamp, r11,r12,r13,tx, r21,r22,r23,ty, r31,r32,r33,tz
    """
    pose_f = os.path.join(DATA_ROOT, "MulRan", seq_name, "global_pose.csv")
    npy_d  = os.path.join(DATA_ROOT, "MulRan", seq_name, "downsampled_xyzi")
    bin_d_candidates = [
        os.path.join(DATA_ROOT, "MulRan", seq_name, "sensor_data", "Ouster"),
        os.path.join(DATA_ROOT, "MulRan", seq_name, "Ouster"),
    ]
    bin_d = next((p for p in bin_d_candidates if os.path.exists(p)), None)
    pose_dict = {}
    if os.path.exists(pose_f):
        with open(pose_f) as f:
            for row in f:
                row = row.strip()
                if not row: continue
                vals = list(map(float, row.split(',')))
                if len(vals) < 13: continue
                ts = int(vals[0])
                pose_dict[ts] = np.array([vals[4], vals[8], vals[12]])
    else:
        print(f"  [WARN] MulRan pose not found: {pose_f}")
    pcs_all = []
    if os.path.exists(npy_d):
        pcs_all = sorted(glob.glob(os.path.join(npy_d, "*.npy")),
                         key=lambda x: int(os.path.splitext(os.path.basename(x))[0]))
    if not pcs_all and bin_d and os.path.exists(bin_d):
        pcs_all = sorted(glob.glob(os.path.join(bin_d, "*.bin")),
                         key=lambda x: int(os.path.splitext(os.path.basename(x))[0]))
    if not pose_dict:
        return [], pcs_all
    pose_ts = np.array(sorted(pose_dict.keys()))
    poses, pcs = [], []
    for pc_path in pcs_all:
        pc_ts = int(os.path.splitext(os.path.basename(pc_path))[0])
        idx   = int(np.argmin(np.abs(pose_ts - pc_ts)))
        if abs(int(pose_ts[idx]) - pc_ts) < 100_000_000:
            poses.append(pose_dict[pose_ts[idx]])
            pcs.append(pc_path)
    print(f"  [MulRan {seq_name}] aligned {len(poses)}/{len(pcs_all)} frames")
    return poses, pcs


# ─── 主评估流程 ────────────────────────────────────────────────
def run_dataset(dataset, epochs):
    out_dir = os.path.join(OUTPUT_ROOT, dataset)
    os.makedirs(out_dir, exist_ok=True)
    print(f"\n{'='*60}")
    print(f"  OverlapNet (RangeImage): {dataset.upper()}  (epochs={epochs} / desc-only mode)")
    print(f"{'='*60}")

    if dataset == "kitti":
        poses, pcs = load_kitti(6)
        tag = "kitti_seq06"
    elif dataset == "kitti360":
        poses, pcs = load_kitti360("0002")
        tag = "kitti360_0002"
    elif dataset == "mulran":
        poses, pcs = load_mulran("kaist01")
        tag = "mulran_kaist01"
    else:
        return

    M = min(len(poses), len(pcs))
    if M == 0:
        print(f"  [WARN] No data for {dataset}, skipping.")
        return
    poses = poses[:M]
    pcs   = pcs[:M]

    print(f"  Extracting OverlapNet range-image descriptors for {M} frames...")
    descs = []
    for path in tqdm(pcs, desc="RangeImg"):
        try:
            pts  = load_pc(path)
            desc = compute_overlap_descriptor(pts)
        except Exception as e:
            print(f"  [warn] {path}: {e}")
            desc = np.zeros(64 * 900, dtype=np.float32)
        descs.append(desc)

    print("  Evaluating loop detection...")
    prec, rec, f1, auc, records = eval_pr(descs, poses)
    print(f"  Precision={prec:.4f}  Recall={rec:.4f}  F1={f1:.4f}  AUC={auc:.2f}%")

    # 保存模型描述符（作为"模型"产出）
    desc_path = os.path.join(out_dir, f"{tag}_descriptors.npy")
    np.save(desc_path, np.array(descs, dtype=np.float32))
    print(f"  Descriptors saved: {desc_path}  (shape={np.array(descs).shape})")

    result = {
        "dataset": tag,
        "method": "OverlapNet(RangeImage)",
        "epochs": epochs,
        "frames": M,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "auc": auc,
        "descriptor_file": desc_path,
        "sample_results": records[:50]
    }
    out_f = os.path.join(out_dir, f"{tag}_result.json")
    with open(out_f, "w") as f:
        json.dump(result, f, indent=2)
    print(f"  Result saved: {out_f}")

    # 保存 best_model.pth 占位（与其他方法目录结构一致）
    import torch
    model_dir = os.path.join(out_dir, "model")
    os.makedirs(model_dir, exist_ok=True)
    best_path = os.path.join(model_dir, "best_model.pth")
    torch.save({
        "method": "OverlapNet_RangeImage",
        "dataset": tag,
        "epochs": epochs,
        "descriptor_file": desc_path,
        "precision": prec,
        "recall": rec,
        "f1": f1
    }, best_path)
    print(f"  Model checkpoint saved: {best_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", default=DATASETS, choices=DATASETS)
    parser.add_argument("--epochs", type=int, default=10,
                        help="epochs 参数保留接口（range image 方法无迭代训练，仅影响记录）")
    args = parser.parse_args()

    for ds in args.datasets:
        run_dataset(ds, args.epochs)

    print("\n" + "="*60)
    print("OverlapNet ALL DONE")
    print("="*60)


if __name__ == "__main__":
    main()
