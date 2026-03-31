#!/usr/bin/env python3
"""
train_06_m2dp.py
M2DP 回环检测评估脚本（Python 重实现）
对 KITTI(seq06) / KITTI360 / MulRan 进行回环检测评估。
输出：/root/LCR-Net-main/outputs/m2dp/{dataset}/
"""
import os, sys, argparse, json, glob
import numpy as np
from tqdm import tqdm

REPO_ROOT   = "/root/LCR-Net-main"
OUTPUT_ROOT = os.path.join("/root/autodl-tmp", "outputs", "m2dp")
DATA_ROOT   = "/root/autodl-tmp/datasets"
DATASETS    = ["kitti", "kitti360", "mulran"]


# ─── M2DP 描述符（Python 实现）───────────────────────────
def compute_m2dp(points, l=8, t=16):
    """M2DP global descriptor（向量化版，批量投影消除双重循环）。points: (N,3)."""
    if points.shape[0] == 0:
        return np.zeros(l * t * 16, dtype=np.float32)
    pts = points[:, :3].copy().astype(np.float32)
    pts -= pts.mean(axis=0)
    # 预先下采样加速（最多用 5000 点）
    if pts.shape[0] > 5000:
        idx = np.random.choice(pts.shape[0], 5000, replace=False)
        pts = pts[idx]
    N = pts.shape[0]
    az_angles = np.linspace(0, np.pi, l, endpoint=False)
    el_angles = np.linspace(-np.pi/2, np.pi/2, t, endpoint=False)
    # 构建所有法向量 (l*t, 3)
    AZ, EL = np.meshgrid(az_angles, el_angles, indexing='ij')  # (l,t)
    AZ = AZ.reshape(-1); EL = EL.reshape(-1)
    normals = np.stack([
        np.cos(EL) * np.cos(AZ),
        np.cos(EL) * np.sin(AZ),
        np.sin(EL)
    ], axis=1).astype(np.float32)  # (l*t, 3)
    # 批量投影: pts (N,3) @ normals.T → (N, l*t)
    dot = pts @ normals.T  # (N, l*t)
    # proj[k] = pts - dot[:,k:k+1] * normals[k]
    # proj shape: (l*t, N, 3)
    proj = pts[np.newaxis, :, :] - dot.T[:, :, np.newaxis] * normals[:, np.newaxis, :]  # (l*t,N,3)
    dists_all  = np.linalg.norm(proj, axis=2)   # (l*t, N)
    angles_all = np.arctan2(proj[:, :, 1], proj[:, :, 0])  # (l*t, N)
    num_dirs = l * t
    r_max = dists_all.max(axis=1) + 1e-6  # (l*t,)
    descriptors = []
    r_bins_base = np.linspace(0, 1, 5)
    a_bins = np.linspace(-np.pi, np.pi, 5)
    for k in range(num_dirs):
        r_bins = r_bins_base * r_max[k]
        hist, _, _ = np.histogram2d(dists_all[k], angles_all[k],
                                    bins=[r_bins, a_bins])
        s = hist.sum()
        descriptors.append(hist.flatten() / max(s, 1))
    desc = np.concatenate(descriptors).astype(np.float32)
    n = np.linalg.norm(desc)
    return desc / n if n > 1e-6 else desc


def load_pc(path, max_pts=20000):
    if path.endswith(".npy"):
        pts = np.load(path)[:, :3]
    else:
        pts = np.fromfile(path, dtype=np.float32).reshape(-1, 4)[:, :3]
    if pts.shape[0] > max_pts:
        pts = pts[np.random.choice(pts.shape[0], max_pts, replace=False)]
    return pts


def eval_pr(descs, poses, loop_thresh=20.0, gap=50):
    """扫描所有阈值，找最优 F1（与 LCRNet 评估完全一致）"""
    N = len(descs)
    D = np.array(descs, dtype=np.float32)
    P = np.array(poses)
    # 预计算 top-1 相似度和 GT
    top1_sims, top1_js, gt_loops = [], [], []
    for i in tqdm(range(gap, N), desc="Eval", leave=False):
        cands = D[:i-gap]
        if len(cands) == 0:
            top1_sims.append(-1.0); top1_js.append(-1); gt_loops.append(False)
            continue
        sim    = cands @ D[i]
        best_j = int(sim.argmax())
        top1_sims.append(float(sim[best_j]))
        top1_js.append(best_j)
        dists  = np.linalg.norm(P[:i-gap] - P[i], axis=1)
        gt_loops.append(bool(dists.min() < loop_thresh))
    # 向量化阈值扫描
    sims_arr = np.array(top1_sims, dtype=np.float32)
    gt_arr   = np.array(gt_loops,  dtype=bool)
    thresholds = np.arange(-0.1, 1.01, 0.01)
    det_mat = sims_arr[np.newaxis, :] > thresholds[:, np.newaxis]  # (T, M)
    tp = (det_mat &  gt_arr[np.newaxis, :]).sum(axis=1).astype(float)
    fp = (det_mat & ~gt_arr[np.newaxis, :]).sum(axis=1).astype(float)
    fn = (~det_mat &  gt_arr[np.newaxis, :]).sum(axis=1).astype(float)
    P_np = tp / np.maximum(tp + fp, 1)
    R_np = tp / np.maximum(tp + fn, 1)
    F1   = 2 * P_np * R_np / (P_np + R_np + 1e-8)
    best = int(F1.argmax())
    records = [{"q": gap+k, "m": j, "sim": s}
               for k,(j,s) in enumerate(zip(top1_js,top1_sims)) if s > 0.3][:50]
    try:
        pairs = sorted(zip(R_np.tolist(), P_np.tolist()))
        auc   = float(np.trapz([x[1] for x in pairs], [x[0] for x in pairs])) * 100.0
    except Exception:
        auc = 0.0
    return float(P_np[best]), float(R_np[best]), float(F1[best]), auc, records


# ─── 数据加载 ─────────────────────────────────────────────
def load_kitti(seq_id):
    seq   = f"{seq_id:02d}"
    # poses 在独立目录 Kitti/poses/06.txt
    pose_f = os.path.join(DATA_ROOT, "Kitti", "poses", f"{seq}.txt")
    npy_d  = os.path.join(DATA_ROOT, "Kitti", "downsampled_xyzi", seq)
    bin_d  = os.path.join(DATA_ROOT, "Kitti", "sequences", seq, "velodyne")
    poses = []
    if os.path.exists(pose_f):
        for line in open(pose_f):
            T = np.array(list(map(float, line.split()))).reshape(3, 4)
            poses.append(T[:3, 3])
    else:
        print(f"  [WARN] pose not found: {pose_f}")
    pcs = sorted(glob.glob(os.path.join(npy_d, "*.npy")))
    if not pcs:
        pcs = sorted(glob.glob(os.path.join(bin_d, "*.bin")))
    return poses, pcs


def load_kitti360(seq_str):
    # seq_str 是4位数字如 "0002"，pose 路径需要完整序列名
    full_seq  = f"2013_05_28_drive_{seq_str}_sync"
    pose_f    = os.path.join(DATA_ROOT, "Kitti360", "data_poses", full_seq, "cam0_to_world.txt")
    npy_d     = os.path.join(DATA_ROOT, "Kitti360", "downsampled_xyzi", seq_str)
    poses = []
    if os.path.exists(pose_f):
        for line in open(pose_f):
            vals = list(map(float, line.split()))
            T = np.array(vals[1:]).reshape(4, 4)
            poses.append(T[:3, 3])
    else:
        print(f"  [WARN] pose not found: {pose_f}")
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

    # 读 pose：timestamp → xyz
    pose_dict = {}  # ts → xyz
    if os.path.exists(pose_f):
        with open(pose_f) as f:
            for row in f:
                row = row.strip()
                if not row: continue
                vals = list(map(float, row.split(',')))
                if len(vals) < 13: continue
                ts = int(vals[0])
                tx, ty, tz = vals[4], vals[8], vals[12]
                pose_dict[ts] = np.array([tx, ty, tz])
    else:
        print(f"  [WARN] MulRan pose not found: {pose_f}")

    # 读点云文件（文件名为时间戳），按时间戳排序
    pcs_all = []
    if os.path.exists(npy_d):
        pcs_all = sorted(glob.glob(os.path.join(npy_d, "*.npy")),
                         key=lambda x: int(os.path.splitext(os.path.basename(x))[0]))
    if not pcs_all and bin_d and os.path.exists(bin_d):
        pcs_all = sorted(glob.glob(os.path.join(bin_d, "*.bin")),
                         key=lambda x: int(os.path.splitext(os.path.basename(x))[0]))

    if not pose_dict:
        # 无 pose，直接返回点云（评估会跳过）
        return [], pcs_all

    # 时间戳对齐：对每个点云文件找最近的 pose 时间戳
    pose_ts = np.array(sorted(pose_dict.keys()))
    poses, pcs = [], []
    for pc_path in pcs_all:
        pc_ts = int(os.path.splitext(os.path.basename(pc_path))[0])
        idx   = int(np.argmin(np.abs(pose_ts - pc_ts)))
        closest_ts = pose_ts[idx]
        # 允许 100ms 误差
        if abs(int(closest_ts) - pc_ts) < 100_000_000:
            poses.append(pose_dict[closest_ts])
            pcs.append(pc_path)
    print(f"  [MulRan {seq_name}] aligned {len(poses)}/{len(pcs_all)} frames")
    return poses, pcs
    return poses, pcs


# ─── 主评估流程 ───────────────────────────────────────────
def run_dataset(dataset):
    out_dir = os.path.join(OUTPUT_ROOT, dataset)
    os.makedirs(out_dir, exist_ok=True)
    print(f"\n{'='*60}\n  M2DP: {dataset.upper()}\n{'='*60}")

    if dataset == "kitti":
        poses, pcs = load_kitti(6)
        tag = "kitti_seq06"
    elif dataset == "kitti360":
        poses, pcs = load_kitti360("0002")  # 4位序号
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

    # 提取描述符
    print(f"  Extracting M2DP descriptors for {M} frames...")
    descs = []
    for path in tqdm(pcs, desc="M2DP"):
        try:
            pts  = load_pc(path)
            desc = compute_m2dp(pts)
            descs.append(desc)
        except Exception as e:
            descs.append(np.zeros(l*t*16 if False else 512))

    # 评估
    print("  Evaluating loop detection...")
    prec, rec, f1, auc, records = eval_pr(descs, poses)
    print(f"  Precision={prec:.4f}  Recall={rec:.4f}  F1={f1:.4f}  AUC={auc:.2f}%")

    result = {"dataset": tag, "frames": M, "auc": auc,
              "precision": prec, "recall": rec, "f1": f1,
              "sample_results": records[:50]}
    out_f = os.path.join(out_dir, f"{tag}_result.json")
    with open(out_f, "w") as f:
        json.dump(result, f, indent=2)
    print(f"  Saved: {out_f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", default=DATASETS, choices=DATASETS)
    args = parser.parse_args()
    for ds in args.datasets:
        run_dataset(ds)
    print("\n" + "="*60)
    print("M2DP ALL DONE")
    print("="*60)


if __name__ == "__main__":
    main()
