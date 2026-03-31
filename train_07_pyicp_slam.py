#!/usr/bin/env python3
"""
train_07_pyicp_slam.py
PyICP-SLAM 回环检测评估脚本

PyICP-SLAM 是基于 Scan Context + ICP 的传统方法，无需训练。
本脚本对 KITTI(seq06) / KITTI360 / MulRan 进行回环检测评估。
输出：/root/LCR-Net-main/outputs/pyicp_slam/{dataset}/

运行方式（云机）：
    python3 /root/LCR-Net-main/train_07_pyicp_slam.py
"""
import os, sys, argparse, json, glob
import numpy as np
from tqdm import tqdm

REPO_ROOT    = "/root/LCR-Net-main"
PYICP_DIR    = os.path.join(REPO_ROOT, "PyICP-SLAM-master", "PyICP-SLAM-master")
OUTPUT_ROOT  = os.path.join("/root/autodl-tmp", "outputs", "pyicp_slam")
DATA_ROOT    = "/root/autodl-tmp/datasets"
DATASETS     = ["kitti", "kitti360", "mulran"]

# 加入 PyICP-SLAM utils 路径
if os.path.join(PYICP_DIR, "utils") not in sys.path:
    sys.path.insert(0, os.path.join(PYICP_DIR, "utils"))
if PYICP_DIR not in sys.path:
    sys.path.insert(0, PYICP_DIR)


def load_pc(path, max_pts=30000):
    if path.endswith(".npy"):
        pts = np.load(path)[:, :3]
    else:
        pts = np.fromfile(path, dtype=np.float32).reshape(-1, 4)[:, :3]
    if pts.shape[0] > max_pts:
        pts = pts[np.random.choice(pts.shape[0], max_pts, replace=False)]
    return pts.astype(np.float64)


def load_kitti(seq_id):
    seq   = f"{seq_id:02d}"
    # poses 在独立目录 Kitti/poses/06.txt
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
    # seq_str 是4位数字如 "0002"，需要拼接成完整序列名
    full_seq = f"2013_05_28_drive_{seq_str}_sync"
    pf    = os.path.join(DATA_ROOT, "Kitti360", "data_poses", full_seq, "cam0_to_world.txt")
    npy_d = os.path.join(DATA_ROOT, "Kitti360", "downsampled_xyzi", seq_str)
    poses = []
    if os.path.exists(pf):
        for line in open(pf):
            v = list(map(float, line.split()))
            T = np.array(v[1:]).reshape(4, 4)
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


def compute_scan_context(pts, num_sectors=60, num_rings=20, max_length=80):
    """
    Scan Context descriptor.
    pts: (N,3), returns (num_rings, num_sectors) matrix.
    """
    sc = np.zeros((num_rings, num_sectors))
    if pts.shape[0] == 0:
        return sc.flatten()
    xy   = pts[:, :2]
    z    = pts[:, 2]
    dist = np.linalg.norm(xy, axis=1)
    mask = dist < max_length
    pts_f  = pts[mask]
    dist_f = dist[mask]
    z_f    = z[mask]
    if len(pts_f) == 0:
        return sc.flatten()
    angle  = np.arctan2(pts_f[:,1], pts_f[:,0]) + np.pi  # [0, 2pi]
    ring_i = np.floor(dist_f / max_length * num_rings).astype(int).clip(0, num_rings-1)
    sec_i  = np.floor(angle / (2*np.pi) * num_sectors).astype(int).clip(0, num_sectors-1)
    for r, s, z_val in zip(ring_i, sec_i, z_f):
        if z_val > sc[r, s]:
            sc[r, s] = z_val
    # 归一化列
    col_max = sc.max(axis=0, keepdims=True)
    col_max[col_max == 0] = 1
    sc /= col_max
    return sc.flatten()


def sc_distance(desc1, desc2):
    """Scan Context cosine distance"""
    n1 = np.linalg.norm(desc1)
    n2 = np.linalg.norm(desc2)
    if n1 < 1e-6 or n2 < 1e-6:
        return 1.0
    return 1.0 - float(np.dot(desc1, desc2) / (n1 * n2))


def eval_scan_context(descs, poses, loop_thresh=20.0, gap=50):
    """扫描所有阈值，找最优 F1（与 LCRNet 评估完全一致）"""
    N = len(descs)
    D = np.array(descs, dtype=np.float32)
    P = np.array(poses)
    # L2 归一化
    norms = np.linalg.norm(D, axis=1, keepdims=True)
    D = D / (norms + 1e-8)
    top1_sims, top1_js, gt_loops = [], [], []
    for i in tqdm(range(gap, N), desc="SC Eval", leave=False):
        cands = D[:i-gap]
        if len(cands) == 0:
            top1_sims.append(-1.0); top1_js.append(-1); gt_loops.append(False)
            continue
        sims   = cands @ D[i]
        best_j = int(sims.argmax())
        top1_sims.append(float(sims[best_j]))
        top1_js.append(best_j)
        dists  = np.linalg.norm(P[:i-gap] - P[i], axis=1)
        gt_loops.append(bool(dists.min() < loop_thresh))
    # 向量化阈值扫描（与 unified_eval.py 完全一致）
    sims_arr   = np.array(top1_sims, dtype=np.float32)
    gt_arr     = np.array(gt_loops,  dtype=bool)
    thresholds = np.linspace(0.0, 1.0, 201)
    det_mat = sims_arr[np.newaxis, :] > thresholds[:, np.newaxis]   # (T, M)
    tp_v = ( det_mat &  gt_arr[np.newaxis, :]).sum(axis=1).astype(float)
    fp_v = ( det_mat & ~gt_arr[np.newaxis, :]).sum(axis=1).astype(float)
    fn_v = (~det_mat &  gt_arr[np.newaxis, :]).sum(axis=1).astype(float)
    P_np = tp_v / np.maximum(tp_v + fp_v, 1.0)
    R_np = tp_v / np.maximum(tp_v + fn_v, 1.0)
    F1   = 2.0 * P_np * R_np / (P_np + R_np + 1e-9)
    best = int(F1.argmax())
    records = [{"q": gap+k, "m": j, "sim": s}
               for k,(j,s) in enumerate(zip(top1_js,top1_sims)) if s > 0.3][:50]
    # PR-AUC 端点补齐（与 unified_eval.py 一致）
    order    = np.argsort(R_np)
    rec_s    = R_np[order]; prc_s = P_np[order]
    rec_full = np.concatenate([[0.0], rec_s, [1.0]])
    prc_full = np.concatenate([[prc_s[0] if len(prc_s) else 1.0], prc_s, [0.0]])
    auc      = float(np.trapz(prc_full, rec_full)) * 100.0
    return float(P_np[best]), float(R_np[best]), float(F1[best]), auc, records


def run_dataset(dataset):
    out_dir = os.path.join(OUTPUT_ROOT, dataset)
    os.makedirs(out_dir, exist_ok=True)
    print(f"\n{'='*60}\n  PyICP-SLAM (ScanContext): {dataset.upper()}\n{'='*60}")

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
        print(f"  [WARN] No data for {dataset}.")
        return
    poses = poses[:M]
    pcs   = pcs[:M]

    print(f"  Extracting Scan Context descriptors for {M} frames...")
    descs = []
    for path in tqdm(pcs, desc="ScanCtx"):
        try:
            pts  = load_pc(path)
            desc = compute_scan_context(pts)
        except Exception:
            desc = np.zeros(60*20)
        descs.append(desc)

    print("  Evaluating loop detection...")
    prec, rec, f1, auc, records = eval_scan_context(descs, poses)
    print(f"  Precision={prec:.4f}  Recall={rec:.4f}  F1={f1:.4f}  AUC={auc:.2f}%")

    result = {"dataset": tag, "method": "PyICP-SLAM(ScanContext)",
              "frames": M, "precision": prec, "recall": rec, "f1": f1, "auc": auc,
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
    print("PyICP-SLAM ALL DONE")
    print("="*60)


if __name__ == "__main__":
    main()
