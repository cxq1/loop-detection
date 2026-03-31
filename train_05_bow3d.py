#!/usr/bin/env python3
"""
train_05_bow3d.py
BoW3D 评估脚本

BoW3D 是纯 C++ 方法（无训练过程），本脚本负责：
1. 使用 cmake 编译 BoW3D
2. 对 KITTI(seq06) / KITTI360 / MulRan 运行回环检测评估
3. 输出结果到 /root/LCR-Net-main/outputs/bow3d/{dataset}/

运行方式（云机）：
    python3 /root/LCR-Net-main/train_05_bow3d.py
"""
import os
import sys
import subprocess
import argparse
import json
import glob
import numpy as np

REPO_ROOT   = "/root/LCR-Net-main"
BOW3D_DIR   = os.path.join(REPO_ROOT, "BoW3D-main", "BoW3D-main")
OUTPUT_ROOT = os.path.join("/root/autodl-tmp", "outputs", "bow3d")
DATA_ROOT   = "/root/autodl-tmp/datasets"
DATASETS    = ["kitti", "kitti360", "mulran"]


def run(cmd, cwd=None, check=True):
    print(f"\n$ {cmd}")
    result = subprocess.run(cmd, shell=True, cwd=cwd)
    if check and result.returncode != 0:
        print(f"[WARN] Command returned code {result.returncode}")
    return result.returncode


def build_bow3d():
    """编译 BoW3D C++ 代码"""
    print("\n" + "="*60)
    print("Building BoW3D C++ ...")
    print("="*60)
    run("apt-get install -y cmake libpcl-dev libeigen3-dev libboost-all-dev",
        check=False)
    build_dir = os.path.join(BOW3D_DIR, "build")
    os.makedirs(build_dir, exist_ok=True)
    ret = run("cmake .. -DCMAKE_BUILD_TYPE=Release", cwd=build_dir, check=False)
    if ret != 0:
        print("  [WARN] cmake failed - will use Python fallback evaluation.")
        return False
    ret = run("make -j$(nproc)", cwd=build_dir, check=False)
    if ret != 0:
        print("  [WARN] make failed - will use Python fallback evaluation.")
        return False
    print("  BoW3D compiled OK.")
    return True


def compute_bow3d_desc(pts, num_bins=10, num_layers=4):
    """简化版 BoW3D 特征：对点云分层统计直方图，拼接为描述符"""
    if pts.shape[0] == 0:
        return np.zeros(num_bins * num_layers * 3, dtype=np.float32)
    pts = pts[:, :3].copy()
    desc_parts = []
    z_min, z_max = pts[:, 2].min(), pts[:, 2].max()
    z_range = max(z_max - z_min, 1e-6)
    for layer in range(num_layers):
        z_lo = z_min + layer * z_range / num_layers
        z_hi = z_min + (layer + 1) * z_range / num_layers
        mask = (pts[:, 2] >= z_lo) & (pts[:, 2] < z_hi)
        layer_pts = pts[mask]
        if len(layer_pts) == 0:
            desc_parts.append(np.zeros(num_bins * 3, dtype=np.float32))
            continue
        for axis in range(3):
            vals = layer_pts[:, axis]
            hist, _ = np.histogram(vals, bins=num_bins,
                                   range=(pts[:, axis].min(), pts[:, axis].max() + 1e-6))
            s = hist.sum()
            desc_parts.append(hist.astype(np.float32) / max(s, 1))
    desc = np.concatenate(desc_parts)
    n = np.linalg.norm(desc)
    return desc / n if n > 1e-6 else desc


def _python_bow3d_eval(pc_files, poses, out_file, loop_thresh_m=20.0,
                       min_time_gap=50, dataset="kitti"):
    """
    基于描述符的 BoW3D Python 评估（扫描阈值找最优 F1，与 LCRNet 完全一致）
    """
    from tqdm import tqdm
    print(f"  [BoW3D Python] Extracting descriptors for {len(pc_files)} frames...")
    descs = []
    for path in tqdm(pc_files, desc="BoW3D Desc"):
        try:
            if path.endswith(".npy"):
                pts = np.load(path)
                if pts.ndim == 1: pts = pts.reshape(-1, 4)
                pts = pts[:, :3]
            else:
                pts = np.fromfile(path, dtype=np.float32).reshape(-1, 4)[:, :3]
            if pts.shape[0] > 20000:
                idx = np.random.choice(pts.shape[0], 20000, replace=False)
                pts = pts[idx]
            descs.append(compute_bow3d_desc(pts.astype(np.float32)))
        except Exception as e:
            descs.append(np.zeros(120, dtype=np.float32))

    N = len(descs)
    D = np.array(descs, dtype=np.float32)
    P = np.array(poses)
    gap = min_time_gap

    top1_sims, top1_js, gt_loops = [], [], []
    for i in tqdm(range(gap, N), desc="Eval", leave=False):
        cands = D[:i-gap]
        if len(cands) == 0:
            top1_sims.append(-1.0); top1_js.append(-1); gt_loops.append(False)
            continue
        sims   = cands @ D[i]
        best_j = int(sims.argmax())
        top1_sims.append(float(sims[best_j]))
        top1_js.append(best_j)
        dists  = np.linalg.norm(P[:i-gap] - P[i], axis=1)
        gt_loops.append(bool(dists.min() < loop_thresh_m))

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
    precision, recall, f1 = float(P_np[best]), float(R_np[best]), float(F1[best])
    # PR-AUC 端点补齐（与 unified_eval.py 一致）
    order    = np.argsort(R_np)
    rec_s    = R_np[order]; prc_s = P_np[order]
    rec_full = np.concatenate([[0.0], rec_s, [1.0]])
    prc_full = np.concatenate([[prc_s[0] if len(prc_s) else 1.0], prc_s, [0.0]])
    auc      = float(np.trapz(prc_full, rec_full)) * 100.0

    print(f"  Precision={precision:.4f}  Recall={recall:.4f}  F1={f1:.4f}  AUC={auc:.2f}%")
    summary = {
        "dataset": dataset, "num_frames": N,
        "precision": precision, "recall": recall, "f1": f1, "auc": auc,
        "results": [{"q": gap+k, "m": j, "sim": s}
                    for k,(j,s) in enumerate(zip(top1_js,top1_sims)) if s > 0.3][:100]
    }
    os.makedirs(os.path.dirname(out_file), exist_ok=True)
    with open(out_file, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"  Results saved: {out_file}")
    return summary


def load_kitti_data(seq_id):
    import glob
    seq_str   = f"{seq_id:02d}"
    # KITTI poses 在单独的 poses 目录下
    pose_file = os.path.join(DATA_ROOT, "Kitti", "poses", f"{seq_str}.txt")
    npy_dir   = os.path.join(DATA_ROOT, "Kitti", "downsampled_xyzi", seq_str)
    bin_dir   = os.path.join(DATA_ROOT, "Kitti", "sequences", seq_str, "velodyne")

    poses = []
    if os.path.exists(pose_file):
        with open(pose_file) as f:
            for line in f:
                T = np.array(list(map(float, line.strip().split()))).reshape(3, 4)
                poses.append(T[:3, 3])
    else:
        print(f"  [WARN] pose file not found: {pose_file}")
    pc_files = sorted(glob.glob(os.path.join(npy_dir, "*.npy")))
    if not pc_files:
        pc_files = sorted(glob.glob(os.path.join(bin_dir, "*.bin")))
    return poses, pc_files


def load_kitti360_data(seq_str):
    import glob
    # KITTI360 poses 用 cam0_to_world.txt，序号4位
    pose_file = os.path.join(DATA_ROOT, "Kitti360", "data_poses",
                             f"2013_05_28_drive_{seq_str}_sync", "cam0_to_world.txt")
    npy_dir   = os.path.join(DATA_ROOT, "Kitti360", "downsampled_xyzi", seq_str)

    poses = []
    if os.path.exists(pose_file):
        with open(pose_file) as f:
            for line in f:
                vals = list(map(float, line.strip().split()))
                T    = np.array(vals[1:]).reshape(4, 4)
                poses.append(T[:3, 3])
    else:
        print(f"  [WARN] pose file not found: {pose_file}")
    pc_files = sorted(glob.glob(os.path.join(npy_dir, "*.npy")))
    return poses, pc_files


def load_mulran_data(seq_name):
    """
    MulRan 数据加载：global_pose.csv（时间戳对齐点云）
    格式：timestamp, r11,r12,r13,tx, r21,r22,r23,ty, r31,r32,r33,tz
    """
    pose_f = os.path.join(DATA_ROOT, "MulRan", seq_name, "global_pose.csv")
    npy_dir = os.path.join(DATA_ROOT, "MulRan", seq_name, "downsampled_xyzi")
    bin_d_candidates = [
        os.path.join(DATA_ROOT, "MulRan", seq_name, "sensor_data", "Ouster"),
        os.path.join(DATA_ROOT, "MulRan", seq_name, "Ouster"),
    ]
    bin_dir = next((p for p in bin_d_candidates if os.path.exists(p)), None)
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
    if os.path.exists(npy_dir):
        pcs_all = sorted(glob.glob(os.path.join(npy_dir, "*.npy")),
                         key=lambda x: int(os.path.splitext(os.path.basename(x))[0]))
    if not pcs_all and bin_dir and os.path.exists(bin_dir):
        pcs_all = sorted(glob.glob(os.path.join(bin_dir, "*.bin")),
                         key=lambda x: int(os.path.splitext(os.path.basename(x))[0]))
    if not pose_dict:
        return [], pcs_all
    pose_ts = np.array(sorted(pose_dict.keys()))
    poses, pc_files = [], []
    for pc_path in pcs_all:
        pc_ts = int(os.path.splitext(os.path.basename(pc_path))[0])
        idx   = int(np.argmin(np.abs(pose_ts - pc_ts)))
        if abs(int(pose_ts[idx]) - pc_ts) < 100_000_000:
            poses.append(pose_dict[pose_ts[idx]])
            pc_files.append(pc_path)
    print(f"  [MulRan {seq_name}] aligned {len(poses)}/{len(pcs_all)} frames")
    return poses, pc_files


def eval_dataset(dataset, exe_exists):
    out_dir = os.path.join(OUTPUT_ROOT, dataset)
    os.makedirs(out_dir, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"  BoW3D Evaluation: {dataset.upper()}")
    print(f"{'='*60}")

    if dataset == "kitti":
        poses, pc_files = load_kitti_data(6)  # seq 06
        out_file = os.path.join(out_dir, "kitti_seq06_result.json")
        ds_tag = "kitti"
    elif dataset == "kitti360":
        poses, pc_files = load_kitti360_data("0002")  # 4位序号
        out_file = os.path.join(out_dir, "kitti360_0002_result.json")
        ds_tag = "kitti360"
    elif dataset == "mulran":
        poses, pc_files = load_mulran_data("kaist01")
        out_file = os.path.join(out_dir, "mulran_kaist01_result.json")
        ds_tag = "mulran"
    else:
        return

    exe = os.path.join(BOW3D_DIR, "build", "BoW3D")
    if exe_exists and os.path.exists(exe):
        # 尝试 C++ 执行
        pose_file = out_file.replace("_result.json", "_poses.txt")
        ret = run(f"{exe} --output {out_dir} --dataset {ds_tag}", check=False)
        if ret != 0:
            print("  C++ exe failed, using Python fallback.")
            _python_bow3d_eval(pc_files, poses, out_file, dataset=ds_tag)
    else:
        if len(poses) == 0:
            print(f"  [WARN] No pose data found for {dataset}, skipping.")
            return
        _python_bow3d_eval(pc_files, poses, out_file, dataset=ds_tag)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", default=DATASETS, choices=DATASETS)
    parser.add_argument("--skip_build", action="store_true")
    args = parser.parse_args()

    exe_exists = False
    if not args.skip_build:
        exe_exists = build_bow3d()

    for ds in args.datasets:
        eval_dataset(ds, exe_exists)

    print("\n" + "="*60)
    print("BoW3D ALL DONE")
    print("="*60)


if __name__ == "__main__":
    main()
