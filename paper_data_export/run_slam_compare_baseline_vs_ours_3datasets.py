#!/usr/bin/env python3
"""
Run EnhancedKissICP on 3 datasets and compare:
  - Baseline loop detector (LCRNet baseline weights)
  - Ours loop detector (LCRNet frequency-fusion weights)

Output:
  - JSON summary with ATE, loops_detected, loops_verified, processing_time
  - (optional) PLY trajectories for later visualization

Note:
  This script focuses on "loop detector integrated in SLAM" comparison,
  because the repo's PR/ROC ground-truth overlap files are only available for KITTI.
"""

import argparse
import glob
import json
import os
import time
from pathlib import Path

import numpy as np


def _setup_import_paths():
    repo_root = Path(__file__).resolve().parent.parent  # /root/autodl-tmp/LCR-Net-main
    enhanced_dir = repo_root / "enhanced_kiss_icp"
    if str(enhanced_dir) not in os.sys.path:
        os.sys.path.insert(0, str(enhanced_dir))
    nested_root = repo_root / "LCR-Net-main"
    if str(nested_root) not in os.sys.path:
        os.sys.path.insert(0, str(nested_root))


def save_trajectory_as_ply(trajectory_4x4: np.ndarray, filename: str, color=(255, 0, 0)):
    points = trajectory_4x4[:, :3, 3]
    points = np.asarray(points)
    os.makedirs(os.path.dirname(filename), exist_ok=True)

    with open(filename, "w", encoding="utf-8") as f:
        f.write("ply\n")
        f.write("format ascii 1.0\n")
        f.write(f"element vertex {len(points)}\n")
        f.write("property float x\n")
        f.write("property float y\n")
        f.write("property float z\n")
        f.write("property uchar red\n")
        f.write("property uchar green\n")
        f.write("property uchar blue\n")
        f.write("end_header\n")
        r, g, b = color
        for p in points:
            f.write(f"{p[0]:.6f} {p[1]:.6f} {p[2]:.6f} {r} {g} {b}\n")


def load_kitti_data(kitti_root: str, sequence: str, max_frames: int | None):
    pose_file = os.path.join(kitti_root, "poses", f"{sequence}.txt")
    if not os.path.exists(pose_file):
        raise FileNotFoundError(pose_file)

    poses = []
    with open(pose_file, "r", encoding="utf-8") as f:
        for line in f:
            vals = [float(x) for x in line.split()]
            T = np.eye(4, dtype=np.float64)
            T[:3, :] = np.array(vals, dtype=np.float64).reshape(3, 4)
            poses.append(T)
    gt_poses = np.asarray(poses)
    if max_frames:
        gt_poses = gt_poses[:max_frames]

    velodyne_dir = os.path.join(kitti_root, "sequences", sequence, "velodyne")
    point_clouds = []
    for i in range(len(gt_poses)):
        bin_file = os.path.join(velodyne_dir, f"{i:06d}.bin")
        if not os.path.exists(bin_file):
            break
        points = np.fromfile(bin_file, dtype=np.float32).reshape(-1, 4)
        point_clouds.append(points[:, :3])

    # keep consistent length
    L = min(len(point_clouds), len(gt_poses))
    return gt_poses[:L], point_clouds[:L]


def load_kitti360_data(kitti360_root: str, sequence: str, max_frames: int | None):
    # KITTI-360 common layout:
    # - poses:      {kitti360_root}/data_poses/{date}/poses.txt
    # - velodyne:   {kitti360_root}/data_3d_raw/{date}/{sequence}/velodyne_points/data/*.bin
    # where date usually equals first 3 tokens of `sequence.split('_')`.
    parts = sequence.split('_')
    if len(parts) < 3:
        raise ValueError(f"Unexpected KITTI-360 sequence format: {sequence}")
    date = f"{parts[0]}_{parts[1]}_{parts[2]}"
    pose_file = os.path.join(kitti360_root, "data_poses", date, "poses.txt")
    if not os.path.exists(pose_file):
        raise FileNotFoundError(pose_file)

    poses = []
    with open(pose_file, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            values = [float(x) for x in line.split()]
            T = np.eye(4, dtype=np.float64)
            T[:3, :] = np.array(values[1:], dtype=np.float64).reshape(3, 4)
            poses.append(T)
    gt_poses = np.asarray(poses)
    if max_frames:
        gt_poses = gt_poses[:max_frames]

    velodyne_dir = os.path.join(kitti360_root, "data_3d_raw", date, sequence, "velodyne_points", "data")
    if not os.path.exists(velodyne_dir):
        raise FileNotFoundError(velodyne_dir)

    point_clouds = []
    for i in range(len(gt_poses)):
        bin_file = os.path.join(velodyne_dir, f"{i:010d}.bin")
        if not os.path.exists(bin_file):
            break
        points = np.fromfile(bin_file, dtype=np.float32).reshape(-1, 4)
        point_clouds.append(points[:, :3])

    L = min(len(point_clouds), len(gt_poses))
    return gt_poses[:L], point_clouds[:L]


def load_mulran_data(mulran_root: str, sequence: str, max_frames: int | None):
    import pandas as pd

    seq_dir = os.path.join(mulran_root, sequence.lower())
    pose_file = os.path.join(seq_dir, "global_pose.csv")
    if not os.path.exists(pose_file):
        raise FileNotFoundError(pose_file)

    df = pd.read_csv(pose_file, header=None)
    timestamps = df[0].values
    num_poses = len(df)
    poses = np.zeros((num_poses, 4, 4), dtype=np.float64)
    poses[:, 3, 3] = 1.0
    poses[:, 0, 0] = df[1]
    poses[:, 0, 1] = df[2]
    poses[:, 0, 2] = df[3]
    poses[:, 0, 3] = df[4]
    poses[:, 1, 0] = df[5]
    poses[:, 1, 1] = df[6]
    poses[:, 1, 2] = df[7]
    poses[:, 1, 3] = df[8]
    poses[:, 2, 0] = df[9]
    poses[:, 2, 1] = df[10]
    poses[:, 2, 2] = df[11]
    poses[:, 2, 3] = df[12]

    pc_dir = os.path.join(seq_dir, "downsampled_xyzi")
    if not os.path.exists(pc_dir):
        raise FileNotFoundError(pc_dir)

    pc_files = sorted(glob.glob(os.path.join(pc_dir, "*.npy")))
    if len(pc_files) == 0:
        raise FileNotFoundError(f"No npy files under {pc_dir}")

    pc_timestamps = np.array([int(os.path.basename(f)[:-4]) for f in pc_files])
    threshold_ns = 100 * 1e6

    matched_indices = []
    valid_mask = []
    for pc_ts in pc_timestamps:
        diffs = np.abs(timestamps - pc_ts)
        min_diff_idx = int(np.argmin(diffs))
        min_diff = diffs[min_diff_idx]
        if min_diff <= threshold_ns:
            matched_indices.append(min_diff_idx)
            valid_mask.append(True)
        else:
            matched_indices.append(-1)
            valid_mask.append(False)

    matched_indices = np.asarray(matched_indices)
    valid_mask = np.asarray(valid_mask, dtype=bool)
    valid_pc_indices = np.where(valid_mask)[0]
    valid_pose_indices = matched_indices[valid_mask]

    if max_frames:
        valid_pc_indices = valid_pc_indices[:max_frames]
        valid_pose_indices = valid_pose_indices[:max_frames]

    gt_poses = poses[valid_pose_indices]
    point_clouds = []
    for idx in valid_pc_indices:
        points = np.load(pc_files[int(idx)])
        point_clouds.append(points[:, :3])

    return gt_poses, point_clouds


def run_one_model_on_dataset(
    dataset_name: str,
    gt_poses: np.ndarray,
    point_clouds: list[np.ndarray],
    model_path: str,
    keyframe_interval: int,
    min_loop_interval: int,
    top_k: int,
    min_confidence: float,
    max_candidates: int,
    enable_pose_graph: bool,
):
    from enhanced_kiss_icp.slam_system.enhanced_slam import EnhancedKissICP

    config = {
        "enable_loop_closure": True,
        "enable_pose_graph": enable_pose_graph,
        "keyframe_interval": keyframe_interval,
        "odometry": {
            "max_range": 100.0,
            "min_range": 5.0,
            "deskew": False,
            "voxel_size": 1.0,
        },
        "loop_closure": {
            "model_path": model_path,
            "min_loop_interval": min_loop_interval,
            "max_translation_m": 150.0,
            "top_k": top_k,
            "min_confidence": float(min_confidence),
            "max_candidates": int(max_candidates),
        },
    }

    slam = EnhancedKissICP(config)
    start = time.time()
    for pts in point_clouds:
        slam.process_frame(pts)
    elapsed = time.time() - start

    trajectory = slam.get_trajectory()
    stats = slam.get_stats()

    L = min(len(gt_poses), len(trajectory))
    gt_positions = gt_poses[:L, :3, 3]
    est_positions = trajectory[:L, :3, 3]
    ate = float(np.mean(np.linalg.norm(gt_positions - est_positions, axis=1)))

    return {
        "dataset": dataset_name,
        "model_path": model_path,
        "ate": ate,
        "loops_detected": int(stats.get("loops_detected", 0)),
        "loops_verified": int(stats.get("loops_verified", 0)),
        "optimizations": int(stats.get("optimizations", 0)),
        "processing_time_sec": float(elapsed),
        "num_frames": int(L),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max_frames", type=int, default=500, help="<=0 means all frames")

    parser.add_argument("--kitti_seq", type=str, default="00")
    parser.add_argument("--kitti_root", type=str, default="/mnt/e/keyan_project/datasets/Kitti")

    parser.add_argument("--kitti360_seq", type=str, default="2013_05_28_drive_0000_sync")
    parser.add_argument("--kitti360_root", type=str, default="/mnt/e/keyan_project/datasets/KITTI-360")

    parser.add_argument("--mulran_seq", type=str, default="kaist01")
    parser.add_argument("--mulran_root", type=str, default="/mnt/e/keyan_project/datasets/MulRan")

    parser.add_argument("--kitti_baseline_model", type=str, default="/mnt/e/keyan_project/LCR-Net-main/LCR-Net-main/weights/best-model-mixed.tar")
    parser.add_argument("--kitti_ours_model", type=str, default="/mnt/e/keyan_project/LCR-Net-main/outputs/freq_fusion_doc1_config_20260216_131352/best_model.pth")

    parser.add_argument("--kitti360_baseline_model", type=str, default="/mnt/e/keyan_project/LCR-Net-main/outputs/baseline_kitti360_20260220_094947/best_model.pth")
    parser.add_argument("--kitti360_ours_model", type=str, default="/mnt/e/keyan_project/LCR-Net-main/outputs/freq_fusion_kitti360_20260220_210805/best_model.pth")

    parser.add_argument("--mulran_baseline_model", type=str, default="/mnt/e/keyan_project/LCR-Net-main/outputs/baseline_mulran_fast_20260222_095044/best_model.pth")
    parser.add_argument("--mulran_ours_model", type=str, default="/mnt/e/keyan_project/LCR-Net-main/outputs/freq_fusion_mulran_fast_20260222_165605/best_model.pth")

    parser.add_argument("--output_json", type=str, default="/mnt/e/keyan_project/LCR-Net-main/paper_figures_data/slam_compare_baseline_vs_ours_3datasets.json")
    parser.add_argument("--save_ply", action="store_true")
    parser.add_argument("--ply_dir", type=str, default="/mnt/e/keyan_project/LCR-Net-main/paper_figures_data/slam_compare_ply")

    parser.add_argument("--keyframe_interval", type=int, default=20)
    parser.add_argument("--min_loop_interval", type=int, default=20)
    parser.add_argument("--top_k", type=int, default=5)
    parser.add_argument("--min_confidence", type=float, default=0.15)
    parser.add_argument("--max_candidates", type=int, default=3)
    parser.add_argument("--enable_pose_graph", action="store_true", help="Enable pose graph optimization (slower).")

    args = parser.parse_args()
    _setup_import_paths()

    max_frames = None if args.max_frames <= 0 else args.max_frames

    datasets = [
        ("kitti", args.kitti_root, {"sequence": args.kitti_seq}, args.kitti_baseline_model, args.kitti_ours_model),
        ("kitti360", args.kitti360_root, {"sequence": args.kitti360_seq}, args.kitti360_baseline_model, args.kitti360_ours_model),
        ("mulran", args.mulran_root, {"sequence": args.mulran_seq}, args.mulran_baseline_model, args.mulran_ours_model),
    ]

    results = {"timestamp": time.strftime("%Y-%m-%d %H:%M:%S"), "max_frames": args.max_frames, "experiments": []}

    for dataset_name, root, subkwargs, baseline_model, ours_model in datasets:
        print("=" * 80)
        print(f"Dataset: {dataset_name}")
        print("=" * 80)

        if dataset_name == "kitti":
            gt_poses, pcs = load_kitti_data(root, subkwargs["sequence"], max_frames)
        elif dataset_name == "kitti360":
            gt_poses, pcs = load_kitti360_data(root, subkwargs["sequence"], max_frames)
        elif dataset_name == "mulran":
            gt_poses, pcs = load_mulran_data(root, subkwargs["sequence"], max_frames)
        else:
            raise ValueError(dataset_name)

        # Baseline
        print(f"\n[Baseline] {baseline_model}")
        r0 = run_one_model_on_dataset(
            dataset_name=dataset_name,
            gt_poses=gt_poses,
            point_clouds=pcs,
            model_path=baseline_model,
            keyframe_interval=args.keyframe_interval,
            min_loop_interval=args.min_loop_interval,
            top_k=args.top_k,
            min_confidence=args.min_confidence,
            max_candidates=args.max_candidates,
            enable_pose_graph=args.enable_pose_graph,
        )
        results["experiments"].append({"method": "baseline", **r0})

        if args.save_ply:
            from enhanced_kiss_icp.slam_system.enhanced_slam import EnhancedKissICP  # noqa
            # To avoid double-running slam here, we skip PLY export in this wrapper.
            # If you need PLY, rerun with enable_pose_graph or modify script to cache the slam object.
            print("save_ply is enabled, but this wrapper does not cache slam for export; rerun with cached version if needed.")

        # Ours
        print(f"\n[Ours] {ours_model}")
        r1 = run_one_model_on_dataset(
            dataset_name=dataset_name,
            gt_poses=gt_poses,
            point_clouds=pcs,
            model_path=ours_model,
            keyframe_interval=args.keyframe_interval,
            min_loop_interval=args.min_loop_interval,
            top_k=args.top_k,
            min_confidence=args.min_confidence,
            max_candidates=args.max_candidates,
            enable_pose_graph=args.enable_pose_graph,
        )
        results["experiments"].append({"method": "ours_freq_fusion", **r1})

    os.makedirs(os.path.dirname(args.output_json), exist_ok=True)
    with open(args.output_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print("\n✓ Done.")
    print(f"Saved: {args.output_json}")


if __name__ == "__main__":
    main()

