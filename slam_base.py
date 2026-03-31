#!/usr/bin/env python3
"""slam_base.py -- SLAM集成基类(方案B): ICP回环约束+scipy位姿图优化"""
import os, json, glob
import numpy as np
from tqdm import tqdm
from scipy.spatial.transform import Rotation
from slam_base_core import (
    icp_registration, pose_graph_optimize,
    compute_ate, eval_loop_detection
)

DATA_ROOT   = "/root/autodl-tmp/datasets"
OUTPUT_ROOT = "/root/autodl-tmp/outputs/slam_exp2"


def load_pc(path, max_pts=30000):
    if path.endswith(".npy"):
        raw = np.load(path)
        pts = raw.reshape(-1, 4)[:, :3]
    else:
        pts = np.fromfile(path, dtype=np.float32).reshape(-1, 4)[:, :3]
    if pts.shape[0] > max_pts:
        pts = pts[np.random.choice(pts.shape[0], max_pts, replace=False)]
    return pts.astype(np.float32)


def load_kitti(seq_id=6):
    seq = f"{seq_id:02d}"
    pf  = os.path.join(DATA_ROOT, "Kitti", "poses", f"{seq}.txt")
    poses = []
    if os.path.exists(pf):
        for line in open(pf):
            T = np.eye(4)
            T[:3, :] = np.array(list(map(float, line.split()))).reshape(3, 4)
            poses.append(T)
    pcs = sorted(glob.glob(os.path.join(
        DATA_ROOT, "Kitti", "downsampled_xyzi", seq, "*.npy")))
    if not pcs:
        pcs = sorted(glob.glob(os.path.join(
            DATA_ROOT, "Kitti", "sequences", seq, "velodyne", "*.bin")))
    return poses, pcs


def load_kitti360(seq_str="0002"):
    pf = os.path.join(DATA_ROOT, "Kitti360", "data_poses",
                      f"2013_05_28_drive_{seq_str}_sync",
                      "cam0_to_world.txt")
    poses = []
    if os.path.exists(pf):
        for line in open(pf):
            v = list(map(float, line.split()))
            poses.append(np.array(v[1:]).reshape(4, 4))
    pcs = sorted(glob.glob(os.path.join(
        DATA_ROOT, "Kitti360", "downsampled_xyzi", seq_str, "*.npy")))
    return poses, pcs


def load_mulran(seq_name="kaist01"):
    pose_f = os.path.join(DATA_ROOT, "MulRan", seq_name, "global_pose.csv")
    npy_d  = os.path.join(DATA_ROOT, "MulRan", seq_name, "downsampled_xyzi")
    bin_ds = [os.path.join(DATA_ROOT, "MulRan", seq_name, s)
              for s in ["sensor_data/Ouster", "Ouster"]]
    bin_d  = next((p for p in bin_ds if os.path.exists(p)), None)
    pose_dict = {}
    if os.path.exists(pose_f):
        for row in open(pose_f):
            v = list(map(float, row.strip().split(',')))
            if len(v) < 13:
                continue
            T = np.eye(4)
            T[:3, :] = np.array(v[1:13]).reshape(3, 4)
            pose_dict[int(v[0])] = T
    pcs_all = sorted(glob.glob(os.path.join(npy_d, "*.npy")),
                     key=lambda x: int(os.path.splitext(
                         os.path.basename(x))[0]))
    if not pcs_all and bin_d:
        pcs_all = sorted(glob.glob(os.path.join(bin_d, "*.bin")),
                         key=lambda x: int(os.path.splitext(
                             os.path.basename(x))[0]))
    if not pose_dict:
        return [], pcs_all
    pose_ts = np.array(sorted(pose_dict.keys()))
    poses, pcs = [], []
    for p in pcs_all:
        ts  = int(os.path.splitext(os.path.basename(p))[0])
        idx = int(np.argmin(np.abs(pose_ts - ts)))
        if abs(int(pose_ts[idx]) - ts) < 100_000_000:
            poses.append(pose_dict[pose_ts[idx]])
            pcs.append(p)
    print(f"  [MulRan] aligned {len(poses)}/{len(pcs_all)}")
    return poses, pcs


class KissICPFrontend:
    def __init__(self, voxel_size=0.5):
        self.available = False
        self.kiss = None
        try:
            from kiss_icp.kiss_icp import KissICP
            try:
                from kiss_icp.config.config import (
                    DataConfig, MappingConfig,
                    RegistrationConfig, AdaptiveThresholdConfig)
                from kiss_icp.config.parser import KISSConfig
                cfg = KISSConfig(
                    data=DataConfig(
                        max_range=100.0, min_range=1.0, deskew=False),
                    mapping=MappingConfig(voxel_size=voxel_size),
                    registration=RegistrationConfig(),
                    adaptive_threshold=AdaptiveThresholdConfig())
            except Exception:
                from kiss_icp.config import load_config
                import inspect
                p = inspect.signature(load_config).parameters
                cfg = (load_config(max_range=100.0)
                       if 'max_range' in p else load_config(None))
                try:
                    cfg = cfg.model_copy(update={
                        'mapping': cfg.mapping.model_copy(
                            update={'voxel_size': voxel_size})})
                except Exception:
                    cfg.mapping.voxel_size = voxel_size
            self.kiss = KissICP(cfg)
            self.available = True
            print(f"  [KISS-ICP] ready (voxel={voxel_size})")
        except Exception as e:
            print(f"  [WARN] KISS-ICP unavailable: {e}")

    def register(self, pts):
        if not self.available:
            return None
        try:
            ts = np.linspace(0.0, 0.1, len(pts), dtype=np.float64)
            self.kiss.register_frame(pts.astype(np.float64), ts)
            return self.kiss.last_pose.copy()
        except Exception as e:
            print(f"  [WARN] {e}")
            self.available = False
            return None


def save_trajectory_kitti(poses, path):
    with open(path, 'w') as f:
        for p in poses:
            f.write(' '.join(
                f'{v:.6f}' for v in p[:3, :].flatten()) + '\n')


def save_trajectory_tum(poses, path):
    with open(path, 'w') as f:
        for i, p in enumerate(poses):
            t = p[:3, 3]
            q = Rotation.from_matrix(p[:3, :3]).as_quat()
            f.write(f"{i} {t[0]:.6f} {t[1]:.6f} {t[2]:.6f} "
                    f"{q[0]:.6f} {q[1]:.6f} {q[2]:.6f} {q[3]:.6f}\n")


def save_point_cloud_pcd(points, path):
    N = len(points)
    with open(path, 'w') as f:
        f.write(
            f"# .PCD v0.7\nVERSION 0.7\nFIELDS x y z\n"
            f"SIZE 4 4 4\nTYPE F F F\nCOUNT 1 1 1\n"
            f"WIDTH {N}\nHEIGHT 1\n"
            f"VIEWPOINT 0 0 0 1 0 0 0\nPOINTS {N}\nDATA ascii\n")
        for pt in points:
            f.write(f"{pt[0]:.4f} {pt[1]:.4f} {pt[2]:.4f}\n")


def save_posegraph_json(keyframe_ids, poses, loop_edges, path):
    nodes = [
        {"id": int(k),
         "xyz": poses[k][:3, 3].tolist(),
         "quat": Rotation.from_matrix(
             poses[k][:3, :3]).as_quat().tolist()}
        for k in keyframe_ids if k < len(poses)]
    edges = [{"i": int(i), "j": int(j), "T": T.tolist()}
             for i, j, T, _ in loop_edges]
    with open(path, 'w') as f:
        json.dump({"keyframes": nodes, "loop_edges": edges}, f, indent=2)


# SLAMRunner 主类 -- 延迟导入避免循环依赖
from slam_runner import SLAMRunner
