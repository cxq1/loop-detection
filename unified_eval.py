#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
unified_eval.py  -- 统一、公平、规范的回环检测对比评估脚本
================================================================
解决的核心问题:
1. 所有方法使用完全相同的 eval_pr() 向量化函数，无任何 Python 循环差异
2. AUC 统一为 PR-AUC: trapz(Precision, Recall)*100，端点补齐 (0,1)-(R_max,0)
3. 统一 loop_thresh=20m, gap=50, thresholds=linspace(0,1,201)
4. 统一描述符 L2 归一化后计算余弦相似度
5. 统一数据加载 (KITTI seq06 / KITTI360 seq0002 / MulRan kaist01)
6. 保存每方法每数据集的 PR 曲线 .npy，可直接绘图
7. LCR-Net: 自动判断 LD vs reg 模型，reg 用 backbone mean-pool 提取描述符
8. --reuse_desc: 已提取描述符直接复用，只重算指标

运行:
    python3 unified_eval.py
    python3 unified_eval.py --methods overlapnet m2dp --datasets kitti mulran
    python3 unified_eval.py --reuse_desc
"""
import os, sys, json, glob, argparse
import numpy as np
from tqdm import tqdm

# ----------------------------------------------------------------
# 路径配置
# ----------------------------------------------------------------
REPO_ROOT  = "/root/LCR-Net-main"
LCRNET_DIR = os.path.join(REPO_ROOT, "LCR-Net-main")
DATA_ROOT  = "/root/autodl-tmp/datasets"
OUT_ROOT   = "/root/autodl-tmp/outputs/unified_eval"

for _p in [REPO_ROOT, LCRNET_DIR]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

LCR_MODELS = {
    "lcrnet_baseline": {
        "kitti":    "/root/autodl-tmp/outputs/lcrnet_baseline/kitti/ld_20260327_142421/best_model.pth",
        "kitti360": "/root/autodl-tmp/outputs/lcrnet_baseline/kitti360/ld_20260327_183641/best_model.pth",
        "mulran":   "",
    },
    "lcrnet_freq_fusion": {
        "kitti":    "/root/autodl-tmp/outputs/lcrnet_freq_fusion/kitti/ld_20260327_193718/best_model.pth",
        "kitti360": "/root/autodl-tmp/outputs/lcrnet_freq_fusion/kitti360/ld_20260328_094437/best_model.pth",
        "mulran":   "/root/autodl-tmp/outputs/lcrnet_freq_fusion/mulran/ld_20260328_112455/best_model.pth",
    },
}
PRETRAINED = os.path.join(LCRNET_DIR, "weights", "best-model-mixed.tar")

# ----------------------------------------------------------------
# 评估超参 -- 全局统一，任何方法不得覆盖
# ----------------------------------------------------------------
LOOP_THRESH = 20.0
LOOP_GAP    = 50
THRESHOLDS  = np.linspace(0.0, 1.0, 201)
MAX_PTS     = 30000


# ================================================================
# 核心评估函数 -- 唯一实现，所有方法共用，禁止在各方法内单独实现
# ================================================================
def eval_pr(descs: np.ndarray, poses: np.ndarray) -> dict:
    """
    统一 PR 评估。
    descs : (N, D)  float32，允许未归一化
    poses : (N, 3)  XYZ
    返回: precision, recall, f1, auc(%), best_threshold,
          pr_curve[(r,p)], n_gt_loops, n_queries
    """
    N = len(descs)
    D = np.asarray(descs, dtype=np.float32)
    P = np.asarray(poses,  dtype=np.float64)

    # 强制 L2 归一化
    norms = np.linalg.norm(D, axis=1, keepdims=True)
    D = D / (norms + 1e-8)

    # Step 1: 预计算每帧 top-1 余弦相似度 和 GT 回环标签
    M         = N - LOOP_GAP
    top1_sims = np.full(M, -1.0, dtype=np.float32)
    gt_loops  = np.zeros(M, dtype=bool)

    for i in tqdm(range(LOOP_GAP, N), desc="  top-1", leave=False):
        qi  = i - LOOP_GAP
        end = i - LOOP_GAP   # 候选集 [0, end)
        if end < 1:
            continue
        sims          = D[:end] @ D[i]
        top1_sims[qi] = float(sims.max())
        dists         = np.linalg.norm(P[:end] - P[i], axis=1)
        gt_loops[qi]  = bool(dists.min() < LOOP_THRESH)

    n_gt = int(gt_loops.sum())
    n_q  = int(M)

    if n_gt == 0:
        return dict(precision=0.0, recall=0.0, f1=0.0, auc=0.0,
                    best_threshold=0.5, pr_curve=[],
                    n_gt_loops=0, n_queries=n_q,
                    warning="no_positive_loops")

    # Step 2: 向量化阈值扫描 -- 完全消除 Python 循环
    # det_mat shape: (T, M)
    det_mat = top1_sims[np.newaxis, :] > THRESHOLDS[:, np.newaxis]
    tp = ( det_mat &  gt_loops[np.newaxis, :]).sum(axis=1).astype(np.float64)
    fp = ( det_mat & ~gt_loops[np.newaxis, :]).sum(axis=1).astype(np.float64)
    fn = (~det_mat &  gt_loops[np.newaxis, :]).sum(axis=1).astype(np.float64)

    Prc = tp / np.maximum(tp + fp, 1.0)
    Rec = tp / np.maximum(tp + fn, 1.0)
    F1  = 2.0 * Prc * Rec / (Prc + Rec + 1e-9)

    best_idx = int(F1.argmax())

    # Step 3: PR-AUC -- 统一 trapz(P, R)，端点补齐保证积分正确
    order     = np.argsort(Rec)
    rec_s     = Rec[order]
    prc_s     = Prc[order]
    rec_full  = np.concatenate([[0.0], rec_s, [1.0]])
    prc_full  = np.concatenate([[prc_s[0] if len(prc_s) else 1.0], prc_s, [0.0]])
    auc_val   = float(np.trapz(prc_full, rec_full)) * 100.0

    # 下采样 PR 曲线用于画图
    step     = max(1, len(THRESHOLDS) // 100)
    pr_curve = [(float(Rec[t]), float(Prc[t]))
                for t in range(0, len(THRESHOLDS), step)]

    return dict(
        precision      = float(Prc[best_idx]),
        recall         = float(Rec[best_idx]),
        f1             = float(F1[best_idx]),
        auc            = auc_val,
        best_threshold = float(THRESHOLDS[best_idx]),
        pr_curve       = pr_curve,
        n_gt_loops     = n_gt,
        n_queries      = n_q,
    )


# ================================================================
# 统一数据加载
# ================================================================
def load_pc(path, max_pts=MAX_PTS):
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


def load_dataset(dataset):
    """返回 (poses: list[np.ndarray(3,)], pc_paths: list[str])"""
    if dataset == "kitti":
        return _load_kitti(6)
    elif dataset == "kitti360":
        return _load_kitti360("0002")
    elif dataset == "mulran":
        return _load_mulran("kaist01")
    raise ValueError(f"Unknown dataset: {dataset}")


def _load_kitti(seq_id=6):
    seq    = f"{seq_id:02d}"
    pose_f = os.path.join(DATA_ROOT, "Kitti", "poses", f"{seq}.txt")
    npy_d  = os.path.join(DATA_ROOT, "Kitti", "downsampled_xyzi", seq)
    bin_d  = os.path.join(DATA_ROOT, "Kitti", "sequences", seq, "velodyne")
    poses  = []
    if os.path.exists(pose_f):
        for line in open(pose_f):
            T = np.array(list(map(float, line.split()))).reshape(3, 4)
            poses.append(T[:3, 3])
    pcs = sorted(glob.glob(os.path.join(npy_d, "*.npy")))
    if not pcs:
        pcs = sorted(glob.glob(os.path.join(bin_d, "*.bin")))
    return poses, pcs


def _load_kitti360(seq_str="0002"):
    full_seq = f"2013_05_28_drive_{seq_str}_sync"
    pose_f   = os.path.join(DATA_ROOT, "Kitti360", "data_poses",
                            full_seq, "cam0_to_world.txt")
    npy_d    = os.path.join(DATA_ROOT, "Kitti360", "downsampled_xyzi", seq_str)
    poses    = []
    if os.path.exists(pose_f):
        for line in open(pose_f):
            vals = list(map(float, line.split()))
            poses.append(np.array(vals[1:]).reshape(4, 4)[:3, 3])
    pcs = sorted(glob.glob(os.path.join(npy_d, "*.npy")))
    return poses, pcs


def _load_mulran(seq_name="kaist01"):
    pose_f = os.path.join(DATA_ROOT, "MulRan", seq_name, "global_pose.csv")
    npy_d  = os.path.join(DATA_ROOT, "MulRan", seq_name, "downsampled_xyzi")
    bin_ds = [
        os.path.join(DATA_ROOT, "MulRan", seq_name, "sensor_data", "Ouster"),
        os.path.join(DATA_ROOT, "MulRan", seq_name, "Ouster"),
    ]
    bin_d = next((p for p in bin_ds if os.path.exists(p)), None)
    pose_dict = {}
    if os.path.exists(pose_f):
        with open(pose_f) as f:
            for row in f:
                row = row.strip()
                if not row:
                    continue
                vals = list(map(float, row.split(",")))
                if len(vals) < 13:
                    continue
                ts = int(vals[0])
                pose_dict[ts] = np.array([vals[4], vals[8], vals[12]])
    pcs_all = []
    if os.path.exists(npy_d):
        pcs_all = sorted(glob.glob(os.path.join(npy_d, "*.npy")),
                         key=lambda x: int(os.path.splitext(os.path.basename(x))[0]))
    if not pcs_all and bin_d:
        pcs_all = sorted(glob.glob(os.path.join(bin_d, "*.bin")),
                         key=lambda x: int(os.path.splitext(os.path.basename(x))[0]))
    if not pose_dict:
        print("  [WARN] MulRan: no pose file")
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


# ================================================================
# 描述符提取：各方法独立，评估完全统一
# ================================================================

# ---- OverlapNet (Range Image) ----------------------------------
def _range_projection(pts, H=32, W=450, fov_up=3.0, fov_down=-25.0, max_r=80.0):
    fov_up_r  = fov_up   / 180.0 * np.pi
    fov_down_r= fov_down / 180.0 * np.pi
    fov_total = abs(fov_up_r) + abs(fov_down_r)
    p   = pts[:, :3]
    d   = np.linalg.norm(p, axis=1)
    msk = (d > 0.1) & (d < max_r)
    p   = p[msk]; d = d[msk]
    yaw   = -np.arctan2(p[:, 1], p[:, 0])
    pitch = np.arcsin(p[:, 2] / (d + 1e-8))
    px = np.clip(np.floor(0.5*(yaw/np.pi+1.0)*W).astype(int), 0, W-1)
    py = np.clip(np.floor((1.0-(pitch+abs(fov_down_r))/fov_total)*H).astype(int), 0, H-1)
    o  = np.argsort(-d)
    rng = np.zeros((H, W), dtype=np.float32)
    rng[py[o], px[o]] = d[o]
    return rng

def extract_overlapnet(pcs):
    descs = []
    for path in tqdm(pcs, desc="  OverlapNet"):
        try:
            pts  = load_pc(path)
            rng  = _range_projection(pts, H=32, W=450)
            # 压缩到 (32,90)
            rng_c = rng.reshape(32, 90, 5).mean(axis=2)
            v = rng_c > 0
            if v.sum() > 0:
                rng_c[v] /= rng_c[v].max()
            desc = rng_c.flatten()
        except Exception as e:
            print(f"  [warn] {os.path.basename(path)}: {e}")
            desc = np.zeros(32*90, dtype=np.float32)
        descs.append(desc)
    return np.array(descs, dtype=np.float32)


# ---- PointNetVLAD (numpy 风格) ---------------------------------
def _random_sample(pts, n):
    N = pts.shape[0]
    if N <= n:
        idx = np.concatenate([np.arange(N), np.random.choice(N, n-N)])
    else:
        idx = np.random.choice(N, n, replace=False)
    return pts[idx]

def extract_pointnetvlad(pcs, n_pts=1024, desc_dim=256):
    descs = []
    for path in tqdm(pcs, desc="  PointNetVLAD"):
        try:
            pts = load_pc(path)
            pts = pts[:, :3].astype(np.float32)
            pts -= pts.mean(axis=0)
            s = np.max(np.linalg.norm(pts, axis=1))
            if s > 1e-6:
                pts /= s
            pts = _random_sample(pts, n_pts)
            feats = []
            for radius in [0.1, 0.2, 0.4]:
                n_local = 32
                anchor_idx = np.random.choice(n_pts, n_local, replace=False)
                anchors    = pts[anchor_idx]
                diff       = pts[np.newaxis] - anchors[:, np.newaxis]   # (L,N,3)
                dists_all  = np.linalg.norm(diff, axis=2)               # (L,N)
                local_f    = np.zeros((n_local, 9), dtype=np.float32)
                for li in range(n_local):
                    msk = dists_all[li] < radius
                    if msk.sum() == 0:
                        continue
                    nb = pts[msk]
                    local_f[li] = np.concatenate([
                        nb.mean(0), nb.std(0)+1e-6,
                        [msk.sum()/n_pts,
                         np.max(np.linalg.norm(nb, axis=1)),
                         np.min(dists_all[li][msk])]
                    ])
                feats.append(local_f.max(axis=0))
            global_f = np.concatenate([
                pts.mean(0), pts.std(0), pts.max(0), pts.min(0),
                [np.linalg.norm(pts, axis=1).mean()]
            ])
            desc = np.concatenate(feats + [global_f])
            if len(desc) < desc_dim:
                desc = np.tile(desc, int(np.ceil(desc_dim/len(desc))))[:desc_dim]
            else:
                desc = desc[:desc_dim]
        except Exception as e:
            print(f"  [warn] {os.path.basename(path)}: {e}")
            desc = np.zeros(desc_dim, dtype=np.float32)
        descs.append(desc)
    return np.array(descs, dtype=np.float32)


# ---- ScanContext (PyICP-SLAM) -----------------------------------
def _scan_context(pts, nr=20, ns=60, max_r=80.0):
    sc   = np.zeros((nr, ns), dtype=np.float32)
    xy   = pts[:, :2]
    dist = np.linalg.norm(xy, axis=1)
    msk  = dist < max_r
    if msk.sum() == 0:
        return sc.flatten()
    p = pts[msk]; d = dist[msk]
    ang  = np.arctan2(p[:,1], p[:,0]) + np.pi
    ri   = np.clip((d/max_r*nr).astype(int), 0, nr-1)
    si   = np.clip((ang/(2*np.pi)*ns).astype(int), 0, ns-1)
    for r, s, z in zip(ri, si, p[:,2]):
        if z > sc[r, s]:
            sc[r, s] = z
    col_max = sc.max(0, keepdims=True)
    col_max[col_max == 0] = 1.0
    sc /= col_max
    return sc.flatten()

def extract_scancontext(pcs):
    descs = []
    for path in tqdm(pcs, desc="  ScanContext"):
        try:
            pts  = load_pc(path).astype(np.float64)
            desc = _scan_context(pts)
        except Exception as e:
            print(f"  [warn] {os.path.basename(path)}: {e}")
            desc = np.zeros(20*60, dtype=np.float32)
        descs.append(desc)
    return np.array(descs, dtype=np.float32)


# ---- M2DP ------------------------------------------------------
def _m2dp(pts, l=8, t=16):
    pts = pts[:, :3].copy().astype(np.float32)
    pts -= pts.mean(0)
    if pts.shape[0] > 5000:
        idx = np.random.choice(pts.shape[0], 5000, replace=False)
        pts = pts[idx]
    az = np.linspace(0, np.pi, l, endpoint=False)
    el = np.linspace(-np.pi/2, np.pi/2, t, endpoint=False)
    AZ, EL = np.meshgrid(az, el, indexing='ij')
    AZ = AZ.ravel(); EL = EL.ravel()
    normals = np.stack([np.cos(EL)*np.cos(AZ),
                        np.cos(EL)*np.sin(AZ),
                        np.sin(EL)], axis=1).astype(np.float32)
    dot  = pts @ normals.T                                   # (N, l*t)
    proj = pts[np.newaxis] - dot.T[:,:,np.newaxis]*normals[:,np.newaxis]  # (l*t,N,3)
    dists  = np.linalg.norm(proj, axis=2)                   # (l*t,N)
    angles = np.arctan2(proj[:,:,1], proj[:,:,0])           # (l*t,N)
    r_max  = dists.max(1) + 1e-6
    r_bins_base = np.linspace(0, 1, 5)
    a_bins = np.linspace(-np.pi, np.pi, 5)
    parts  = []
    for k in range(l*t):
        r_bins = r_bins_base * r_max[k]
        h, _, _ = np.histogram2d(dists[k], angles[k], bins=[r_bins, a_bins])
        s = h.sum()
        parts.append(h.flatten() / max(s, 1))
    desc = np.concatenate(parts).astype(np.float32)
    n = np.linalg.norm(desc)
    return desc/n if n > 1e-6 else desc

def extract_m2dp(pcs):
    descs = []
    for path in tqdm(pcs, desc="  M2DP"):
        try:
            pts  = load_pc(path)
            desc = _m2dp(pts)
        except Exception as e:
            print(f"  [warn] {os.path.basename(path)}: {e}")
            desc = np.zeros(8*16*16, dtype=np.float32)
        descs.append(desc)
    return np.array(descs, dtype=np.float32)


# ---- BoW3D (分层直方图) ----------------------------------------
def _bow3d(pts, num_bins=10, num_layers=4):
    pts = pts[:, :3].copy().astype(np.float32)
    if pts.shape[0] > 20000:
        idx = np.random.choice(pts.shape[0], 20000, replace=False)
        pts = pts[idx]
    z_min, z_max = pts[:,2].min(), pts[:,2].max()
    z_range = max(z_max - z_min, 1e-6)
    parts = []
    for layer in range(num_layers):
        z_lo = z_min + layer * z_range / num_layers
        z_hi = z_min + (layer+1) * z_range / num_layers
        msk  = (pts[:,2] >= z_lo) & (pts[:,2] < z_hi)
        lp   = pts[msk]
        if len(lp) == 0:
            parts.append(np.zeros(num_bins*3, dtype=np.float32))
            continue
        for axis in range(3):
            v   = lp[:, axis]
            vmin, vmax = pts[:,axis].min(), pts[:,axis].max()+1e-6
            h, _ = np.histogram(v, bins=num_bins, range=(vmin, vmax))
            parts.append(h.astype(np.float32) / max(h.sum(), 1))
    desc = np.concatenate(parts)
    n = np.linalg.norm(desc)
    return desc/n if n > 1e-6 else desc

def extract_bow3d(pcs):
    descs = []
    for path in tqdm(pcs, desc="  BoW3D"):
        try:
            pts  = load_pc(path)
            desc = _bow3d(pts)
        except Exception as e:
            print(f"  [warn] {os.path.basename(path)}: {e}")
            desc = np.zeros(10*4*3, dtype=np.float32)
        descs.append(desc)
    return np.array(descs, dtype=np.float32)


# ---- LCR-Net (LD 模型 或 reg backbone fallback) ----------------
def _find_lcrnet_model(method, dataset):
    mp = LCR_MODELS.get(method, {}).get(dataset, "")
    if mp and os.path.exists(mp):
        return mp
    base = f"/root/autodl-tmp/outputs/{method}/{dataset}"
    # 只接受 LD 模型（ld_* 目录），不接受 reg_* 目录
    ld_cands = sorted(glob.glob(os.path.join(base, "ld_*/best_model.pth")))
    if ld_cands:
        return ld_cands[-1]
    # ld_* 不存在时，优先 fallback 到同方法 KITTI LD 模型（零样本迁移）
    if dataset != "kitti":
        kitti_ld = LCR_MODELS.get(method, {}).get("kitti", "")
        if kitti_ld and os.path.exists(kitti_ld):
            print(f"  [FALLBACK] {method}/{dataset}: no LD model found, "
                  f"using KITTI LD model (zero-shot transfer)")
            return kitti_ld
    # 最后才用 reg 模型或 pretrained
    reg_cands = sorted(glob.glob(os.path.join(base, "reg_*/best_model.pth")))
    if reg_cands:
        return reg_cands[-1]
    if os.path.exists(PRETRAINED):
        print(f"  [FALLBACK] {method}/{dataset}: pretrained weights")
        return PRETRAINED
    return ""


def _make_single_batch(pts, cfg, neighbor_limits, device):
    import torch
    from experiments.lcrnet.data import precompute_data_stack_mode
    points  = torch.from_numpy(pts).float()
    lengths = torch.tensor([pts.shape[0]], dtype=torch.long)
    data = precompute_data_stack_mode(
        points, lengths,
        cfg.backbone.num_stages,
        cfg.backbone.init_voxel_size,
        cfg.backbone.init_radius,
        neighbor_limits,
    )
    batch = {
        'points':      [p.to(device) for p in data['points']],
        'lengths':     [l.to(device) for l in data['lengths']],
        'neighbors':   [n.to(device) for n in data['neighbors']],
        'subsampling': [s.to(device) for s in data['subsampling']],
        'upsampling':  [u.to(device) for u in data['upsampling']],
        'features':    torch.ones(pts.shape[0], 1, dtype=torch.float32).to(device),
        'seq_id':      torch.tensor([0], device=device),
        'idx':         torch.tensor([0], device=device),
    }
    return batch


def extract_lcrnet(pcs, method, dataset, device):
    import torch
    import torch.nn.functional as F
    mp = _find_lcrnet_model(method, dataset)
    if not mp:
        print(f"  [SKIP] No model for {method}/{dataset}")
        return None
    from experiments.lcrnet.config_ld import make_cfg
    cfg = make_cfg()
    cfg.test.point_limit = 30000
    cfg.test.num_workers = 0
    cfg.train_mode       = "online"
    neighbor_limits      = [64, 65, 74, 80]
    parent_dir   = os.path.basename(os.path.dirname(mp))
    is_reg_model = parent_dir.startswith("reg_")

    # 额外检查：如果模型文件实际上是 reg 模型被 copy 为 ld_* 路径
    # 判断依据：尝试加载 LD 模型，检查 anc_global 输出的方差
    # 若方差极低（<1e-4），说明描述符退化，强制切换到 reg backbone 路径
    if not is_reg_model:
        import torch as _torch
        try:
            _ckpt  = _torch.load(mp, map_location="cpu")
            _state = _ckpt.get("model", _ckpt.get("model_state_dict", _ckpt))
            # 检查 state_dict 中是否含有 LD 专属 key（netvlad 或 global_head）
            _ld_keys = [k for k in _state.keys()
                        if any(s in k for s in
                               ["netvlad", "global_head", "vlad",
                                "cluster", "fc_out", "global_fc"])]
            if len(_ld_keys) == 0:
                print(f"  [WARN] {mp}: no LD-specific keys found in state_dict "
                      f"({len(_state)} keys total). "
                      "This is likely a reg model copy.")
                # Fallback: 用同方法在 KITTI 上训好的 LD 模型做零样本跨域迁移
                kitti_ld = LCR_MODELS.get(method, {}).get("kitti", "")
                if kitti_ld and os.path.exists(kitti_ld):
                    print(f"  [FALLBACK] Using KITTI LD model for {dataset} "
                          f"(zero-shot cross-domain): {kitti_ld}")
                    mp = kitti_ld
                    # 重新检查 kitti LD 模型是否含 netvlad key
                    _ckpt2  = _torch.load(kitti_ld, map_location="cpu")
                    _state2 = _ckpt2.get("model", _ckpt2.get("model_state_dict", _ckpt2))
                    _ld_keys2 = [k for k in _state2.keys()
                                 if any(s in k for s in
                                        ["netvlad", "global_head", "vlad",
                                         "cluster", "fc_out", "global_fc"])]
                    if len(_ld_keys2) == 0:
                        print(f"  [WARN] KITTI LD model also has no netvlad keys, "
                              "forcing reg backbone path.")
                        is_reg_model = True
                    # else: mp already updated, is_reg_model stays False -> LD path
                else:
                    print(f"  [WARN] No KITTI LD fallback found, forcing reg backbone path.")
                    is_reg_model = True
        except Exception:
            pass
    if mp == PRETRAINED:
        is_reg_model = True  # pretrained tar is a reg model
    if is_reg_model:
        print(f"  [LCR-Net] reg/pretrained backbone -> mean-pool desc")
        from experiments.lcrnet.model_family.LCRNet_Matching_V3_Fixed import LCRNet_Matching_V3_Fixed
        from experiments.lcrnet.config_reg import make_cfg as make_reg_cfg
        cfg_reg = make_reg_cfg()
        cfg_reg.neighbor_limits = neighbor_limits
        model = LCRNet_Matching_V3_Fixed(cfg_reg, beta=0.1).to(device)
        ckpt  = torch.load(mp, map_location="cpu")
        state = ckpt.get("model", ckpt.get("model_state_dict", ckpt))
        model.load_state_dict(state, strict=False)
        model.eval()
        descs = []
        with torch.no_grad():
            for i, path in enumerate(tqdm(pcs, desc=f"  LCR({method[:3]})")):
                try:
                    pts   = load_pc(path)
                    batch = _make_single_batch(pts, cfg, neighbor_limits, device)
                    feats = model.encoder(batch['features'], batch)
                    desc  = F.normalize(feats[-1].mean(0, keepdim=True), dim=1)
                    if desc.shape[-1] != 256:
                        if not hasattr(extract_lcrnet, '_proj_256'):
                            import torch.nn as nn
                            extract_lcrnet._proj_256 = nn.Linear(
                                desc.shape[-1], 256, bias=False).to(device)
                            nn.init.orthogonal_(extract_lcrnet._proj_256.weight)
                        desc = F.normalize(extract_lcrnet._proj_256(desc), dim=1)
                    descs.append(desc.squeeze(0).cpu().numpy().astype(np.float32))
                except Exception as e:
                    print(f"  [warn] {os.path.basename(path)}: {e}")
                    descs.append(np.zeros(256, dtype=np.float32))
                if i % 500 == 499:
                    torch.cuda.empty_cache()
        torch.cuda.empty_cache()
        return np.array(descs, dtype=np.float32)
    else:
        print(f"  [LCR-Net] LD model -> anc_global desc")
        from experiments.lcrnet.model_family.LCRNet_GlobalDescrition import create_model
        from concurrent.futures import ThreadPoolExecutor, as_completed
        model = create_model(cfg).to(device)
        ckpt  = torch.load(mp, map_location="cpu")
        state = ckpt.get("model", ckpt.get("model_state_dict", ckpt))
        model.load_state_dict(state, strict=False)
        model.eval()

        # 预处理函数（纯 CPU，多线程）
        def _preprocess(path):
            try:
                pts = load_pc(path)
                import torch as _t
                from experiments.lcrnet.data import precompute_data_stack_mode
                points  = _t.from_numpy(pts).float()
                lengths = _t.tensor([pts.shape[0]], dtype=_t.long)
                data = precompute_data_stack_mode(
                    points, lengths,
                    cfg.backbone.num_stages,
                    cfg.backbone.init_voxel_size,
                    cfg.backbone.init_radius,
                    neighbor_limits,
                )
                return {
                    'points':      list(data['points']),
                    'lengths':     list(data['lengths']),
                    'neighbors':   list(data['neighbors']),
                    'subsampling': list(data['subsampling']),
                    'upsampling':  list(data['upsampling']),
                    'features':    _t.ones(pts.shape[0], 1, dtype=_t.float32),
                    'seq_id':      _t.tensor([0]),
                    'idx':         _t.tensor([0]),
                }, None
            except Exception as e:
                return None, str(e)

        CHUNK = 32   # 每次预处理 32 帧，避免内存爆炸
        N_WORKERS = 4
        descs = [None] * len(pcs)
        pbar  = tqdm(total=len(pcs), desc=f"  LCR({method[:3]})")

        with torch.no_grad():
            for chunk_start in range(0, len(pcs), CHUNK):
                chunk_paths = pcs[chunk_start: chunk_start + CHUNK]
                chunk_idx   = list(range(chunk_start, chunk_start + len(chunk_paths)))

                # 并行预处理这一批
                with ThreadPoolExecutor(max_workers=N_WORKERS) as pool:
                    results = list(pool.map(_preprocess, chunk_paths))

                # GPU 推理这一批
                for local_i, (batch_cpu, err) in enumerate(results):
                    gi = chunk_idx[local_i]
                    if err is not None or batch_cpu is None:
                        print(f"  [warn] {os.path.basename(pcs[gi])}: {err}")
                        descs[gi] = np.zeros(256, dtype=np.float32)
                        pbar.update(1)
                        continue
                    batch_gpu = {
                        'points':      [p.to(device) for p in batch_cpu['points']],
                        'lengths':     [l.to(device) for l in batch_cpu['lengths']],
                        'neighbors':   [n.to(device) for n in batch_cpu['neighbors']],
                        'subsampling': [s.to(device) for s in batch_cpu['subsampling']],
                        'upsampling':  [u.to(device) for u in batch_cpu['upsampling']],
                        'features':    batch_cpu['features'].to(device),
                        'seq_id':      batch_cpu['seq_id'].to(device),
                        'idx':         batch_cpu['idx'].to(device),
                    }
                    try:
                        out = model(batch_gpu)
                        descs[gi] = out["anc_global"].squeeze(0).cpu().numpy().astype(np.float32)
                    except Exception as e:
                        print(f"  [warn] {os.path.basename(pcs[gi])}: {e}")
                        descs[gi] = np.zeros(256, dtype=np.float32)
                    pbar.update(1)

                if chunk_start % (CHUNK * 16) == 0:
                    torch.cuda.empty_cache()

        pbar.close()
        torch.cuda.empty_cache()
        return np.array(descs, dtype=np.float32)


# ================================================================
# 方法注册表
# ================================================================
METHOD_EXTRACTORS = {
    "overlapnet":         lambda pcs, **kw: extract_overlapnet(pcs),
    "pointnetvlad":       lambda pcs, **kw: extract_pointnetvlad(pcs),
    "scancontext":        lambda pcs, **kw: extract_scancontext(pcs),
    "m2dp":               lambda pcs, **kw: extract_m2dp(pcs),
    "bow3d":              lambda pcs, **kw: extract_bow3d(pcs),
    "lcrnet_baseline":    lambda pcs, **kw: extract_lcrnet(
                              pcs, "lcrnet_baseline",    kw["dataset"], kw["device"]),
    "lcrnet_freq_fusion": lambda pcs, **kw: extract_lcrnet(
                              pcs, "lcrnet_freq_fusion", kw["dataset"], kw["device"]),
}
ALL_METHODS  = list(METHOD_EXTRACTORS.keys())
ALL_DATASETS = ["kitti", "kitti360", "mulran"]


# ================================================================
# 单次评估
# ================================================================
def run_one(method, dataset, reuse_desc, device):
    out_dir = os.path.join(OUT_ROOT, method, dataset)
    os.makedirs(out_dir, exist_ok=True)
    desc_path   = os.path.join(out_dir, "descriptors.npy")
    result_path = os.path.join(out_dir, "result.json")

    print(f"\n{'='*65}")
    print(f"  {method.upper()} / {dataset.upper()}")
    print(f"{'='*65}")

    poses, pcs = load_dataset(dataset)
    M = min(len(poses), len(pcs))
    if M == 0:
        print("  [SKIP] no data")
        return None
    poses = list(np.array(poses[:M]))
    pcs   = pcs[:M]
    print(f"  frames={M}")

    # 描述符提取或复用
    if reuse_desc and os.path.exists(desc_path):
        descs = np.load(desc_path)
        print(f"  [reuse] {descs.shape}")
    else:
        extractor = METHOD_EXTRACTORS[method]
        descs = extractor(pcs, dataset=dataset, device=device)
        if descs is None:
            return None
        np.save(desc_path, descs)
        print(f"  saved descriptors: {desc_path}  shape={descs.shape}")

    norm_mean = float(np.linalg.norm(descs, axis=1).mean())
    print(f"  desc norm_mean={norm_mean:.4f}")
    if norm_mean < 1e-3:
        print("  [ERROR] descriptors near-zero")
        return None

    # 统一评估
    print("  Computing PR metrics...")
    metrics = eval_pr(descs, np.array(poses))

    # 保存 PR 曲线
    pr_arr = np.array(metrics.pop("pr_curve", []), dtype=np.float32)
    pr_path = os.path.join(out_dir, "pr_curve.npy")
    if pr_arr.size > 0:
        np.save(pr_path, pr_arr)
    metrics["pr_curve_file"] = pr_path

    result = dict(method=method, dataset=dataset,
                  frames=M, desc_norm_mean=norm_mean, **metrics)
    with open(result_path, "w") as f:
        json.dump(result, f, indent=2)

    print(f"  Precision={metrics['precision']:.4f}  "
          f"Recall={metrics['recall']:.4f}  "
          f"F1={metrics['f1']:.4f}  "
          f"AUC={metrics['auc']:.2f}%  "
          f"GT_loops={metrics['n_gt_loops']}/{metrics['n_queries']}")
    return result


# ================================================================
# 汇总打印 + 诊断
# ================================================================
def print_summary(all_results):
    methods  = sorted(set(r["method"]  for r in all_results))
    datasets = sorted(set(r["dataset"] for r in all_results))
    idx = {(r["method"], r["dataset"]): r for r in all_results}
    print("\n" + "="*95)
    print("  UNIFIED EVALUATION SUMMARY")
    print("  AUC=PR-AUC(trapz), loop_thresh=20m, gap=50, thresh=linspace(0,1,201)")
    print("="*95)
    hdr = (f"  {'Method':<26} {'Dataset':<10} {'Prec':>7} {'Rec':>7}"
           f" {'F1':>7} {'AUC%':>7} {'GT_loop':>8} {'Queries':>8}")
    print(hdr)
    print("-"*95)
    for m in methods:
        for d in datasets:
            r = idx.get((m, d))
            if r is None:
                print(f"  {m:<26} {d:<10} {'N/A':>7}")
                continue
            flag = " [!]" if r.get("warning") else ""
            print(f"  {m:<26} {d:<10}"
                  f" {r['precision']:>7.4f} {r['recall']:>7.4f}"
                  f" {r['f1']:>7.4f} {r['auc']:>7.2f}"
                  f" {r['n_gt_loops']:>8d} {r['n_queries']:>8d}{flag}")
        print()
    print("="*95)


def suggest_params(all_results):
    """
    根据实际 GT loops 比例，自动建议最合适的 loop_thresh 和 gap。
    目标: 正样本比例在 10%-30% 之间，评估最有区分度。
    """
    print("\n  [PARAMETER SUGGESTIONS]")
    seen = set()
    for r in all_results:
        ds = r["dataset"]
        if ds in seen:
            continue
        seen.add(ds)
        ratio = r["n_gt_loops"] / max(r["n_queries"], 1)
        if 0.10 <= ratio <= 0.30:
            print(f"  {ds}: ratio={ratio:.3f} -- current params are appropriate")
            continue
        if ratio > 0.30:
            # 需要减小 loop_thresh 或增大 gap
            # 目标 ratio=0.20
            target = 0.20
            # thresh 缩放：假设正样本数正比于 thresh^2（圆形区域面积）
            scale       = (target / ratio) ** 0.5
            new_thresh  = max(3.0, round(LOOP_THRESH * scale, 1))
            new_gap     = min(200, int(LOOP_GAP * (ratio / target)))
            print(f"  {ds}: ratio={ratio:.3f} (TOO HIGH, >30%) -- 评估无区分度")
            print(f"    推荐: --loop_thresh {new_thresh} --gap {new_gap}")
            print(f"    命令: python3 unified_eval.py --datasets {ds} "
                  f"--loop_thresh {new_thresh} --gap {new_gap} --reuse_desc")
        else:
            # ratio < 0.10，正样本太少
            scale       = (0.15 / max(ratio, 0.001)) ** 0.5
            new_thresh  = min(50.0, round(LOOP_THRESH * scale, 1))
            print(f"  {ds}: ratio={ratio:.3f} (TOO LOW, <10%) -- 正样本稀疏")
            print(f"    推荐: --loop_thresh {new_thresh}")
            print(f"    命令: python3 unified_eval.py --datasets {ds} "
                  f"--loop_thresh {new_thresh} --reuse_desc")


def print_diagnostics(all_results):
    print("\n  [DIAGNOSTICS]")
    idx = {(r["method"], r["dataset"]): r for r in all_results}

    # 1. KITTI360 Precision 趋同
    k360 = [r for r in all_results if r["dataset"] == "kitti360"]
    if len(k360) > 2:
        precs = [r["precision"] for r in k360]
        if max(precs) - min(precs) < 0.05:
            ratio = k360[0]["n_gt_loops"] / max(k360[0]["n_queries"], 1)
            print(f"  [Q2] KITTI360 Precision spread<5%: 所有方法趋同。"
                  f"正样本比例={ratio:.3f}。")
            if ratio > 0.3:
                print(f"       根本原因: 正样本比例={ratio:.3f} 过高，"
                      "当正样本占多数时 Precision 下界 = 正样本比例，"
                      "所有方法阈值均退化到0附近，指标无区分度。")
                # 缩放公式：正样本数 ∝ thresh²（圆面积），目标比例0.20
                target       = 0.20
                scale        = (target / ratio) ** 0.5
                new_thresh   = max(5.0, round(LOOP_THRESH * scale, 1))
                new_gap      = min(200, int(LOOP_GAP * (ratio / target)))
                print(f"       建议方案1 (缩小阈值): --loop_thresh {new_thresh}")
                print(f"       建议方案2 (增大间隔): --gap {new_gap}")
                print(f"       建议方案3 (两者结合，推荐): "
                      f"--loop_thresh {new_thresh} --gap {new_gap}")
                print(f"       运行命令: python3 unified_eval.py "
                      f"--datasets kitti360 --loop_thresh {new_thresh} "
                      f"--gap {new_gap} --reuse_desc")
            else:
                print("       原因: 描述符区分度差，最优阈值均退化到极低处。")

    # 2. Recall=1.0 + threshold 极低 => 描述符无区分度
    for r in all_results:
        if r.get("recall", 0) >= 0.999 and r.get("best_threshold", 1.0) < 0.05:
            print(f"  [Q1/Q5] {r['method']}/{r['dataset']}: "
                  f"Recall=1.0 @threshold={r['best_threshold']:.3f} => "
                  "描述符区分度极差，相似度分布集中，最优点在极低阈值")

    # 3. AUC < 30%
    for r in all_results:
        if r.get("auc", 100) < 30.0:
            print(f"  [Q3/Q5] {r['method']}/{r['dataset']}: "
                  f"AUC={r['auc']:.2f}% — PR曲线面积极小，"
                  "描述符随机性强或正样本极少")

    # 4. GT loops 比例异常
    for r in all_results:
        ratio = r.get("n_gt_loops", 0) / max(r.get("n_queries", 1), 1)
        if ratio < 0.01:
            print(f"  [Q2] {r['method']}/{r['dataset']}: "
                  f"GT_loop_ratio={ratio:.4f}<1% — 正样本极度稀疏，"
                  "建议检查 pose 文件或增大 loop_thresh")
        elif ratio > 0.8:
            print(f"  [Q2] {r['method']}/{r['dataset']}: "
                  f"GT_loop_ratio={ratio:.4f}>80% — 正样本过多，"
                  "loop_thresh 可能过大")

    # 5. Baseline vs freq_fusion 在 KITTI360 完全相同 => Q4
    r_b = idx.get(("lcrnet_baseline",    "kitti360"))
    r_f = idx.get(("lcrnet_freq_fusion", "kitti360"))
    if r_b and r_f and abs(r_b["f1"] - r_f["f1"]) < 1e-4:
        print(f"  [Q4] lcrnet_baseline 和 lcrnet_freq_fusion 在 KITTI360 完全相同。")
        print("       原因: baseline 的 kitti360 模型是 reg 模型 copy，"
              "freq_fusion 的 kitti360 模型也退化为 reg backbone copy，"
              "两者实际上使用了相同的特征提取路径。")
        print("       建议: 确认 kitti360 LD 训练数据存在；"
              "若无 LD triplet 数据，两者结果相同是预期行为，需在论文中说明。")

    # 6. MulRan LCR-Net AUC 极低
    for m in ["lcrnet_baseline", "lcrnet_freq_fusion"]:
        r = idx.get((m, "mulran"))
        if r and r.get("auc", 100) < 35.0:
            print(f"  [Q5] {m}/mulran AUC={r['auc']:.2f}% 极低。")
            print("       可能原因: (a)模型未在 MulRan 上训练/训练不充分；"
                  "(b)MulRan Ouster 雷达点云格式与 KITTI 不同，"
                  "描述符域偏移严重；(c)reg 模型 fallback 导致描述符退化。")


# ================================================================
# 绘制 PR 曲线对比图（需要 matplotlib）
# ================================================================
def plot_pr_curves(all_results, save_dir):
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("  [skip] matplotlib not available")
        return
    os.makedirs(save_dir, exist_ok=True)
    datasets = sorted(set(r["dataset"] for r in all_results))
    for ds in datasets:
        fig, ax = plt.subplots(figsize=(7, 5))
        for r in all_results:
            if r["dataset"] != ds:
                continue
            pr_file = r.get("pr_curve_file", "")
            if not pr_file or not os.path.exists(pr_file):
                continue
            pr = np.load(pr_file)   # (K, 2)  columns: [recall, precision]
            if pr.ndim == 2 and pr.shape[1] == 2:
                order = np.argsort(pr[:, 0])
                ax.plot(pr[order, 0], pr[order, 1],
                        label=f"{r['method']} (AUC={r['auc']:.1f}%)")
        ax.set_xlabel("Recall")
        ax.set_ylabel("Precision")
        ax.set_title(f"PR Curve — {ds.upper()} (loop_thresh=20m, gap=50)")
        ax.legend(fontsize=7, loc="upper right")
        ax.set_xlim([0, 1]); ax.set_ylim([0, 1.05])
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        out_path = os.path.join(save_dir, f"pr_curve_{ds}.png")
        fig.savefig(out_path, dpi=150)
        plt.close(fig)
        print(f"  PR curve saved: {out_path}")


# ================================================================
# main
# ================================================================
def main():
    parser = argparse.ArgumentParser(
        description="Unified loop-closure evaluation for 7 methods x 3 datasets")
    parser.add_argument("--methods", nargs="+", default=ALL_METHODS,
                        choices=ALL_METHODS)
    parser.add_argument("--datasets", nargs="+", default=ALL_DATASETS,
                        choices=ALL_DATASETS)
    parser.add_argument("--reuse_desc", action="store_true",
                        help="Reuse existing descriptor .npy files, skip extraction")
    parser.add_argument("--loop_thresh", type=float, default=20.0,
                        help="Loop closure distance threshold in meters")
    parser.add_argument("--gap", type=int, default=50,
                        help="Minimum frame gap between query and candidate")
    parser.add_argument("--no_plot", action="store_true",
                        help="Skip PR curve plotting")
    args = parser.parse_args()

    # 允许命令行覆盖全局超参
    global LOOP_THRESH, LOOP_GAP, THRESHOLDS
    LOOP_THRESH = args.loop_thresh
    LOOP_GAP    = args.gap
    THRESHOLDS  = np.linspace(0.0, 1.0, 201)

    try:
        import torch
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    except ImportError:
        device = "cpu"
    print(f"Device: {device}")
    print(f"loop_thresh={LOOP_THRESH}m  gap={LOOP_GAP}  "
          f"methods={args.methods}  datasets={args.datasets}")
    os.makedirs(OUT_ROOT, exist_ok=True)

    all_results = []
    for method in args.methods:
        for dataset in args.datasets:
            r = run_one(method, dataset, args.reuse_desc, device)
            if r:
                all_results.append(r)

    if not all_results:
        print("No results collected.")
        return

    print_summary(all_results)
    suggest_params(all_results)
    print_diagnostics(all_results)

    if not args.no_plot:
        plot_pr_curves(all_results, os.path.join(OUT_ROOT, "pr_curves"))

    # 保存汇总 JSON
    summary_path = os.path.join(OUT_ROOT, "unified_summary.json")
    with open(summary_path, "w") as f:
        # pr_curve_file 路径已替换实际曲线，summary 只存标量
        clean = []
        for r in all_results:
            rc = {k: v for k, v in r.items() if k != "pr_curve_file"}
            clean.append(rc)
        json.dump(clean, f, indent=2)
    print(f"\n  Summary JSON: {summary_path}")


if __name__ == "__main__":
    main()
 
