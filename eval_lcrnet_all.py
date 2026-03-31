#!/usr/bin/env python3
"""
eval_lcrnet_all.py  v4
直接读 .npy 点云 + pose，用 precompute_data_stack_mode 构造 KPConv batch，
正确提取 LCRNet 全局描述符，计算回环检测 Precision/Recall/F1/AUC。

修复 (v4):
- thresholds 统一为 linspace(0,1,201)，与 unified_eval.py 完全一致
- AUC 统一为 PR-AUC(trapz) 端点补齐，不再用旧版 pairs 排序方式

用法（云机）:
    python3 /root/LCR-Net-main/eval_lcrnet_all.py
"""
import os, sys, json, glob, argparse
import numpy as np
from tqdm import tqdm

REPO_ROOT  = "/root/LCR-Net-main"
LCRNET_DIR = os.path.join(REPO_ROOT, "LCR-Net-main")
for _p in [REPO_ROOT, LCRNET_DIR]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

DATA_ROOT   = "/root/autodl-tmp/datasets"
OUTPUT_ROOT = "/root/autodl-tmp/outputs"

MODEL_PATHS = {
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
PRETRAINED_FALLBACK = "/root/LCR-Net-main/LCR-Net-main/weights/best-model-mixed.tar"


def find_latest_model(method, dataset):
    base = os.path.join(OUTPUT_ROOT, method, dataset)
    for pat in ["ld_*/best_model.pth", "reg_*/best_model.pth"]:
        cands = sorted(glob.glob(os.path.join(base, pat)))
        if cands:
            return cands[-1]
    return ""


# ----------------------------------------------------------------
# 数据加载
# ----------------------------------------------------------------
def load_pcs_poses_kitti(seq_id=6):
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


def load_pcs_poses_kitti360(seq_str="0002"):
    full_seq = f"2013_05_28_drive_{seq_str}_sync"
    pose_f   = os.path.join(DATA_ROOT, "Kitti360", "data_poses",
                            full_seq, "cam0_to_world.txt")
    npy_d    = os.path.join(DATA_ROOT, "Kitti360", "downsampled_xyzi", seq_str)
    poses    = []
    if os.path.exists(pose_f):
        for line in open(pose_f):
            vals = list(map(float, line.split()))
            T    = np.array(vals[1:]).reshape(4, 4)
            poses.append(T[:3, 3])
    pcs = sorted(glob.glob(os.path.join(npy_d, "*.npy")))
    return poses, pcs


def load_pcs_poses_mulran(seq_name="kaist01"):
    pose_f = os.path.join(DATA_ROOT, "MulRan", seq_name, "global_pose.csv")
    npy_d  = os.path.join(DATA_ROOT, "MulRan", seq_name, "downsampled_xyzi")
    bin_ds = [
        os.path.join(DATA_ROOT, "MulRan", seq_name, "sensor_data", "Ouster"),
        os.path.join(DATA_ROOT, "MulRan", seq_name, "Ouster"),
    ]
    bin_d     = next((p for p in bin_ds if os.path.exists(p)), None)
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


def load_pc(path, point_limit=30000):
    if path.endswith(".npy"):
        pts = np.load(path)
        if pts.ndim == 1:
            pts = pts.reshape(-1, 4)
    else:
        pts = np.fromfile(path, dtype=np.float32).reshape(-1, 4)
    pts = pts[:, :3].astype(np.float32)
    if point_limit and pts.shape[0] > point_limit:
        idx = np.random.permutation(pts.shape[0])[:point_limit]
        pts = pts[idx]
    return pts


# ----------------------------------------------------------------
# KPConv batch 构建
# ----------------------------------------------------------------
def make_single_frame_batch(pts, cfg, neighbor_limits, device):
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
        "points":      [p.unsqueeze(0).to(device) if p.dim() == 1 else p.to(device)
                        for p in data["points"]],
        "lengths":     [l.to(device) for l in data["lengths"]],
        "neighbors":   [n.to(device) for n in data["neighbors"]],
        "subsampling": [s.to(device) for s in data["subsampling"]],
        "upsampling":  [u.to(device) for u in data["upsampling"]],
        "features":    torch.ones(pts.shape[0], 1, dtype=torch.float32).to(device),
        "seq_id":      torch.tensor([0], device=device),
        "idx":         torch.tensor([0], device=device),
    }
    return batch


# ----------------------------------------------------------------
# 描述符提取
# ----------------------------------------------------------------
def extract_descriptors(model_path, pcs, cfg, neighbor_limits, device,
                        is_reg_model=False):
    import torch
    import torch.nn.functional as F

    if is_reg_model:
        from experiments.lcrnet.model_family.LCRNet_Matching_V3_Fixed import LCRNet_Matching_V3_Fixed
        from experiments.lcrnet.config_reg import make_cfg as make_reg_cfg
        cfg_reg = make_reg_cfg()
        cfg_reg.neighbor_limits = neighbor_limits
        model = LCRNet_Matching_V3_Fixed(cfg_reg, beta=0.1).to(device)
        ckpt  = torch.load(model_path, map_location="cpu")
        state = ckpt.get("model", ckpt.get("model_state_dict", ckpt))
        model.load_state_dict(state, strict=False)
        model.eval()
        print(f"  [reg backbone] {os.path.basename(os.path.dirname(model_path))}")
        descs = []
        with torch.no_grad():
            for path in tqdm(pcs, desc="ExtractDesc(reg)"):
                try:
                    pts   = load_pc(path, cfg.test.point_limit or 30000)
                    batch = make_single_frame_batch(pts, cfg, neighbor_limits, device)
                    fl    = model.encoder(batch["features"], batch)
                    desc  = F.normalize(fl[-1].mean(dim=0, keepdim=True), dim=1)
                    if desc.shape[-1] != 256:
                        if not hasattr(extract_descriptors, "_proj"):
                            import torch.nn as nn
                            extract_descriptors._proj = nn.Linear(
                                desc.shape[-1], 256, bias=False).to(device)
                            nn.init.orthogonal_(extract_descriptors._proj.weight)
                        desc = F.normalize(extract_descriptors._proj(desc), dim=1)
                    descs.append(desc.squeeze(0).cpu().numpy().astype(np.float32))
                except Exception as e:
                    print(f"  [warn] {os.path.basename(path)}: {e}")
                    descs.append(np.zeros(256, dtype=np.float32))
                torch.cuda.empty_cache()
        return np.array(descs, dtype=np.float32)

    # LD model
    from experiments.lcrnet.model_family.LCRNet_GlobalDescrition import create_model
    model = create_model(cfg).to(device)
    ckpt  = torch.load(model_path, map_location="cpu")
    state = ckpt.get("model", ckpt.get("model_state_dict", ckpt))
    model.load_state_dict(state, strict=False)
    model.eval()
    print(f"  [LD model] {os.path.basename(os.path.dirname(model_path))}")
    descs = []
    with torch.no_grad():
        for path in tqdm(pcs, desc="ExtractDesc"):
            try:
                pts  = load_pc(path, cfg.test.point_limit or 30000)
                batch = make_single_frame_batch(pts, cfg, neighbor_limits, device)
                out  = model(batch)
                desc = out["anc_global"].squeeze(0).cpu().numpy().astype(np.float32)
            except Exception as e:
                print(f"  [warn] {os.path.basename(path)}: {e}")
                desc = np.zeros(256, dtype=np.float32)
            descs.append(desc)
            torch.cuda.empty_cache()
    return np.array(descs, dtype=np.float32)


# ----------------------------------------------------------------
# 统一评估函数 -- 与 unified_eval.py 完全一致
# thresholds: linspace(0,1,201)
# AUC: PR-AUC(trapz) 端点补齐
# ----------------------------------------------------------------
def eval_pr(descs, poses, loop_thresh=20.0, gap=50):
    N = len(descs)
    D = np.asarray(descs, dtype=np.float32).copy()
    norms = np.linalg.norm(D, axis=1, keepdims=True)
    D = D / (norms + 1e-8)
    P = np.array(poses)
    if np.allclose(P, 0):
        print("  [warn] poses all zero")
        return 0.0, 0.0, 0.0, 0.0, []

    top1_sims, top1_js, gt_loops = [], [], []
    for i in tqdm(range(gap, N), desc="TopK", leave=False):
        cands = D[:i - gap]
        if len(cands) == 0:
            top1_sims.append(-1.0); top1_js.append(-1); gt_loops.append(False)
            continue
        sims   = cands @ D[i]
        best_j = int(sims.argmax())
        top1_sims.append(float(sims[best_j]))
        top1_js.append(best_j)
        dists = np.linalg.norm(P[:i - gap] - P[i], axis=1)
        gt_loops.append(bool(dists.min() < loop_thresh))

    sims_arr   = np.array(top1_sims, dtype=np.float32)
    gt_arr     = np.array(gt_loops,  dtype=bool)
    thresholds = np.linspace(0.0, 1.0, 201)   # unified with unified_eval.py
    det_mat = sims_arr[np.newaxis, :] > thresholds[:, np.newaxis]  # (T, M)
    tp_arr  = ( det_mat &  gt_arr[np.newaxis, :]).sum(axis=1).astype(float)
    fp_arr  = ( det_mat & ~gt_arr[np.newaxis, :]).sum(axis=1).astype(float)
    fn_arr  = (~det_mat &  gt_arr[np.newaxis, :]).sum(axis=1).astype(float)
    P_np    = tp_arr / np.maximum(tp_arr + fp_arr, 1)
    R_np    = tp_arr / np.maximum(tp_arr + fn_arr, 1)
    F1      = 2 * P_np * R_np / (P_np + R_np + 1e-9)
    best    = int(F1.argmax())

    # PR-AUC with endpoint padding -- consistent with unified_eval.py
    order    = np.argsort(R_np)
    rec_s    = R_np[order]; prc_s = P_np[order]
    rec_full = np.concatenate([[0.0], rec_s, [1.0]])
    prc_full = np.concatenate([[prc_s[0] if len(prc_s) else 1.0], prc_s, [0.0]])
    auc      = float(np.trapz(prc_full, rec_full)) * 100.0
    records  = [{"q": gap+k, "m": j, "sim": s}
                for k,(j,s) in enumerate(zip(top1_js, top1_sims)) if s > 0.3][:50]
    return float(F1[best]), float(P_np[best]), float(R_np[best]), auc, records


# ----------------------------------------------------------------
# 主评估流程
# ----------------------------------------------------------------
def evaluate(method, dataset, model_path, device):
    print(f"\n{'='*70}")
    print(f"  {method.upper()} / {dataset.upper()}")
    print(f"  model: {model_path}")
    print(f"{'='*70}")

    out_dir = os.path.join(OUTPUT_ROOT, method, dataset)
    os.makedirs(out_dir, exist_ok=True)

    if dataset == "kitti":
        poses, pcs = load_pcs_poses_kitti(6)
    elif dataset == "kitti360":
        poses, pcs = load_pcs_poses_kitti360("0002")
    elif dataset == "mulran":
        poses, pcs = load_pcs_poses_mulran("kaist01")
    else:
        return None

    M = min(len(poses), len(pcs))
    if M == 0:
        print("  [SKIP] no data")
        return None
    poses = list(np.array(poses[:M]))
    pcs   = pcs[:M]
    print(f"  frames={M}")

    from experiments.lcrnet.config_ld import make_cfg
    cfg = make_cfg()
    cfg.test.point_limit = 30000
    cfg.test.num_workers = 0
    cfg.train_mode       = "online"
    neighbor_limits      = [64, 65, 74, 80]

    parent_dir   = os.path.basename(os.path.dirname(model_path))
    is_reg_model = parent_dir.startswith("reg_")
    print(f"  [INFO] {'reg' if is_reg_model else 'LD'} model ({parent_dir})")

    try:
        descs = extract_descriptors(model_path, pcs, cfg, neighbor_limits,
                                    device, is_reg_model=is_reg_model)
    except Exception as e:
        print(f"  [ERROR] {e}")
        import traceback; traceback.print_exc()
        return None

    norm_mean = float(np.linalg.norm(descs, axis=1).mean())
    print(f"  desc shape={descs.shape}  norm_mean={norm_mean:.4f}")
    if norm_mean < 0.01:
        print("  [ERROR] descriptors near-zero")
        return None

    desc_path = os.path.join(out_dir, f"{dataset}_descriptors.npy")
    np.save(desc_path, descs)

    print("  Computing PR metrics...")
    f1, prec, rec, auc, records = eval_pr(descs, np.array(poses))
    print(f"  Precision={prec:.4f}  Recall={rec:.4f}  "
          f"F1={f1:.4f}  AUC={auc:.2f}%")

    result = {
        "method": method, "dataset": dataset,
        "model_path": model_path, "frames": M,
        "precision": prec, "recall": rec, "f1": f1, "auc": auc,
        "descriptor_norm_mean": norm_mean,
        "descriptor_file": desc_path,
        "sample_results": records,
    }
    out_f = os.path.join(out_dir, f"{dataset}_eval_result.json")
    with open(out_f, "w") as f:
        json.dump(result, f, indent=2)
    print(f"  saved: {out_f}")
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--methods", nargs="+",
                        default=["lcrnet_baseline", "lcrnet_freq_fusion"],
                        choices=["lcrnet_baseline", "lcrnet_freq_fusion"])
    parser.add_argument("--datasets", nargs="+",
                        default=["kitti", "kitti360", "mulran"],
                        choices=["kitti", "kitti360", "mulran"])
    args = parser.parse_args()

    import torch
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    all_results = {}
    for method in args.methods:
        for ds in args.datasets:
            mp = MODEL_PATHS.get(method, {}).get(ds, "")
            if not mp or not os.path.exists(mp):
                mp = find_latest_model(method, ds)
            if not mp or not os.path.exists(mp):
                if os.path.exists(PRETRAINED_FALLBACK):
                    mp = PRETRAINED_FALLBACK
                    print(f"  [FALLBACK] {method}/{ds}: pretrained")
                else:
                    print(f"  [SKIP] {method}/{ds}: no model")
                    continue
            r = evaluate(method, ds, mp, device)
            if r:
                all_results[f"{method}/{ds}"] = r

    print("\n" + "="*70)
    print("  SUMMARY  (AUC = PR-AUC, linspace(0,1,201) thresholds)")
    print("="*70)
    print(f"  {'Method':<28} {'Dataset':<10} {'Prec':>8} "
          f"{'Rec':>8} {'F1':>8} {'AUC':>8}")
    print("-"*70)
    for key, r in all_results.items():
        print(f"  {r['method']:<28} {r['dataset']:<10} "
              f"{r['precision']:>8.4f} {r['recall']:>8.4f} "
              f"{r['f1']:>8.4f} {r['auc']:>7.2f}%")
    summary_path = os.path.join(OUTPUT_ROOT, "eval_lcrnet_summary.json")
    with open(summary_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\n  Summary: {summary_path}")
    print("="*70)


if __name__ == "__main__":
    main()
