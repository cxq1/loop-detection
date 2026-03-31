#!/usr/bin/env python3
"""slam_base_core.py -- 核心算法函数（ICP、位姿图优化、评估指标）"""
import numpy as np
from tqdm import tqdm
from scipy.spatial.transform import Rotation


# ============================================================
# ICP 精配准
# ============================================================
def _numpy_icp(src_pts, dst_pts, init_T, max_iter, max_dist):
    try:
        from sklearn.neighbors import KDTree
    except ImportError:
        from scipy.spatial import KDTree
    N_SAMPLE = 2000
    def _sample(pts, n):
        if len(pts) > n:
            return pts[np.random.choice(len(pts), n, replace=False)].copy()
        return pts.copy()
    src_s = _sample(src_pts, N_SAMPLE).astype(np.float64)
    dst_s = _sample(dst_pts, N_SAMPLE).astype(np.float64)
    T = init_T.copy().astype(np.float64)
    prev_rmse = np.inf
    last_mask = np.zeros(len(src_s), dtype=bool)
    tree = KDTree(dst_s)
    for _ in range(max_iter):
        src_h = np.hstack([src_s, np.ones((len(src_s), 1))])
        src_t = (T @ src_h.T).T[:, :3]
        dists, idxs = tree.query(src_t, k=1)
        dists = dists.ravel(); idxs = idxs.ravel()
        mask = dists < max_dist
        last_mask = mask
        if mask.sum() < 6:
            break
        A = src_t[mask]; B = dst_s[idxs[mask]]
        cA = A.mean(0); cB = B.mean(0)
        H2 = (A - cA).T @ (B - cB)
        U, S, Vt = np.linalg.svd(H2)
        R = Vt.T @ U.T
        if np.linalg.det(R) < 0:
            Vt[-1] *= -1; R = Vt.T @ U.T
        t = cB - R @ cA
        dT = np.eye(4); dT[:3, :3] = R; dT[:3, 3] = t
        T = dT @ T
        cur_rmse = float(np.sqrt((dists[mask] ** 2).mean()))
        if abs(prev_rmse - cur_rmse) < 1e-5:
            break
        prev_rmse = cur_rmse
    fitness = float(last_mask.sum()) / max(len(src_s), 1)
    rmse = prev_rmse if prev_rmse < np.inf else float('inf')
    return T, fitness, rmse


def icp_registration(src_pts, dst_pts, init_T=None, max_iter=50,
                     max_dist=2.0, voxel_down=0.5):
    """
    点云ICP精配准。返回 (T_ij, fitness, rmse)。
    T_ij是src->dst的精确相对变换，不含里程计漂移。
    必须用此结果作为回环约束，不能用里程计位姿差。
    """
    if init_T is None:
        init_T = np.eye(4, dtype=np.float64)
    else:
        init_T = np.asarray(init_T, dtype=np.float64)
    try:
        import open3d as o3d
        def _to_pcd(arr):
            pcd = o3d.geometry.PointCloud()
            pcd.points = o3d.utility.Vector3dVector(arr.astype(np.float64))
            return pcd
        src_pcd = _to_pcd(src_pts)
        dst_pcd = _to_pcd(dst_pts)
        if voxel_down and voxel_down > 0:
            src_pcd = src_pcd.voxel_down_sample(voxel_down)
            dst_pcd = dst_pcd.voxel_down_sample(voxel_down)
        if len(src_pcd.points) < 10 or len(dst_pcd.points) < 10:
            return np.eye(4, dtype=np.float64), 0.0, float('inf')
        criteria = o3d.pipelines.registration.ICPConvergenceCriteria(
            relative_fitness=1e-6, relative_rmse=1e-6, max_iteration=max_iter)
        result = o3d.pipelines.registration.registration_icp(
            src_pcd, dst_pcd, max_dist, init_T,
            o3d.pipelines.registration.TransformationEstimationPointToPoint(),
            criteria)
        return (np.asarray(result.transformation, dtype=np.float64),
                float(result.fitness), float(result.inlier_rmse))
    except ImportError:
        pass
    except Exception as e:
        print(f"  [ICP] Open3D failed: {e}, falling back")
    return _numpy_icp(src_pts, dst_pts, init_T, max_iter, max_dist)


# ============================================================
# SE(3) 工具
# ============================================================
def _pose2vec(T):
    return np.concatenate([T[:3, 3],
                           Rotation.from_matrix(T[:3, :3]).as_euler('xyz')])


def _vec2pose(v):
    T = np.eye(4)
    T[:3, 3] = v[:3]
    T[:3, :3] = Rotation.from_euler('xyz', v[3:]).as_matrix()
    return T


def _relative_error(T_meas, T_pred):
    return _pose2vec(np.linalg.inv(T_meas) @ T_pred)


# ============================================================
# 位姿图优化 -- scipy 稀疏 Gauss-Newton
# ============================================================
def pose_graph_optimize(poses, odom_edges, loop_edges,
                        iterations=10, lambda_odom=500.0, lambda_loop=100.0):
    """
    loop_edges 的 T_ij 必须来自 icp_registration()，不能用里程计差。
    """
    from scipy.sparse import lil_matrix
    from scipy.sparse.linalg import spsolve
    N = len(poses)
    if N < 2 or (not odom_edges and not loop_edges):
        return poses
    Omega_odom = np.eye(6) * lambda_odom
    Omega_loop = np.eye(6) * lambda_loop
    all_edges = ([(i, j, T, Omega_odom) for i, j, T, _ in odom_edges] +
                 [(i, j, T, Omega_loop) for i, j, T, _ in loop_edges])
    state = np.array([_pose2vec(p) for p in poses], dtype=np.float64)
    prev_err = np.inf
    for it in range(iterations):
        H = lil_matrix((N * 6, N * 6), dtype=np.float64)
        b = np.zeros(N * 6, dtype=np.float64)
        total_err = 0.0
        for (i, j, T_meas, W) in all_edges:
            if i < 0 or j < 0 or i >= N or j >= N:
                continue
            T_pred = np.linalg.inv(_vec2pose(state[i])) @ _vec2pose(state[j])
            err = _relative_error(T_meas, T_pred)
            total_err += float(err @ W @ err)
            Ji = -np.eye(6); Jj = np.eye(6)
            if i > 0:
                H[i*6:(i+1)*6, i*6:(i+1)*6] += Ji.T @ W @ Ji
                H[i*6:(i+1)*6, j*6:(j+1)*6] += Ji.T @ W @ Jj
                H[j*6:(j+1)*6, i*6:(i+1)*6] += Jj.T @ W @ Ji
                b[i*6:(i+1)*6] += Ji.T @ W @ err
            H[j*6:(j+1)*6, j*6:(j+1)*6] += Jj.T @ W @ Jj
            b[j*6:(j+1)*6] += Jj.T @ W @ err
        H[:6, :6] += np.eye(6) * 1e9
        try:
            dx = spsolve(H.tocsr(), -b)
            if np.any(np.isnan(dx)) or np.any(np.isinf(dx)):
                break
            state += np.clip(dx, -0.5, 0.5).reshape(N, 6)
        except Exception as e:
            print(f"  [PGO] iter {it}: {e}"); break
        rel = abs(prev_err - total_err) / max(abs(prev_err), 1e-8)
        if rel < 1e-5:
            print(f"  [PGO] converged at iter {it+1}")
            break
        prev_err = total_err
    return [_vec2pose(v) for v in state]


# ============================================================
# 评估指标
# ============================================================
def compute_ate(gt_poses, est_poses):
    """ATE (translational RMSE, m). Umeyama alignment."""
    n = min(len(gt_poses), len(est_poses))
    if n < 3:
        return 0.0, 0.0, 0.0
    gt_xyz  = np.array([p[:3, 3] for p in gt_poses[:n]],  dtype=np.float64)
    est_xyz = np.array([p[:3, 3] for p in est_poses[:n]], dtype=np.float64)
    mu_gt = gt_xyz.mean(0); mu_est = est_xyz.mean(0)
    H = (est_xyz - mu_est).T @ (gt_xyz - mu_gt)
    U, S, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1] *= -1; R = Vt.T @ U.T
    aligned = (R @ est_xyz.T).T + (mu_gt - R @ mu_est)
    err = np.linalg.norm(aligned - gt_xyz, axis=1)
    return float(err.mean()), float(err.max()), float(err.std())


def eval_loop_detection(descs, gt_poses_xyz, loop_thresh=20.0, gap=50):
    """Precision/Recall/F1/AUC -- 统一评估标准。"""
    N = len(descs)
    D = np.array(descs, dtype=np.float32)
    D = D / (np.linalg.norm(D, axis=1, keepdims=True) + 1e-8)
    P = np.array(gt_poses_xyz)
    top1_sims, gt_loops = [], []
    for i in tqdm(range(gap, N), desc="LoopEval", leave=False):
        end = i - gap
        if end < 1:
            top1_sims.append(-1.0); gt_loops.append(False); continue
        sims = D[:end] @ D[i]
        top1_sims.append(float(sims.max()))
        gt_loops.append(bool(np.linalg.norm(P[:end]-P[i], axis=1).min() < loop_thresh))
    sims_arr = np.array(top1_sims, dtype=np.float32)
    gt_arr   = np.array(gt_loops, dtype=bool)
    thresholds = np.arange(-0.1, 1.01, 0.01)
    det_mat = sims_arr[np.newaxis, :] > thresholds[:, np.newaxis]
    tp = (det_mat &  gt_arr[np.newaxis, :]).sum(axis=1).astype(float)
    fp = (det_mat & ~gt_arr[np.newaxis, :]).sum(axis=1).astype(float)
    fn = (~det_mat &  gt_arr[np.newaxis, :]).sum(axis=1).astype(float)
    Prc = tp / np.maximum(tp + fp, 1)
    Rec = tp / np.maximum(tp + fn, 1)
    F1  = 2 * Prc * Rec / (Prc + Rec + 1e-8)
    best = int(F1.argmax())
    # PR-AUC 端点补齐（与 unified_eval.py 完全一致）
    order    = np.argsort(Rec)
    rec_s    = Rec[order]; prc_s = Prc[order]
    rec_full = np.concatenate([[0.0], rec_s, [1.0]])
    prc_full = np.concatenate([[prc_s[0] if len(prc_s) else 1.0], prc_s, [0.0]])
    auc      = float(np.trapz(prc_full, rec_full)) * 100.0
    return float(Prc[best]), float(Rec[best]), float(F1[best]), auc
