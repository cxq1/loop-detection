"""
评估指标计算
包括ATE (Absolute Trajectory Error) 和 RPE (Relative Pose Error)
"""
import numpy as np
from scipy.spatial.transform import Rotation

def compute_ate(gt_poses, est_poses):
    """
    计算绝对轨迹误差 (ATE)
    
    Args:
        gt_poses: ground truth位姿 (N, 4, 4)
        est_poses: 估计位姿 (N, 4, 4)
        
    Returns:
        ate: 平均ATE (米)
    """
    assert len(gt_poses) == len(est_poses), "位姿数量不匹配"
    
    # 提取平移部分
    gt_trans = gt_poses[:, :3, 3]
    est_trans = est_poses[:, :3, 3]
    
    # 计算欧氏距离
    errors = np.linalg.norm(gt_trans - est_trans, axis=1)
    
    # 返回平均误差
    ate = np.mean(errors)
    
    return ate

def compute_rpe(gt_poses, est_poses, delta=1):
    """
    计算相对位姿误差 (RPE)
    
    Args:
        gt_poses: ground truth位姿 (N, 4, 4)
        est_poses: 估计位姿 (N, 4, 4)
        delta: 帧间隔
        
    Returns:
        rpe_trans: 平移RPE (米)
        rpe_rot: 旋转RPE (度)
    """
    assert len(gt_poses) == len(est_poses), "位姿数量不匹配"
    
    trans_errors = []
    rot_errors = []
    
    for i in range(len(gt_poses) - delta):
        # Ground truth相对位姿
        gt_rel = np.linalg.inv(gt_poses[i]) @ gt_poses[i + delta]
        
        # 估计相对位姿
        est_rel = np.linalg.inv(est_poses[i]) @ est_poses[i + delta]
        
        # 误差
        error = np.linalg.inv(gt_rel) @ est_rel
        
        # 平移误差
        trans_error = np.linalg.norm(error[:3, 3])
        trans_errors.append(trans_error)
        
        # 旋转误差
        rot_error = rotation_error(error[:3, :3])
        rot_errors.append(rot_error)
    
    rpe_trans = np.mean(trans_errors)
    rpe_rot = np.mean(rot_errors)
    
    return rpe_trans, rpe_rot


def rotation_error(R):
    """
    计算旋转误差（度）
    
    Args:
        R: 3x3旋转矩阵
        
    Returns:
        error: 旋转误差（度）
    """
    trace = np.trace(R)
    trace = np.clip(trace, -1.0, 3.0)
    angle = np.arccos((trace - 1) / 2)
    return np.degrees(angle)


def align_trajectory(est_poses, gt_poses):
    """
    使用Umeyama算法对齐轨迹
    
    Args:
        est_poses: 估计位姿 (N, 4, 4)
        gt_poses: ground truth位姿 (N, 4, 4)
        
    Returns:
        aligned_poses: 对齐后的估计位姿 (N, 4, 4)
    """
    # 提取平移部分
    est_trans = est_poses[:, :3, 3]
    gt_trans = gt_poses[:, :3, 3]
    
    # 计算质心
    est_centroid = np.mean(est_trans, axis=0)
    gt_centroid = np.mean(gt_trans, axis=0)
    
    # 去中心化
    est_centered = est_trans - est_centroid
    gt_centered = gt_trans - gt_centroid
    
    # 计算协方差矩阵
    H = est_centered.T @ gt_centered
    
    # SVD分解
    U, S, Vt = np.linalg.svd(H)
    
    # 计算旋转矩阵
    R = Vt.T @ U.T
    
    # 确保是右手坐标系
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1
        R = Vt.T @ U.T
    
    # 计算缩放
    scale = np.sum(S) / np.sum(est_centered ** 2)
    
    # 计算平移
    t = gt_centroid - scale * R @ est_centroid
    
    # 应用变换
    aligned_poses = np.zeros_like(est_poses)
    for i in range(len(est_poses)):
        aligned_poses[i, :3, :3] = R @ est_poses[i, :3, :3]
        aligned_poses[i, :3, 3] = scale * R @ est_poses[i, :3, 3] + t
        aligned_poses[i, 3, 3] = 1.0
    
    return aligned_poses
    
    for i in range(len(gt_poses) - delta):
        # Ground truth相对位姿
        gt_relative = np.linalg.inv(gt_poses[i]) @ gt_poses[i + delta]
        
        # 估计相对位姿
        est_relative = np.linalg.inv(est_poses[i]) @ est_poses[i + delta]
        
        # 误差
        error = np.linalg.inv(gt_relative) @ est_relative
        
        # 平移误差
        trans_error = np.linalg.norm(error[:3, 3])
        trans_errors.append(trans_error)
        
        # 旋转误差
        rot_error = rotation_error(error[:3, :3])
        rot_errors.append(rot_error)
    
    rpe_trans = np.mean(trans_errors)
    rpe_rot = np.mean(rot_errors)
    
    return rpe_trans, rpe_rot

def rotation_error(R):
    """
    计算旋转矩阵的角度误差
    
    Args:
        R: 3x3旋转矩阵
        
    Returns:
        error: 角度误差 (度)
    """
    # 使用迹计算旋转角度
    trace = np.trace(R)
    # 限制在[-1, 3]范围内，避免数值误差
    trace = np.clip(trace, -1.0, 3.0)
    angle = np.arccos((trace - 1) / 2)
    error = np.degrees(angle)
    
    return error

def compute_trajectory_length(poses):
    """
    计算轨迹长度
    
    Args:
        poses: 位姿序列 (N, 4, 4)
        
    Returns:
        length: 轨迹长度 (米)
    """
    trans = poses[:, :3, 3]
    diffs = np.diff(trans, axis=0)
    distances = np.linalg.norm(diffs, axis=1)
    length = np.sum(distances)
    
    return length

def align_trajectories(gt_poses, est_poses):
    """
    对齐两条轨迹（使用Umeyama算法）
    
    Args:
        gt_poses: ground truth位姿 (N, 4, 4)
        est_poses: 估计位姿 (N, 4, 4)
        
    Returns:
        aligned_est_poses: 对齐后的估计位姿 (N, 4, 4)
        transformation: 对齐变换 (4, 4)
    """
    # 提取平移部分
    gt_trans = gt_poses[:, :3, 3]
    est_trans = est_poses[:, :3, 3]
    
    # 计算质心
    gt_centroid = np.mean(gt_trans, axis=0)
    est_centroid = np.mean(est_trans, axis=0)
    
    # 去中心化
    gt_centered = gt_trans - gt_centroid
    est_centered = est_trans - est_centroid
    
    # SVD
    H = est_centered.T @ gt_centered
    U, S, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    
    # 处理反射
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1
        R = Vt.T @ U.T
    
    # 计算尺度
    scale = np.sum(S) / np.sum(est_centered ** 2)
    
    # 计算平移
    t = gt_centroid - scale * R @ est_centroid
    
    # 构建变换矩阵
    transformation = np.eye(4)
    transformation[:3, :3] = scale * R
    transformation[:3, 3] = t
    
    # 应用变换
    aligned_est_poses = np.array([transformation @ pose for pose in est_poses])
    
    return aligned_est_poses, transformation

def compute_detailed_errors(gt_poses, est_poses):
    """
    计算详细的误差统计
    
    Args:
        gt_poses: ground truth位姿 (N, 4, 4)
        est_poses: 估计位姿 (N, 4, 4)
        
    Returns:
        errors: 误差字典
    """
    # ATE
    ate = compute_ate(gt_poses, est_poses)
    
    # RPE (不同间隔)
    rpe_1_trans, rpe_1_rot = compute_rpe(gt_poses, est_poses, delta=1)
    rpe_10_trans, rpe_10_rot = compute_rpe(gt_poses, est_poses, delta=10)
    rpe_50_trans, rpe_50_rot = compute_rpe(gt_poses, est_poses, delta=50)
    
    # 轨迹长度
    gt_length = compute_trajectory_length(gt_poses)
    est_length = compute_trajectory_length(est_poses)
    
    # 逐帧误差
    gt_trans = gt_poses[:, :3, 3]
    est_trans = est_poses[:, :3, 3]
    frame_errors = np.linalg.norm(gt_trans - est_trans, axis=1)
    
    errors = {
        'ate': {
            'mean': float(ate),
            'std': float(np.std(frame_errors)),
            'min': float(np.min(frame_errors)),
            'max': float(np.max(frame_errors)),
            'median': float(np.median(frame_errors))
        },
        'rpe': {
            'delta_1': {
                'trans': float(rpe_1_trans),
                'rot': float(rpe_1_rot)
            },
            'delta_10': {
                'trans': float(rpe_10_trans),
                'rot': float(rpe_10_rot)
            },
            'delta_50': {
                'trans': float(rpe_50_trans),
                'rot': float(rpe_50_rot)
            }
        },
        'trajectory_length': {
            'gt': float(gt_length),
            'est': float(est_length),
            'error': float(abs(gt_length - est_length))
        }
    }
    
    return errors
