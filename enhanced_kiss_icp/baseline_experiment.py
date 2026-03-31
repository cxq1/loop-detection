"""Baseline实验 - 纯KISS-ICP (无回环检测)"""
import numpy as np
import yaml
from pathlib import Path
import time
from kiss_icp.kiss_icp import KissICP
from kiss_icp.config import KISSConfig
from utils.data_loader import KITTIDataset
from utils.metrics import compute_ate, compute_rpe

print("="*80)
print("Baseline实验: 纯KISS-ICP (无回环检测)")
print("="*80)

# 配置
sequence = "05"
data_root = Path("E:/keyan_project/datasets/Kitti")

# 创建输出目录
output_dir = Path(__file__).parent / "results" / "baseline"
output_dir.mkdir(parents=True, exist_ok=True)

# 加载数据
print(f"\n加载KITTI序列 {sequence}...")
dataset = KITTIDataset(data_root, sequence)
print(f"总帧数: {len(dataset)}")

# 初始化KISS-ICP
print("\n初始化KISS-ICP...")
config = KISSConfig()
config.data.max_range = 100.0
config.data.min_range = 5.0
config.data.deskew = False
config.mapping.voxel_size = 0.5

odometry = KissICP(config)

# 运行里程计
print("\n运行里程计...")
trajectory = []
start_time = time.time()

for i in range(len(dataset)):
    # 加载点云
    points, _, _ = dataset[i]
    
    # 里程计估计
    pose = odometry.register_frame(points, np.eye(4))
    
    # 确保pose是4x4矩阵
    if isinstance(pose, tuple):
        pose = pose[0]  # 如果返回元组，取第一个元素
    
    trajectory.append(pose)
    
    # 进度显示
    if (i + 1) % 100 == 0:
        elapsed = time.time() - start_time
        fps = (i + 1) / elapsed
        print(f"  处理: {i+1}/{len(dataset)} 帧 ({fps:.1f} fps)")

elapsed_time = time.time() - start_time
print(f"\n处理完成! 用时: {elapsed_time/60:.2f} 分钟")
print(f"平均速度: {len(dataset)/elapsed_time:.1f} fps")

# 转换为numpy数组 - 确保每个pose都是4x4矩阵
trajectory_array = np.zeros((len(trajectory), 4, 4))
for i, pose in enumerate(trajectory):
    if pose.shape == (4, 4):
        trajectory_array[i] = pose
    else:
        print(f"警告: 第{i}帧位姿形状异常: {pose.shape}")
        trajectory_array[i] = np.eye(4)

trajectory = trajectory_array

# 保存轨迹
np.save(output_dir / "trajectory.npy", trajectory)
print(f"\n轨迹已保存: {output_dir / 'trajectory.npy'}")

# 加载ground truth
print("\n加载ground truth...")
gt_file = data_root / "poses" / f"{sequence}.txt"
gt_poses = np.loadtxt(gt_file).reshape(-1, 3, 4)

# 转换为4x4矩阵
gt_trajectory = np.zeros((len(gt_poses), 4, 4))
for i, pose in enumerate(gt_poses):
    gt_trajectory[i, :3, :] = pose
    gt_trajectory[i, 3, 3] = 1.0

# 计算评估指标
print("\n计算评估指标...")
ate = compute_ate(trajectory, gt_trajectory)
rpe_trans, rpe_rot = compute_rpe(trajectory, gt_trajectory)

print(f"\n评估结果:")
print(f"  ATE: {ate:.3f} m")
print(f"  RPE平移: {rpe_trans:.3f} m")
print(f"  RPE旋转: {rpe_rot:.3f} deg")

# 保存结果
results = {
    'sequence': sequence,
    'frames': len(dataset),
    'time_minutes': elapsed_time / 60,
    'ate': float(ate),
    'rpe_trans': float(rpe_trans),
    'rpe_rot': float(rpe_rot),
}

with open(output_dir / "results.yaml", 'w') as f:
    yaml.dump(results, f, default_flow_style=False)

print(f"\n结果已保存: {output_dir / 'results.yaml'}")

print("\n" + "="*80)
print("Baseline实验完成!")
print("="*80)
