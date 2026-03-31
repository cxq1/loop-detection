"""
快速测试脚本 - 仅处理10帧验证系统功能
"""
import sys
import os
import numpy as np
import yaml
from pathlib import Path

# 添加路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

print("="*80)
print("SLAM快速测试 - 仅处理10帧")
print("="*80)

# 配置
sequence = '05'
max_frames = 10
data_root = Path("E:/keyan_project/datasets/Kitti")
output_dir = Path("results/quick_test")
output_dir.mkdir(parents=True, exist_ok=True)

# 加载点云文件
velodyne_dir = data_root / f"sequences/{sequence}/velodyne"
pointcloud_files = sorted(list(velodyne_dir.glob("*.bin")))[:max_frames]

print(f"\n[1/3] 加载数据...")
print(f"  序列: {sequence}")
print(f"  帧数: {len(pointcloud_files)}")

# 加载ground truth
poses_file = data_root / f"poses/{sequence}.txt"
if poses_file.exists():
    gt_poses = np.loadtxt(poses_file)
    gt_poses = gt_poses.reshape(-1, 3, 4)[:max_frames]
    print(f"  Ground truth: {len(gt_poses)} 帧")
else:
    gt_poses = None
    print(f"  Ground truth: 未找到")

# 加载配置
print(f"\n[2/3] 初始化SLAM系统...")
config_file = Path("config/slam_config.yaml")
with open(config_file, 'r', encoding='utf-8') as f:
    config_dict = yaml.safe_load(f)

# 简化配置 - 禁用回环检测以加快测试
config_dict['enable_loop_closure'] = False
config_dict['enable_pose_graph'] = False

# 添加KISS-ICP必需的配置
if 'odometry' not in config_dict:
    config_dict['odometry'] = {}
config_dict['odometry']['voxel_size'] = 0.5
config_dict['odometry']['max_range'] = 100.0
config_dict['odometry']['min_range'] = 5.0
config_dict['odometry']['max_points_per_voxel'] = 20
config_dict['odometry']['deskew'] = False

print(f"  回环检测: 禁用 (快速测试)")
print(f"  位姿图优化: 禁用 (快速测试)")

# 创建SLAM系统
from slam_system.enhanced_slam import EnhancedKissICP

class Config:
    def __init__(self, d):
        self._dict = d
        for k, v in d.items():
            if isinstance(v, dict):
                setattr(self, k, Config(v))
            else:
                setattr(self, k, v)
    def __contains__(self, k):
        return k in self._dict
    def __getitem__(self, k):
        return self._dict[k]
    def get(self, k, default=None):
        return self._dict.get(k, default)

config = Config(config_dict)
slam = EnhancedKissICP(config)

# 处理帧
print(f"\n[3/3] 处理帧...")
estimated_poses = []

for idx, pc_file in enumerate(pointcloud_files):
    # 加载点云
    pointcloud = np.fromfile(pc_file, dtype=np.float32).reshape(-1, 4)
    points = pointcloud[:, :3]
    timestamps = np.zeros(len(points))
    
    # 处理
    pose = slam.process_frame(points, timestamps)
    estimated_poses.append(pose)
    
    print(f"  帧 {idx+1}/{len(pointcloud_files)}: {len(points)} 点")

estimated_poses = np.array(estimated_poses)

# 保存结果
print(f"\n保存结果...")
np.save(output_dir / "trajectory.npy", estimated_poses)
print(f"  轨迹已保存: {output_dir / 'trajectory.npy'}")

# 评估（如果有ground truth）
if gt_poses is not None:
    from utils.metrics import compute_ate, compute_rpe
    
    # 转换ground truth为4x4
    gt_poses_4x4 = []
    for pose in gt_poses:
        pose_4x4 = np.eye(4)
        pose_4x4[:3, :] = pose
        gt_poses_4x4.append(pose_4x4)
    gt_poses_4x4 = np.array(gt_poses_4x4)
    
    ate = compute_ate(gt_poses_4x4, estimated_poses)
    rpe_trans, rpe_rot = compute_rpe(gt_poses_4x4, estimated_poses)
    
    print(f"\n评估结果:")
    print(f"  ATE: {ate:.3f} m")
    print(f"  RPE Trans: {rpe_trans:.3f} m")
    print(f"  RPE Rot: {rpe_rot:.3f} deg")
    
    # 保存评估结果
    results = {
        'sequence': sequence,
        'frames': len(pointcloud_files),
        'ate': float(ate),
        'rpe_trans': float(rpe_trans),
        'rpe_rot': float(rpe_rot)
    }
    
    with open(output_dir / "results.yaml", 'w') as f:
        yaml.dump(results, f)
    print(f"  结果已保存: {output_dir / 'results.yaml'}")

print("\n" + "="*80)
print("快速测试完成!")
print("="*80)
print(f"\n结果目录: {output_dir.absolute()}")
print("\n下一步:")
print("  1. 查看结果: type results\\quick_test\\results.yaml")
print("  2. 运行完整测试: python experiments\\run_kitti_slam.py --sequence 05 --config config\\slam_config.yaml --output results\\seq05")
