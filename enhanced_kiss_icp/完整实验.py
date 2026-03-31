"""完整SLAM实验 - 启用所有功能"""
import sys, os, numpy as np, yaml, time
from pathlib import Path
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

print("="*80)
print("完整SLAM实验 - KITTI序列05 (启用回环检测和位姿图优化)")
print("="*80)

# 配置
sequence = '05'
max_frames = None  # 处理所有帧
data_root = Path("E:/keyan_project/datasets/Kitti")
output_dir = Path("results/full_experiment")
output_dir.mkdir(parents=True, exist_ok=True)

# 加载点云文件
velodyne_dir = data_root / f"sequences/{sequence}/velodyne"
pointcloud_files = sorted(list(velodyne_dir.glob("*.bin")))
if max_frames: pointcloud_files = pointcloud_files[:max_frames]

print(f"\n[1/3] 加载数据...")
print(f"  序列: {sequence}")
print(f"  帧数: {len(pointcloud_files)}")

# 加载ground truth
poses_file = data_root / f"poses/{sequence}.txt"
if poses_file.exists():
    gt_poses = np.loadtxt(poses_file)
    gt_poses = gt_poses.reshape(-1, 3, 4)
    if max_frames: gt_poses = gt_poses[:max_frames]
    print(f"  Ground truth: {len(gt_poses)} 帧")
else:
    gt_poses = None
    print(f"  Ground truth: 未找到")

# 加载配置
print(f"\n[2/3] 初始化SLAM系统...")
script_dir = Path(__file__).parent
config_file = script_dir / "config" / "slam_config.yaml"
with open(config_file, 'r', encoding='utf-8') as f:
    config_dict = yaml.safe_load(f)

# 启用完整功能
config_dict['enable_loop_closure'] = True
config_dict['enable_pose_graph'] = True

# 确保odometry配置存在
if 'odometry' not in config_dict:
    config_dict['odometry'] = {}
config_dict['odometry']['voxel_size'] = 0.5
config_dict['odometry']['max_range'] = 100.0
config_dict['odometry']['min_range'] = 5.0
config_dict['odometry']['max_points_per_voxel'] = 20
config_dict['odometry']['deskew'] = False

print(f"  回环检测: 启用 (频域融合模型)")
print(f"  位姿图优化: 启用")

# 创建SLAM系统
from slam_system.enhanced_slam import EnhancedKissICP

class Config:
    def __init__(self, d):
        self._dict = d
        for k, v in d.items():
            if isinstance(v, dict): setattr(self, k, Config(v))
            else: setattr(self, k, v)
    def __contains__(self, k): return k in self._dict
    def __getitem__(self, k): return self._dict[k]
    def get(self, k, default=None): return self._dict.get(k, default)

config = Config(config_dict)
slam = EnhancedKissICP(config)

# 处理帧
print(f"\n[3/3] 处理帧...")
estimated_poses = []
start_time = time.time()

for idx in tqdm(range(len(pointcloud_files)), desc="处理进度"):
    pc_file = pointcloud_files[idx]
    pointcloud = np.fromfile(pc_file, dtype=np.float32).reshape(-1, 4)
    points = pointcloud[:, :3]
    timestamps = np.zeros(len(points))
    pose = slam.process_frame(points, timestamps)
    estimated_poses.append(pose)

estimated_poses = np.array(estimated_poses)
total_time = time.time() - start_time

# 保存结果
print(f"\n保存结果...")
np.save(output_dir / "trajectory.npy", estimated_poses)

# 评估
if gt_poses is not None:
    # Inline metrics computation to avoid import issues
    def compute_ate_inline(gt_poses, est_poses):
        gt_trans = gt_poses[:, :3, 3]
        est_trans = est_poses[:, :3, 3]
        errors = np.linalg.norm(gt_trans - est_trans, axis=1)
        return np.mean(errors)
    
    def compute_rpe_inline(gt_poses, est_poses):
        trans_errors = []
        rot_errors = []
        for i in range(len(gt_poses) - 1):
            gt_rel = np.linalg.inv(gt_poses[i]) @ gt_poses[i+1]
            est_rel = np.linalg.inv(est_poses[i]) @ est_poses[i+1]
            error_rel = np.linalg.inv(gt_rel) @ est_rel
            trans_errors.append(np.linalg.norm(error_rel[:3, 3]))
            rot_errors.append(np.arccos(np.clip((np.trace(error_rel[:3, :3]) - 1) / 2, -1, 1)) * 180 / np.pi)
        return np.mean(trans_errors), np.mean(rot_errors)
    
    gt_poses_4x4 = []
    for pose in gt_poses:
        pose_4x4 = np.eye(4)
        pose_4x4[:3, :] = pose
        gt_poses_4x4.append(pose_4x4)
    gt_poses_4x4 = np.array(gt_poses_4x4)
    
    ate = compute_ate_inline(gt_poses_4x4, estimated_poses)
    rpe_trans, rpe_rot = compute_rpe_inline(gt_poses_4x4, estimated_poses)
    stats = slam.get_statistics()
    
    print(f"\n" + "="*80)
    print("实验结果")
    print("="*80)
    print(f"ATE: {ate:.3f} m")
    print(f"RPE Trans: {rpe_trans:.3f} m")
    print(f"RPE Rot: {rpe_rot:.3f} deg")
    print(f"回环数: {stats['loops_verified']}")
    print(f"优化次数: {stats['optimizations']}")
    print(f"处理时间: {total_time/60:.1f} 分钟")
    print(f"平均速度: {len(pointcloud_files)/total_time:.1f} fps")
    print("="*80)
    
    results = {
        'sequence': sequence,
        'frames': len(pointcloud_files),
        'ate': float(ate),
        'rpe_trans': float(rpe_trans),
        'rpe_rot': float(rpe_rot),
        'loops': stats['loops_verified'],
        'optimizations': stats['optimizations'],
        'time_minutes': total_time/60
    }
    
    with open(output_dir / "results.yaml", 'w') as f:
        yaml.dump(results, f)
    
    print(f"\n结果已保存到: {output_dir.absolute()}")
    print(f"查看结果: type {output_dir}\\results.yaml")
