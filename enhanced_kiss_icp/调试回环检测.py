"""调试回环检测 - 只处理500帧"""
import sys, os, numpy as np, yaml, time
from pathlib import Path
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

print("="*80)
print("调试回环检测 - KITTI序列05 (前500帧)")
print("="*80)

# 配置
sequence = '05'
max_frames = 500  # 只处理500帧
data_root = Path("E:/keyan_project/datasets/Kitti")
output_dir = Path("results/debug_loop")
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

# 加载配置
print(f"\n[2/3] 初始化SLAM系统...")
config_file = Path("config/slam_config.yaml")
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

print(f"  回环检测: 启用")
print(f"  位姿图优化: 启用")
print(f"  最小置信度: {config_dict['loop_closure']['min_confidence']}")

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

# 获取统计
stats = slam.get_statistics()

print(f"\n" + "="*80)
print("调试结果")
print("="*80)
print(f"处理帧数: {len(pointcloud_files)}")
print(f"回环候选: {stats['loops_detected']}")
print(f"回环验证通过: {stats['loops_verified']}")
print(f"优化次数: {stats['optimizations']}")
print(f"处理时间: {total_time:.1f} 秒")
print(f"平均速度: {len(pointcloud_files)/total_time:.1f} fps")
print("="*80)
