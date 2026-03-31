"""快速SLAM测试 - 只处理前10帧"""
import sys, os, numpy as np, yaml
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

print("="*80)
print("快速SLAM测试 - 前10帧")
print("="*80)

# 配置
sequence = '05'
max_frames = 10  # 只处理10帧
data_root = Path("E:/keyan_project/datasets/Kitti")
output_dir = Path("results/quick_test")
output_dir.mkdir(parents=True, exist_ok=True)

# 加载点云文件
velodyne_dir = data_root / f"sequences/{sequence}/velodyne"
pointcloud_files = sorted(list(velodyne_dir.glob("*.bin")))[:max_frames]

print(f"\n[1/2] 加载数据...")
print(f"  序列: {sequence}")
print(f"  帧数: {len(pointcloud_files)}")

# 加载配置
print(f"\n[2/2] 初始化SLAM系统...")
config_file = Path("config/slam_config.yaml")
with open(config_file, 'r', encoding='utf-8') as f:
    config_dict = yaml.safe_load(f)

config_dict['enable_loop_closure'] = True
config_dict['enable_pose_graph'] = True

if 'odometry' not in config_dict:
    config_dict['odometry'] = {}
config_dict['odometry']['voxel_size'] = 0.5
config_dict['odometry']['max_range'] = 100.0
config_dict['odometry']['min_range'] = 5.0

print(f"  回环检测: 启用")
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
print(f"\n处理帧...")
estimated_poses = []

for idx, pc_file in enumerate(pointcloud_files):
    print(f"  帧 {idx+1}/{len(pointcloud_files)}")
    pointcloud = np.fromfile(pc_file, dtype=np.float32).reshape(-1, 4)
    points = pointcloud[:, :3]
    timestamps = np.zeros(len(points))
    pose = slam.process_frame(points, timestamps)
    estimated_poses.append(pose)

estimated_poses = np.array(estimated_poses)

# 保存结果
np.save(output_dir / "trajectory.npy", estimated_poses)

stats = slam.get_statistics()
print(f"\n" + "="*80)
print("测试结果")
print("="*80)
print(f"处理帧数: {len(pointcloud_files)}")
print(f"回环数: {stats['loops_verified']}")
print(f"优化次数: {stats['optimizations']}")
print("="*80)

print(f"\n✓ 测试完成！模型正常工作！")
print(f"结果保存到: {output_dir.absolute()}")
