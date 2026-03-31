@echo off
REM 运行完整SLAM实验 - 启用回环检测和位姿图优化

echo ================================================================================
echo 运行完整SLAM实验
echo ================================================================================
echo.
echo 配置:
echo   - 序列: KITTI 05
echo   - 帧数: 全部 (2761帧)
echo   - 回环检测: 启用 (使用训练好的频域融合模型)
echo   - 位姿图优化: 启用
echo   - 预计时间: 10-15分钟
echo.
echo 按任意键开始...
pause >nul

echo.
echo 正在创建完整实验脚本...

REM 创建Python脚本
(
echo """完整SLAM实验 - 启用所有功能"""
echo import sys, os, numpy as np, yaml
echo from pathlib import Path
echo sys.path.insert^(0, os.path.dirname^(os.path.dirname^(os.path.abspath^(__file__^)^)^)^)
echo.
echo print^("="*80^)
echo print^("完整SLAM实验 - KITTI序列05"^)
echo print^("="*80^)
echo.
echo # 配置
echo sequence = '05'
echo max_frames = None  # 处理所有帧
echo data_root = Path^("E:/keyan_project/datasets/Kitti"^)
echo output_dir = Path^("results/full_experiment"^)
echo output_dir.mkdir^(parents=True, exist_ok=True^)
echo.
echo # 加载点云文件
echo velodyne_dir = data_root / f"sequences/{sequence}/velodyne"
echo pointcloud_files = sorted^(list^(velodyne_dir.glob^("*.bin"^)^)^)
echo if max_frames: pointcloud_files = pointcloud_files[:max_frames]
echo.
echo print^(f"\n[1/3] 加载数据..."^)
echo print^(f"  序列: {sequence}"^)
echo print^(f"  帧数: {len^(pointcloud_files^)}"^)
echo.
echo # 加载ground truth
echo poses_file = data_root / f"poses/{sequence}.txt"
echo if poses_file.exists^(^):
echo     gt_poses = np.loadtxt^(poses_file^)
echo     gt_poses = gt_poses.reshape^(-1, 3, 4^)
echo     if max_frames: gt_poses = gt_poses[:max_frames]
echo     print^(f"  Ground truth: {len^(gt_poses^)} 帧"^)
echo else:
echo     gt_poses = None
echo     print^(f"  Ground truth: 未找到"^)
echo.
echo # 加载配置
echo print^(f"\n[2/3] 初始化SLAM系统..."^)
echo config_file = Path^("config/slam_config.yaml"^)
echo with open^(config_file, 'r', encoding='utf-8'^) as f:
echo     config_dict = yaml.safe_load^(f^)
echo.
echo # 启用完整功能
echo config_dict['enable_loop_closure'] = True
echo config_dict['enable_pose_graph'] = True
echo.
echo # 确保odometry配置存在
echo if 'odometry' not in config_dict:
echo     config_dict['odometry'] = {}
echo config_dict['odometry']['voxel_size'] = 0.5
echo config_dict['odometry']['max_range'] = 100.0
echo config_dict['odometry']['min_range'] = 5.0
echo config_dict['odometry']['max_points_per_voxel'] = 20
echo config_dict['odometry']['deskew'] = False
echo.
echo print^(f"  回环检测: 启用"^)
echo print^(f"  位姿图优化: 启用"^)
echo print^(f"  模型: 频域融合LCR-Net"^)
echo.
echo # 创建SLAM系统
echo from slam_system.enhanced_slam import EnhancedKissICP
echo.
echo class Config:
echo     def __init__^(self, d^):
echo         self._dict = d
echo         for k, v in d.items^(^):
echo             if isinstance^(v, dict^): setattr^(self, k, Config^(v^)^)
echo             else: setattr^(self, k, v^)
echo     def __contains__^(self, k^): return k in self._dict
echo     def __getitem__^(self, k^): return self._dict[k]
echo     def get^(self, k, default=None^): return self._dict.get^(k, default^)
echo.
echo config = Config^(config_dict^)
echo slam = EnhancedKissICP^(config^)
echo.
echo # 处理帧
echo print^(f"\n[3/3] 处理帧..."^)
echo estimated_poses = []
echo import time
echo start_time = time.time^(^)
echo.
echo for idx, pc_file in enumerate^(pointcloud_files^):
echo     pointcloud = np.fromfile^(pc_file, dtype=np.float32^).reshape^(-1, 4^)
echo     points = pointcloud[:, :3]
echo     timestamps = np.zeros^(len^(points^)^)
echo     pose = slam.process_frame^(points, timestamps^)
echo     estimated_poses.append^(pose^)
echo     if ^(idx + 1^) %% 100 == 0:
echo         elapsed = time.time^(^) - start_time
echo         fps = ^(idx + 1^) / elapsed
echo         eta = ^(len^(pointcloud_files^) - idx - 1^) / fps / 60
echo         print^(f"  进度: {idx+1}/{len^(pointcloud_files^)} ^({fps:.1f} fps, 剩余: {eta:.1f}分钟^)"^)
echo.
echo estimated_poses = np.array^(estimated_poses^)
echo total_time = time.time^(^) - start_time
echo.
echo # 保存结果
echo print^(f"\n保存结果..."^)
echo np.save^(output_dir / "trajectory.npy", estimated_poses^)
echo print^(f"  轨迹已保存"^)
echo.
echo # 评估
echo if gt_poses is not None:
echo     from utils.metrics import compute_ate, compute_rpe
echo     gt_poses_4x4 = []
echo     for pose in gt_poses:
echo         pose_4x4 = np.eye^(4^)
echo         pose_4x4[:3, :] = pose
echo         gt_poses_4x4.append^(pose_4x4^)
echo     gt_poses_4x4 = np.array^(gt_poses_4x4^)
echo     ate = compute_ate^(gt_poses_4x4, estimated_poses^)
echo     rpe_trans, rpe_rot = compute_rpe^(gt_poses_4x4, estimated_poses^)
echo     stats = slam.get_statistics^(^)
echo     print^(f"\n评估结果:"^)
echo     print^(f"  ATE: {ate:.3f} m"^)
echo     print^(f"  RPE Trans: {rpe_trans:.3f} m"^)
echo     print^(f"  RPE Rot: {rpe_rot:.3f} deg"^)
echo     print^(f"  回环数: {stats['loops_verified']}"^)
echo     print^(f"  优化次数: {stats['optimizations']}"^)
echo     print^(f"  处理时间: {total_time/60:.1f} 分钟"^)
echo     print^(f"  平均速度: {len^(pointcloud_files^)/total_time:.1f} fps"^)
echo     results = {'sequence': sequence, 'frames': len^(pointcloud_files^), 'ate': float^(ate^), 'rpe_trans': float^(rpe_trans^), 'rpe_rot': float^(rpe_rot^), 'loops': stats['loops_verified'], 'optimizations': stats['optimizations'], 'time_minutes': total_time/60}
echo     with open^(output_dir / "results.yaml", 'w'^) as f: yaml.dump^(results, f^)
echo     print^(f"  结果已保存"^)
echo.
echo print^("\n" + "="*80^)
echo print^("完整实验完成!"^)
echo print^("="*80^)
) > 完整实验.py

echo.
echo 开始运行...
echo.

python 完整实验.py

echo.
echo ================================================================================
echo 实验完成!
echo ================================================================================
echo.
echo 查看结果:
echo   type results\full_experiment\results.yaml
echo.
pause
