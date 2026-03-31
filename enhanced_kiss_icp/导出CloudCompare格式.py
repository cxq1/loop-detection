"""导出CloudCompare格式 - 生成轨迹点云用于可视化对比"""
import numpy as np
from pathlib import Path
import struct

print("="*80)
print("导出CloudCompare格式")
print("="*80)

def save_trajectory_as_ply(trajectory, output_file, color=[255, 0, 0]):
    """保存轨迹为PLY格式点云"""
    positions = trajectory[:, :3, 3]
    
    with open(output_file, 'w') as f:
        # PLY头部
        f.write("ply\n")
        f.write("format ascii 1.0\n")
        f.write(f"element vertex {len(positions)}\n")
        f.write("property float x\n")
        f.write("property float y\n")
        f.write("property float z\n")
        f.write("property uchar red\n")
        f.write("property uchar green\n")
        f.write("property uchar blue\n")
        f.write("end_header\n")
        
        # 写入点
        for pos in positions:
            f.write(f"{pos[0]:.6f} {pos[1]:.6f} {pos[2]:.6f} {color[0]} {color[1]} {color[2]}\n")
    
    print(f"  已保存: {output_file}")
    print(f"  点数: {len(positions)}")

def save_trajectory_as_txt(trajectory, output_file):
    """保存轨迹为TXT格式 (x y z格式)"""
    positions = trajectory[:, :3, 3]
    np.savetxt(output_file, positions, fmt='%.6f', delimiter=' ')
    print(f"  已保存: {output_file}")
    print(f"  点数: {len(positions)}")

def save_trajectory_as_pcd(trajectory, output_file, color=[1.0, 0.0, 0.0]):
    """保存轨迹为PCD格式点云"""
    positions = trajectory[:, :3, 3]
    
    with open(output_file, 'w') as f:
        # PCD头部
        f.write("# .PCD v0.7 - Point Cloud Data file format\n")
        f.write("VERSION 0.7\n")
        f.write("FIELDS x y z rgb\n")
        f.write("SIZE 4 4 4 4\n")
        f.write("TYPE F F F F\n")
        f.write("COUNT 1 1 1 1\n")
        f.write(f"WIDTH {len(positions)}\n")
        f.write("HEIGHT 1\n")
        f.write("VIEWPOINT 0 0 0 1 0 0 0\n")
        f.write(f"POINTS {len(positions)}\n")
        f.write("DATA ascii\n")
        
        # 写入点
        rgb = (int(color[0]*255) << 16) | (int(color[1]*255) << 8) | int(color[2]*255)
        for pos in positions:
            f.write(f"{pos[0]:.6f} {pos[1]:.6f} {pos[2]:.6f} {rgb}\n")
    
    print(f"  已保存: {output_file}")
    print(f"  点数: {len(positions)}")

# 创建输出目录
output_dir = Path(__file__).parent / "results" / "cloudcompare"
output_dir.mkdir(parents=True, exist_ok=True)

# 加载轨迹数据
print("\n加载轨迹数据...")

# 1. Ground Truth (黑色)
gt_file = Path("E:/keyan_project/datasets/Kitti/poses/05.txt")
if gt_file.exists():
    print("\n[1/3] Ground Truth")
    gt_poses = np.loadtxt(gt_file).reshape(-1, 3, 4)
    gt_trajectory = np.zeros((len(gt_poses), 4, 4))
    for i, pose in enumerate(gt_poses):
        gt_trajectory[i, :3, :] = pose
        gt_trajectory[i, 3, 3] = 1.0
    
    save_trajectory_as_ply(gt_trajectory, output_dir / "ground_truth.ply", color=[0, 0, 0])
    save_trajectory_as_txt(gt_trajectory, output_dir / "ground_truth.txt")
    save_trajectory_as_pcd(gt_trajectory, output_dir / "ground_truth.pcd", color=[0.0, 0.0, 0.0])
else:
    print("  警告: Ground truth文件不存在")

# 2. Baseline (蓝色)
baseline_file = Path(__file__).parent / "results" / "baseline" / "trajectory.npy"
if baseline_file.exists():
    print("\n[2/3] Baseline (原始KISS-ICP)")
    baseline_traj = np.load(baseline_file)
    
    save_trajectory_as_ply(baseline_traj, output_dir / "baseline_kiss_icp.ply", color=[0, 0, 255])
    save_trajectory_as_txt(baseline_traj, output_dir / "baseline_kiss_icp.txt")
    save_trajectory_as_pcd(baseline_traj, output_dir / "baseline_kiss_icp.pcd", color=[0.0, 0.0, 1.0])
else:
    print("\n[2/3] Baseline (原始KISS-ICP)")
    print("  警告: Baseline轨迹不存在，请先运行: python baseline_experiment.py")

# 3. Enhanced (红色)
enhanced_file = Path(__file__).parent / "results" / "full_experiment" / "trajectory.npy"
if enhanced_file.exists():
    print("\n[3/3] Enhanced (频域融合优化版)")
    enhanced_traj = np.load(enhanced_file)
    
    save_trajectory_as_ply(enhanced_traj, output_dir / "enhanced_frequency_fusion.ply", color=[255, 0, 0])
    save_trajectory_as_txt(enhanced_traj, output_dir / "enhanced_frequency_fusion.txt")
    save_trajectory_as_pcd(enhanced_traj, output_dir / "enhanced_frequency_fusion.pcd", color=[1.0, 0.0, 0.0])
else:
    print("\n[3/3] Enhanced (频域融合优化版)")
    print("  警告: Enhanced轨迹不存在，请先运行: python 完整实验.py")

print("\n" + "="*80)
print("导出完成!")
print("="*80)
print(f"\n文件保存在: {output_dir}")
print("\nCloudCompare使用说明:")
print("  1. 打开CloudCompare软件")
print("  2. 拖入以下文件:")
print("     - ground_truth.ply (黑色 - 真实轨迹)")
print("     - baseline_kiss_icp.ply (蓝色 - 原始KISS-ICP)")
print("     - enhanced_frequency_fusion.ply (红色 - 频域融合优化版)")
print("  3. 在左侧树形列表中可以切换显示/隐藏各轨迹")
print("  4. 使用鼠标旋转、缩放查看3D轨迹对比")
print("  5. 工具 -> 配准 -> 精细配准 可以计算两条轨迹的差异")
print("\n支持的格式:")
print("  - .ply (推荐，带颜色)")
print("  - .pcd (点云格式)")
print("  - .txt (纯坐标)")
print("\n" + "="*80)
