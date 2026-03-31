"""可视化SLAM结果 - 生成轨迹对比图和回环分布图"""
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import yaml

print("="*80)
print("可视化SLAM结果")
print("="*80)

# 加载结果
results_dir = Path(__file__).parent / "results" / "full_experiment"
trajectory = np.load(results_dir / "trajectory.npy")

# 加载ground truth
gt_file = Path("E:/keyan_project/datasets/Kitti/poses/05.txt")
gt_poses = np.loadtxt(gt_file).reshape(-1, 3, 4)

# 提取位置
est_positions = trajectory[:, :3, 3]
gt_positions = np.zeros((len(gt_poses), 3))
for i, pose in enumerate(gt_poses):
    gt_positions[i] = pose[:, 3]

# 创建图表
fig = plt.figure(figsize=(20, 10))

# 1. 俯视图 (XY平面)
ax1 = fig.add_subplot(2, 3, 1)
ax1.plot(gt_positions[:, 0], gt_positions[:, 1], 'b-', linewidth=2, label='Ground Truth', alpha=0.7)
ax1.plot(est_positions[:, 0], est_positions[:, 1], 'r--', linewidth=1.5, label='Estimated', alpha=0.7)
ax1.set_xlabel('X (m)', fontsize=12)
ax1.set_ylabel('Y (m)', fontsize=12)
ax1.set_title('Trajectory - Top View (XY)', fontsize=14, fontweight='bold')
ax1.legend(fontsize=10)
ax1.grid(True, alpha=0.3)
ax1.axis('equal')

# 2. 侧视图 (XZ平面)
ax2 = fig.add_subplot(2, 3, 2)
ax2.plot(gt_positions[:, 0], gt_positions[:, 2], 'b-', linewidth=2, label='Ground Truth', alpha=0.7)
ax2.plot(est_positions[:, 0], est_positions[:, 2], 'r--', linewidth=1.5, label='Estimated', alpha=0.7)
ax2.set_xlabel('X (m)', fontsize=12)
ax2.set_ylabel('Z (m)', fontsize=12)
ax2.set_title('Trajectory - Side View (XZ)', fontsize=14, fontweight='bold')
ax2.legend(fontsize=10)
ax2.grid(True, alpha=0.3)

# 3. 误差分布
ax3 = fig.add_subplot(2, 3, 3)
errors = np.linalg.norm(est_positions - gt_positions, axis=1)
ax3.plot(errors, 'g-', linewidth=1.5)
ax3.set_xlabel('Frame', fontsize=12)
ax3.set_ylabel('Position Error (m)', fontsize=12)
ax3.set_title('Position Error over Time', fontsize=14, fontweight='bold')
ax3.grid(True, alpha=0.3)
ax3.axhline(y=np.mean(errors), color='r', linestyle='--', label=f'Mean: {np.mean(errors):.2f}m')
ax3.legend(fontsize=10)

# 4. XYZ误差分量
ax4 = fig.add_subplot(2, 3, 4)
error_xyz = est_positions - gt_positions
ax4.plot(error_xyz[:, 0], 'r-', linewidth=1, label='X error', alpha=0.7)
ax4.plot(error_xyz[:, 1], 'g-', linewidth=1, label='Y error', alpha=0.7)
ax4.plot(error_xyz[:, 2], 'b-', linewidth=1, label='Z error', alpha=0.7)
ax4.set_xlabel('Frame', fontsize=12)
ax4.set_ylabel('Error (m)', fontsize=12)
ax4.set_title('Position Error Components', fontsize=14, fontweight='bold')
ax4.legend(fontsize=10)
ax4.grid(True, alpha=0.3)

# 5. 误差直方图
ax5 = fig.add_subplot(2, 3, 5)
ax5.hist(errors, bins=50, color='skyblue', edgecolor='black', alpha=0.7)
ax5.set_xlabel('Position Error (m)', fontsize=12)
ax5.set_ylabel('Frequency', fontsize=12)
ax5.set_title('Error Distribution', fontsize=14, fontweight='bold')
ax5.axvline(x=np.mean(errors), color='r', linestyle='--', linewidth=2, label=f'Mean: {np.mean(errors):.2f}m')
ax5.axvline(x=np.median(errors), color='g', linestyle='--', linewidth=2, label=f'Median: {np.median(errors):.2f}m')
ax5.legend(fontsize=10)
ax5.grid(True, alpha=0.3)

# 6. 统计信息
ax6 = fig.add_subplot(2, 3, 6)
ax6.axis('off')

# 加载统计信息
with open(results_dir / "results.yaml", 'r') as f:
    results = yaml.safe_load(f)

stats_text = f"""
SLAM Performance Statistics
{'='*40}

Trajectory Metrics:
  • ATE: {results['ate']:.3f} m
  • RPE Trans: {results['rpe_trans']:.3f} m
  • RPE Rot: {results['rpe_rot']:.3f} deg

Error Statistics:
  • Mean Error: {np.mean(errors):.3f} m
  • Median Error: {np.median(errors):.3f} m
  • Std Dev: {np.std(errors):.3f} m
  • Max Error: {np.max(errors):.3f} m
  • Min Error: {np.min(errors):.3f} m

Loop Closure:
  • Loops Detected: {results['loops']}
  • Optimizations: {results['optimizations']}

Processing:
  • Total Frames: {results['frames']}
  • Time: {results['time_minutes']:.1f} min
  • Speed: {results['frames']/results['time_minutes']/60:.1f} fps
"""

ax6.text(0.1, 0.5, stats_text, fontsize=11, family='monospace',
         verticalalignment='center', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

plt.tight_layout()

# 保存图表
output_file = results_dir / "visualization.png"
plt.savefig(output_file, dpi=300, bbox_inches='tight')
print(f"\n图表已保存: {output_file}")

# 显示图表
plt.show()

print("\n" + "="*80)
print("可视化完成!")
print("="*80)
