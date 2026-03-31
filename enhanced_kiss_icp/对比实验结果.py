"""对比实验结果 - Baseline vs 回环检测版本"""
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import yaml

print("="*80)
print("对比实验结果: Baseline vs 回环检测版本")
print("="*80)

# 加载结果
baseline_dir = Path(__file__).parent / "results" / "baseline"
enhanced_dir = Path(__file__).parent / "results" / "full_experiment"

# 检查文件是否存在
if not (baseline_dir / "results.yaml").exists():
    print("\n错误: Baseline实验结果不存在!")
    print("请先运行: python baseline_experiment.py")
    exit(1)

if not (enhanced_dir / "results.yaml").exists():
    print("\n错误: 增强版实验结果不存在!")
    print("请先运行: python 完整实验.py")
    exit(1)

# 加载轨迹
baseline_traj = np.load(baseline_dir / "trajectory.npy")
enhanced_traj = np.load(enhanced_dir / "trajectory.npy")

# 加载统计信息
with open(baseline_dir / "results.yaml", 'r') as f:
    baseline_results = yaml.safe_load(f)

with open(enhanced_dir / "results.yaml", 'r') as f:
    enhanced_results = yaml.safe_load(f)

# 加载ground truth
gt_file = Path("E:/keyan_project/datasets/Kitti/poses/05.txt")
gt_poses = np.loadtxt(gt_file).reshape(-1, 3, 4)

# 提取位置
baseline_pos = baseline_traj[:, :3, 3]
enhanced_pos = enhanced_traj[:, :3, 3]
gt_pos = np.zeros((len(gt_poses), 3))
for i, pose in enumerate(gt_poses):
    gt_pos[i] = pose[:, 3]

# 计算误差
baseline_errors = np.linalg.norm(baseline_pos - gt_pos, axis=1)
enhanced_errors = np.linalg.norm(enhanced_pos - gt_pos, axis=1)

# 创建对比图表
fig = plt.figure(figsize=(20, 12))

# 1. 轨迹对比 - 俯视图
ax1 = fig.add_subplot(2, 3, 1)
ax1.plot(gt_pos[:, 0], gt_pos[:, 1], 'k-', linewidth=2.5, label='Ground Truth', alpha=0.8)
ax1.plot(baseline_pos[:, 0], baseline_pos[:, 1], 'b--', linewidth=1.5, label='Baseline (KISS-ICP)', alpha=0.7)
ax1.plot(enhanced_pos[:, 0], enhanced_pos[:, 1], 'r--', linewidth=1.5, label='Enhanced (Loop Closure)', alpha=0.7)
ax1.set_xlabel('X (m)', fontsize=12)
ax1.set_ylabel('Y (m)', fontsize=12)
ax1.set_title('Trajectory Comparison - Top View', fontsize=14, fontweight='bold')
ax1.legend(fontsize=10)
ax1.grid(True, alpha=0.3)
ax1.axis('equal')

# 2. 误差对比曲线
ax2 = fig.add_subplot(2, 3, 2)
ax2.plot(baseline_errors, 'b-', linewidth=1.5, label='Baseline', alpha=0.7)
ax2.plot(enhanced_errors, 'r-', linewidth=1.5, label='Enhanced', alpha=0.7)
ax2.set_xlabel('Frame', fontsize=12)
ax2.set_ylabel('Position Error (m)', fontsize=12)
ax2.set_title('Position Error Comparison', fontsize=14, fontweight='bold')
ax2.legend(fontsize=10)
ax2.grid(True, alpha=0.3)

# 3. 误差分布直方图
ax3 = fig.add_subplot(2, 3, 3)
ax3.hist(baseline_errors, bins=50, alpha=0.6, color='blue', label='Baseline', edgecolor='black')
ax3.hist(enhanced_errors, bins=50, alpha=0.6, color='red', label='Enhanced', edgecolor='black')
ax3.set_xlabel('Position Error (m)', fontsize=12)
ax3.set_ylabel('Frequency', fontsize=12)
ax3.set_title('Error Distribution', fontsize=14, fontweight='bold')
ax3.legend(fontsize=10)
ax3.grid(True, alpha=0.3)

# 4. 累积误差分布
ax4 = fig.add_subplot(2, 3, 4)
baseline_sorted = np.sort(baseline_errors)
enhanced_sorted = np.sort(enhanced_errors)
baseline_cdf = np.arange(1, len(baseline_sorted)+1) / len(baseline_sorted)
enhanced_cdf = np.arange(1, len(enhanced_sorted)+1) / len(enhanced_sorted)
ax4.plot(baseline_sorted, baseline_cdf, 'b-', linewidth=2, label='Baseline', alpha=0.7)
ax4.plot(enhanced_sorted, enhanced_cdf, 'r-', linewidth=2, label='Enhanced', alpha=0.7)
ax4.set_xlabel('Position Error (m)', fontsize=12)
ax4.set_ylabel('Cumulative Probability', fontsize=12)
ax4.set_title('Cumulative Error Distribution', fontsize=14, fontweight='bold')
ax4.legend(fontsize=10)
ax4.grid(True, alpha=0.3)

# 5. 指标对比柱状图
ax5 = fig.add_subplot(2, 3, 5)
metrics = ['ATE', 'RPE Trans', 'RPE Rot']
baseline_vals = [baseline_results['ate'], baseline_results['rpe_trans'], baseline_results['rpe_rot']]
enhanced_vals = [enhanced_results['ate'], enhanced_results['rpe_trans'], enhanced_results['rpe_rot']]

x = np.arange(len(metrics))
width = 0.35

bars1 = ax5.bar(x - width/2, baseline_vals, width, label='Baseline', color='blue', alpha=0.7)
bars2 = ax5.bar(x + width/2, enhanced_vals, width, label='Enhanced', color='red', alpha=0.7)

ax5.set_ylabel('Value', fontsize=12)
ax5.set_title('Metrics Comparison', fontsize=14, fontweight='bold')
ax5.set_xticks(x)
ax5.set_xticklabels(metrics)
ax5.legend(fontsize=10)
ax5.grid(True, alpha=0.3, axis='y')

# 添加数值标签
for bars in [bars1, bars2]:
    for bar in bars:
        height = bar.get_height()
        ax5.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.2f}',
                ha='center', va='bottom', fontsize=9)

# 6. 统计对比表格
ax6 = fig.add_subplot(2, 3, 6)
ax6.axis('off')

# 计算改进百分比
ate_improve = (baseline_results['ate'] - enhanced_results['ate']) / baseline_results['ate'] * 100
rpe_trans_improve = (baseline_results['rpe_trans'] - enhanced_results['rpe_trans']) / baseline_results['rpe_trans'] * 100
rpe_rot_improve = (baseline_results['rpe_rot'] - enhanced_results['rpe_rot']) / baseline_results['rpe_rot'] * 100

comparison_text = f"""
Performance Comparison
{'='*50}

Baseline (KISS-ICP only):
  • ATE: {baseline_results['ate']:.3f} m
  • RPE Trans: {baseline_results['rpe_trans']:.3f} m
  • RPE Rot: {baseline_results['rpe_rot']:.3f} deg
  • Time: {baseline_results['time_minutes']:.1f} min
  • Speed: {baseline_results['frames']/baseline_results['time_minutes']/60:.1f} fps

Enhanced (with Loop Closure):
  • ATE: {enhanced_results['ate']:.3f} m
  • RPE Trans: {enhanced_results['rpe_trans']:.3f} m
  • RPE Rot: {enhanced_results['rpe_rot']:.3f} deg
  • Time: {enhanced_results['time_minutes']:.1f} min
  • Speed: {enhanced_results['frames']/enhanced_results['time_minutes']/60:.1f} fps
  • Loops: {enhanced_results['loops']}
  • Optimizations: {enhanced_results['optimizations']}

Improvement:
  • ATE: {ate_improve:+.1f}%
  • RPE Trans: {rpe_trans_improve:+.1f}%
  • RPE Rot: {rpe_rot_improve:+.1f}%

Error Statistics:
  Baseline - Mean: {np.mean(baseline_errors):.2f}m, Std: {np.std(baseline_errors):.2f}m
  Enhanced - Mean: {np.mean(enhanced_errors):.2f}m, Std: {np.std(enhanced_errors):.2f}m
"""

ax6.text(0.1, 0.5, comparison_text, fontsize=10, family='monospace',
         verticalalignment='center', bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.5))

plt.tight_layout()

# 保存图表
output_file = Path(__file__).parent / "results" / "comparison.png"
plt.savefig(output_file, dpi=300, bbox_inches='tight')
print(f"\n对比图表已保存: {output_file}")

# 显示图表
plt.show()

# 打印对比结果
print("\n" + "="*80)
print("对比结果:")
print("="*80)
print(f"\nBaseline (KISS-ICP only):")
print(f"  ATE: {baseline_results['ate']:.3f} m")
print(f"  RPE Trans: {baseline_results['rpe_trans']:.3f} m")
print(f"  RPE Rot: {baseline_results['rpe_rot']:.3f} deg")

print(f"\nEnhanced (with Loop Closure):")
print(f"  ATE: {enhanced_results['ate']:.3f} m")
print(f"  RPE Trans: {enhanced_results['rpe_trans']:.3f} m")
print(f"  RPE Rot: {enhanced_results['rpe_rot']:.3f} deg")
print(f"  Loops: {enhanced_results['loops']}")

print(f"\nImprovement:")
print(f"  ATE: {ate_improve:+.1f}%")
print(f"  RPE Trans: {rpe_trans_improve:+.1f}%")
print(f"  RPE Rot: {rpe_rot_improve:+.1f}%")

print("\n" + "="*80)
print("对比完成!")
print("="*80)
