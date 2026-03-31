"""
可视化工具
用于绘制轨迹、误差等
"""
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

def plot_trajectory(gt_poses, est_poses, title="Trajectory Comparison"):
    """
    绘制轨迹对比图
    
    Args:
        gt_poses: ground truth位姿 (N, 4, 4)
        est_poses: 估计位姿 (N, 4, 4)
        title: 图标题
        
    Returns:
        fig: matplotlib figure
    """
    # 提取平移部分
    gt_trans = gt_poses[:, :3, 3]
    est_trans = est_poses[:, :3, 3]
    
    # 创建图形
    fig = plt.figure(figsize=(12, 10))
    
    # 2D俯视图
    ax1 = fig.add_subplot(2, 2, 1)
    ax1.plot(gt_trans[:, 0], gt_trans[:, 1], 'b-', label='Ground Truth', linewidth=2)
    ax1.plot(est_trans[:, 0], est_trans[:, 1], 'r--', label='Estimated', linewidth=2)
    ax1.set_xlabel('X (m)')
    ax1.set_ylabel('Y (m)')
    ax1.set_title('Top View (XY)')
    ax1.legend()
    ax1.grid(True)
    ax1.axis('equal')
    
    # X-Z视图
    ax2 = fig.add_subplot(2, 2, 2)
    ax2.plot(gt_trans[:, 0], gt_trans[:, 2], 'b-', label='Ground Truth', linewidth=2)
    ax2.plot(est_trans[:, 0], est_trans[:, 2], 'r--', label='Estimated', linewidth=2)
    ax2.set_xlabel('X (m)')
    ax2.set_ylabel('Z (m)')
    ax2.set_title('Side View (XZ)')
    ax2.legend()
    ax2.grid(True)
    
    # Y-Z视图
    ax3 = fig.add_subplot(2, 2, 3)
    ax3.plot(gt_trans[:, 1], gt_trans[:, 2], 'b-', label='Ground Truth', linewidth=2)
    ax3.plot(est_trans[:, 1], est_trans[:, 2], 'r--', label='Estimated', linewidth=2)
    ax3.set_xlabel('Y (m)')
    ax3.set_ylabel('Z (m)')
    ax3.set_title('Front View (YZ)')
    ax3.legend()
    ax3.grid(True)
    
    # 3D视图
    ax4 = fig.add_subplot(2, 2, 4, projection='3d')
    ax4.plot(gt_trans[:, 0], gt_trans[:, 1], gt_trans[:, 2], 'b-', label='Ground Truth', linewidth=2)
    ax4.plot(est_trans[:, 0], est_trans[:, 1], est_trans[:, 2], 'r--', label='Estimated', linewidth=2)
    ax4.set_xlabel('X (m)')
    ax4.set_ylabel('Y (m)')
    ax4.set_zlabel('Z (m)')
    ax4.set_title('3D View')
    ax4.legend()
    
    plt.suptitle(title, fontsize=16, fontweight='bold')
    plt.tight_layout()
    
    return fig

def plot_errors(gt_poses, est_poses):
    """
    绘制误差图
    
    Args:
        gt_poses: ground truth位姿 (N, 4, 4)
        est_poses: 估计位姿 (N, 4, 4)
        
    Returns:
        fig: matplotlib figure
    """
    # 计算逐帧误差
    gt_trans = gt_poses[:, :3, 3]
    est_trans = est_poses[:, :3, 3]
    
    errors = np.linalg.norm(gt_trans - est_trans, axis=1)
    
    # 计算各轴误差
    error_x = np.abs(gt_trans[:, 0] - est_trans[:, 0])
    error_y = np.abs(gt_trans[:, 1] - est_trans[:, 1])
    error_z = np.abs(gt_trans[:, 2] - est_trans[:, 2])
    
    # 创建图形
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # 总误差
    ax1 = axes[0, 0]
    ax1.plot(errors, 'b-', linewidth=1.5)
    ax1.set_xlabel('Frame')
    ax1.set_ylabel('Error (m)')
    ax1.set_title(f'Translation Error (Mean: {np.mean(errors):.3f} m)')
    ax1.grid(True)
    
    # X轴误差
    ax2 = axes[0, 1]
    ax2.plot(error_x, 'r-', linewidth=1.5)
    ax2.set_xlabel('Frame')
    ax2.set_ylabel('Error (m)')
    ax2.set_title(f'X-axis Error (Mean: {np.mean(error_x):.3f} m)')
    ax2.grid(True)
    
    # Y轴误差
    ax3 = axes[1, 0]
    ax3.plot(error_y, 'g-', linewidth=1.5)
    ax3.set_xlabel('Frame')
    ax3.set_ylabel('Error (m)')
    ax3.set_title(f'Y-axis Error (Mean: {np.mean(error_y):.3f} m)')
    ax3.grid(True)
    
    # Z轴误差
    ax4 = axes[1, 1]
    ax4.plot(error_z, 'm-', linewidth=1.5)
    ax4.set_xlabel('Frame')
    ax4.set_ylabel('Error (m)')
    ax4.set_title(f'Z-axis Error (Mean: {np.mean(error_z):.3f} m)')
    ax4.grid(True)
    
    plt.suptitle('Translation Errors', fontsize=16, fontweight='bold')
    plt.tight_layout()
    
    return fig

def plot_error_histogram(gt_poses, est_poses):
    """
    绘制误差直方图
    
    Args:
        gt_poses: ground truth位姿 (N, 4, 4)
        est_poses: 估计位姿 (N, 4, 4)
        
    Returns:
        fig: matplotlib figure
    """
    # 计算误差
    gt_trans = gt_poses[:, :3, 3]
    est_trans = est_poses[:, :3, 3]
    errors = np.linalg.norm(gt_trans - est_trans, axis=1)
    
    # 创建图形
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # 绘制直方图
    ax.hist(errors, bins=50, color='blue', alpha=0.7, edgecolor='black')
    ax.axvline(np.mean(errors), color='red', linestyle='--', linewidth=2, label=f'Mean: {np.mean(errors):.3f} m')
    ax.axvline(np.median(errors), color='green', linestyle='--', linewidth=2, label=f'Median: {np.median(errors):.3f} m')
    
    ax.set_xlabel('Error (m)')
    ax.set_ylabel('Frequency')
    ax.set_title('Translation Error Distribution')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    return fig

def plot_loop_closures(trajectory, loop_edges):
    """
    绘制回环检测结果
    
    Args:
        trajectory: 轨迹 (N, 4, 4)
        loop_edges: 回环边列表 [(from_id, to_id), ...]
        
    Returns:
        fig: matplotlib figure
    """
    # 提取平移部分
    trans = trajectory[:, :3, 3]
    
    # 创建图形
    fig = plt.figure(figsize=(12, 10))
    
    # 2D俯视图
    ax1 = fig.add_subplot(1, 2, 1)
    ax1.plot(trans[:, 0], trans[:, 1], 'b-', linewidth=2, label='Trajectory')
    
    # 绘制回环边
    for from_id, to_id in loop_edges:
        ax1.plot([trans[from_id, 0], trans[to_id, 0]], 
                [trans[from_id, 1], trans[to_id, 1]], 
                'r--', linewidth=1, alpha=0.5)
    
    ax1.set_xlabel('X (m)')
    ax1.set_ylabel('Y (m)')
    ax1.set_title(f'Loop Closures (Total: {len(loop_edges)})')
    ax1.legend()
    ax1.grid(True)
    ax1.axis('equal')
    
    # 3D视图
    ax2 = fig.add_subplot(1, 2, 2, projection='3d')
    ax2.plot(trans[:, 0], trans[:, 1], trans[:, 2], 'b-', linewidth=2, label='Trajectory')
    
    # 绘制回环边
    for from_id, to_id in loop_edges:
        ax2.plot([trans[from_id, 0], trans[to_id, 0]], 
                [trans[from_id, 1], trans[to_id, 1]],
                [trans[from_id, 2], trans[to_id, 2]], 
                'r--', linewidth=1, alpha=0.5)
    
    ax2.set_xlabel('X (m)')
    ax2.set_ylabel('Y (m)')
    ax2.set_zlabel('Z (m)')
    ax2.set_title('3D View with Loop Closures')
    ax2.legend()
    
    plt.tight_layout()
    
    return fig

def save_trajectory_video(trajectory, output_path, fps=10):
    """
    保存轨迹动画视频
    
    Args:
        trajectory: 轨迹 (N, 4, 4)
        output_path: 输出路径
        fps: 帧率
    """
    try:
        from matplotlib.animation import FuncAnimation, FFMpegWriter
        
        trans = trajectory[:, :3, 3]
        
        fig, ax = plt.subplots(figsize=(10, 10))
        ax.set_xlabel('X (m)')
        ax.set_ylabel('Y (m)')
        ax.set_title('Trajectory Animation')
        ax.grid(True)
        ax.axis('equal')
        
        # 设置坐标轴范围
        margin = 10
        ax.set_xlim(trans[:, 0].min() - margin, trans[:, 0].max() + margin)
        ax.set_ylim(trans[:, 1].min() - margin, trans[:, 1].max() + margin)
        
        line, = ax.plot([], [], 'b-', linewidth=2)
        point, = ax.plot([], [], 'ro', markersize=10)
        
        def init():
            line.set_data([], [])
            point.set_data([], [])
            return line, point
        
        def update(frame):
            line.set_data(trans[:frame, 0], trans[:frame, 1])
            point.set_data([trans[frame, 0]], [trans[frame, 1]])
            return line, point
        
        anim = FuncAnimation(fig, update, init_func=init, frames=len(trans), 
                           interval=1000/fps, blit=True)
        
        writer = FFMpegWriter(fps=fps)
        anim.save(output_path, writer=writer)
        
        plt.close(fig)
        print(f"✓ 视频已保存: {output_path}")
        
    except Exception as e:
        print(f"⚠ 保存视频失败: {e}")


# 别名，用于兼容性
plot_trajectories = plot_trajectory
