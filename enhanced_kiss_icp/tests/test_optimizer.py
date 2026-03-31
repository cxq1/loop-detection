"""
位姿图优化器测试

测试PoseGraphOptimizer的功能
"""

import numpy as np
import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from pose_graph.graph import PoseGraph
from pose_graph.optimizer import PoseGraphOptimizer, create_optimizer


def create_pose(x, y, theta):
    """创建2D位姿（在3D空间中）"""
    pose = np.eye(4, dtype=np.float64)
    c, s = np.cos(theta), np.sin(theta)
    pose[:2, :2] = [[c, -s], [s, c]]
    pose[0, 3] = x
    pose[1, 3] = y
    return pose


def test_optimizer_creation():
    """测试优化器创建"""
    print("\n" + "="*60)
    print("测试优化器创建")
    print("="*60)
    
    # 创建优化器
    optimizer = create_optimizer(use_robust_kernel=True, verbose=False)
    
    assert optimizer is not None
    print(f"✓ 优化器创建成功: {type(optimizer).__name__}")


def test_error_computation():
    """测试误差计算"""
    print("\n" + "="*60)
    print("测试误差计算")
    print("="*60)
    
    # 创建简单的位姿图
    graph = PoseGraph()
    
    # 添加节点（正方形轨迹）
    graph.add_node(0, create_pose(0, 0, 0))
    graph.add_node(1, create_pose(1, 0, 0))
    graph.add_node(2, create_pose(1, 1, np.pi/2))
    graph.add_node(3, create_pose(0, 1, np.pi))
    
    # 添加里程计边
    info = np.eye(6) * 100
    graph.add_odometry_edge(0, 1, create_pose(1, 0, 0), info)
    graph.add_odometry_edge(1, 2, create_pose(0, 1, np.pi/2), info)
    graph.add_odometry_edge(2, 3, create_pose(-1, 0, np.pi/2), info)
    
    # 计算误差
    optimizer = create_optimizer()
    error = optimizer.compute_error(graph)
    
    print(f"位姿图误差: {error:.6f}")
    assert error >= 0, "误差应该非负"
    print("✓ 误差计算测试通过")


def test_optimization_without_loops():
    """测试无回环的优化"""
    print("\n" + "="*60)
    print("测试无回环优化")
    print("="*60)
    
    # 创建位姿图
    graph = PoseGraph()
    
    # 添加节点
    for i in range(5):
        graph.add_node(i, create_pose(i, 0, 0))
    
    # 添加里程计边
    info = np.eye(6) * 100
    for i in range(4):
        graph.add_odometry_edge(i, i+1, create_pose(1, 0, 0), info)
    
    # 优化前的误差
    optimizer = create_optimizer(verbose=True)
    error_before = optimizer.compute_error(graph)
    
    # 执行优化
    optimized_poses = optimizer.optimize(graph, iterations=10)
    
    # 更新位姿
    for frame_id, pose in optimized_poses.items():
        graph.update_node_pose(frame_id, pose)
    
    # 优化后的误差
    error_after = optimizer.compute_error(graph)
    
    print(f"优化前误差: {error_before:.6f}")
    print(f"优化后误差: {error_after:.6f}")
    print(f"误差减少: {error_before - error_after:.6f}")
    
    # 验证误差不增加
    assert error_after <= error_before + 1e-6, "优化后误差不应增加"
    print("✓ 无回环优化测试通过")


def test_optimization_with_loops():
    """测试有回环的优化"""
    print("\n" + "="*60)
    print("测试有回环优化")
    print("="*60)
    
    # 创建位姿图（正方形轨迹）
    graph = PoseGraph()
    
    # 添加节点（有累积误差）
    graph.add_node(0, create_pose(0, 0, 0))
    graph.add_node(1, create_pose(1.1, 0, 0))  # 有误差
    graph.add_node(2, create_pose(1.1, 1.1, np.pi/2))  # 有误差
    graph.add_node(3, create_pose(0.1, 1.1, np.pi))  # 有误差
    
    # 添加里程计边
    info_odom = np.eye(6) * 100
    graph.add_odometry_edge(0, 1, create_pose(1, 0, 0), info_odom)
    graph.add_odometry_edge(1, 2, create_pose(0, 1, np.pi/2), info_odom)
    graph.add_odometry_edge(2, 3, create_pose(-1, 0, np.pi/2), info_odom)
    
    # 添加回环边（闭合约束）
    info_loop = np.eye(6) * 50
    graph.add_loop_edge(3, 0, create_pose(-0.1, -1, np.pi/2), info_loop)
    
    # 优化前的误差
    optimizer = create_optimizer(verbose=True)
    error_before = optimizer.compute_error(graph)
    
    # 执行优化
    optimized_poses = optimizer.optimize(graph, iterations=20)
    
    # 更新位姿
    for frame_id, pose in optimized_poses.items():
        graph.update_node_pose(frame_id, pose)
    
    # 优化后的误差
    error_after = optimizer.compute_error(graph)
    
    print(f"优化前误差: {error_before:.6f}")
    print(f"优化后误差: {error_after:.6f}")
    print(f"误差减少: {error_before - error_after:.6f}")
    print(f"误差减少比例: {(error_before - error_after) / error_before * 100:.2f}%")
    
    # 验证误差显著减少
    assert error_after < error_before, "有回环时优化应该减少误差"
    print("✓ 有回环优化测试通过")


def test_fixed_node():
    """测试固定节点"""
    print("\n" + "="*60)
    print("测试固定节点")
    print("="*60)
    
    # 创建位姿图
    graph = PoseGraph()
    
    # 添加节点（第一个固定）
    graph.add_node(0, create_pose(0, 0, 0), fixed=True)
    graph.add_node(1, create_pose(1, 0, 0))
    graph.add_node(2, create_pose(2, 0, 0))
    
    # 添加边
    info = np.eye(6) * 100
    graph.add_odometry_edge(0, 1, create_pose(1, 0, 0), info)
    graph.add_odometry_edge(1, 2, create_pose(1, 0, 0), info)
    
    # 记录第一个节点的原始位姿
    original_pose = graph.get_node(0).pose.copy()
    
    # 优化
    optimizer = create_optimizer()
    optimized_poses = optimizer.optimize(graph, iterations=10)
    
    # 验证第一个节点未改变
    optimized_first_pose = optimized_poses[0]
    assert np.allclose(optimized_first_pose, original_pose), \
        "固定节点的位姿不应改变"
    
    print("✓ 固定节点测试通过")


def run_all_tests():
    """运行所有测试"""
    print("\n" + "="*60)
    print("位姿图优化器测试套件")
    print("="*60)
    
    test_optimizer_creation()
    test_error_computation()
    test_optimization_without_loops()
    test_optimization_with_loops()
    test_fixed_node()
    
    print("\n" + "="*60)
    print("✓ 所有测试通过!")
    print("="*60)


if __name__ == '__main__':
    run_all_tests()
