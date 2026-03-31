"""
位姿图单元测试

测试PoseGraph类的基本功能
"""

import numpy as np
import pytest
import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from pose_graph.graph import PoseGraph, EdgeType, Node, Edge


def create_identity_pose():
    """创建单位位姿矩阵"""
    return np.eye(4, dtype=np.float64)


def create_random_pose():
    """创建随机位姿矩阵"""
    pose = np.eye(4, dtype=np.float64)
    # 随机平移
    pose[:3, 3] = np.random.randn(3)
    # 简单的随机旋转（小角度）
    angle = np.random.rand() * 0.1
    c, s = np.cos(angle), np.sin(angle)
    pose[:2, :2] = [[c, -s], [s, c]]
    return pose


def create_information_matrix():
    """创建信息矩阵（单位矩阵）"""
    return np.eye(6, dtype=np.float64)


class TestNode:
    """测试Node类"""
    
    def test_node_creation(self):
        """测试节点创建"""
        pose = create_identity_pose()
        node = Node(frame_id=0, pose=pose, timestamp=1.0, fixed=False)
        
        assert node.frame_id == 0
        assert np.allclose(node.pose, pose)
        assert node.timestamp == 1.0
        assert node.fixed == False
    
    def test_node_invalid_pose(self):
        """测试无效位姿"""
        # 错误的形状
        with pytest.raises(AssertionError):
            Node(frame_id=0, pose=np.eye(3))
        
        # 错误的最后一行
        invalid_pose = np.eye(4)
        invalid_pose[3, :] = [1, 0, 0, 1]
        with pytest.raises(AssertionError):
            Node(frame_id=0, pose=invalid_pose)


class TestEdge:
    """测试Edge类"""
    
    def test_edge_creation(self):
        """测试边创建"""
        rel_pose = create_identity_pose()
        info = create_information_matrix()
        
        edge = Edge(
            from_id=0,
            to_id=1,
            relative_pose=rel_pose,
            information=info,
            edge_type=EdgeType.ODOMETRY,
            timestamp=1.0
        )
        
        assert edge.from_id == 0
        assert edge.to_id == 1
        assert np.allclose(edge.relative_pose, rel_pose)
        assert np.allclose(edge.information, info)
        assert edge.edge_type == EdgeType.ODOMETRY
    
    def test_edge_invalid_matrices(self):
        """测试无效矩阵"""
        # 错误的相对位姿形状
        with pytest.raises(AssertionError):
            Edge(
                from_id=0,
                to_id=1,
                relative_pose=np.eye(3),
                information=create_information_matrix(),
                edge_type=EdgeType.ODOMETRY
            )
        
        # 错误的信息矩阵形状
        with pytest.raises(AssertionError):
            Edge(
                from_id=0,
                to_id=1,
                relative_pose=create_identity_pose(),
                information=np.eye(3),
                edge_type=EdgeType.ODOMETRY
            )


class TestPoseGraph:
    """测试PoseGraph类"""
    
    def test_initialization(self):
        """测试初始化"""
        graph = PoseGraph()
        
        assert len(graph) == 0
        assert len(graph.edges) == 0
        assert graph.get_loop_count() == 0
    
    def test_add_node(self):
        """测试添加节点"""
        graph = PoseGraph()
        pose = create_identity_pose()
        
        graph.add_node(frame_id=0, pose=pose, timestamp=1.0)
        
        assert len(graph) == 1
        node = graph.get_node(0)
        assert node is not None
        assert node.frame_id == 0
        assert np.allclose(node.pose, pose)
    
    def test_add_duplicate_node(self):
        """测试添加重复节点"""
        graph = PoseGraph()
        pose = create_identity_pose()
        
        graph.add_node(frame_id=0, pose=pose)
        
        # 尝试添加相同ID的节点
        with pytest.raises(ValueError):
            graph.add_node(frame_id=0, pose=pose)
    
    def test_add_odometry_edge(self):
        """测试添加里程计边"""
        graph = PoseGraph()
        
        # 添加两个节点
        graph.add_node(0, create_identity_pose())
        graph.add_node(1, create_identity_pose())
        
        # 添加里程计边
        rel_pose = create_identity_pose()
        info = create_information_matrix()
        graph.add_odometry_edge(0, 1, rel_pose, info)
        
        assert len(graph.edges) == 1
        assert len(graph.odometry_edges) == 1
        
        edge = graph.get_edge(0, 1)
        assert edge is not None
        assert edge.edge_type == EdgeType.ODOMETRY
    
    def test_add_loop_edge(self):
        """测试添加回环边"""
        graph = PoseGraph()
        
        # 添加节点
        graph.add_node(0, create_identity_pose())
        graph.add_node(10, create_identity_pose())
        
        # 添加回环边
        rel_pose = create_identity_pose()
        info = create_information_matrix()
        graph.add_loop_edge(10, 0, rel_pose, info)
        
        assert len(graph.edges) == 1
        assert len(graph.loop_edges) == 1
        assert graph.get_loop_count() == 1
        assert graph.new_loop_count == 1
        
        edge = graph.get_edge(10, 0)
        assert edge is not None
        assert edge.edge_type == EdgeType.LOOP
    
    def test_add_edge_nonexistent_nodes(self):
        """测试添加边到不存在的节点"""
        graph = PoseGraph()
        
        rel_pose = create_identity_pose()
        info = create_information_matrix()
        
        # 节点不存在
        with pytest.raises(ValueError):
            graph.add_odometry_edge(0, 1, rel_pose, info)
    
    def test_get_edges_by_type(self):
        """测试按类型获取边"""
        graph = PoseGraph()
        
        # 添加节点
        for i in range(5):
            graph.add_node(i, create_identity_pose())
        
        # 添加里程计边
        rel_pose = create_identity_pose()
        info = create_information_matrix()
        for i in range(4):
            graph.add_odometry_edge(i, i+1, rel_pose, info)
        
        # 添加回环边
        graph.add_loop_edge(4, 0, rel_pose, info)
        
        # 测试获取
        all_edges = graph.get_edges()
        assert len(all_edges) == 5
        
        odom_edges = graph.get_edges(EdgeType.ODOMETRY)
        assert len(odom_edges) == 4
        
        loop_edges = graph.get_edges(EdgeType.LOOP)
        assert len(loop_edges) == 1
    
    def test_has_new_loops(self):
        """测试新回环检测"""
        graph = PoseGraph()
        
        # 添加节点
        graph.add_node(0, create_identity_pose())
        graph.add_node(10, create_identity_pose())
        
        assert not graph.has_new_loops(threshold=1)
        
        # 添加回环
        rel_pose = create_identity_pose()
        info = create_information_matrix()
        graph.add_loop_edge(10, 0, rel_pose, info)
        
        assert graph.has_new_loops(threshold=1)
        assert not graph.has_new_loops(threshold=2)
        
        # 重置计数
        graph.reset_new_loop_count()
        assert not graph.has_new_loops(threshold=1)
    
    def test_update_node_pose(self):
        """测试更新节点位姿"""
        graph = PoseGraph()
        
        original_pose = create_identity_pose()
        graph.add_node(0, original_pose)
        
        # 更新位姿
        new_pose = create_random_pose()
        graph.update_node_pose(0, new_pose)
        
        node = graph.get_node(0)
        assert np.allclose(node.pose, new_pose)
        assert not np.allclose(node.pose, original_pose)
    
    def test_get_trajectory(self):
        """测试获取轨迹"""
        graph = PoseGraph()
        
        # 添加节点（乱序）
        poses = [create_random_pose() for _ in range(5)]
        for i, pose in enumerate(poses):
            graph.add_node(i, pose)
        
        trajectory = graph.get_trajectory()
        
        assert len(trajectory) == 5
        for i, pose in enumerate(trajectory):
            assert np.allclose(pose, poses[i])
    
    def test_get_nodes_by_time_range(self):
        """测试按时间范围查询节点"""
        graph = PoseGraph()
        
        # 添加带时间戳的节点
        for i in range(10):
            graph.add_node(i, create_identity_pose(), timestamp=float(i))
        
        # 查询时间范围
        nodes = graph.get_nodes_by_time_range(2.0, 5.0)
        
        assert len(nodes) == 4  # 2, 3, 4, 5
        for node in nodes:
            assert 2.0 <= node.timestamp <= 5.0
    
    def test_clear(self):
        """测试清空图"""
        graph = PoseGraph()
        
        # 添加一些数据
        graph.add_node(0, create_identity_pose())
        graph.add_node(1, create_identity_pose())
        graph.add_odometry_edge(0, 1, create_identity_pose(), create_information_matrix())
        
        assert len(graph) > 0
        
        # 清空
        graph.clear()
        
        assert len(graph) == 0
        assert len(graph.edges) == 0
        assert graph.get_loop_count() == 0
    
    def test_statistics(self):
        """测试统计信息"""
        graph = PoseGraph()
        
        # 添加节点和边
        for i in range(5):
            graph.add_node(i, create_identity_pose(), fixed=(i == 0))
        
        rel_pose = create_identity_pose()
        info = create_information_matrix()
        
        for i in range(4):
            graph.add_odometry_edge(i, i+1, rel_pose, info)
        
        graph.add_loop_edge(4, 0, rel_pose, info)
        
        stats = graph.get_statistics()
        
        assert stats['num_nodes'] == 5
        assert stats['num_edges'] == 5
        assert stats['num_odometry_edges'] == 4
        assert stats['num_loop_edges'] == 1
        assert stats['num_fixed_nodes'] == 1
        assert stats['new_loop_count'] == 1


def test_pose_graph_integration():
    """集成测试：模拟SLAM场景"""
    graph = PoseGraph()
    
    # 模拟SLAM轨迹
    num_frames = 20
    
    # 添加关键帧
    for i in range(num_frames):
        pose = create_random_pose()
        graph.add_node(i, pose, timestamp=float(i))
    
    # 添加里程计边
    rel_pose = create_identity_pose()
    info = create_information_matrix() * 100  # 高置信度
    
    for i in range(num_frames - 1):
        graph.add_odometry_edge(i, i+1, rel_pose, info)
    
    # 添加回环边
    loop_info = create_information_matrix() * 50  # 中等置信度
    graph.add_loop_edge(19, 0, rel_pose, loop_info)
    graph.add_loop_edge(15, 5, rel_pose, loop_info)
    
    # 验证图结构
    assert len(graph) == num_frames
    assert len(graph.odometry_edges) == num_frames - 1
    assert len(graph.loop_edges) == 2
    assert graph.get_loop_count() == 2
    
    # 验证轨迹
    trajectory = graph.get_trajectory()
    assert len(trajectory) == num_frames
    
    # 验证统计
    stats = graph.get_statistics()
    assert stats['num_nodes'] == num_frames
    assert stats['num_odometry_edges'] == num_frames - 1
    assert stats['num_loop_edges'] == 2
    
    print(f"✓ 位姿图集成测试通过: {graph}")


if __name__ == '__main__':
    # 运行测试
    pytest.main([__file__, '-v'])
