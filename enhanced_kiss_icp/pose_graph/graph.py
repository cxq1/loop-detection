"""
位姿图数据结构

表示SLAM轨迹为节点和边的图结构：
- 节点：关键帧位姿（SE3变换）
- 边：约束（里程计边 + 回环边）
"""

import numpy as np
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
from enum import Enum


class EdgeType(Enum):
    """边的类型"""
    ODOMETRY = "odometry"  # 里程计边（相邻帧）
    LOOP = "loop"          # 回环边（非相邻帧）


@dataclass
class Node:
    """
    位姿图节点
    
    Attributes:
        frame_id: 帧ID
        pose: 4x4位姿矩阵（SE3）
        timestamp: 时间戳（可选）
        fixed: 是否固定（优化时不改变）
    """
    frame_id: int
    pose: np.ndarray  # 4x4
    timestamp: Optional[float] = None
    fixed: bool = False
    
    def __post_init__(self):
        """验证位姿矩阵格式"""
        assert self.pose.shape == (4, 4), f"位姿必须是4x4矩阵，当前: {self.pose.shape}"
        assert np.allclose(self.pose[3, :], [0, 0, 0, 1]), "位姿矩阵最后一行必须是[0,0,0,1]"


@dataclass
class Edge:
    """
    位姿图边（约束）
    
    Attributes:
        from_id: 源节点ID
        to_id: 目标节点ID
        relative_pose: 相对位姿（4x4）
        information: 信息矩阵（6x6，协方差的逆）
        edge_type: 边类型（里程计或回环）
        timestamp: 时间戳（可选）
    """
    from_id: int
    to_id: int
    relative_pose: np.ndarray  # 4x4
    information: np.ndarray    # 6x6
    edge_type: EdgeType
    timestamp: Optional[float] = None
    
    def __post_init__(self):
        """验证边的格式"""
        assert self.relative_pose.shape == (4, 4), \
            f"相对位姿必须是4x4矩阵，当前: {self.relative_pose.shape}"
        assert self.information.shape == (6, 6), \
            f"信息矩阵必须是6x6，当前: {self.information.shape}"
        assert np.allclose(self.relative_pose[3, :], [0, 0, 0, 1]), \
            "相对位姿最后一行必须是[0,0,0,1]"


class PoseGraph:
    """
    位姿图数据结构
    
    管理SLAM轨迹的图表示：
    - 节点：关键帧位姿
    - 边：里程计约束 + 回环约束
    
    功能：
    1. 添加/查询节点
    2. 添加/查询边（里程计边和回环边）
    3. 跟踪新增回环数量（用于触发优化）
    """
    
    def __init__(self):
        """初始化空的位姿图"""
        # 节点存储：frame_id -> Node
        self.nodes: Dict[int, Node] = {}
        
        # 边存储：(from_id, to_id) -> Edge
        self.edges: Dict[Tuple[int, int], Edge] = {}
        
        # 分类存储边ID
        self.odometry_edges: List[Tuple[int, int]] = []
        self.loop_edges: List[Tuple[int, int]] = []
        
        # 跟踪新增回环（用于优化触发）
        self.new_loop_count = 0
        self.last_optimization_loop_count = 0
        
    def add_node(
        self,
        frame_id: int,
        pose: np.ndarray,
        timestamp: Optional[float] = None,
        fixed: bool = False
    ):
        """
        添加节点到位姿图
        
        Args:
            frame_id: 帧ID（唯一标识）
            pose: 4x4位姿矩阵
            timestamp: 时间戳（可选）
            fixed: 是否固定此节点（优化时不改变）
        
        Raises:
            ValueError: 如果frame_id已存在
        """
        if frame_id in self.nodes:
            raise ValueError(f"节点 {frame_id} 已存在")
        
        node = Node(
            frame_id=frame_id,
            pose=pose.copy(),
            timestamp=timestamp,
            fixed=fixed
        )
        
        self.nodes[frame_id] = node
    
    def add_odometry_edge(
        self,
        from_id: int,
        to_id: int,
        relative_pose: np.ndarray,
        information: np.ndarray,
        timestamp: Optional[float] = None
    ):
        """
        添加里程计边（相邻帧约束）
        
        Args:
            from_id: 源节点ID
            to_id: 目标节点ID
            relative_pose: 相对位姿（4x4）
            information: 信息矩阵（6x6）
            timestamp: 时间戳（可选）
        
        Raises:
            ValueError: 如果节点不存在或边已存在
        """
        self._validate_edge_nodes(from_id, to_id)
        
        edge_key = (from_id, to_id)
        if edge_key in self.edges:
            raise ValueError(f"边 {edge_key} 已存在")
        
        edge = Edge(
            from_id=from_id,
            to_id=to_id,
            relative_pose=relative_pose.copy(),
            information=information.copy(),
            edge_type=EdgeType.ODOMETRY,
            timestamp=timestamp
        )
        
        self.edges[edge_key] = edge
        self.odometry_edges.append(edge_key)
    
    def add_loop_edge(
        self,
        from_id: int,
        to_id: int,
        relative_pose: np.ndarray,
        information: np.ndarray,
        timestamp: Optional[float] = None
    ):
        """
        添加回环边（非相邻帧约束）
        
        Args:
            from_id: 源节点ID
            to_id: 目标节点ID
            relative_pose: 相对位姿（4x4）
            information: 信息矩阵（6x6）
            timestamp: 时间戳（可选）
        
        Raises:
            ValueError: 如果节点不存在或边已存在
        """
        self._validate_edge_nodes(from_id, to_id)
        
        edge_key = (from_id, to_id)
        if edge_key in self.edges:
            raise ValueError(f"边 {edge_key} 已存在")
        
        edge = Edge(
            from_id=from_id,
            to_id=to_id,
            relative_pose=relative_pose.copy(),
            information=information.copy(),
            edge_type=EdgeType.LOOP,
            timestamp=timestamp
        )
        
        self.edges[edge_key] = edge
        self.loop_edges.append(edge_key)
        self.new_loop_count += 1
    
    def _validate_edge_nodes(self, from_id: int, to_id: int):
        """验证边的节点是否存在"""
        if from_id not in self.nodes:
            raise ValueError(f"源节点 {from_id} 不存在")
        if to_id not in self.nodes:
            raise ValueError(f"目标节点 {to_id} 不存在")
    
    def get_node(self, frame_id: int) -> Optional[Node]:
        """
        获取节点
        
        Args:
            frame_id: 帧ID
            
        Returns:
            Node对象，如果不存在返回None
        """
        return self.nodes.get(frame_id)
    
    def get_edge(self, from_id: int, to_id: int) -> Optional[Edge]:
        """
        获取边
        
        Args:
            from_id: 源节点ID
            to_id: 目标节点ID
            
        Returns:
            Edge对象，如果不存在返回None
        """
        return self.edges.get((from_id, to_id))
    
    def get_edges(self, edge_type: Optional[EdgeType] = None) -> List[Edge]:
        """
        获取所有边或特定类型的边
        
        Args:
            edge_type: 边类型过滤（None表示所有边）
            
        Returns:
            边列表
        """
        if edge_type is None:
            return list(self.edges.values())
        
        if edge_type == EdgeType.ODOMETRY:
            return [self.edges[key] for key in self.odometry_edges]
        elif edge_type == EdgeType.LOOP:
            return [self.edges[key] for key in self.loop_edges]
        else:
            return []
    
    def get_loop_edges(self) -> List[Tuple[int, int]]:
        """
        获取所有回环边的ID对
        
        Returns:
            回环边ID对列表 [(from_id, to_id), ...]
        """
        return self.loop_edges.copy()
    
    def get_nodes_by_time_range(
        self,
        start_time: float,
        end_time: float
    ) -> List[Node]:
        """
        按时间范围查询节点
        
        Args:
            start_time: 起始时间
            end_time: 结束时间
            
        Returns:
            时间范围内的节点列表
        """
        result = []
        for node in self.nodes.values():
            if node.timestamp is not None:
                if start_time <= node.timestamp <= end_time:
                    result.append(node)
        return result
    
    def has_new_loops(self, threshold: int = 1) -> bool:
        """
        检查是否有足够的新回环（用于触发优化）
        
        Args:
            threshold: 新回环数量阈值
            
        Returns:
            是否有足够的新回环
        """
        return self.new_loop_count >= threshold
    
    def reset_new_loop_count(self):
        """
        重置新回环计数（优化后调用）
        """
        self.last_optimization_loop_count = len(self.loop_edges)
        self.new_loop_count = 0
    
    def get_loop_count(self) -> int:
        """
        获取总回环数量
        
        Returns:
            回环边总数
        """
        return len(self.loop_edges)
    
    def update_node_pose(self, frame_id: int, new_pose: np.ndarray):
        """
        更新节点位姿（优化后调用）
        
        Args:
            frame_id: 帧ID
            new_pose: 新的4x4位姿矩阵
        
        Raises:
            ValueError: 如果节点不存在
        """
        if frame_id not in self.nodes:
            raise ValueError(f"节点 {frame_id} 不存在")
        
        self.nodes[frame_id].pose = new_pose.copy()
    
    def get_all_poses(self) -> Dict[int, np.ndarray]:
        """
        获取所有节点的位姿
        
        Returns:
            字典 {frame_id: pose}
        """
        return {fid: node.pose.copy() for fid, node in self.nodes.items()}
    
    def get_trajectory(self) -> List[np.ndarray]:
        """
        获取轨迹（按frame_id排序的位姿列表）
        
        Returns:
            位姿列表
        """
        sorted_ids = sorted(self.nodes.keys())
        return [self.nodes[fid].pose.copy() for fid in sorted_ids]
    
    def clear(self):
        """清空位姿图"""
        self.nodes.clear()
        self.edges.clear()
        self.odometry_edges.clear()
        self.loop_edges.clear()
        self.new_loop_count = 0
        self.last_optimization_loop_count = 0
    
    def get_statistics(self) -> Dict:
        """
        获取位姿图统计信息
        
        Returns:
            统计信息字典
        """
        return {
            'num_nodes': len(self.nodes),
            'num_edges': len(self.edges),
            'num_odometry_edges': len(self.odometry_edges),
            'num_loop_edges': len(self.loop_edges),
            'new_loop_count': self.new_loop_count,
            'num_fixed_nodes': sum(1 for node in self.nodes.values() if node.fixed)
        }
    
    def __len__(self) -> int:
        """返回节点数量"""
        return len(self.nodes)
    
    def __repr__(self) -> str:
        """字符串表示"""
        stats = self.get_statistics()
        return (
            f"PoseGraph("
            f"nodes={stats['num_nodes']}, "
            f"odometry_edges={stats['num_odometry_edges']}, "
            f"loop_edges={stats['num_loop_edges']})"
        )
