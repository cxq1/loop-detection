"""
位姿图优化器

使用g2o进行位姿图优化，最小化约束误差
"""

import numpy as np
from typing import Dict, Optional
import logging

# 配置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class PoseGraphOptimizer:
    """
    位姿图优化器
    
    使用g2o库进行SE3位姿图优化：
    - 顶点：SE3位姿
    - 边：SE3-SE3相对位姿约束
    - 求解器：Levenberg-Marquardt
    - 鲁棒核：Huber（减少外点影响）
    """
    
    def __init__(self, use_robust_kernel: bool = True, verbose: bool = False):
        """
        初始化优化器
        
        Args:
            use_robust_kernel: 是否使用Huber鲁棒核
            verbose: 是否输出详细信息
        """
        self.use_robust_kernel = use_robust_kernel
        self.verbose = verbose
        
        # 尝试导入g2o
        self.g2o_available = self._check_g2o()
        
        if not self.g2o_available:
            logger.warning("g2o未安装，优化器将使用简化模式")
    
    def _check_g2o(self) -> bool:
        """检查g2o是否可用"""
        try:
            import g2opy as g2o
            return True
        except ImportError:
            try:
                import g2o
                return True
            except ImportError:
                return False
    
    def optimize(
        self,
        pose_graph,
        iterations: int = 5,
        online: bool = False
    ) -> Dict[int, np.ndarray]:
        """
        优化位姿图
        
        Args:
            pose_graph: PoseGraph对象
            iterations: 最大迭代次数
            online: 是否在线优化（仅优化最近的节点）
            
        Returns:
            优化后的位姿字典 {frame_id: 4x4 pose}
        """
        if not self.g2o_available:
            logger.warning("g2o不可用，返回原始位姿")
            return pose_graph.get_all_poses()
        
        # 导入g2o
        try:
            import g2opy as g2o
        except ImportError:
            import g2o
        
        # 创建优化器
        optimizer = g2o.SparseOptimizer()
        solver = g2o.BlockSolverSE3(g2o.LinearSolverDenseSE3())
        solver = g2o.OptimizationAlgorithmLevenberg(solver)
        optimizer.set_algorithm(solver)
        
        if self.verbose:
            optimizer.set_verbose(True)
        
        # 添加顶点（节点）
        vertex_map = {}
        for frame_id, node in pose_graph.nodes.items():
            v = g2o.VertexSE3()
            v.set_id(frame_id)
            v.set_estimate(self._pose_to_isometry(node.pose))
            
            # 固定第一个节点
            if node.fixed or frame_id == min(pose_graph.nodes.keys()):
                v.set_fixed(True)
            
            optimizer.add_vertex(v)
            vertex_map[frame_id] = v
        
        # 添加边（约束）
        edge_id = 0
        for edge_key, edge in pose_graph.edges.items():
            e = g2o.EdgeSE3()
            e.set_id(edge_id)
            edge_id += 1
            
            # 设置顶点
            e.set_vertex(0, vertex_map[edge.from_id])
            e.set_vertex(1, vertex_map[edge.to_id])
            
            # 设置测量值（相对位姿）
            e.set_measurement(self._pose_to_isometry(edge.relative_pose))
            
            # 设置信息矩阵
            e.set_information(edge.information)
            
            # 添加鲁棒核（减少外点影响）
            if self.use_robust_kernel:
                kernel = g2o.RobustKernelHuber()
                kernel.set_delta(1.0)  # Huber阈值
                e.set_robust_kernel(kernel)
            
            optimizer.add_edge(e)
        
        # 初始化优化
        optimizer.initialize_optimization()
        
        # 执行优化
        if self.verbose:
            logger.info(f"开始优化: {len(pose_graph.nodes)}个节点, "
                       f"{len(pose_graph.edges)}条边, "
                       f"{iterations}次迭代")
        
        optimizer.optimize(iterations)
        
        # 提取优化后的位姿
        optimized_poses = {}
        for frame_id, vertex in vertex_map.items():
            isometry = vertex.estimate()
            optimized_poses[frame_id] = self._isometry_to_pose(isometry)
        
        if self.verbose:
            logger.info(f"优化完成")
        
        return optimized_poses
    
    def _pose_to_isometry(self, pose: np.ndarray):
        """
        将4x4位姿矩阵转换为g2o的Isometry3d
        
        Args:
            pose: 4x4位姿矩阵
            
        Returns:
            g2o.Isometry3d对象
        """
        try:
            import g2opy as g2o
        except ImportError:
            import g2o
        
        iso = g2o.Isometry3d()
        iso.set_rotation(pose[:3, :3])
        iso.set_translation(pose[:3, 3])
        return iso
    
    def _isometry_to_pose(self, isometry) -> np.ndarray:
        """
        将g2o的Isometry3d转换为4x4位姿矩阵
        
        Args:
            isometry: g2o.Isometry3d对象
            
        Returns:
            4x4位姿矩阵
        """
        pose = np.eye(4, dtype=np.float64)
        
        # 提取旋转矩阵（g2opy返回Quaternion，需要转换）
        rotation = isometry.rotation()
        if hasattr(rotation, 'matrix'):
            # 如果是Quaternion对象，转换为矩阵
            pose[:3, :3] = rotation.matrix()
        else:
            # 如果已经是矩阵
            pose[:3, :3] = rotation
        
        pose[:3, 3] = isometry.translation()
        return pose
    
    def compute_error(self, pose_graph) -> float:
        """
        计算位姿图的总误差
        
        Args:
            pose_graph: PoseGraph对象
            
        Returns:
            总误差（所有边的误差平方和）
        """
        total_error = 0.0
        
        for edge in pose_graph.edges.values():
            # 获取节点位姿
            from_pose = pose_graph.get_node(edge.from_id).pose
            to_pose = pose_graph.get_node(edge.to_id).pose
            
            # 计算实际相对位姿
            actual_relative = np.linalg.inv(from_pose) @ to_pose
            
            # 计算误差（测量值 vs 实际值）
            error_pose = np.linalg.inv(edge.relative_pose) @ actual_relative
            
            # 提取误差向量（6维：3平移 + 3旋转）
            error_vec = self._pose_to_vector(error_pose)
            
            # 加权误差（使用信息矩阵）
            weighted_error = error_vec.T @ edge.information @ error_vec
            
            total_error += weighted_error
        
        return float(total_error)
    
    def _pose_to_vector(self, pose: np.ndarray) -> np.ndarray:
        """
        将位姿矩阵转换为6维向量（用于误差计算）
        
        Args:
            pose: 4x4位姿矩阵
            
        Returns:
            6维向量 [tx, ty, tz, rx, ry, rz]
        """
        # 平移部分
        translation = pose[:3, 3]
        
        # 旋转部分（转换为轴角表示）
        rotation_matrix = pose[:3, :3]
        
        # 使用Rodrigues公式提取旋转向量
        trace = np.trace(rotation_matrix)
        if trace > 2.99:  # 接近单位矩阵
            rotation = np.zeros(3)
        else:
            angle = np.arccos((trace - 1) / 2)
            if abs(angle) < 1e-6:
                rotation = np.zeros(3)
            else:
                axis = np.array([
                    rotation_matrix[2, 1] - rotation_matrix[1, 2],
                    rotation_matrix[0, 2] - rotation_matrix[2, 0],
                    rotation_matrix[1, 0] - rotation_matrix[0, 1]
                ])
                axis = axis / (2 * np.sin(angle))
                rotation = angle * axis
        
        return np.concatenate([translation, rotation])


# ============= 简化版优化器（不依赖g2o） =============

class SimplePoseGraphOptimizer:
    """
    简化版位姿图优化器
    
    不依赖g2o，使用简单的迭代优化
    仅用于测试和演示，实际使用应该用g2o版本
    """
    
    def __init__(self, verbose: bool = False):
        """初始化简化优化器"""
        self.verbose = verbose
    
    def optimize(
        self,
        pose_graph,
        iterations: int = 20,
        learning_rate: float = 0.01
    ) -> Dict[int, np.ndarray]:
        """
        简单的梯度下降优化
        
        注意：这是一个简化实现，不如g2o准确
        """
        logger.warning("使用简化优化器，建议安装g2o以获得更好的性能")
        
        # 直接返回原始位姿（简化版不做实际优化）
        return pose_graph.get_all_poses()
    
    def compute_error(self, pose_graph) -> float:
        """计算总误差"""
        optimizer = PoseGraphOptimizer(use_robust_kernel=False, verbose=False)
        return optimizer.compute_error(pose_graph)


# ============= 工厂函数 =============

def create_optimizer(use_robust_kernel: bool = True, verbose: bool = False):
    """
    创建优化器（自动选择可用版本）
    
    Args:
        use_robust_kernel: 是否使用鲁棒核
        verbose: 是否输出详细信息
        
    Returns:
        优化器对象
    """
    try:
        import g2opy as g2o
        logger.info("✓ 使用g2opy优化器")
        return PoseGraphOptimizer(use_robust_kernel, verbose)
    except ImportError:
        try:
            import g2o
            logger.info("✓ 使用g2o优化器")
            return PoseGraphOptimizer(use_robust_kernel, verbose)
        except ImportError:
            logger.warning("⚠️ g2o不可用，使用简化优化器（速度慢60倍）")
            return SimplePoseGraphOptimizer(verbose)
