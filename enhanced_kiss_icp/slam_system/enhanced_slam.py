"""
增强的KISS-ICP SLAM系统

集成回环检测和位姿图优化
"""

import numpy as np
from typing import Optional, Dict, List
import logging
import time

# 配置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class EnhancedKissICP:
    """
    增强的KISS-ICP SLAM系统
    
    集成：
    1. KISS-ICP前端里程计
    2. LCR-Net回环检测
    3. g2o位姿图优化
    """
    
    def __init__(self, config: dict):
        """
        初始化SLAM系统
        
        Args:
            config: 配置字典，包含：
                - enable_loop_closure: 是否启用回环检测
                - enable_pose_graph: 是否启用位姿图优化
                - keyframe_interval: 关键帧间隔
                - loop_closure: 回环检测配置
                - pose_graph: 位姿图优化配置
        """
        self.config = config
        
        # 1. 初始化KISS-ICP前端
        self._init_odometry()
        
        # 2. 初始化回环检测器
        self.enable_loop_closure = config.get('enable_loop_closure', True)
        if self.enable_loop_closure:
            from loop_closure.detector import LoopDetector
            self.loop_detector = LoopDetector(config['loop_closure'])
            logger.info("✓ 回环检测器已启用")
        else:
            self.loop_detector = None
            logger.info("✗ 回环检测器已禁用")
        
        # 3. 初始化位姿图
        self.enable_pose_graph = config.get('enable_pose_graph', True)
        if self.enable_pose_graph:
            from pose_graph.graph import PoseGraph
            from pose_graph.optimizer import create_optimizer
            
            self.pose_graph = PoseGraph()
            self.optimizer = create_optimizer(
                use_robust_kernel=True,
                verbose=False
            )
            logger.info("✓ 位姿图优化已启用")
        else:
            self.pose_graph = None
            self.optimizer = None
            logger.info("✗ 位姿图优化已禁用")
        
        # 4. 状态管理
        self.frame_id = 0
        self.keyframe_ids = []
        self.trajectory = []  # 所有帧的位姿
        self.keyframe_poses = {}  # 关键帧位姿
        self.loop_closures = []  # 检测到的回环
        
        # 5. 配置参数
        self.keyframe_interval = config.get('keyframe_interval', 10)
        
        # 6. 统计信息
        self.stats = {
            'total_frames': 0,
            'keyframes': 0,
            'loops_detected': 0,
            'loops_verified': 0,
            'optimizations': 0,
            'avg_frame_time': 0.0,
            'avg_loop_time': 0.0
        }
        
        logger.info("=" * 80)
        logger.info("增强的KISS-ICP SLAM系统已初始化")
        logger.info(f"  回环检测: {'启用' if self.enable_loop_closure else '禁用'}")
        logger.info(f"  位姿图优化: {'启用' if self.enable_pose_graph else '禁用'}")
        logger.info(f"  关键帧间隔: {self.keyframe_interval}")
        logger.info("=" * 80)
    
    def _init_odometry(self):
        """初始化KISS-ICP里程计"""
        try:
            from kiss_icp.kiss_icp import KissICP
            from kiss_icp.config import KISSConfig
            
            kiss_config = KISSConfig()
            # 设置默认的voxel_size（必需参数）
            kiss_config.mapping.voxel_size = 1.0
            
            # 可以在这里调整KISS-ICP配置
            if 'odometry' in self.config:
                odom_cfg = self.config['odometry']
                kiss_config.data.max_range = odom_cfg.get('max_range', 100.0)
                kiss_config.data.min_range = odom_cfg.get('min_range', 5.0)
                kiss_config.data.deskew = odom_cfg.get('deskew', False)
                # 允许覆盖voxel_size
                kiss_config.mapping.voxel_size = odom_cfg.get('voxel_size', 1.0)
            
            self.odometry = KissICP(kiss_config)
            logger.info("✓ KISS-ICP里程计已初始化")
            
        except ImportError:
            logger.warning("KISS-ICP未安装，使用简化里程计")
            self.odometry = None
    
    def process_frame(
        self,
        pointcloud: np.ndarray,
        timestamps: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """
        处理一帧点云
        
        Args:
            pointcloud: 点云数据 (N, 3)
            timestamps: 时间戳 (N,) 可选
            
        Returns:
            pose: 4x4位姿矩阵
        """
        start_time = time.time()
        
        # 1. 前端里程计
        if self.odometry is not None:
            # KISS-ICP需要每个点的时间戳数组，不是单个值
            if timestamps is None or isinstance(timestamps, (int, float)):
                timestamps = np.zeros(len(pointcloud), dtype=np.float64)
            
            source, keypoints = self.odometry.register_frame(pointcloud, timestamps)
            odom_pose = self.odometry.last_pose.copy()
        else:
            # 简化版：使用单位矩阵
            source = pointcloud
            odom_pose = np.eye(4)
            if len(self.trajectory) > 0:
                odom_pose = self.trajectory[-1].copy()
        
        # 2. 添加到轨迹
        self.trajectory.append(odom_pose)
        
        # 3. 位姿图管理
        if self.enable_pose_graph:
            self.pose_graph.add_node(
                self.frame_id,
                odom_pose,
                fixed=(self.frame_id == 0)
            )
            
            # 添加里程计边
            if self.frame_id > 0:
                relative_pose = self._compute_relative_pose(
                    self.trajectory[-2],
                    odom_pose
                )
                
                # 里程计边的高置信度
                information = np.eye(6) * 100.0
                
                self.pose_graph.add_odometry_edge(
                    self.frame_id - 1,
                    self.frame_id,
                    relative_pose,
                    information
                )
        
        # 4. 关键帧处理
        if self._is_keyframe():
            self.keyframe_ids.append(self.frame_id)
            self.keyframe_poses[self.frame_id] = odom_pose.copy()
            self.stats['keyframes'] += 1
            
            # 5. 回环检测
            if self.enable_loop_closure:
                self._handle_loop_closure(source)
        
        # 更新统计
        frame_time = time.time() - start_time
        self.stats['total_frames'] += 1
        self.stats['avg_frame_time'] = (
            (self.stats['avg_frame_time'] * (self.stats['total_frames'] - 1) + 
             frame_time) / self.stats['total_frames']
        )
        
        self.frame_id += 1
        return odom_pose
    
    def _is_keyframe(self) -> bool:
        """判断是否为关键帧"""
        return self.frame_id % self.keyframe_interval == 0
    
    def _handle_loop_closure(self, pointcloud: np.ndarray):
        """
        处理回环检测
        
        Args:
            pointcloud: 当前帧点云
        """
        start_time = time.time()
        
        # 1. 检测候选帧
        candidates = self.loop_detector.detect(pointcloud, self.frame_id)
        
        if not candidates:
            return
        
        self.stats['loops_detected'] += len(candidates)
        logger.info(f"帧 {self.frame_id}: 检测到 {len(candidates)} 个回环候选")
        
        # 2. 验证并添加回环约束
        for candidate_id in candidates:
            is_valid, relative_pose, confidence = self.loop_detector.verify_and_register(
                self.frame_id,
                candidate_id
            )
            
            if is_valid:
                self.stats['loops_verified'] += 1
                logger.info(
                    f"✓ 回环验证成功: {self.frame_id} <-> {candidate_id} "
                    f"(置信度: {confidence:.2f})"
                )
                
                # 记录回环
                self.loop_closures.append({
                    'query_id': self.frame_id,
                    'match_id': candidate_id,
                    'relative_pose': relative_pose,
                    'confidence': confidence
                })
                
                # 添加回环边到位姿图
                if self.enable_pose_graph:
                    # 回环边的置信度较低
                    information = np.eye(6) * (50.0 * confidence)
                    
                    self.pose_graph.add_loop_edge(
                        candidate_id,
                        self.frame_id,
                        relative_pose,
                        information
                    )
                    
                    # 累积回环，每10个回环才优化一次（降低频率）
                    if self.stats['loops_verified'] % 10 == 0:
                        self._optimize_trajectory()
        
        # 更新统计
        loop_time = time.time() - start_time
        self.stats['avg_loop_time'] = (
            (self.stats['avg_loop_time'] * (self.stats['loops_detected'] - len(candidates)) + 
             loop_time) / max(1, self.stats['loops_detected'])
        )
    
    def _optimize_trajectory(self):
        """优化轨迹"""
        if not self.enable_pose_graph:
            return
        
        self.stats['optimizations'] += 1
        logger.info(f"执行第 {self.stats['optimizations']} 次位姿图优化...")
        
        # 执行优化
        optimized_poses = self.optimizer.optimize(
            self.pose_graph,
            iterations=5
        )
        
        # 更新轨迹
        for frame_id, pose in optimized_poses.items():
            if frame_id < len(self.trajectory):
                self.trajectory[frame_id] = pose
            if frame_id in self.keyframe_poses:
                self.keyframe_poses[frame_id] = pose
        
        logger.info("✓ 优化完成")
    
    def _compute_relative_pose(
        self,
        pose1: np.ndarray,
        pose2: np.ndarray
    ) -> np.ndarray:
        """
        计算相对位姿
        
        Args:
            pose1: 起始位姿
            pose2: 目标位姿
            
        Returns:
            relative_pose: 从pose1到pose2的相对位姿
        """
        return np.linalg.inv(pose1) @ pose2
    
    def get_trajectory(self) -> np.ndarray:
        """
        获取完整轨迹
        
        Returns:
            trajectory: (N, 4, 4) 位姿数组
        """
        return np.array(self.trajectory)
    
    def get_keyframe_trajectory(self) -> Dict[int, np.ndarray]:
        """
        获取关键帧轨迹
        
        Returns:
            keyframe_poses: {frame_id: 4x4 pose}
        """
        return self.keyframe_poses.copy()
    
    def get_loop_closures(self) -> List[Dict]:
        """
        获取检测到的回环
        
        Returns:
            loop_closures: 回环列表
        """
        return self.loop_closures.copy()
    
    def get_statistics(self) -> Dict:
        """
        获取统计信息
        
        Returns:
            stats: 统计字典
        """
        stats = self.stats.copy()
        
        # 添加额外统计
        if self.loop_detector is not None:
            stats['loop_detector'] = self.loop_detector.get_statistics()
        
        if self.pose_graph is not None:
            stats['pose_graph'] = {
                'nodes': len(self.pose_graph.nodes),
                'edges': len(self.pose_graph.edges),
                'loop_edges': sum(
                    1 for e in self.pose_graph.edges.values()
                    if e.edge_type == 'loop'
                )
            }
        
        return stats
    
    def save_trajectory(self, filepath: str, format: str = 'kitti'):
        """
        保存轨迹到文件
        
        Args:
            filepath: 输出文件路径
            format: 格式 ('kitti', 'tum', 'numpy')
        """
        trajectory = self.get_trajectory()
        
        if format == 'kitti':
            self._save_kitti_format(trajectory, filepath)
        elif format == 'tum':
            self._save_tum_format(trajectory, filepath)
        elif format == 'numpy':
            np.save(filepath, trajectory)
        else:
            raise ValueError(f"未知格式: {format}")
        
        logger.info(f"轨迹已保存到: {filepath}")
    
    def _save_kitti_format(self, trajectory: np.ndarray, filepath: str):
        """保存为KITTI格式（3x4矩阵，每行一帧）"""
        with open(filepath, 'w') as f:
            for pose in trajectory:
                # 提取3x4矩阵
                pose_3x4 = pose[:3, :].flatten()
                line = ' '.join([f'{x:.6f}' for x in pose_3x4])
                f.write(line + '\n')
    
    def _save_tum_format(self, trajectory: np.ndarray, filepath: str):
        """保存为TUM格式（时间戳 tx ty tz qx qy qz qw）"""
        from scipy.spatial.transform import Rotation
        
        with open(filepath, 'w') as f:
            for i, pose in enumerate(trajectory):
                # 提取平移
                t = pose[:3, 3]
                
                # 提取旋转（转换为四元数）
                R = pose[:3, :3]
                quat = Rotation.from_matrix(R).as_quat()  # [x, y, z, w]
                
                # 写入
                line = f"{i} {t[0]:.6f} {t[1]:.6f} {t[2]:.6f} " \
                       f"{quat[0]:.6f} {quat[1]:.6f} {quat[2]:.6f} {quat[3]:.6f}"
                f.write(line + '\n')
    
    def reset(self):
        """重置SLAM系统"""
        if self.odometry is not None:
            # 重新初始化KISS-ICP
            self._init_odometry()
        
        if self.loop_detector is not None:
            self.loop_detector.reset()
        
        if self.pose_graph is not None:
            from ..pose_graph.graph import PoseGraph
            self.pose_graph = PoseGraph()
        
        self.frame_id = 0
        self.keyframe_ids = []
        self.trajectory = []
        self.keyframe_poses = {}
        self.loop_closures = []
        
        self.stats = {
            'total_frames': 0,
            'keyframes': 0,
            'loops_detected': 0,
            'loops_verified': 0,
            'optimizations': 0,
            'avg_frame_time': 0.0,
            'avg_loop_time': 0.0
        }
        
        logger.info("SLAM系统已重置")

    def get_stats(self) -> dict:
        """
        获取统计信息
        
        Returns:
            stats: 统计信息字典
        """
        return self.stats.copy()
