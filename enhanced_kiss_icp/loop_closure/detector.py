"""
回环检测器 - 核心模块

功能：
1. 管理描述子数据库
2. 检测回环候选帧
3. 验证回环并计算相对位姿
"""

import numpy as np
from typing import List, Tuple, Optional, Dict
import time


class LoopDetector:
    """
    回环检测器
    
    集成你的LCR-Net改进方法，实现：
    - 描述子提取
    - 候选帧检索
    - 回环验证
    - 相对位姿估计
    """
    
    def __init__(self, config: dict):
        """
        初始化回环检测器
        
        Args:
            config: 配置字典，包含：
                - model_path: LCR-Net模型路径
                - min_loop_interval: 最小回环间隔（帧数）
                - distance_threshold: 距离阈值（米）
                - top_k: 检索候选帧数量
                - verification_threshold: 验证阈值
        """
        self.config = config
        
        # 从你的LCR-Net代码导入模型
        # TODO: 替换为你的实际模型路径
        from .lcrnet_wrapper import LCRNetWrapper
        self.lcrnet = LCRNetWrapper(config['model_path'])
        
        # 描述子数据库
        from .descriptor_db import DescriptorDatabase
        self.descriptor_db = DescriptorDatabase()
        
        # 配置参数
        self.min_loop_interval = config.get('min_loop_interval', 50)
        self.distance_threshold = config.get('max_translation_m', 150.0)  # 放宽到150m
        self.top_k = config.get('top_k', 5)
        self.verification_threshold = config.get('min_confidence', 0.15)  # 降低到0.15
        
        # 统计信息
        self.stats = {
            'total_detections': 0,
            'valid_loops': 0,
            'false_positives': 0,
            'avg_detection_time': 0.0
        }
        
    def detect(self, pointcloud: np.ndarray, frame_id: int) -> List[int]:
        """
        检测回环候选帧
        
        Args:
            pointcloud: 当前帧点云 (N, 3)
            frame_id: 当前帧ID
            
        Returns:
            candidates: 候选帧ID列表
        """
        start_time = time.time()
        
        # 1. 提取描述子
        descriptor = self.lcrnet.extract_descriptor(pointcloud)
        
        # 2. 存入数据库
        self.descriptor_db.add(frame_id, descriptor, pointcloud)
        
        # 3. 检索候选帧
        # 排除最近的帧（避免短期回环）
        candidates = self.descriptor_db.query(
            descriptor,
            top_k=self.top_k,
            exclude_recent=self.min_loop_interval,
            current_id=frame_id
        )
        
        # 更新统计
        detection_time = time.time() - start_time
        self.stats['total_detections'] += 1
        self.stats['avg_detection_time'] = (
            (self.stats['avg_detection_time'] * (self.stats['total_detections'] - 1) + 
             detection_time) / self.stats['total_detections']
        )
        
        return candidates
    
    def verify_and_register(
        self,
        query_id: int,
        candidate_id: int
    ) -> Tuple[bool, Optional[np.ndarray], float]:
        """
        验证回环并计算相对位姿
        
        Args:
            query_id: 查询帧ID
            candidate_id: 候选帧ID
            
        Returns:
            is_valid: 是否是有效回环
            relative_pose: 4x4相对位姿矩阵（如果有效）
            confidence: 置信度分数
        """
        # 1. 获取点云
        query_pc = self.descriptor_db.get_pointcloud(query_id)
        candidate_pc = self.descriptor_db.get_pointcloud(candidate_id)
        
        if query_pc is None or candidate_pc is None:
            return False, None, 0.0
        
        # 2. 使用LCR-Net进行配准
        relative_pose, confidence = self.lcrnet.register(
            query_pc, candidate_pc
        )
        
        # 3. 几何验证
        is_valid = self._geometric_verification(
            relative_pose, confidence
        )
        
        # 4. 更新统计
        if is_valid:
            self.stats['valid_loops'] += 1
        else:
            self.stats['false_positives'] += 1
        
        return is_valid, relative_pose, confidence
    
    def _geometric_verification(
        self,
        pose: np.ndarray,
        confidence: float
    ) -> bool:
        """
        几何一致性检验
        
        检查：
        1. 旋转误差是否合理
        2. 平移距离是否合理
        3. 置信度是否足够高
        
        Args:
            pose: 4x4位姿矩阵
            confidence: 置信度分数
            
        Returns:
            is_valid: 是否通过验证
        """
        # 1. 检查置信度
        if confidence < self.verification_threshold:
            print(f"  验证失败: 置信度 {confidence:.3f} < {self.verification_threshold}")
            return False
        
        # 2. 检查旋转误差 (放宽到60度)
        rotation_error = self._compute_rotation_error(pose)
        if rotation_error > 60.0:  # 度 - 放宽限制
            print(f"  验证失败: 旋转误差 {rotation_error:.1f}° > 60°")
            return False
        
        # 3. 检查平移距离
        translation_norm = np.linalg.norm(pose[:3, 3])
        if translation_norm > self.distance_threshold:
            print(f"  验证失败: 平移距离 {translation_norm:.1f}m > {self.distance_threshold}m")
            return False
        
        print(f"  验证成功: 置信度={confidence:.3f}, 旋转={rotation_error:.1f}°, 平移={translation_norm:.1f}m")
        return True
    
    def _compute_rotation_error(self, pose: np.ndarray) -> float:
        """
        计算旋转误差（度）
        
        Args:
            pose: 4x4位姿矩阵
            
        Returns:
            error: 旋转误差（度）
        """
        R = pose[:3, :3]
        trace = np.trace(R)
        # 避免数值误差
        trace = np.clip(trace, -1.0, 3.0)
        angle = np.arccos((trace - 1) / 2)
        return np.degrees(angle)
    
    def get_statistics(self) -> Dict:
        """获取统计信息"""
        return {
            **self.stats,
            'success_rate': (
                self.stats['valid_loops'] / 
                max(1, self.stats['valid_loops'] + self.stats['false_positives'])
            ),
            'database_size': len(self.descriptor_db)
        }
    
    def reset(self):
        """重置检测器"""
        self.descriptor_db.clear()
        self.stats = {
            'total_detections': 0,
            'valid_loops': 0,
            'false_positives': 0,
            'avg_detection_time': 0.0
        }
