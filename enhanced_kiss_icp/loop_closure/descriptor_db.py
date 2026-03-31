"""
描述子数据库

管理所有关键帧的描述子和点云数据
"""

import numpy as np
from typing import List, Optional, Dict
from collections import OrderedDict


class DescriptorDatabase:
    """
    描述子数据库
    
    功能：
    1. 存储描述子和点云
    2. 快速检索相似描述子
    3. 管理内存（可选）
    """
    
    def __init__(self, max_size: Optional[int] = None):
        """
        初始化数据库
        
        Args:
            max_size: 最大存储数量（None表示无限制）
        """
        self.max_size = max_size
        
        # 存储结构
        self.descriptors: OrderedDict[int, np.ndarray] = OrderedDict()
        self.pointclouds: OrderedDict[int, np.ndarray] = OrderedDict()
        
        # 用于快速检索的索引（可选使用FAISS）
        self.use_faiss = False
        self.faiss_index = None
        self.id_mapping = []  # frame_id到FAISS索引的映射
        
        # 尝试导入FAISS
        try:
            import faiss
            self.use_faiss = True
            print("使用FAISS加速检索")
        except ImportError:
            print("未安装FAISS，使用numpy检索（较慢）")
    
    def add(
        self,
        frame_id: int,
        descriptor: np.ndarray,
        pointcloud: np.ndarray
    ):
        """
        添加新的描述子和点云
        
        Args:
            frame_id: 帧ID
            descriptor: 描述子向量
            pointcloud: 点云数据
        """
        # 检查是否超过最大容量
        if self.max_size and len(self.descriptors) >= self.max_size:
            # 删除最旧的条目
            oldest_id = next(iter(self.descriptors))
            self.descriptors.pop(oldest_id)
            self.pointclouds.pop(oldest_id)
        
        # 添加新条目
        self.descriptors[frame_id] = descriptor.copy()
        self.pointclouds[frame_id] = pointcloud.copy()
        
        # 更新FAISS索引
        if self.use_faiss:
            self._update_faiss_index()
    
    def query(
        self,
        descriptor: np.ndarray,
        top_k: int = 5,
        exclude_recent: int = 50,
        current_id: int = 0
    ) -> List[int]:
        """
        检索最相似的描述子
        
        Args:
            descriptor: 查询描述子
            top_k: 返回前k个结果
            exclude_recent: 排除最近的N帧
            current_id: 当前帧ID
            
        Returns:
            candidates: 候选帧ID列表
        """
        if len(self.descriptors) == 0:
            return []
        
        if self.use_faiss and self.faiss_index is not None:
            return self._query_faiss(descriptor, top_k, exclude_recent, current_id)
        else:
            return self._query_numpy(descriptor, top_k, exclude_recent, current_id)
    
    def _query_numpy(
        self,
        descriptor: np.ndarray,
        top_k: int,
        exclude_recent: int,
        current_id: int
    ) -> List[int]:
        """使用numpy进行检索（较慢但不需要额外依赖）"""
        # 计算所有描述子的距离
        distances = {}
        for frame_id, db_descriptor in self.descriptors.items():
            # 排除最近的帧
            if abs(frame_id - current_id) < exclude_recent:
                continue
            
            # 计算L2距离
            dist = np.linalg.norm(descriptor - db_descriptor)
            distances[frame_id] = dist
        
        # 排序并返回top_k
        sorted_ids = sorted(distances.keys(), key=lambda x: distances[x])
        return sorted_ids[:top_k]
    
    def _query_faiss(
        self,
        descriptor: np.ndarray,
        top_k: int,
        exclude_recent: int,
        current_id: int
    ) -> List[int]:
        """使用FAISS进行快速检索"""
        import faiss
        
        # 搜索
        query = descriptor.reshape(1, -1).astype(np.float32)
        distances, indices = self.faiss_index.search(query, min(top_k * 3, len(self.id_mapping)))
        
        # 过滤结果
        candidates = []
        for idx in indices[0]:
            if idx < 0 or idx >= len(self.id_mapping):
                continue
            
            frame_id = self.id_mapping[idx]
            
            # 排除最近的帧
            if abs(frame_id - current_id) < exclude_recent:
                continue
            
            candidates.append(frame_id)
            
            if len(candidates) >= top_k:
                break
        
        return candidates
    
    def _update_faiss_index(self):
        """更新FAISS索引"""
        import faiss
        
        # 收集所有描述子
        all_descriptors = []
        self.id_mapping = []
        
        for frame_id, descriptor in self.descriptors.items():
            all_descriptors.append(descriptor)
            self.id_mapping.append(frame_id)
        
        if len(all_descriptors) == 0:
            return
        
        # 转换为numpy数组
        descriptors_array = np.vstack(all_descriptors).astype(np.float32)
        
        # 创建FAISS索引
        dimension = descriptors_array.shape[1]
        self.faiss_index = faiss.IndexFlatL2(dimension)
        self.faiss_index.add(descriptors_array)
    
    def get_pointcloud(self, frame_id: int) -> Optional[np.ndarray]:
        """
        获取指定帧的点云
        
        Args:
            frame_id: 帧ID
            
        Returns:
            pointcloud: 点云数据，如果不存在返回None
        """
        return self.pointclouds.get(frame_id)
    
    def get_descriptor(self, frame_id: int) -> Optional[np.ndarray]:
        """
        获取指定帧的描述子
        
        Args:
            frame_id: 帧ID
            
        Returns:
            descriptor: 描述子，如果不存在返回None
        """
        return self.descriptors.get(frame_id)
    
    def __len__(self) -> int:
        """返回数据库大小"""
        return len(self.descriptors)
    
    def clear(self):
        """清空数据库"""
        self.descriptors.clear()
        self.pointclouds.clear()
        self.faiss_index = None
        self.id_mapping = []
    
    def get_statistics(self) -> Dict:
        """获取统计信息"""
        total_points = sum(pc.shape[0] for pc in self.pointclouds.values())
        avg_points = total_points / len(self.pointclouds) if self.pointclouds else 0
        
        return {
            'num_frames': len(self.descriptors),
            'total_points': total_points,
            'avg_points_per_frame': avg_points,
            'descriptor_dim': next(iter(self.descriptors.values())).shape[0] if self.descriptors else 0,
            'using_faiss': self.use_faiss
        }
