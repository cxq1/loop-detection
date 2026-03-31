"""
LCR-Net模型包装器

将你的LCR-Net改进模型包装成统一接口
"""

import numpy as np
import torch
import sys
import os
from typing import Tuple, Optional
from pathlib import Path

# Add LCR-Net to path
# __file__ is in: enhanced_kiss_icp/loop_closure/lcrnet_wrapper.py
# We need to go up to project root, then into LCR-Net-main
# But we're already in LCR-Net-main, so just go up 3 levels to get project root
PROJECT_ROOT = Path(__file__).parent.parent.parent
LCRNET_PATH = PROJECT_ROOT / "LCR-Net-main"

# If LCR-Net-main doesn't exist at that path, we might already be in it
if not LCRNET_PATH.exists():
    # We're probably already in LCR-Net-main, so use PROJECT_ROOT directly
    LCRNET_PATH = PROJECT_ROOT

if str(LCRNET_PATH) not in sys.path:
    sys.path.insert(0, str(LCRNET_PATH))

# Import LCR-Net modules
# Note: grid_subsample and radius_search are imported inside _precompute_data_stack_mode
# to avoid circular import issues


class LCRNetWrapper:
    """
    LCR-Net模型包装器
    
    提供统一接口：
    1. extract_descriptor: 提取全局描述子
    2. register: 点云配准，输出相对位姿
    """
    
    def __init__(self, model_path: str, device: str = 'cuda'):
        """
        初始化LCR-Net模型
        
        Args:
            model_path: 模型权重路径
            device: 'cuda' 或 'cpu'
        """
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        
        # Configuration - 先初始化默认配置
        self.voxel_size = 0.3  # Voxel size for downsampling
        self.descriptor_dim = 256  # Feature dimension from transformer
        self.config = None  # Will be set in _load_model
        
        # Load model
        self.model = self._load_model(model_path)
        if self.model is not None:
            self.model.eval()
        
        if self.model is not None:
            print(f"LCR-Net模型已加载到 {self.device}")
        else:
            print(f"LCR-Net模型未加载，使用fallback模式进行测试")
        
    def _load_model(self, model_path: str):
        """
        加载LCR-Net模型
        """
        try:
            # Import LCR-Net model and config
            from experiments.lcrnet.model_family.LCRNet import create_model
            from experiments.lcrnet.config_reg import make_cfg
            
            print("Loading LCR-Net configuration...")
            cfg = make_cfg()
            
            # Disable visualization
            cfg.vis = False
            
            # 添加缺失的配置
            if not hasattr(cfg, 'neighbor_limits'):
                cfg.neighbor_limits = [30, 30, 30, 30]
            
            # 保存配置到self
            self.config = cfg
            
            print("Creating LCR-Net model...")
            model = create_model(cfg)
            
            # Load weights if path provided and exists
            if model_path and os.path.exists(model_path):
                print(f"Loading model weights from {model_path}")
                checkpoint = torch.load(model_path, map_location=self.device)
                
                # Handle different checkpoint formats
                if 'model_state_dict' in checkpoint:
                    state_dict = checkpoint['model_state_dict']
                elif 'state_dict' in checkpoint:
                    state_dict = checkpoint['state_dict']
                else:
                    state_dict = checkpoint
                
                # Load state dict
                model.load_state_dict(state_dict, strict=False)
                print("OK Model weights loaded successfully")
            else:
                print(f"Warning: Model path '{model_path}' not found.")
                print("Using random initialization for testing.")
            
            model.to(self.device)
            return model
            
        except Exception as e:
            print(f"X Error loading LCR-Net model: {e}")
            import traceback
            traceback.print_exc()
            print("\nFalling back to dummy model for testing")
            return None
    
    def extract_descriptor(self, pointcloud: np.ndarray) -> np.ndarray:
        """
        提取全局描述子
        
        Args:
            pointcloud: 点云数据 (N, 3)
            
        Returns:
            descriptor: 全局描述子向量 (D,)
        """
        if self.model is None:
            # Fallback: use geometric features as descriptor
            return self._extract_geometric_descriptor(pointcloud)
        
        # Preprocess point cloud - create data dict for single point cloud
        data_dict = self._preprocess_single_pointcloud(pointcloud)
        
        with torch.no_grad():
            try:
                # Run keypoint detection to get coarse features
                vote_dict, feats_list, pos_feats_c, anc_feats_c = self.model.KeypointDetection(data_dict)
                
                # Use GlobalDescriptionHEAD to extract descriptor
                # pos_feats_c is the feature for the input point cloud
                descriptor = self.model.GlobalDescritionHEAD(pos_feats_c)  # (1, 256)
                
                # Convert to numpy and squeeze
                descriptor = descriptor.squeeze(0).cpu().numpy().astype(np.float32)
                
                return descriptor
                
            except Exception as e:
                print(f"Error in descriptor extraction: {e}")
                import traceback
                traceback.print_exc()
                # Fallback to geometric descriptor
                return self._extract_geometric_descriptor(pointcloud)
    
    def _extract_geometric_descriptor(self, pointcloud: np.ndarray) -> np.ndarray:
        """
        提取几何特征描述子 (fallback方法)
        使用点云的统计特征和空间分布特征
        
        Args:
            pointcloud: 点云数据 (N, 3)
            
        Returns:
            descriptor: 几何描述子 (256,)
        """
        # 下采样到固定数量的点
        if len(pointcloud) > 4096:
            indices = np.random.choice(len(pointcloud), 4096, replace=False)
            pc = pointcloud[indices]
        else:
            pc = pointcloud
        
        # 中心化
        centroid = np.mean(pc, axis=0)
        pc_centered = pc - centroid
        
        # 1. 全局统计特征 (12维)
        mean_xyz = np.mean(pc_centered, axis=0)  # 3
        std_xyz = np.std(pc_centered, axis=0)    # 3
        min_xyz = np.min(pc_centered, axis=0)    # 3
        max_xyz = np.max(pc_centered, axis=0)    # 3
        
        # 2. 距离统计 (8维)
        distances = np.linalg.norm(pc_centered, axis=1)
        dist_mean = np.mean(distances)
        dist_std = np.std(distances)
        dist_min = np.min(distances)
        dist_max = np.max(distances)
        dist_percentiles = np.percentile(distances, [25, 50, 75, 90])
        
        # 3. 协方差矩阵特征 (6维)
        cov = np.cov(pc_centered.T)
        eigenvalues = np.linalg.eigvalsh(cov)
        eigenvalues = np.sort(eigenvalues)[::-1]  # 降序
        # 特征值比率
        e1, e2, e3 = eigenvalues[0], eigenvalues[1], eigenvalues[2]
        linearity = (e1 - e2) / (e1 + 1e-10)
        planarity = (e2 - e3) / (e1 + 1e-10)
        sphericity = e3 / (e1 + 1e-10)
        
        # 4. 空间分布直方图 (64维: 4x4x4网格)
        # 将点云划分到4x4x4的网格中
        grid_size = 4
        bounds = np.array([min_xyz, max_xyz]).T
        ranges = bounds[:, 1] - bounds[:, 0]
        ranges[ranges < 1e-6] = 1.0  # 避免除零
        
        # 计算每个点所在的网格索引
        grid_indices = ((pc_centered - min_xyz) / ranges * (grid_size - 1)).astype(int)
        grid_indices = np.clip(grid_indices, 0, grid_size - 1)
        
        # 统计每个网格的点数
        hist = np.zeros((grid_size, grid_size, grid_size))
        for idx in grid_indices:
            hist[idx[0], idx[1], idx[2]] += 1
        
        # 归一化
        hist = hist.flatten() / (len(pc) + 1e-10)
        
        # 5. 高度分布特征 (16维)
        z_values = pc_centered[:, 2]
        z_hist, _ = np.histogram(z_values, bins=16, range=(min_xyz[2], max_xyz[2]))
        z_hist = z_hist.astype(float) / (len(pc) + 1e-10)
        
        # 6. 径向分布特征 (16维)
        r_hist, _ = np.histogram(distances, bins=16, range=(dist_min, dist_max))
        r_hist = r_hist.astype(float) / (len(pc) + 1e-10)
        
        # 7. 法向量统计 (如果点足够多) (32维)
        normal_features = np.zeros(32)
        if len(pc) > 100:
            # 简单的法向量估计：使用最近邻
            from scipy.spatial import cKDTree
            tree = cKDTree(pc_centered)
            k = min(20, len(pc))
            _, indices = tree.query(pc_centered, k=k)
            
            normals = []
            for i in range(min(500, len(pc))):  # 采样500个点
                neighbors = pc_centered[indices[i]]
                cov_local = np.cov(neighbors.T)
                eigenvalues_local = np.linalg.eigvalsh(cov_local)
                eigenvector = np.linalg.eigh(cov_local)[1][:, 0]  # 最小特征值对应的特征向量
                normals.append(eigenvector)
            
            normals = np.array(normals)
            # 法向量分布统计
            normal_hist_x, _ = np.histogram(normals[:, 0], bins=10, range=(-1, 1))
            normal_hist_y, _ = np.histogram(normals[:, 1], bins=10, range=(-1, 1))
            normal_hist_z, _ = np.histogram(normals[:, 2], bins=10, range=(-1, 1))
            normal_features[:10] = normal_hist_x / (len(normals) + 1e-10)
            normal_features[10:20] = normal_hist_y / (len(normals) + 1e-10)
            normal_features[20:30] = normal_hist_z / (len(normals) + 1e-10)
            # 法向量方差
            normal_features[30] = np.std(normals[:, 0])
            normal_features[31] = np.std(normals[:, 2])
        
        # 8. 填充到256维
        # 组合所有特征
        features = np.concatenate([
            mean_xyz,           # 3
            std_xyz,            # 3
            min_xyz,            # 3
            max_xyz,            # 3
            [dist_mean, dist_std, dist_min, dist_max],  # 4
            dist_percentiles,   # 4
            eigenvalues,        # 3
            [linearity, planarity, sphericity],  # 3
            hist,               # 64
            z_hist,             # 16
            r_hist,             # 16
            normal_features,    # 32
        ])
        
        # 如果不足256维，用零填充
        if len(features) < 256:
            features = np.pad(features, (0, 256 - len(features)), mode='constant')
        else:
            features = features[:256]
        
        # L2归一化
        norm = np.linalg.norm(features)
        if norm > 1e-10:
            features = features / norm
        
        return features.astype(np.float32)
    
    def register(
        self,
        source_pc: np.ndarray,
        target_pc: np.ndarray
    ) -> Tuple[np.ndarray, float]:
        """
        点云配准，估计相对位姿
        
        Args:
            source_pc: 源点云 (N, 3) - query/positive
            target_pc: 目标点云 (M, 3) - anchor/reference
            
        Returns:
            relative_pose: 4x4相对位姿矩阵 (从target到source的变换)
            confidence: 置信度分数 [0, 1]
        """
        if self.model is None:
            # Fallback: use simple ICP registration
            return self._icp_registration(source_pc, target_pc)
        
        # Preprocess and combine point clouds
        data_dict = self._preprocess_pair_pointclouds(source_pc, target_pc)
        
        with torch.no_grad():
            try:
                # Run full model forward pass
                output_dict = self.model(data_dict)
                
                # Extract estimated transformation
                if 'estimated_transform' in output_dict:
                    estimated_transform = output_dict['estimated_transform']
                    
                    # Convert to numpy
                    if isinstance(estimated_transform, torch.Tensor):
                        relative_pose = estimated_transform.cpu().numpy()
                    else:
                        relative_pose = estimated_transform
                    
                    # Ensure it's 4x4
                    if relative_pose.shape != (4, 4):
                        print(f"Warning: unexpected transform shape {relative_pose.shape}")
                        relative_pose = np.eye(4, dtype=np.float32)
                    
                    # Compute confidence from correspondence scores
                    confidence = self._compute_confidence(output_dict)
                    
                else:
                    # No transformation estimated, return identity
                    relative_pose = np.eye(4, dtype=np.float32)
                    confidence = 0.0
                
                return relative_pose, confidence
                
            except Exception as e:
                print(f"Error in registration: {e}")
                import traceback
                traceback.print_exc()
                # Fallback to ICP
                return self._icp_registration(source_pc, target_pc)
    
    def _icp_registration(self, source: np.ndarray, target: np.ndarray) -> Tuple[np.ndarray, float]:
        """
        简单的ICP配准 (fallback方法)
        
        Args:
            source: 源点云 (N, 3)
            target: 目标点云 (M, 3)
            
        Returns:
            transformation: 4x4变换矩阵
            confidence: 置信度
        """
        try:
            import open3d as o3d
            
            # 下采样
            if len(source) > 5000:
                indices = np.random.choice(len(source), 5000, replace=False)
                source = source[indices]
            if len(target) > 5000:
                indices = np.random.choice(len(target), 5000, replace=False)
                target = target[indices]
            
            # 创建Open3D点云
            source_o3d = o3d.geometry.PointCloud()
            source_o3d.points = o3d.utility.Vector3dVector(source)
            
            target_o3d = o3d.geometry.PointCloud()
            target_o3d.points = o3d.utility.Vector3dVector(target)
            
            # ICP配准
            threshold = 2.0  # 2米阈值
            trans_init = np.eye(4)
            
            reg_result = o3d.pipelines.registration.registration_icp(
                source_o3d, target_o3d, threshold, trans_init,
                o3d.pipelines.registration.TransformationEstimationPointToPoint(),
                o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=50)
            )
            
            # 计算置信度：基于fitness和inlier_rmse
            fitness = reg_result.fitness
            rmse = reg_result.inlier_rmse
            
            # 置信度计算：fitness高且rmse低表示好的配准
            confidence = fitness * np.exp(-rmse / 0.5)
            confidence = np.clip(confidence, 0.0, 1.0)
            
            return reg_result.transformation.astype(np.float32), float(confidence)
            
        except Exception as e:
            # open3d不可用，使用简化的点云配准
            # 使用质心对齐作为粗略估计
            source_centroid = np.mean(source, axis=0)
            target_centroid = np.mean(target, axis=0)
            
            # 构建变换矩阵
            transformation = np.eye(4, dtype=np.float32)
            transformation[:3, 3] = target_centroid - source_centroid
            
            # 计算简单的置信度：基于点云大小相似度
            size_ratio = min(len(source), len(target)) / max(len(source), len(target))
            confidence = float(size_ratio * 0.5)  # 最高0.5的置信度
            
            return transformation, confidence
    
    def _preprocess_single_pointcloud(self, pointcloud: np.ndarray) -> dict:
        """
        预处理单个点云用于描述子提取
        
        For single point cloud, we duplicate it as both positive and anchor
        to avoid issues with zero-length batches in C++ extensions.
        
        Args:
            pointcloud: 原始点云 (N, 3)
            
        Returns:
            data_dict: LCR-Net需要的数据字典
        """
        # Voxel downsample
        pc_downsampled = voxel_downsample(pointcloud, self.voxel_size)
        
        # Convert to tensor
        pc_tensor = torch.from_numpy(pc_downsampled).float().to(self.device)
        
        # IMPORTANT: Duplicate the point cloud as both positive and anchor
        # This avoids zero-length batch issues in C++ extensions
        # The model will extract descriptor from the positive part
        combined_points = torch.cat([pc_tensor, pc_tensor], dim=0)
        lengths = torch.tensor([len(pc_tensor), len(pc_tensor)], device=self.device, dtype=torch.long)
        
        # Initial features (all ones)
        features = torch.ones((len(combined_points), 1), device=self.device, dtype=torch.float32)
        
        # Precompute multi-scale data
        input_dict = self._precompute_data_stack_mode(
            combined_points, 
            lengths,
            num_stages=4,
            voxel_size=self.voxel_size,
            radius=self.config.backbone.init_radius,
            neighbor_limits=self.config.neighbor_limits
        )
        
        # Build data dict
        data_dict = {
            'features': features,
            **input_dict
        }
        
        return data_dict
    
    def _preprocess_pair_pointclouds(
        self, 
        source_pc: np.ndarray, 
        target_pc: np.ndarray
    ) -> dict:
        """
        预处理点云对用于配准
        
        LCR-Net期望输入格式：
        - points: [pos_points + anc_points] 拼接在一起
        - lengths: [[pos_length, anc_length]] 记录每个点云的长度
        - features: 初始特征
        - neighbors, subsampling, upsampling: 预计算的索引
        
        Args:
            source_pc: 源点云 (N, 3) - positive
            target_pc: 目标点云 (M, 3) - anchor
            
        Returns:
            data_dict: LCR-Net需要的数据字典
        """
        # Voxel downsample both point clouds
        src_downsampled = voxel_downsample(source_pc, self.voxel_size)
        tgt_downsampled = voxel_downsample(target_pc, self.voxel_size)
        
        # Convert to tensors
        src_tensor = torch.from_numpy(src_downsampled).float().to(self.device)
        tgt_tensor = torch.from_numpy(tgt_downsampled).float().to(self.device)
        
        # Concatenate: [positive, anchor]
        combined_points = torch.cat([src_tensor, tgt_tensor], dim=0)
        
        # Record lengths - as 1D tensor for grid_subsample
        src_len = len(src_tensor)
        tgt_len = len(tgt_tensor)
        lengths = torch.tensor([src_len, tgt_len], device=self.device, dtype=torch.long)
        
        # Initial features (all ones)
        features = torch.ones((len(combined_points), 1), device=self.device, dtype=torch.float32)
        
        # Precompute multi-scale data
        input_dict = self._precompute_data_stack_mode(
            combined_points,
            lengths,
            num_stages=4,
            voxel_size=self.voxel_size,
            radius=self.config.backbone.init_radius,
            neighbor_limits=self.config.neighbor_limits
        )
        
        # Build data dict
        data_dict = {
            'features': features,
            **input_dict
        }
        
        return data_dict
    
    def _compute_confidence(self, model_output: dict) -> float:
        """
        计算配准置信度
        
        可以基于：
        1. 内点比例
        2. 匹配分数
        3. 残差大小
        
        Args:
            model_output: 模型输出字典
            
        Returns:
            confidence: 置信度 [0, 1]
        """
        try:
            # Use correspondence scores if available
            if 'corr_scores' in model_output:
                corr_scores = model_output['corr_scores']
                if isinstance(corr_scores, torch.Tensor):
                    corr_scores = corr_scores.cpu().numpy()
                
                # Average of top correspondence scores
                if len(corr_scores) > 0:
                    confidence = float(np.mean(corr_scores))
                    confidence = np.clip(confidence, 0.0, 1.0)
                    return confidence
            
            # Use matching scores if available
            if 'matching_scores' in model_output:
                matching_scores = model_output['matching_scores']
                if isinstance(matching_scores, torch.Tensor):
                    matching_scores = matching_scores.cpu().numpy()
                
                # Max matching score as confidence
                confidence = float(np.max(matching_scores))
                confidence = np.clip(confidence, 0.0, 1.0)
                return confidence
            
            # Default confidence
            return 0.5
            
        except Exception as e:
            print(f"Error computing confidence: {e}")
            return 0.5


    def _precompute_data_stack_mode(self, points, lengths, num_stages, voxel_size, radius, neighbor_limits):
        """
        预计算多尺度数据：下采样、邻居索引等
        
        这是LCR-Net训练时使用的标准数据预处理流程
        
        Args:
            points: 点云 (N, 3) tensor
            lengths: 长度 (2,) tensor - [pos_length, anc_length]
            num_stages: 尺度数量
            voxel_size: 初始体素大小
            radius: 初始搜索半径
            neighbor_limits: 每个尺度的邻居数量限制
            
        Returns:
            dict with keys: points, lengths, neighbors, subsampling, upsampling
        """
        # Import here to avoid circular imports
        from experiments.lcrnet.modules.ops import grid_subsample, radius_search
        
        assert num_stages == len(neighbor_limits)
        
        points_list = []
        lengths_list = []
        neighbors_list = []
        subsampling_list = []
        upsampling_list = []
        
        # Grid subsampling for multiple scales
        for i in range(num_stages):
            if i > 0:
                # C++扩展需要CPU tensor
                points_cpu = points.cpu()
                lengths_cpu = lengths.cpu()
                points, lengths = grid_subsample(points_cpu, lengths_cpu, voxel_size=voxel_size)
                # 转回原设备
                points = points.to(self.device)
                lengths = lengths.to(self.device)
            points_list.append(points)
            lengths_list.append(lengths)
            voxel_size *= 2
        
        # Radius search for neighbors
        for i in range(num_stages):
            cur_points = points_list[i]
            cur_lengths = lengths_list[i]
            
            # C++扩展需要CPU tensor
            cur_points_cpu = cur_points.cpu()
            cur_lengths_cpu = cur_lengths.cpu()
            
            neighbors = radius_search(
                cur_points_cpu,
                cur_points_cpu,
                cur_lengths_cpu,
                cur_lengths_cpu,
                radius,
                neighbor_limits[i],
            )
            # 转回原设备
            neighbors = neighbors.to(self.device)
            neighbors_list.append(neighbors)
            
            if i < num_stages - 1:
                sub_points = points_list[i + 1]
                sub_lengths = lengths_list[i + 1]
                
                # C++扩展需要CPU tensor
                sub_points_cpu = sub_points.cpu()
                sub_lengths_cpu = sub_lengths.cpu()
                
                subsampling = radius_search(
                    sub_points_cpu,
                    cur_points_cpu,
                    sub_lengths_cpu,
                    cur_lengths_cpu,
                    radius,
                    neighbor_limits[i],
                )
                # 转回原设备
                subsampling = subsampling.to(self.device)
                subsampling_list.append(subsampling)
                
                upsampling = radius_search(
                    cur_points_cpu,
                    sub_points_cpu,
                    cur_lengths_cpu,
                    sub_lengths_cpu,
                    radius * 2,
                    neighbor_limits[i + 1],
                )
                # 转回原设备
                upsampling = upsampling.to(self.device)
                upsampling_list.append(upsampling)
            
            radius *= 2
        
        return {
            'points': points_list,
            'lengths': lengths_list,
            'neighbors': neighbors_list,
            'subsampling': subsampling_list,
            'upsampling': upsampling_list,
        }



# ============= 辅助函数 =============

def voxel_downsample(pointcloud: np.ndarray, voxel_size: float) -> np.ndarray:
    """
    体素下采样
    
    Args:
        pointcloud: 输入点云 (N, 3)
        voxel_size: 体素大小
        
    Returns:
        downsampled: 下采样后的点云
    """
    try:
        import open3d as o3d
        
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(pointcloud)
        pcd_down = pcd.voxel_down_sample(voxel_size)
        
        return np.asarray(pcd_down.points)
    except ImportError:
        print("Warning: Open3D not available, using naive downsampling")
        # Naive downsampling: just take every Nth point
        stride = max(1, int(len(pointcloud) / 10000))
        return pointcloud[::stride]


def normalize_pointcloud(pointcloud: np.ndarray) -> np.ndarray:
    """
    归一化点云到单位球
    
    Args:
        pointcloud: 输入点云 (N, 3)
        
    Returns:
        normalized: 归一化后的点云
    """
    centroid = np.mean(pointcloud, axis=0)
    pointcloud_centered = pointcloud - centroid
    
    max_dist = np.max(np.linalg.norm(pointcloud_centered, axis=1))
    if max_dist > 0:
        pointcloud_normalized = pointcloud_centered / max_dist
    else:
        pointcloud_normalized = pointcloud_centered
    
    return pointcloud_normalized

