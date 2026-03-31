"""
数据加载工具

支持加载KITTI数据集
"""

import numpy as np
from pathlib import Path
from typing import Tuple, Optional, List
import logging

logger = logging.getLogger(__name__)


def load_kitti_sequence(
    data_root: str,
    sequence: str,
    max_frames: Optional[int] = None
) -> Tuple[List[np.ndarray], List[np.ndarray], np.ndarray]:
    """
    加载KITTI序列数据
    
    Args:
        data_root: KITTI数据集根目录
        sequence: 序列号（如 '05'）
        max_frames: 最大帧数（可选）
        
    Returns:
        pointclouds: 点云列表
        timestamps: 时间戳列表
        ground_truth: Ground truth轨迹 (N, 4, 4)
    """
    data_root = Path(data_root)
    sequence_dir = data_root / "sequences" / sequence
    
    # 检查目录是否存在
    if not sequence_dir.exists():
        raise FileNotFoundError(f"序列目录不存在: {sequence_dir}")
    
    # 加载点云文件列表
    velodyne_dir = sequence_dir / "velodyne"
    if not velodyne_dir.exists():
        raise FileNotFoundError(f"点云目录不存在: {velodyne_dir}")
    
    bin_files = sorted(velodyne_dir.glob("*.bin"))
    
    if max_frames is not None:
        bin_files = bin_files[:max_frames]
    
    logger.info(f"加载KITTI序列 {sequence}: {len(bin_files)} 帧")
    
    # 加载点云
    pointclouds = []
    timestamps = []
    
    for i, bin_file in enumerate(bin_files):
        # 读取点云（KITTI格式：x, y, z, intensity）
        points = np.fromfile(str(bin_file), dtype=np.float32).reshape(-1, 4)
        
        # 只保留xyz坐标
        pointcloud = points[:, :3]
        
        pointclouds.append(pointcloud)
        
        # 生成时间戳（假设10Hz）
        timestamp = np.full(len(pointcloud), i * 0.1)
        timestamps.append(timestamp)
    
    # 加载ground truth轨迹
    poses_file = data_root / "poses" / f"{sequence}.txt"
    
    if poses_file.exists():
        ground_truth = load_kitti_poses(poses_file)
        logger.info(f"加载ground truth: {len(ground_truth)} 个位姿")
    else:
        logger.warning(f"Ground truth文件不存在: {poses_file}")
        # 创建单位矩阵作为默认值
        ground_truth = np.array([np.eye(4) for _ in range(len(pointclouds))])
    
    return pointclouds, timestamps, ground_truth


def load_kitti_poses(poses_file: Path) -> np.ndarray:
    """
    加载KITTI位姿文件
    
    KITTI格式：每行12个数字，表示3x4变换矩阵
    
    Args:
        poses_file: 位姿文件路径
        
    Returns:
        poses: (N, 4, 4) 位姿数组
    """
    poses = []
    
    with open(poses_file, 'r') as f:
        for line in f:
            # 解析每行的12个数字
            values = [float(x) for x in line.strip().split()]
            
            if len(values) != 12:
                logger.warning(f"位姿行格式错误: {line}")
                continue
            
            # 构建4x4矩阵
            pose = np.eye(4)
            pose[0, :] = values[0:4]
            pose[1, :] = values[4:8]
            pose[2, :] = values[8:12]
            
            poses.append(pose)
    
    return np.array(poses)


def save_kitti_poses(poses: np.ndarray, output_file: str):
    """
    保存位姿为KITTI格式
    
    Args:
        poses: (N, 4, 4) 位姿数组
        output_file: 输出文件路径
    """
    with open(output_file, 'w') as f:
        for pose in poses:
            # 提取3x4矩阵
            pose_3x4 = pose[:3, :].flatten()
            line = ' '.join([f'{x:.6f}' for x in pose_3x4])
            f.write(line + '\n')
    
    logger.info(f"位姿已保存到: {output_file}")


def load_kitti_calibration(calib_file: Path) -> dict:
    """
    加载KITTI标定文件
    
    Args:
        calib_file: 标定文件路径
        
    Returns:
        calib: 标定参数字典
    """
    calib = {}
    
    if not calib_file.exists():
        logger.warning(f"标定文件不存在: {calib_file}")
        return calib
    
    with open(calib_file, 'r') as f:
        for line in f:
            if ':' not in line:
                continue
            
            key, value = line.split(':', 1)
            calib[key.strip()] = np.array([float(x) for x in value.strip().split()])
    
    return calib


def preprocess_pointcloud(
    pointcloud: np.ndarray,
    max_range: float = 100.0,
    min_range: float = 3.0
) -> np.ndarray:
    """
    预处理点云
    
    Args:
        pointcloud: 输入点云 (N, 3)
        max_range: 最大距离
        min_range: 最小距离
        
    Returns:
        filtered_pointcloud: 过滤后的点云
    """
    # 计算距离
    distances = np.linalg.norm(pointcloud, axis=1)
    
    # 距离过滤
    mask = (distances >= min_range) & (distances <= max_range)
    
    filtered_pointcloud = pointcloud[mask]
    
    return filtered_pointcloud


def downsample_pointcloud(
    pointcloud: np.ndarray,
    voxel_size: float = 0.5
) -> np.ndarray:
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
        logger.warning("Open3D未安装，使用简单下采样")
        # 简单下采样：每N个点取一个
        stride = max(1, int(len(pointcloud) / 10000))
        return pointcloud[::stride]


class KITTIDataset:
    """
    KITTI数据集类
    
    提供迭代器接口
    """
    
    def __init__(
        self,
        data_root: str,
        sequence: str,
        max_frames: Optional[int] = None,
        preprocess: bool = True,
        max_range: float = 100.0,
        min_range: float = 3.0
    ):
        """
        初始化数据集
        
        Args:
            data_root: 数据集根目录
            sequence: 序列号
            max_frames: 最大帧数
            preprocess: 是否预处理
            max_range: 最大距离
            min_range: 最小距离
        """
        self.data_root = data_root
        self.sequence = sequence
        self.preprocess = preprocess
        self.max_range = max_range
        self.min_range = min_range
        
        # 加载数据
        self.pointclouds, self.timestamps, self.ground_truth = load_kitti_sequence(
            data_root, sequence, max_frames
        )
        
        logger.info(f"KITTI数据集初始化完成: {len(self)} 帧")
    
    def __len__(self) -> int:
        """数据集大小"""
        return len(self.pointclouds)
    
    def __getitem__(self, idx: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        获取一帧数据
        
        Args:
            idx: 帧索引
            
        Returns:
            pointcloud: 点云
            timestamp: 时间戳
            pose: Ground truth位姿
        """
        pointcloud = self.pointclouds[idx]
        timestamp = self.timestamps[idx]
        pose = self.ground_truth[idx]
        
        # 预处理
        if self.preprocess:
            pointcloud = preprocess_pointcloud(
                pointcloud,
                self.max_range,
                self.min_range
            )
        
        return pointcloud, timestamp, pose
    
    def __iter__(self):
        """迭代器"""
        for i in range(len(self)):
            yield self[i]


# ============= 测试代码 =============

if __name__ == "__main__":
    # 测试数据加载
    logging.basicConfig(level=logging.INFO)
    
    data_root = "/mnt/e/keyan_project/datasets/Kitti"
    sequence = "05"
    
    try:
        # 测试加载函数
        pointclouds, timestamps, ground_truth = load_kitti_sequence(
            data_root, sequence, max_frames=10
        )
        
        print(f"✓ 加载成功")
        print(f"  点云数量: {len(pointclouds)}")
        print(f"  第一帧点数: {len(pointclouds[0])}")
        print(f"  Ground truth: {ground_truth.shape}")
        
        # 测试数据集类
        dataset = KITTIDataset(data_root, sequence, max_frames=10)
        
        print(f"\n✓ 数据集初始化成功")
        print(f"  数据集大小: {len(dataset)}")
        
        # 测试迭代
        pc, ts, pose = dataset[0]
        print(f"\n✓ 数据访问成功")
        print(f"  点云形状: {pc.shape}")
        print(f"  时间戳形状: {ts.shape}")
        print(f"  位姿形状: {pose.shape}")
        
    except Exception as e:
        print(f"✗ 测试失败: {e}")
        import traceback
        traceback.print_exc()
