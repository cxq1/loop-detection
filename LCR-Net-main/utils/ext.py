
def grid_subsample_python(points, lengths, voxel_size):
    """
    Pure Python implementation of grid subsampling
    
    Args:
        points: (N, 3) numpy array or torch tensor
        lengths: (B,) numpy array or torch tensor  
        voxel_size: float
        
    Returns:
        s_points: subsampled points
        s_lengths: subsampled lengths
    """
    import numpy as np
    import torch
    
    # Convert to numpy
    if isinstance(points, torch.Tensor):
        points_np = points.cpu().numpy()
        lengths_np = lengths.cpu().numpy()
        device = points.device
        use_torch = True
    else:
        points_np = np.asarray(points)
        lengths_np = np.asarray(lengths)
        device = None
        use_torch = False
    
    # Process each batch
    all_subsampled = []
    s_lengths_list = []
    
    start_idx = 0
    for length in lengths_np:
        end_idx = start_idx + int(length)
        batch_points = points_np[start_idx:end_idx]
        
        if len(batch_points) == 0:
            s_lengths_list.append(0)
            start_idx = end_idx
            continue
        
        # Voxel grid subsampling
        # Quantize points to voxel grid
        voxel_indices = np.floor(batch_points / voxel_size).astype(np.int32)
        
        # Find unique voxels
        unique_voxels, inverse_indices = np.unique(
            voxel_indices, axis=0, return_inverse=True
        )
        
        # Compute centroid for each voxel
        subsampled = np.zeros((len(unique_voxels), 3), dtype=np.float32)
        for i in range(len(unique_voxels)):
            mask = inverse_indices == i
            subsampled[i] = batch_points[mask].mean(axis=0)
        
        all_subsampled.append(subsampled)
        s_lengths_list.append(len(subsampled))
        start_idx = end_idx
    
    # Concatenate results
    if all_subsampled:
        s_points_np = np.vstack(all_subsampled).astype(np.float32)
    else:
        s_points_np = np.zeros((0, 3), dtype=np.float32)
    
    s_lengths_np = np.array(s_lengths_list, dtype=np.int32)
    
    # Convert back to torch if needed
    if use_torch:
        s_points = torch.from_numpy(s_points_np).to(device)
        s_lengths = torch.from_numpy(s_lengths_np).to(device, dtype=torch.long)
    else:
        s_points = s_points_np
        s_lengths = s_lengths_np
    
    return s_points, s_lengths


"""
C++扩展包装器
将编译好的C++模块包装成统一的ext接口
"""
import sys
from pathlib import Path
import torch
import numpy as np

# 添加cpp_wrappers到路径
cpp_wrappers = Path(__file__).parent.parent / "cpp_wrappers"
sys.path.insert(0, str(cpp_wrappers / "cpp_neighbors"))
sys.path.insert(0, str(cpp_wrappers / "cpp_subsampling"))

# 导入编译好的模块
try:
    import radius_neighbors as _radius_neighbors
    _has_radius_neighbors = True
except ImportError as e:
    print(f"Warning: radius_neighbors not available: {e}")
    _has_radius_neighbors = False

try:
    import grid_subsampling as _grid_subsampling
    _has_grid_subsampling = True
except ImportError as e:
    print(f"Warning: grid_subsampling not available: {e}")
    _has_grid_subsampling = False




def radius_neighbors_python(queries, supports, q_lengths, s_lengths, radius):
    """
    Pure Python implementation of radius neighbors search
    
    Args:
        queries: (N, 3) query points
        supports: (M, 3) support points  
        q_lengths: (B,) query batch lengths
        s_lengths: (B,) support batch lengths
        radius: search radius
        
    Returns:
        neighbors: (N, K) neighbor indices, filled with M (total support count) for invalid
    """
    import numpy as np
    import torch
    from scipy.spatial import cKDTree
    
    # Convert to numpy
    if isinstance(queries, torch.Tensor):
        queries_np = queries.cpu().numpy()
        supports_np = supports.cpu().numpy()
        q_lengths_np = q_lengths.cpu().numpy()
        s_lengths_np = s_lengths.cpu().numpy()
        device = queries.device
        use_torch = True
    else:
        queries_np = np.asarray(queries)
        supports_np = np.asarray(supports)
        q_lengths_np = np.asarray(q_lengths)
        s_lengths_np = np.asarray(s_lengths)
        device = None
        use_torch = False
    
    # Total number of support points (for invalid neighbor marker)
    total_supports = len(supports_np)
    
    # Process each batch
    all_neighbors = []
    max_neighbors = 0
    
    q_start = 0
    s_start = 0
    for q_len, s_len in zip(q_lengths_np, s_lengths_np):
        q_end = q_start + int(q_len)
        s_end = s_start + int(s_len)
        
        batch_queries = queries_np[q_start:q_end]
        batch_supports = supports_np[s_start:s_end]
        
        if len(batch_queries) == 0 or len(batch_supports) == 0:
            # Use total_supports as invalid marker
            batch_neighbors = np.full((len(batch_queries), 1), total_supports, dtype=np.int64)
        else:
            # Build KD-tree for supports
            tree = cKDTree(batch_supports)
            
            # Query neighbors within radius
            neighbors_list = tree.query_ball_point(batch_queries, radius)
            
            # Convert to fixed-size array
            max_k = max((len(n) for n in neighbors_list), default=1)
            max_k = max(max_k, 1)  # At least 1
            
            # Use total_supports as invalid marker (not -1!)
            batch_neighbors = np.full((len(batch_queries), max_k), total_supports, dtype=np.int64)
            for i, neighbors in enumerate(neighbors_list):
                if len(neighbors) > 0:
                    # CRITICAL: Convert local indices to global indices
                    global_neighbors = np.array(neighbors, dtype=np.int64) + s_start
                    batch_neighbors[i, :len(neighbors)] = global_neighbors
        
        all_neighbors.append(batch_neighbors)
        max_neighbors = max(max_neighbors, batch_neighbors.shape[1])
        
        q_start = q_end
        s_start = s_end
    
    # Pad all batches to same size
    padded_neighbors = []
    for batch_neighbors in all_neighbors:
        if batch_neighbors.shape[1] < max_neighbors:
            pad_width = ((0, 0), (0, max_neighbors - batch_neighbors.shape[1]))
            # Use total_supports for padding
            batch_neighbors = np.pad(batch_neighbors, pad_width, constant_values=total_supports)
        padded_neighbors.append(batch_neighbors)
    
    # Concatenate
    if padded_neighbors:
        neighbors_np = np.vstack(padded_neighbors).astype(np.int64)
    else:
        neighbors_np = np.zeros((0, 1), dtype=np.int64)
    
    # Convert back to torch if needed
    if use_torch:
        neighbors = torch.from_numpy(neighbors_np).to(device, dtype=torch.long)
    else:
        neighbors = neighbors_np
    
    return neighbors


def grid_subsampling(points, lengths, voxel_size):
    """
    Grid subsampling in stack mode.
    
    Args:
        points (Tensor): stacked points. (N, 3)
        lengths (Tensor): number of points in the stacked batch. (B,)
        voxel_size (float): voxel size.
        
    Returns:
        s_points (Tensor): stacked subsampled points (M, 3)
        s_lengths (Tensor): numbers of subsampled points in the batch. (B,)
    """
    if not _has_grid_subsampling:
        raise ImportError("grid_subsampling module not compiled")
    
    # 转换为numpy
    if isinstance(points, torch.Tensor):
        points_np = points.cpu().numpy().astype(np.float32)
        lengths_np = lengths.cpu().numpy().astype(np.int32)
        device = points.device
        dtype = points.dtype
    else:
        points_np = np.asarray(points, dtype=np.float32)
        lengths_np = np.asarray(lengths, dtype=np.int32)
        device = None
        dtype = None
    
    # 使用Python fallback
    try:
        s_points_np, s_lengths_np = _grid_subsampling.subsample_batch(
            points_np, lengths_np, sampleDl=voxel_size
        )
    except AttributeError:
        # C++扩展不可用,使用Python fallback
        return grid_subsample_python(points, lengths, voxel_size)
    
    # 转换回torch
    if device is not None:
        s_points = torch.from_numpy(s_points_np).to(device=device, dtype=dtype)
        s_lengths = torch.from_numpy(s_lengths_np).to(device=device, dtype=torch.long)
    else:
        s_points = s_points_np
        s_lengths = s_lengths_np
    
    return s_points, s_lengths


def radius_neighbors(queries, supports, q_lengths, s_lengths, radius):
    """
    Compute radius neighbors in batch mode.
    
    Args:
        queries (Tensor): query points (N, 3)
        supports (Tensor): support points (M, 3)
        q_lengths (Tensor): lengths of query batches (B,)
        s_lengths (Tensor): lengths of support batches (B,)
        radius (float): search radius
        
    Returns:
        neighbors (Tensor): neighbor indices (N, K)
    """
    if not _has_radius_neighbors:
        # 使用Python fallback
        return radius_neighbors_python(queries, supports, q_lengths, s_lengths, radius)
    
    # 转换为numpy
    if isinstance(queries, torch.Tensor):
        queries_np = queries.cpu().numpy().astype(np.float32)
        supports_np = supports.cpu().numpy().astype(np.float32)
        q_lengths_np = q_lengths.cpu().numpy().astype(np.int32)
        s_lengths_np = s_lengths.cpu().numpy().astype(np.int32)
        device = queries.device
    else:
        queries_np = np.asarray(queries, dtype=np.float32)
        supports_np = np.asarray(supports, dtype=np.float32)
        q_lengths_np = np.asarray(q_lengths, dtype=np.int32)
        s_lengths_np = np.asarray(s_lengths, dtype=np.int32)
        device = None
    
    # 调用C++函数 - 使用batch_query
    neighbors_np = _radius_neighbors.batch_query(
        queries_np, supports_np, q_lengths_np, s_lengths_np, radius=radius
    )
    
    # 转换回torch
    if device is not None:
        neighbors = torch.from_numpy(neighbors_np).to(device=device, dtype=torch.long)
    else:
        neighbors = neighbors_np
    
    return neighbors


# 检查可用性
def check_availability():
    """检查C++扩展是否可用"""
    print("C++ Extensions Status:")
    print(f"  grid_subsampling: {'✓ Available' if _has_grid_subsampling else '✗ Not available'}")
    print(f"  radius_neighbors: {'✓ Available' if _has_radius_neighbors else '✗ Not available'}")
    return _has_grid_subsampling and _has_radius_neighbors


if __name__ == "__main__":
    check_availability()
