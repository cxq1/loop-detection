"""
回环检测模块

包含：
- LoopDetector: 回环检测器主类
- LCRNetWrapper: LCR-Net模型包装器
- DescriptorDatabase: 描述子数据库
"""

from .detector import LoopDetector
from .lcrnet_wrapper import LCRNetWrapper
from .descriptor_db import DescriptorDatabase

__all__ = [
    'LoopDetector',
    'LCRNetWrapper',
    'DescriptorDatabase'
]
