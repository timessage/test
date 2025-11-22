"""
碰撞检测模块
"""

import numpy as np
import open3d as o3d
from scipy.spatial import KDTree
import logging

logger = logging.getLogger(__name__)


class CollisionChecker:
    """碰撞检测器"""
    
    def __init__(self, point_cloud: o3d.geometry.PointCloud, 
                 robot_radius: float = 0.5,
                 voxel_size: float = 0.1):
        """
        初始化碰撞检测器
        
        Args:
            point_cloud: 点云地图
            robot_radius: 机器人半径
            voxel_size: 体素大小
        """
        self.robot_radius = robot_radius
        self.voxel_size = voxel_size
        
        self.voxel_grid = o3d.geometry.VoxelGrid.create_from_point_cloud(
            point_cloud, voxel_size)
        
        self.points = np.asarray(point_cloud.points)
        self.kdtree = KDTree(self.points)
        
        logger.info(f"碰撞检测器初始化: 机器人半径={robot_radius}m")
    
    def is_collision_free(self, point: np.ndarray) -> bool:
        """
        检查点是否无碰撞
        
        Args:
            point: 3D点
            
        Returns:
            True如果无碰撞
        """
        distance, _ = self.kdtree.query(point, k=1)
        return distance > self.robot_radius
    
    def is_path_collision_free(self, 
                              start: np.ndarray, 
                              end: np.ndarray,
                              num_checks: int = 10) -> bool:
        """
        检查路径段是否无碰撞
        
        Args:
            start: 起点
            end: 终点
            num_checks: 检查点数
            
        Returns:
            True如果路径无碰撞
        """
        for t in np.linspace(0, 1, num_checks):
            point = start * (1 - t) + end * t
            if not self.is_collision_free(point):
                return False
        return True
