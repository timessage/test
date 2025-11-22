"""
传感器模拟模块
"""

import numpy as np
import open3d as o3d
from typing import Optional, Dict
import logging

logger = logging.getLogger(__name__)


class SimulatedLiDARSensor:
    """模拟激光雷达传感器"""
    
    def __init__(self, 
                 fov_h: float = np.pi,
                 fov_v: float = np.pi/3,
                 max_range: float = 100.0,
                 num_rays_h: int = 512,
                 num_rays_v: int = 64):
        """
        初始化模拟激光雷达
        
        Args:
            fov_h: 水平视场角
            fov_v: 竖直视场角
            max_range: 最大测量距离
            num_rays_h: 水平射线数
            num_rays_v: 竖直射线数
        """
        self.fov_h = fov_h
        self.fov_v = fov_v
        self.max_range = max_range
        self.num_rays_h = num_rays_h
        self.num_rays_v = num_rays_v
    
    def scan(self, 
            camera_pose: np.ndarray,
            point_cloud: Optional[o3d.geometry.PointCloud] = None) -> Dict:
        """
        模拟激光雷达扫描
        
        Args:
            camera_pose: 相机位姿 (4x4矩阵)
            point_cloud: 场景点云
            
        Returns:
            扫描结果字典
        """
        if point_cloud is None or len(point_cloud.points) == 0:
            points = np.empty((0, 3))
            intensities = np.empty(0)
        else:
            points = np.asarray(point_cloud.points)
            
            pose_inv = np.linalg.inv(camera_pose)
            homogeneous_points = np.column_stack([points, np.ones(len(points))])
            sensor_points = (pose_inv @ homogeneous_points.T).T[:, :3]
            
            distances = np.linalg.norm(sensor_points, axis=1)
            angles_h = np.arctan2(sensor_points[:, 1], sensor_points[:, 0])
            angles_v = np.arctan2(sensor_points[:, 2], 
                                 np.sqrt(sensor_points[:, 0]**2 + sensor_points[:, 1]**2))
            
            mask = (
                (distances <= self.max_range) &
                (np.abs(angles_h) <= self.fov_h/2) &
                (np.abs(angles_v) <= self.fov_v/2)
            )
            
            points = points[mask]
            intensities = distances[mask] / self.max_range
        
        return {
            'points': points,
            'intensities': intensities,
            'timestamp': None
        }
