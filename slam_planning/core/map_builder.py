"""
地图构建工具模块
"""

import numpy as np
import open3d as o3d
import logging

logger = logging.getLogger(__name__)


class MapBuilder:
    """地图构建器"""
    
    @staticmethod
    def build_voxel_grid(point_cloud: o3d.geometry.PointCloud, 
                        voxel_size: float) -> o3d.geometry.VoxelGrid:
        """构建体素网格"""
        return o3d.geometry.VoxelGrid.create_from_point_cloud(
            point_cloud, voxel_size)
    
    @staticmethod
    def extract_mesh(point_cloud: o3d.geometry.PointCloud) -> o3d.geometry.TriangleMesh:
        """从点云提取网格"""
        point_cloud.estimate_normals()
        mesh, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
            point_cloud, depth=9)
        return mesh
    
    @staticmethod
    def downsample_cloud(cloud: o3d.geometry.PointCloud, 
                        voxel_size: float) -> o3d.geometry.PointCloud:
        """下采样点云"""
        return cloud.voxel_down_sample(voxel_size)
    
    @staticmethod
    def get_cloud_statistics(cloud: o3d.geometry.PointCloud) -> dict:
        """获取点云统计信息"""
        points = np.asarray(cloud.points)
        
        if len(points) == 0:
            return {}
        
        return {
            'total_points': len(points),
            'bounds': {
                'x': [float(points[:, 0].min()), float(points[:, 0].max())],
                'y': [float(points[:, 1].min()), float(points[:, 1].max())],
                'z': [float(points[:, 2].min()), float(points[:, 2].max())]
            },
            'center': points.mean(axis=0).tolist(),
            'density': float(len(points) / (
                (points[:, 0].max() - points[:, 0].min()) *
                (points[:, 1].max() - points[:, 1].min()) *
                (points[:, 2].max() - points[:, 2].min()) + 1e-6
            ))
        }
