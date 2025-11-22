"""
点云工具模块
处理点云的各种操作和转换
"""

import numpy as np
import open3d as o3d
import logging
from typing import Tuple, Optional, List
from scipy.spatial.transform import Rotation as R

logger = logging.getLogger(__name__)


class CloudUtils:
    """点云工具类"""
    
    @staticmethod
    def points_to_cloud(points: np.ndarray, 
                       colors: Optional[np.ndarray] = None) -> o3d.geometry.PointCloud:
        """
        将点数组转换为Open3D点云对象
        
        Args:
            points: (N, 3) 点坐标数组
            colors: (N, 3) 可选的颜色数组
            
        Returns:
            Open3D点云对象
        """
        cloud = o3d.geometry.PointCloud()
        cloud.points = o3d.utility.Vector3dVector(points)
        
        if colors is not None:
            # 确保颜色值在0-1范围内
            if colors.max() > 1:
                colors = colors.astype(np.float32) / 255.0
            cloud.colors = o3d.utility.Vector3dVector(colors)
        
        return cloud
    
    @staticmethod
    def cloud_to_points(cloud: o3d.geometry.PointCloud) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """
        将点云对象转换为点数组
        
        Args:
            cloud: Open3D点云对象
            
        Returns:
            (点数组, 颜色数组)
        """
        points = np.asarray(cloud.points)
        colors = None
        
        if len(cloud.colors) > 0:
            colors = np.asarray(cloud.colors)
        
        return points, colors
    
    @staticmethod
    def transform_cloud(cloud: o3d.geometry.PointCloud, 
                       transformation: np.ndarray) -> o3d.geometry.PointCloud:
        """
        对点云进行刚性变换
        
        Args:
            cloud: 输入点云
            transformation: (4, 4) 变换矩阵
            
        Returns:
            变换后的点云
        """
        cloud_transformed = cloud.transform(transformation)
        return cloud_transformed
    
    @staticmethod
    def merge_clouds(clouds: List[o3d.geometry.PointCloud]) -> o3d.geometry.PointCloud:
        """
        合并多个点云
        
        Args:
            clouds: 点云列表
            
        Returns:
            合并后的点云
        """
        if not clouds:
            return o3d.geometry.PointCloud()
        
        merged = clouds[0]
        for cloud in clouds[1:]:
            merged += cloud
        
        return merged
    
    @staticmethod
    def downsample_cloud(cloud: o3d.geometry.PointCloud,
                        voxel_size: float) -> o3d.geometry.PointCloud:
        """
        点云下采样
        
        Args:
            cloud: 输入点云
            voxel_size: 体素大小
            
        Returns:
            下采样后的点云
        """
        downsampled = cloud.voxel_down_sample(voxel_size)
        logger.info(f"下采样: {len(cloud.points)} -> {len(downsampled.points)} 点")
        return downsampled
    
    @staticmethod
    def remove_outliers(cloud: o3d.geometry.PointCloud,
                       nb_neighbors: int = 20,
                       std_ratio: float = 2.0) -> o3d.geometry.PointCloud:
        """
        移除点云离群点
        
        Args:
            cloud: 输入点云
            nb_neighbors: 邻近点数
            std_ratio: 标准差倍数
            
        Returns:
            清理后的点云
        """
        cleaned, _ = cloud.remove_statistical_outlier(nb_neighbors, std_ratio)
        logger.info(f"移除离群点: {len(cloud.points)} -> {len(cleaned.points)} 点")
        return cleaned
    
    @staticmethod
    def estimate_normals(cloud: o3d.geometry.PointCloud,
                        search_radius: float = 0.1,
                        max_nn: int = 30) -> o3d.geometry.PointCloud:
        """
        估计点云法向量
        
        Args:
            cloud: 输入点云
            search_radius: 搜索半径
            max_nn: 最大邻近点数
            
        Returns:
            带有法向量的点云
        """
        cloud.estimate_normals(
            search_param=o3d.geometry.KDTreeSearchParamHybrid(
                radius=search_radius,
                max_nn=max_nn
            )
        )
        logger.info("法向量估计完成")
        return cloud
    
    @staticmethod
    def compute_cloud_bounds(cloud: o3d.geometry.PointCloud) -> dict:
        """
        计算点云的边界
        
        Args:
            cloud: 输入点云
            
        Returns:
            包含min, max, center信息的字典
        """
        points = np.asarray(cloud.points)
        
        bounds = {
            'min': points.min(axis=0),
            'max': points.max(axis=0),
            'center': points.mean(axis=0),
            'size': points.max(axis=0) - points.min(axis=0)
        }
        
        return bounds
    
    @staticmethod
    def cloud_to_mesh(cloud: o3d.geometry.PointCloud,
                     depth: int = 9) -> o3d.geometry.TriangleMesh:
        """
        从点云生成网格（Poisson重建）
        
        Args:
            cloud: 输入点云（需要法向量）
            depth: Poisson重建深度
            
        Returns:
            三角形网格
        """
        # 估计法向量
        cloud.estimate_normals()
        
        mesh, _ = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
            cloud, 
            depth=depth
        )
        
        logger.info(f"网格生成完成: {len(mesh.vertices)} 个顶点, {len(mesh.triangles)} 个三角形")
        return mesh
    
    @staticmethod
    def filter_by_bounds(cloud: o3d.geometry.PointCloud,
                        bounds: dict) -> o3d.geometry.PointCloud:
        """
        按边界过滤点云
        
        Args:
            cloud: 输入点云
            bounds: 边界字典 {'min': [x_min, y_min, z_min], 'max': [x_max, y_max, z_max]}
            
        Returns:
            过滤后的点云
        """
        points = np.asarray(cloud.points)
        
        mask = (
            (points[:, 0] >= bounds['min'][0]) & (points[:, 0] <= bounds['max'][0]) &
            (points[:, 1] >= bounds['min'][1]) & (points[:, 1] <= bounds['max'][1]) &
            (points[:, 2] >= bounds['min'][2]) & (points[:, 2] <= bounds['max'][2])
        )
        
        filtered_points = points[mask]
        
        filtered_cloud = o3d.geometry.PointCloud()
        filtered_cloud.points = o3d.utility.Vector3dVector(filtered_points)
        
        if len(cloud.colors) > 0:
            colors = np.asarray(cloud.colors)
            filtered_cloud.colors = o3d.utility.Vector3dVector(colors[mask])
        
        logger.info(f"边界过滤: {len(points)} -> {len(filtered_points)} 点")
        return filtered_cloud
    
    @staticmethod
    def crop_cloud(cloud: o3d.geometry.PointCloud,
                  bbox: o3d.geometry.AxisAlignedBoundingBox) -> o3d.geometry.PointCloud:
        """
        使用边界框剪裁点云
        
        Args:
            cloud: 输入点云
            bbox: 轴对齐边界框
            
        Returns:
            剪裁后的点云
        """
        cropped = cloud.crop(bbox)
        logger.info(f"剪裁: {len(cloud.points)} -> {len(cropped.points)} 点")
        return cropped
    
    @staticmethod
    def voxelize_cloud(cloud: o3d.geometry.PointCloud,
                      voxel_size: float) -> o3d.geometry.VoxelGrid:
        """
        体素化点云
        
        Args:
            cloud: 输入点云
            voxel_size: 体素大小
            
        Returns:
            体素网格
        """
        voxel_grid = o3d.geometry.VoxelGrid.create_from_point_cloud(
            cloud, 
            voxel_size=voxel_size
        )
        logger.info(f"体素化完成: {len(voxel_grid.get_voxels())} 个体素")
        return voxel_grid
    
    @staticmethod
    def compute_point_distances(cloud: o3d.geometry.PointCloud,
                               reference_point: np.ndarray) -> np.ndarray:
        """
        计算点到参考点的距离
        
        Args:
            cloud: 输入点云
            reference_point: 参考点 (3,)
            
        Returns:
            距离数组
        """
        points = np.asarray(cloud.points)
        distances = np.linalg.norm(points - reference_point, axis=1)
        return distances
    
    @staticmethod
    def create_bounding_box(cloud: o3d.geometry.PointCloud,
                           color: List[float] = [1, 0, 0]) -> o3d.geometry.LineSet:
        """
        为点云创建边界框
        
        Args:
            cloud: 输入点云
            color: 边界框颜色 [R, G, B]
            
        Returns:
            边界框线集
        """
        bbox = cloud.get_axis_aligned_bounding_box()
        bbox.color = color
        return bbox
    
    @staticmethod
    def get_cloud_statistics(cloud: o3d.geometry.PointCloud) -> dict:
        """
        获取点云统计信息
        
        Args:
            cloud: 输入点云
            
        Returns:
            统计信息字典
        """
        points = np.asarray(cloud.points)
        
        if len(points) == 0:
            return {}
        
        distances_from_origin = np.linalg.norm(points, axis=1)
        
        stats = {
            'num_points': len(points),
            'mean': points.mean(axis=0).tolist(),
            'std': points.std(axis=0).tolist(),
            'min': points.min(axis=0).tolist(),
            'max': points.max(axis=0).tolist(),
            'density': float(len(points) / (
                (points[:, 0].max() - points[:, 0].min() + 1e-6) *
                (points[:, 1].max() - points[:, 1].min() + 1e-6) *
                (points[:, 2].max() - points[:, 2].min() + 1e-6)
            )),
            'mean_distance_from_origin': float(distances_from_origin.mean()),
            'max_distance_from_origin': float(distances_from_origin.max()),
        }
        
        return stats
