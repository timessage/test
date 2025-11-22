"""
数据加载模块
处理激光雷达数据、点云数据的加载和预处理
"""

import numpy as np
import open3d as o3d
import logging
from pathlib import Path
from typing import Tuple, Optional, Dict
import json

logger = logging.getLogger(__name__)


class DataLoader:
    """数据加载器"""
    
    @staticmethod
    def load_point_cloud(filepath: str) -> Optional[o3d.geometry.PointCloud]:
        """
        加载点云文件
        
        支持格式: .pcd, .ply, .xyz, .xyzn, .xyzrgb
        
        Args:
            filepath: 点云文件路径
            
        Returns:
            Open3D点云对象或None
        """
        try:
            filepath = Path(filepath)
            
            if not filepath.exists():
                logger.error(f"文件不存在: {filepath}")
                return None
            
            logger.info(f"加载点云: {filepath}")
            cloud = o3d.io.read_point_cloud(str(filepath))
            
            logger.info(f"点云加载成功: {len(cloud.points)} 个点")
            return cloud
            
        except Exception as e:
            logger.error(f"点云加载失败: {e}")
            return None
    
    @staticmethod
    def load_lidar_csv(filepath: str, 
                      has_intensity: bool = True) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """
        从CSV文件加载激光雷达数据
        
        CSV格式: x,y,z[,intensity]
        
        Args:
            filepath: CSV文件路径
            has_intensity: 是否包含强度值
            
        Returns:
            (点云数组, 强度数组) 或 (点云数组, None)
        """
        try:
            filepath = Path(filepath)
            
            if not filepath.exists():
                logger.error(f"文件不存在: {filepath}")
                return np.array([]), None
            
            logger.info(f"加载激光雷达数据: {filepath}")
            data = np.loadtxt(filepath, delimiter=',', skiprows=1)
            
            if has_intensity and data.shape[1] >= 4:
                points = data[:, :3]
                intensities = data[:, 3]
            else:
                points = data[:, :3]
                intensities = None
            
            logger.info(f"数据加载成功: {len(points)} 个点")
            return points, intensities
            
        except Exception as e:
            logger.error(f"激光雷达数据加载失败: {e}")
            return np.array([]), None
    
    @staticmethod
    def load_trajectory(filepath: str) -> Optional[np.ndarray]:
        """
        加载轨迹文件
        
        文件格式支持:
        - JSON: [x, y, z, qx, qy, qz, qw]
        - NPZ: numpy压缩格式
        - TUM格式: timestamp x y z qx qy qz qw
        
        Args:
            filepath: 轨迹文件路径
            
        Returns:
            轨迹数据数组
        """
        try:
            filepath = Path(filepath)
            
            if not filepath.exists():
                logger.error(f"文件不存在: {filepath}")
                return None
            
            logger.info(f"加载轨迹: {filepath}")
            
            if filepath.suffix == '.json':
                with open(filepath, 'r') as f:
                    data = json.load(f)
                trajectory = np.array(data)
                
            elif filepath.suffix == '.npz':
                data = np.load(filepath)
                trajectory = data['trajectory']
                
            elif filepath.suffix == '.txt':
                trajectory = np.loadtxt(filepath)
                
            else:
                logger.error(f"不支持的文件格式: {filepath.suffix}")
                return None
            
            logger.info(f"轨迹加载成功: {len(trajectory)} 个位姿")
            return trajectory
            
        except Exception as e:
            logger.error(f"轨迹加载失败: {e}")
            return None
    
    @staticmethod
    def load_config(filepath: str) -> Optional[Dict]:
        """
        加载配置文件
        
        Args:
            filepath: 配置文件路径 (.json)
            
        Returns:
            配置字典或None
        """
        try:
            filepath = Path(filepath)
            
            if not filepath.exists():
                logger.error(f"配置文件不存在: {filepath}")
                return None
            
            with open(filepath, 'r') as f:
                config = json.load(f)
            
            logger.info(f"配置文件加载成功: {filepath}")
            return config
            
        except Exception as e:
            logger.error(f"配置文件加载失败: {e}")
            return None
    
    @staticmethod
    def load_multiple_clouds(directory: str) -> Dict[str, o3d.geometry.PointCloud]:
        """
        加载目录中的所有点云文件
        
        Args:
            directory: 目录路径
            
        Returns:
            {文件名: 点云对象} 字典
        """
        clouds = {}
        dir_path = Path(directory)
        
        if not dir_path.exists():
            logger.error(f"目录不存在: {directory}")
            return clouds
        
        # 支持的点云格式
        supported_formats = ['.pcd', '.ply', '.xyz']
        
        for cloud_file in dir_path.iterdir():
            if cloud_file.suffix.lower() in supported_formats:
                try:
                    cloud = DataLoader.load_point_cloud(str(cloud_file))
                    if cloud is not None:
                        clouds[cloud_file.stem] = cloud
                        logger.info(f"加载: {cloud_file.name}")
                except Exception as e:
                    logger.warning(f"加载 {cloud_file.name} 失败: {e}")
        
        logger.info(f"共加载 {len(clouds)} 个点云")
        return clouds
    
    @staticmethod
    def preprocess_points(points: np.ndarray,
                         remove_outliers: bool = True,
                         voxel_size: Optional[float] = None) -> np.ndarray:
        """
        预处理点云数据
        
        Args:
            points: 输入点云 (N, 3)
            remove_outliers: 是否移除离群点
            voxel_size: 体素大小（用于下采样）
            
        Returns:
            处理后的点云
        """
        try:
            # 创建临时点云对象
            cloud = o3d.geometry.PointCloud()
            cloud.points = o3d.utility.Vector3dVector(points)
            
            # 移除离群点
            if remove_outliers:
                cloud, _ = cloud.remove_statistical_outlier(
                    nb_neighbors=20, 
                    std_ratio=2.0
                )
                logger.info(f"移除离群点后: {len(cloud.points)} 个点")
            
            # 下采样
            if voxel_size is not None and voxel_size > 0:
                cloud = cloud.voxel_down_sample(voxel_size)
                logger.info(f"下采样后: {len(cloud.points)} 个点")
            
            return np.asarray(cloud.points)
            
        except Exception as e:
            logger.error(f"点云预处理失败: {e}")
            return points
    
    @staticmethod
    def save_point_cloud(points: np.ndarray, 
                        filepath: str,
                        colors: Optional[np.ndarray] = None):
        """
        保存点云文件
        
        Args:
            points: 点云数据 (N, 3)
            filepath: 保存路径
            colors: 点云颜色 (N, 3) 可选
        """
        try:
            cloud = o3d.geometry.PointCloud()
            cloud.points = o3d.utility.Vector3dVector(points)
            
            if colors is not None:
                cloud.colors = o3d.utility.Vector3dVector(colors)
            
            filepath = Path(filepath)
            filepath.parent.mkdir(parents=True, exist_ok=True)
            
            o3d.io.write_point_cloud(str(filepath), cloud)
            logger.info(f"点云已保存: {filepath}")
            
        except Exception as e:
            logger.error(f"点云保存失败: {e}")
    
    @staticmethod
    def save_trajectory(trajectory: np.ndarray,
                       filepath: str,
                       format: str = 'json'):
        """
        保存轨迹文件
        
        Args:
            trajectory: 轨迹数据
            filepath: 保存路径
            format: 保存格式 ('json', 'npz', 'txt')
        """
        try:
            filepath = Path(filepath)
            filepath.parent.mkdir(parents=True, exist_ok=True)
            
            if format == 'json':
                with open(filepath, 'w') as f:
                    json.dump(trajectory.tolist(), f, indent=2)
                    
            elif format == 'npz':
                np.savez(filepath, trajectory=trajectory)
                
            elif format == 'txt':
                np.savetxt(filepath, trajectory)
            
            logger.info(f"轨迹已保存: {filepath}")
            
        except Exception as e:
            logger.error(f"轨迹保存失败: {e}")
