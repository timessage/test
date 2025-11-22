"""
激光雷达SLAM建图模块
使用Open3D进行点云处理和SLAM
"""

import numpy as np
import open3d as o3d
from collections import deque
import logging
from typing import List, Tuple, Optional

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class LidarSLAM:
    """激光雷达SLAM建图器"""
    
    def __init__(self, voxel_size: float = 0.05, max_depth: float = 100.0):
        """
        初始化SLAM建图器
        
        Args:
            voxel_size: 体素大小，用于点云下采样
            max_depth: 激光雷达最大测量距离
        """
        self.voxel_size = voxel_size
        self.max_depth = max_depth
        
        # 全局点云地图
        self.global_cloud = o3d.geometry.PointCloud()
        
        # 位姿估计
        self.current_pose = np.eye(4)
        self.pose_history = [self.current_pose.copy()]
        
        # 关键帧
        self.keyframes = []
        self.keyframe_poses = []
        
        # ICP配置
        self.icp_threshold = 0.02
        
        logger.info("LidarSLAM初始化完成")
    
    def process_lidar_scan(self, 
                          points: np.ndarray, 
                          intensities: Optional[np.ndarray] = None) -> o3d.geometry.PointCloud:
        """
        处理单帧激光雷达扫描数据
        
        Args:
            points: (N, 3) 点云坐标
            intensities: (N,) 点云强度值（可选）
            
        Returns:
            处理后的点云
        """
        cloud = o3d.geometry.PointCloud()
        cloud.points = o3d.utility.Vector3dVector(points)
        
        if intensities is not None:
            colors = np.zeros((len(points), 3))
            norm_intensities = (intensities - intensities.min()) / (intensities.max() - intensities.min() + 1e-6)
            colors[:, 0] = norm_intensities
            cloud.colors = o3d.utility.Vector3dVector(colors)
        
        # 移除离群点
        cloud, _ = cloud.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)
        
        # 下采样
        cloud = cloud.voxel_down_sample(self.voxel_size)
        
        # 估计法向量
        cloud.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamHybrid(
            radius=0.1, max_nn=30))
        
        return cloud
    
    def register_frame(self, current_cloud: o3d.geometry.PointCloud) -> bool:
        """
        使用ICP配准当前帧到全局地图
        
        Args:
            current_cloud: 当前帧点云
            
        Returns:
            配准是否成功
        """
        if len(self.global_cloud.points) == 0:
            self.global_cloud = current_cloud
            self.keyframes.append(current_cloud)
            self.keyframe_poses.append(self.current_pose.copy())
            return True
        
        try:
            reg = o3d.pipelines.registration.registration_icp(
                current_cloud,
                self.global_cloud,
                self.icp_threshold,
                np.eye(4),
                o3d.pipelines.registration.TransformationEstimationPointToPlane(),
                o3d.pipelines.registration.ICPConvergenceCriteria(
                    max_iteration=50
                )
            )
            
            if reg.fitness < 0.3:
                logger.warning(f"ICP配准质量较低: fitness={reg.fitness:.4f}")
                return False
            
            self.current_pose = reg.transformation @ self.current_pose
            self.pose_history.append(self.current_pose.copy())
            
            current_cloud_transformed = current_cloud.transform(self.current_pose)
            self.global_cloud += current_cloud_transformed
            
            if len(self.keyframes) % 10 == 0:
                self.global_cloud = self.global_cloud.voxel_down_sample(self.voxel_size * 2)
            
            if reg.fitness > 0.7:
                self.keyframes.append(current_cloud)
                self.keyframe_poses.append(self.current_pose.copy())
            
            return True
            
        except Exception as e:
            logger.error(f"ICP配准失败: {e}")
            return False
    
    def get_global_map(self) -> o3d.geometry.PointCloud:
        """获取全局点云地图"""
        return self.global_cloud
    
    def get_current_pose(self) -> np.ndarray:
        """获取当前位姿"""
        return self.current_pose.copy()
    
    def save_map(self, filepath: str):
        """保存点云地图"""
        o3d.io.write_point_cloud(filepath, self.global_cloud)
        logger.info(f"地图已保存到: {filepath}")
    
    def save_trajectory(self, filepath: str):
        """保存轨迹"""
        trajectory = o3d.camera.PinholeCameraTrajectory()
        for pose in self.pose_history:
            param = o3d.camera.PinholeCameraParameters()
            param.extrinsic = pose
            trajectory.parameters.append(param)
        
        o3d.io.write_pinhole_camera_trajectory(filepath, trajectory)
        logger.info(f"轨迹已保存到: {filepath}")
