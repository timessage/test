"""
统计信息绘制模块
"""

import open3d as o3d
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import logging

logger = logging.getLogger(__name__)


class StatisticsPlotter:
    """统计信息绘制器"""
    
    @staticmethod
    def plot_cloud_statistics(cloud: o3d.geometry.PointCloud):
        """
        绘制点云统计信息
        
        Args:
            cloud: 点云对象
        """
        points = np.asarray(cloud.points)
        
        fig = plt.figure(figsize=(15, 5))
        
        ax1 = fig.add_subplot(131, projection='3d')
        ax1.scatter(points[:, 0], points[:, 1], points[:, 2], c='b', s=1)
        ax1.set_xlabel('X')
        ax1.set_ylabel('Y')
        ax1.set_zlabel('Z')
        ax1.set_title('3D Point Cloud')
        
        ax2 = fig.add_subplot(132)
        ax2.hist(points[:, 2], bins=50, edgecolor='black')
        ax2.set_xlabel('Height (Z)')
        ax2.set_ylabel('Count')
        ax2.set_title('Height Distribution')
        
        ax3 = fig.add_subplot(133)
        h = ax3.hist2d(points[:, 0], points[:, 1], bins=50, cmap='hot')
        ax3.set_xlabel('X')
        ax3.set_ylabel('Y')
        ax3.set_title('Point Density (Top View)')
        plt.colorbar(h[3], ax=ax3)
        
        plt.tight_layout()
        plt.show()
    
    @staticmethod
    def plot_trajectory(poses: list):
        """
        绘制轨迹
        
        Args:
            poses: 位姿列表
        """
        positions = [pose[:3, 3] for pose in poses]
        positions = np.array(positions)
        
        fig = plt.figure(figsize=(12, 5))
        
        ax1 = fig.add_subplot(121, projection='3d')
        ax1.plot(positions[:, 0], positions[:, 1], positions[:, 2], 'b-')
        ax1.scatter(positions[0, 0], positions[0, 1], positions[0, 2], 
                   c='g', s=100, label='Start')
        ax1.scatter(positions[-1, 0], positions[-1, 1], positions[-1, 2], 
                   c='r', s=100, label='End')
        ax1.set_xlabel('X')
        ax1.set_ylabel('Y')
        ax1.set_zlabel('Z')
        ax1.set_title('3D Trajectory')
        ax1.legend()
        
        ax2 = fig.add_subplot(122)
        ax2.plot(positions[:, 0], positions[:, 1], 'b-')
        ax2.scatter(positions[0, 0], positions[0, 1], c='g', s=100, label='Start')
        ax2.scatter(positions[-1, 0], positions[-1, 1], c='r', s=100, label='End')
        ax2.set_xlabel('X')
        ax2.set_ylabel('Y')
        ax2.set_title('2D Top View')
        ax2.legend()
        ax2.axis('equal')
        
        plt.tight_layout()
        plt.show()
