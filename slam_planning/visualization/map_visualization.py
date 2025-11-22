"""
点云地图可视化模块
"""

import open3d as o3d
import numpy as np
import logging

logger = logging.getLogger(__name__)


class MapVisualizer:
    """地图可视化器"""
    
    @staticmethod
    def visualize_point_cloud(cloud: o3d.geometry.PointCloud, 
                             title: str = "Point Cloud",
                             window_name: str = "PegasusSimulator - 3D Point Cloud"):
        """
        实时可视化点云
        
        Args:
            cloud: 点云对象
            title: 标题
            window_name: 窗口名称
        """
        vis = o3d.visualization.Visualizer()
        vis.create_window(window_name=window_name)
        vis.add_geometry(cloud)
        
        ctr = vis.get_view_control()
        ctr.set_zoom(0.8)
        
        vis.run()
        vis.destroy_window()
        logger.info(f"关闭{window_name}")
    
    @staticmethod
    def visualize_with_trajectory(cloud: o3d.geometry.PointCloud,
                                 poses: list):
        """
        同时显示点云和轨迹
        
        Args:
            cloud: 点云对象
            poses: 位姿列表
        """
        vis = o3d.visualization.Visualizer()
        vis.create_window(window_name="Point Cloud with Trajectory")
        vis.add_geometry(cloud)
        
        line_set = MapVisualizer._create_trajectory_linesets(poses)
        vis.add_geometry(line_set)
        
        vis.run()
        vis.destroy_window()
    
    @staticmethod
    def save_visualization(cloud: o3d.geometry.PointCloud, 
                          filepath: str,
                          width: int = 1024,
                          height: int = 768):
        """
        保存点云渲染图像
        
        Args:
            cloud: 点云对象
            filepath: 保存路径
            width: 图像宽度
            height: 图像高度
        """
        vis = o3d.visualization.Visualizer()
        vis.create_window(width=width, height=height, visible=False)
        vis.add_geometry(cloud)
        
        ctr = vis.get_view_control()
        ctr.set_zoom(0.8)
        
        vis.capture_screen_image(filepath)
        vis.destroy_window()
        logger.info(f"点云渲染图已保存到: {filepath}")
    
    @staticmethod
    def _create_trajectory_linesets(poses: list) -> o3d.geometry.LineSet:
        """从位姿列表创建轨迹线集"""
        points = []
        lines = []
        
        for pose in poses:
            point = pose[:3, 3]
            points.append(point)
        
        for i in range(len(points) - 1):
            lines.append([i, i + 1])
        
        line_set = o3d.geometry.LineSet()
        line_set.points = o3d.utility.Vector3dVector(points)
        line_set.lines = o3d.utility.Vector2iVector(lines)
        
        colors = np.zeros((len(lines), 3))
        colors[:, 1] = 1.0
        line_set.colors = o3d.utility.Vector3dVector(colors)
        
        return line_set
