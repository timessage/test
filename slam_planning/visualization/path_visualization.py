"""
路径可视化模块
"""

import open3d as o3d
import numpy as np
import logging

logger = logging.getLogger(__name__)


class PathVisualizer:
    """路径可视化器"""
    
    @staticmethod
    def visualize_path(cloud: o3d.geometry.PointCloud,
                      path: list,
                      start_color: list = [0, 1, 0],
                      end_color: list = [1, 0, 0],
                      path_color: list = [0, 0, 1]):
        """
        可视化规划的路径
        
        Args:
            cloud: 点云
            path: 路径点列表
            start_color: 起点颜色
            end_color: 终点颜色
            path_color: 路径颜色
        """
        vis = o3d.visualization.Visualizer()
        vis.create_window(window_name="Path Planning Result")
        vis.add_geometry(cloud)
        
        # 添加路径
        path_array = np.array(path)
        path_line = o3d.geometry.LineSet()
        path_line.points = o3d.utility.Vector3dVector(path_array)
        path_line.lines = o3d.utility.Vector2iVector(
            [[i, i+1] for i in range(len(path_array)-1)]
        )
        
        colors = np.zeros((len(path_array)-1, 3))
        colors[:, :] = path_color
        path_line.colors = o3d.utility.Vector3dVector(colors)
        
        vis.add_geometry(path_line)
        
        # 添加起点和终点
        start_sphere = o3d.geometry.TriangleMesh.create_sphere(radius=0.5)
        start_sphere.paint_uniform_color(start_color)
        start_sphere.translate(path[0])
        
        goal_sphere = o3d.geometry.TriangleMesh.create_sphere(radius=0.5)
        goal_sphere.paint_uniform_color(end_color)
        goal_sphere.translate(path[-1])
        
        vis.add_geometry(start_sphere)
        vis.add_geometry(goal_sphere)
        
        vis.run()
        vis.destroy_window()
    
    @staticmethod
    def save_path_visualization(cloud: o3d.geometry.PointCloud,
                               path: list,
                               filepath: str,
                               width: int = 1024,
                               height: int = 768):
        """保存路径可视化图像"""
        vis = o3d.visualization.Visualizer()
        vis.create_window(width=width, height=height, visible=False)
        vis.add_geometry(cloud)
        
        path_array = np.array(path)
        path_line = o3d.geometry.LineSet()
        path_line.points = o3d.utility.Vector3dVector(path_array)
        path_line.lines = o3d.utility.Vector2iVector(
            [[i, i+1] for i in range(len(path_array)-1)]
        )
        
        colors = np.zeros((len(path_array)-1, 3))
        colors[:, 0] = 1.0
        path_line.colors = o3d.utility.Vector3dVector(colors)
        
        vis.add_geometry(path_line)
        
        vis.capture_screen_image(filepath)
        vis.destroy_window()
        logger.info(f"路径可视化已保存到: {filepath}")
