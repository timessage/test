"""
轨迹优化模块
"""

import numpy as np
import logging

logger = logging.getLogger(__name__)


class TrajectoryOptimizer:
    """轨迹优化器"""
    
    @staticmethod
    def smooth_path(path: list, num_passes: int = 5) -> list:
        """
        使用移动平均平滑路径
        
        Args:
            path: 原始路径点列表
            num_passes: 平滑次数
            
        Returns:
            平滑后的路径
        """
        smoothed = [p.copy() for p in path]
        
        for _ in range(num_passes):
            new_smoothed = [smoothed[0]]
            
            for i in range(1, len(smoothed) - 1):
                new_point = (smoothed[i-1] + smoothed[i] + smoothed[i+1]) / 3.0
                new_smoothed.append(new_point)
            
            new_smoothed.append(smoothed[-1])
            smoothed = new_smoothed
        
        return smoothed
    
    @staticmethod
    def compute_path_length(path: np.ndarray) -> float:
        """计算路径长度"""
        return sum(np.linalg.norm(path[i+1] - path[i]) 
                   for i in range(len(path) - 1))
    
    @staticmethod
    def simplify_path(path: list, epsilon: float = 0.1) -> list:
        """
        使用Douglas-Peucker算法简化路径
        
        Args:
            path: 路径点列表
            epsilon: 简化阈值
            
        Returns:
            简化后的路径
        """
        if len(path) < 3:
            return path
        
        # 计算点到直线的距离
        start = np.array(path[0])
        end = np.array(path[-1])
        
        max_dist = 0
        max_idx = 0
        
        for i in range(1, len(path) - 1):
            point = np.array(path[i])
            dist = TrajectoryOptimizer._point_to_line_distance(point, start, end)
            
            if dist > max_dist:
                max_dist = dist
                max_idx = i
        
        if max_dist > epsilon:
            # 递归简化
            left = TrajectoryOptimizer.simplify_path(path[:max_idx+1], epsilon)
            right = TrajectoryOptimizer.simplify_path(path[max_idx:], epsilon)
            return left[:-1] + right
        else:
            return [path[0], path[-1]]
    
    @staticmethod
    def _point_to_line_distance(point: np.ndarray, 
                               start: np.ndarray, 
                               end: np.ndarray) -> float:
        """计算点到直线的距离"""
        line_vec = end - start
        line_len = np.linalg.norm(line_vec)
        
        if line_len < 1e-6:
            return np.linalg.norm(point - start)
        
        t = max(0, min(1, np.dot(point - start, line_vec) / (line_len ** 2)))
        closest_point = start + t * line_vec
        
        return np.linalg.norm(point - closest_point)
