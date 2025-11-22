"""
Pegasus无人机控制器
"""

import numpy as np
from typing import Optional, Dict
import logging

logger = logging.getLogger(__name__)


class PegasusDroneController:
    """Pegasus无人机控制器"""
    
    def __init__(self, slam_planner):
        """
        初始化无人机控制器
        
        Args:
            slam_planner: PegasusSLAMPlanner实例
        """
        self.slam_planner = slam_planner
        self.current_position = np.array([0.0, 0.0, 0.0])
        self.current_velocity = np.array([0.0, 0.0, 0.0])
        self.max_speed = 5.0
        self.max_acceleration = 2.0
    
    def process_lidar_data(self, 
                          lidar_data: Dict) -> bool:
        """
        处理激光雷达数据
        
        Args:
            lidar_data: 激光雷达数据字典
            
        Returns:
            处理是否成功
        """
        try:
            points = lidar_data['points']
            intensities = lidar_data.get('intensities', None)
            
            result = self.slam_planner.process_lidar_scan(points, intensities)
            
            return result['success']
        except Exception as e:
            logger.error(f"激光雷达数据处理失败: {e}")
            return False
    
    def update_position(self, position: np.ndarray, velocity: np.ndarray):
        """
        更新无人机位置和速度
        
        Args:
            position: 当前位置 (3,)
            velocity: 当前速度 (3,)
        """
        self.current_position = position.copy()
        self.current_velocity = velocity.copy()
    
    def plan_waypoints(self, 
                      goal: np.ndarray,
                      algorithm: str = 'rrt') -> Optional[np.ndarray]:
        """
        规划路径并生成航点
        
        Args:
            goal: 目标位置 (3,)
            algorithm: 规划算法
            
        Returns:
            航点数组 (N, 3)
        """
        if not self.slam_planner.build_collision_detector():
            logger.error("无法构建碰撞检测器")
            return None
        
        result = self.slam_planner.plan_path(
            self.current_position,
            goal,
            algorithm=algorithm
        )
        
        if not result.success:
            logger.error("路径规划失败")
            return None
        
        waypoints = self._smooth_path(result.path)
        
        return np.array(waypoints)
    
    def _smooth_path(self, path: list, num_smooth_passes: int = 5) -> list:
        """
        使用移动平均平滑路径
        
        Args:
            path: 原始路径点列表
            num_smooth_passes: 平滑次数
            
        Returns:
            平滑后的路径
        """
        smoothed = [p.copy() for p in path]
        
        for _ in range(num_smooth_passes):
            new_smoothed = [smoothed[0]]
            
            for i in range(1, len(smoothed) - 1):
                new_point = (smoothed[i-1] + smoothed[i] + smoothed[i+1]) / 3.0
                new_smoothed.append(new_point)
            
            new_smoothed.append(smoothed[-1])
            smoothed = new_smoothed
        
        return smoothed
    
    def compute_trajectory_velocity(self, 
                                   waypoints: np.ndarray,
                                   target_speed: float = 3.0) -> np.ndarray:
        """
        根据航点计算速度指令
        
        Args:
            waypoints: 航点 (N, 3)
            target_speed: 目标速度 m/s
            
        Returns:
            速度指令 (N, 3)
        """
        velocities = []
        
        for i in range(len(waypoints) - 1):
            direction = waypoints[i+1] - waypoints[i]
            distance = np.linalg.norm(direction)
            
            if distance > 1e-6:
                direction = direction / distance
                velocity = direction * min(target_speed, self.max_speed)
            else:
                velocity = np.array([0.0, 0.0, 0.0])
            
            velocities.append(velocity)
        
        velocities.append(np.array([0.0, 0.0, 0.0]))
        
        return np.array(velocities)
