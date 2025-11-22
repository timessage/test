"""
航点生成模块
"""

import numpy as np
import logging

logger = logging.getLogger(__name__)


class WaypointGenerator:
    """航点生成器"""
    
    @staticmethod
    def generate_velocity_commands(waypoints: np.ndarray,
                                  target_speed: float = 3.0,
                                  max_speed: float = 5.0) -> np.ndarray:
        """
        根据航点计算速度指令
        
        Args:
            waypoints: 航点 (N, 3)
            target_speed: 目标速度 m/s
            max_speed: 最大速度 m/s
            
        Returns:
            速度指令 (N, 3)
        """
        velocities = []
        
        for i in range(len(waypoints) - 1):
            direction = waypoints[i+1] - waypoints[i]
            distance = np.linalg.norm(direction)
            
            if distance > 1e-6:
                direction = direction / distance
                velocity = direction * min(target_speed, max_speed)
            else:
                velocity = np.array([0.0, 0.0, 0.0])
            
            velocities.append(velocity)
        
        velocities.append(np.array([0.0, 0.0, 0.0]))
        
        return np.array(velocities)
    
    @staticmethod
    def interpolate_waypoints(waypoints: np.ndarray,
                             interpolation_distance: float = 0.5) -> np.ndarray:
        """
        在航点之间插入中间点
        
        Args:
            waypoints: 航点
            interpolation_distance: 插值距离
            
        Returns:
            插值后的航点
        """
        interpolated = [waypoints[0]]
        
        for i in range(len(waypoints) - 1):
            start = waypoints[i]
            end = waypoints[i + 1]
            
            direction = end - start
            distance = np.linalg.norm(direction)
            
            if distance > interpolation_distance:
                direction = direction / distance
                num_steps = int(distance / interpolation_distance)
                
                for j in range(1, num_steps):
                    interpolated_point = start + direction * j * interpolation_distance
                    interpolated.append(interpolated_point)
            
            interpolated.append(end)
        
        return np.array(interpolated)
