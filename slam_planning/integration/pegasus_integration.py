"""
PegasusSimulator SLAM和路径规划集成模块
"""

import numpy as np
import open3d as o3d
from typing import Optional, List, Dict
import logging
from dataclasses import dataclass
import json
from datetime import datetime

from ..core.lidar_slam import LidarSLAM
from ..core.collision_checker import CollisionChecker
from ..planning.path_planner import RRTPlanner, AStarPlanner
from ..visualization.map_visualization import MapVisualizer

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


@dataclass
class PlanningResult:
    """路径规划结果"""
    success: bool
    path: Optional[List[np.ndarray]] = None
    path_length: float = 0.0
    algorithm: str = ""
    planning_time: float = 0.0
    num_waypoints: int = 0


class PegasusSLAMPlanner:
    """集成SLAM和路径规划的系统"""
    
    def __init__(self, 
                 config_file: Optional[str] = None):
        """
        初始化系统
        
        Args:
            config_file: 配置文件路径
        """
        self.config = self._load_config(config_file)
        
        self.slam = LidarSLAM(
            voxel_size=self.config['slam']['voxel_size'],
            max_depth=self.config['slam']['max_depth']
        )
        
        self.collision_checker = None
        self.planners = {}
        
        logger.info("PegasusSLAMPlanner系统初始化完成")
    
    def _load_config(self, config_file: Optional[str] = None) -> Dict:
        """加载配置文件"""
        if config_file:
            try:
                with open(config_file, 'r') as f:
                    return json.load(f)
            except Exception as e:
                logger.warning(f"配置文件加载失败: {e}，使用默认配置")
        
        return {
            'slam': {
                'voxel_size': 0.05,
                'max_depth': 100.0
            },
            'planning': {
                'robot_radius': 0.5,
                'rrt_step_size': 1.0,
                'rrt_max_iterations': 5000,
                'astar_grid_size': 0.5
            },
            'bounds': {
                'x': [-50, 50],
                'y': [-50, 50],
                'z': [0, 30]
            }
        }
    
    def process_lidar_scan(self, 
                          points: np.ndarray,
                          intensities: Optional[np.ndarray] = None) -> Dict:
        """
        处理激光雷达扫描
        
        Args:
            points: (N, 3) 点云坐标
            intensities: (N,) 点云强度
            
        Returns:
            处理结果信息
        """
        logger.info(f"处理激光雷达扫描: {len(points)} 个点")
        
        cloud = self.slam.process_lidar_scan(points, intensities)
        success = self.slam.register_frame(cloud)
        
        current_pose = self.slam.get_current_pose()
        
        result = {
            'success': success,
            'num_points': len(points),
            'num_points_after_processing': len(cloud.points),
            'pose': current_pose.tolist(),
            'global_points': len(self.slam.get_global_map().points)
        }
        
        logger.info(f"SLAM配准结果: {result}")
        
        return result
    
    def build_collision_detector(self):
        """基于当前地图构建碰撞检测器"""
        cloud = self.slam.get_global_map()
        
        if len(cloud.points) == 0:
            logger.warning("全局点云为空，无法构建碰撞检测器")
            return False
        
        self.collision_checker = CollisionChecker(
            cloud,
            robot_radius=self.config['planning']['robot_radius']
        )
        
        logger.info("碰撞检测器构建完成")
        return True
    
    def plan_path(self,
                 start: np.ndarray,
                 goal: np.ndarray,
                 algorithm: str = 'rrt',
                 visualize: bool = False) -> PlanningResult:
        """
        规划路径
        
        Args:
            start: 起点 (3,)
            goal: 终点 (3,)
            algorithm: 规划算法 ('rrt' 或 'astar')
            visualize: 是否可视化
            
        Returns:
            PlanningResult对象
        """
        import time
        
        if self.collision_checker is None:
            logger.error("碰撞检测器未初始化，请先调用build_collision_detector")
            return PlanningResult(success=False)
        
        bounds = (
            tuple(self.config['bounds']['x']),
            tuple(self.config['bounds']['y']),
            tuple(self.config['bounds']['z'])
        )
        
        start_time = time.time()
        
        try:
            if algorithm.lower() == 'rrt':
                planner = RRTPlanner(
                    self.collision_checker,
                    step_size=self.config['planning']['rrt_step_size'],
                    max_iterations=self.config['planning']['rrt_max_iterations']
                )
                path = planner.plan(start, goal, bounds)
                
            elif algorithm.lower() == 'astar':
                planner = AStarPlanner(
                    self.collision_checker,
                    grid_size=self.config['planning']['astar_grid_size']
                )
                path = planner.plan(start, goal, bounds)
            else:
                logger.error(f"未知的规划算法: {algorithm}")
                return PlanningResult(success=False)
            
            planning_time = time.time() - start_time
            
            if path:
                path_length = sum(
                    np.linalg.norm(path[i+1] - path[i]) 
                    for i in range(len(path) - 1)
                )
                
                result = PlanningResult(
                    success=True,
                    path=path,
                    path_length=path_length,
                    algorithm=algorithm,
                    planning_time=planning_time,
                    num_waypoints=len(path)
                )
                
                logger.info(f"路径规划成功 ({algorithm}): "
                          f"长度={path_length:.2f}m, "
                          f"路点数={len(path)}, "
                          f"用时={planning_time:.2f}s")
                
                return result
            else:
                logger.warning(f"{algorithm}路径规划失败")
                return PlanningResult(success=False, algorithm=algorithm, 
                                    planning_time=planning_time)
        
        except Exception as e:
            logger.error(f"路径规划异常: {e}")
            return PlanningResult(success=False)
    
    def save_map(self, filepath: str):
        """保存点云地图"""
        self.slam.save_map(filepath)
    
    def save_trajectory(self, filepath: str):
        """保存轨迹"""
        self.slam.save_trajectory(filepath)
    
    def get_map_statistics(self) -> Dict:
        """获取地图统计信息"""
        cloud = self.slam.get_global_map()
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
