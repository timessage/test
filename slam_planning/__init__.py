"""
PegasusSimulator SLAM Planning 模块
激光雷达SLAM建图 + 3D点云路径规划系统
"""

__version__ = "1.0.0"
__author__ = "PegasusSimulator Contributors"
__description__ = "LIDAR SLAM and 3D Path Planning for PegasusSimulator"

# 核心模块
from .core.lidar_slam import LidarSLAM
from .core.collision_checker import CollisionChecker
from .core.map_builder import MapBuilder

# 规划模块
from .planning.path_planner import RRTPlanner, AStarPlanner
from .planning.trajectory_optimizer import TrajectoryOptimizer
from .planning.waypoint_generator import WaypointGenerator

# 可视化模块
from .visualization.map_visualization import MapVisualizer
from .visualization.path_visualization import PathVisualizer
from .visualization.statistics import StatisticsPlotter

# 集成模块
from .integration.pegasus_integration import PegasusSLAMPlanner, PlanningResult
from .integration.drone_controller import PegasusDroneController
from .integration.sensor_simulator import SimulatedLiDARSensor

# 工具模块
from .utils.data_loader import DataLoader
from .utils.cloud_utils import CloudUtils
from .utils.math_utils import MathUtils

__all__ = [
    # Core
    'LidarSLAM',
    'CollisionChecker',
    'MapBuilder',
    
    # Planning
    'RRTPlanner',
    'AStarPlanner',
    'TrajectoryOptimizer',
    'WaypointGenerator',
    
    # Visualization
    'MapVisualizer',
    'PathVisualizer',
    'StatisticsPlotter',
    
    # Integration
    'PegasusSLAMPlanner',
    'PlanningResult',
    'PegasusDroneController',
    'SimulatedLiDARSensor',
    
    # Utils
    'DataLoader',
    'CloudUtils',
    'MathUtils',
]
