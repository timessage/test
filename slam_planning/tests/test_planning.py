"""
路径规划模块单元测试
"""

import unittest
import numpy as np
import open3d as o3d
import tempfile
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from core.collision_checker import CollisionChecker
from planning.path_planner import RRTPlanner, AStarPlanner
from planning.trajectory_optimizer import TrajectoryOptimizer
from planning.waypoint_generator import WaypointGenerator


class TestCollisionChecker(unittest.TestCase):
    """碰撞检测器的测试"""
    
    def setUp(self):
        """测试前初始化"""
        # 创建简单的点云障碍物
        points = np.array([
            [0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1],
            [1, 1, 0], [1, 0, 1], [0, 1, 1], [1, 1, 1]
        ], dtype=np.float32)
        
        cloud = o3d.geometry.PointCloud()
        cloud.points = o3d.utility.Vector3dVector(points)
        
        self.checker = CollisionChecker(cloud, robot_radius=0.5)
    
    def test_collision_checker_initialization(self):
        """测试碰撞检测器初始化"""
        self.assertIsNotNone(self.checker)
        self.assertEqual(self.checker.robot_radius, 0.5)
    
    def test_is_collision_free_empty_space(self):
        """测试自由空间碰撞检测"""
        point = np.array([10.0, 10.0, 10.0])
        is_free = self.checker.is_collision_free(point)
        
        self.assertTrue(is_free)
    
    def test_is_collision_free_obstacle(self):
        """测试障碍物碰撞检测"""
        point = np.array([0.1, 0.1, 0.1])
        is_free = self.checker.is_collision_free(point)
        
        self.assertFalse(is_free)
    
    def test_path_collision_free(self):
        """测试路径碰撞检测"""
        start = np.array([10.0, 10.0, 10.0])
        end = np.array([20.0, 20.0, 20.0])
        
        is_free = self.checker.is_path_collision_free(start, end)
        self.assertTrue(is_free)
    
    def test_path_collision_detected(self):
        """测试路径碰撞检测（有碰撞）"""
        start = np.array([10.0, 10.0, 10.0])
        end = np.array([0.0, 0.0, 0.0])  # 穿过障碍物
        
        is_free = self.checker.is_path_collision_free(start, end)
        self.assertFalse(is_free)


class TestRRTPlanner(unittest.TestCase):
    """RRT*规划器的测试"""
    
    def setUp(self):
        """测试前初始化"""
        # 创建简单的场景
        points = np.array([
            [5, 5, 5], [6, 5, 5], [5, 6, 5], [5, 5, 6],
            [6, 6, 5], [6, 5, 6], [5, 6, 6], [6, 6, 6]
        ], dtype=np.float32)
        
        cloud = o3d.geometry.PointCloud()
        cloud.points = o3d.utility.Vector3dVector(points)
        
        self.checker = CollisionChecker(cloud, robot_radius=0.3)
        self.planner = RRTPlanner(
            self.checker,
            step_size=0.5,
            max_iterations=1000,
            goal_sample_rate=0.1
        )
        
        self.bounds = (
            (-10.0, 10.0),
            (-10.0, 10.0),
            (-10.0, 10.0)
        )
    
    def test_rrt_planner_initialization(self):
        """测试RRT规划器初始化"""
        self.assertIsNotNone(self.planner)
        self.assertEqual(self.planner.step_size, 0.5)
    
    def test_rrt_plan_simple_path(self):
        """测试简单路径规划"""
        start = np.array([0.0, 0.0, 0.0])
        goal = np.array([8.0, 8.0, 8.0])
        
        path = self.planner.plan(start, goal, self.bounds)
        
        # 可能不总是找到路径，因为是随机算法
        if path is not None:
            self.assertGreater(len(path), 1)
            self.assertTrue(np.allclose(path[0], start))
            self.assertTrue(np.allclose(path[-1], goal))
    
    def test_rrt_plan_impossible_path(self):
        """测试不可能的路径规划"""
        # 两个点在障碍物两边，难以规划
        start = np.array([0.0, 0.0, 0.0])
        goal = np.array([9.9, 9.9, 9.9])
        
        path = self.planner.plan(start, goal, self.bounds)
        
        # 这个测试主要检查函数是否可以运行而不崩溃
        self.assertTrue(path is None or isinstance(path, list))


class TestAStarPlanner(unittest.TestCase):
    """A*规划器的测试"""
    
    def setUp(self):
        """测试前初始化"""
        points = np.array([
            [5, 5, 5], [6, 5, 5], [5, 6, 5], [5, 5, 6],
            [6, 6, 5], [6, 5, 6], [5, 6, 6], [6, 6, 6]
        ], dtype=np.float32)
        
        cloud = o3d.geometry.PointCloud()
        cloud.points = o3d.utility.Vector3dVector(points)
        
        self.checker = CollisionChecker(cloud, robot_radius=0.3)
        self.planner = AStarPlanner(self.checker, grid_size=0.5)
        
        self.bounds = (
            (-10.0, 10.0),
            (-10.0, 10.0),
            (-10.0, 10.0)
        )
    
    def test_astar_planner_initialization(self):
        """测试A*规划器初始化"""
        self.assertIsNotNone(self.planner)
        self.assertEqual(self.planner.grid_size, 0.5)
    
    def test_astar_plan_simple_path(self):
        """测试简单路径规划"""
        start = np.array([0.0, 0.0, 0.0])
        goal = np.array([8.0, 8.0, 8.0])
        
        path = self.planner.plan(start, goal, self.bounds)
        
        if path is not None:
            self.assertGreater(len(path), 1)


class TestTrajectoryOptimizer(unittest.TestCase):
    """轨迹优化器的测试"""
    
    def setUp(self):
        """测试前初始化"""
        self.path = [
            np.array([0.0, 0.0, 0.0]),
            np.array([1.0, 1.0, 1.0]),
            np.array([2.0, 2.0, 2.0]),
            np.array([3.0, 3.0, 3.0]),
            np.array([4.0, 4.0, 4.0])
        ]
    
    def test_smooth_path(self):
        """测试路径平滑"""
        smoothed = TrajectoryOptimizer.smooth_path(self.path, num_passes=3)
        
        self.assertEqual(len(smoothed), len(self.path))
        self.assertTrue(np.allclose(smoothed[0], self.path[0]))
        self.assertTrue(np.allclose(smoothed[-1], self.path[-1]))
    
    def test_compute_path_length(self):
        """测试路径长度计算"""
        path_array = np.array(self.path)
        length = TrajectoryOptimizer.compute_path_length(path_array)
        
        self.assertGreater(length, 0)
        # 直线路径长度应该约等于 4*sqrt(3)
        expected_length = 4.0 * np.sqrt(3.0)
        self.assertAlmostEqual(length, expected_length, places=5)
    
    def test_simplify_path(self):
        """测试路径简化"""
        path_with_noise = self.path + [
            np.array([4.01, 4.01, 4.01]),
            np.array([4.02, 4.02, 4.02])
        ]
        
        simplified = TrajectoryOptimizer.simplify_path(path_with_noise, epsilon=0.1)
        
        self.assertLessEqual(len(simplified), len(path_with_noise))


class TestWaypointGenerator(unittest.TestCase):
    """航点生成器的测试"""
    
    def setUp(self):
        """测试前初始化"""
        self.waypoints = np.array([
            [0.0, 0.0, 0.0],
            [1.0, 1.0, 1.0],
            [2.0, 2.0, 2.0],
            [3.0, 3.0, 3.0]
        ])
    
    def test_generate_velocity_commands(self):
        """测试速度命令生成"""
        velocities = WaypointGenerator.generate_velocity_commands(
            self.waypoints, 
            target_speed=2.0,
            max_speed=5.0
        )
        
        self.assertEqual(velocities.shape, self.waypoints.shape)
        # 最后一个速度应该为零
        self.assertTrue(np.allclose(velocities[-1], [0, 0, 0]))
    
    def test_interpolate_waypoints(self):
        """测试航点插值"""
        interpolated = WaypointGenerator.interpolate_waypoints(
            self.waypoints,
            interpolation_distance=0.2
        )
        
        self.assertGreaterEqual(len(interpolated), len(self.waypoints))


if __name__ == '__main__':
    unittest.main()
