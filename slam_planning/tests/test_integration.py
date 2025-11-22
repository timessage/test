"""
集成测试 - SLAM和路径规划系统
"""

import unittest
import numpy as np
import open3d as o3d
import tempfile
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from integration.pegasus_integration import PegasusSLAMPlanner, PlanningResult
from integration.drone_controller import PegasusDroneController
from integration.sensor_simulator import SimulatedLiDARSensor
from utils.data_loader import DataLoader


class TestPegasusSLAMPlanner(unittest.TestCase):
    """PegasusSLAMPlanner集成测试"""
    
    def setUp(self):
        """测试前初始化"""
        self.planner = PegasusSLAMPlanner()
        self.temp_dir = tempfile.mkdtemp()
    
    def tearDown(self):
        """测试后清理"""
        import shutil
        if os.path.exists(self.temp_dir):
            shutil.rmtree(self.temp_dir)
    
    def _create_test_cloud(self, num_points=500) -> np.ndarray:
        """创建测试点云"""
        np.random.seed(42)
        points = np.random.randn(num_points, 3) * 5
        return points
    
    def test_system_initialization(self):
        """测试系统初始化"""
        self.assertIsNotNone(self.planner)
        self.assertIsNotNone(self.planner.slam)
        self.assertIsNone(self.planner.collision_checker)
    
    def test_load_config(self):
        """测试配置加载"""
        config = self.planner.config
        
        self.assertIn('slam', config)
        self.assertIn('planning', config)
        self.assertIn('bounds', config)
    
    def test_process_lidar_scan(self):
        """测试激光雷达扫描处理"""
        points = self._create_test_cloud()
        intensities = np.random.rand(len(points))
        
        result = self.planner.process_lidar_scan(points, intensities)
        
        self.assertTrue(result['success'])
        self.assertIn('global_points', result)
        self.assertGreater(result['global_points'], 0)
    
    def test_multiple_scans(self):
        """测试多帧扫描"""
        initial_points = 0
        
        for i in range(3):
            points = self._create_test_cloud(300)
            points[:, 0] += i * 1.0  # 平移
            
            result = self.planner.process_lidar_scan(points)
            
            self.assertTrue(result['success'])
            self.assertGreaterEqual(result['global_points'], initial_points)
            initial_points = result['global_points']
    
    def test_get_map_statistics(self):
        """测试地图统计"""
        points = self._create_test_cloud()
        self.planner.process_lidar_scan(points)
        
        stats = self.planner.get_map_statistics()
        
        self.assertIn('total_points', stats)
        self.assertIn('bounds', stats)
        self.assertIn('center', stats)
        self.assertIn('density', stats)
    
    def test_save_and_load_map(self):
        """测试地图保存和加载"""
        points = self._create_test_cloud()
        self.planner.process_lidar_scan(points)
        
        map_file = os.path.join(self.temp_dir, 'test_map.pcd')
        self.planner.save_map(map_file)
        
        self.assertTrue(os.path.exists(map_file))
        
        # 加载地图
        loaded = o3d.io.read_point_cloud(map_file)
        self.assertGreater(len(loaded.points), 0)
    
    def test_save_trajectory(self):
        """测试轨迹保存"""
        for i in range(3):
            points = self._create_test_cloud(200)
            self.planner.process_lidar_scan(points)
        
        traj_file = os.path.join(self.temp_dir, 'test_trajectory.json')
        self.planner.save_trajectory(traj_file)
        
        self.assertTrue(os.path.exists(traj_file))


class TestPegasusDroneController(unittest.TestCase):
    """无人机控制器集成测试"""
    
    def setUp(self):
        """测试前初始化"""
        self.planner = PegasusSLAMPlanner()
        self.controller = PegasusDroneController(self.planner)
    
    def _create_test_cloud(self, num_points=300) -> np.ndarray:
        """创建测试点云"""
        np.random.seed(42)
        points = np.random.randn(num_points, 3) * 5
        return points
    
    def test_controller_initialization(self):
        """测试控制器初始化"""
        self.assertIsNotNone(self.controller)
        self.assertEqual(self.controller.max_speed, 5.0)
    
    def test_update_position(self):
        """测试位置更新"""
        pos = np.array([1.0, 2.0, 3.0])
        vel = np.array([0.5, 0.5, 0.5])
        
        self.controller.update_position(pos, vel)
        
        self.assertTrue(np.allclose(self.controller.current_position, pos))
        self.assertTrue(np.allclose(self.controller.current_velocity, vel))
    
    def test_process_lidar_data(self):
        """测试激光雷达数据处理"""
        points = self._create_test_cloud()
        lidar_data = {
            'points': points,
            'intensities': np.random.rand(len(points))
        }
        
        success = self.controller.process_lidar_data(lidar_data)
        
        self.assertTrue(success)
    
    def test_compute_trajectory_velocity(self):
        """测试轨迹速度计算"""
        waypoints = np.array([
            [0.0, 0.0, 0.0],
            [1.0, 1.0, 1.0],
            [2.0, 2.0, 2.0]
        ])
        
        velocities = self.controller.compute_trajectory_velocity(
            waypoints,
            target_speed=2.0
        )
        
        self.assertEqual(velocities.shape, waypoints.shape)


class TestSimulatedLiDARSensor(unittest.TestCase):
    """模拟激光雷达传感器测试"""
    
    def setUp(self):
        """测试前初始化"""
        self.sensor = SimulatedLiDARSensor()
    
    def test_sensor_initialization(self):
        """测试传感器初始化"""
        self.assertIsNotNone(self.sensor)
        self.assertEqual(self.sensor.max_range, 100.0)
    
    def test_scan_empty_scene(self):
        """测试扫描空场景"""
        pose = np.eye(4)
        
        result = self.sensor.scan(pose, point_cloud=None)
        
        self.assertEqual(len(result['points']), 0)
        self.assertEqual(len(result['intensities']), 0)
    
    def test_scan_with_point_cloud(self):
        """测试带点云的扫描"""
        # 创建简单点云
        points = np.array([
            [0, 0, 5], [1, 0, 5], [0, 1, 5]
        ], dtype=np.float32)
        
        cloud = o3d.geometry.PointCloud()
        cloud.points = o3d.utility.Vector3dVector(points)
        
        pose = np.eye(4)
        pose[:3, 3] = [0, 0, 0]
        
        result = self.sensor.scan(pose, cloud)
        
        self.assertIn('points', result)
        self.assertIn('intensities', result)


class TestEndToEndWorkflow(unittest.TestCase):
    """端到端工作流测试"""
    
    def setUp(self):
        """测试前初始化"""
        self.planner = PegasusSLAMPlanner()
        self.controller = PegasusDroneController(self.planner)
        self.sensor = SimulatedLiDARSensor()
        self.temp_dir = tempfile.mkdtemp()
    
    def tearDown(self):
        """测试后清理"""
        import shutil
        if os.path.exists(self.temp_dir):
            shutil.rmtree(self.temp_dir)
    
    def test_complete_slam_workflow(self):
        """测试完整SLAM工作流"""
        np.random.seed(42)
        
        # 模拟多帧扫描
        for i in range(5):
            points = np.random.randn(200, 3) * 3 + np.array([i, i, 5])
            intensities = np.random.rand(200)
            
            result = self.planner.process_lidar_scan(points, intensities)
            self.assertTrue(result['success'])
        
        # 获取统计信息
        stats = self.planner.get_map_statistics()
        self.assertGreater(stats['total_points'], 0)
    
    def test_slam_and_planning_workflow(self):
        """测试SLAM和规划的完整工作流"""
        np.random.seed(42)
        
        # SLAM建图
        for i in range(3):
            points = np.random.randn(150, 3) * 2 + np.array([i*0.5, i*0.5, 3])
            self.planner.process_lidar_scan(points)
        
        # 构建碰撞检测器
        success = self.planner.build_collision_detector()
        if success:
            # 规划路径
            start = np.array([0.0, 0.0, 3.0])
            goal = np.array([2.0, 2.0, 3.0])
            
            result = self.planner.plan_path(start, goal, algorithm='rrt')
            
            # 路径规划可能失败（随机算法），但应该返回PlanningResult对象
            self.assertIsInstance(result, PlanningResult)


class TestDataLoaderIntegration(unittest.TestCase):
    """数据加载器集成测试"""
    
    def setUp(self):
        """测试前初始化"""
        self.temp_dir = tempfile.mkdtemp()
    
    def tearDown(self):
        """测试后清理"""
        import shutil
        if os.path.exists(self.temp_dir):
            shutil.rmtree(self.temp_dir)
    
    def test_save_and_load_point_cloud(self):
        """测试点云保存和加载"""
        # 创建测试点云
        points = np.random.randn(100, 3)
        
        file_path = os.path.join(self.temp_dir, 'test_cloud.pcd')
        DataLoader.save_point_cloud(points, file_path)
        
        # 加载点云
        loaded_cloud = DataLoader.load_point_cloud(file_path)
        
        self.assertIsNotNone(loaded_cloud)
        self.assertEqual(len(loaded_cloud.points), len(points))
    
    def test_preprocess_points(self):
        """测试点云预处理"""
        points = np.random.randn(500, 3)
        
        processed = DataLoader.preprocess_points(
            points,
            remove_outliers=True,
            voxel_size=0.1
        )
        
        self.assertGreater(len(processed), 0)
        self.assertLessEqual(len(processed), len(points))


if __name__ == '__main__':
    unittest.main()
