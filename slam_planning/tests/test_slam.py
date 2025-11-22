"""
SLAM模块单元测试
"""

import unittest
import numpy as np
import open3d as o3d
import tempfile
import os
from pathlib import Path
import sys

# 添加父目录到路径
sys.path.insert(0, str(Path(__file__).parent.parent))

from core.lidar_slam import LidarSLAM
from utils.data_loader import DataLoader
from utils.cloud_utils import CloudUtils


class TestLidarSLAM(unittest.TestCase):
    """LidarSLAM类的测试"""
    
    def setUp(self):
        """测试前的初始化"""
        self.slam = LidarSLAM(voxel_size=0.05, max_depth=100.0)
        self.temp_dir = tempfile.mkdtemp()
    
    def tearDown(self):
        """测试后的清理"""
        import shutil
        if os.path.exists(self.temp_dir):
            shutil.rmtree(self.temp_dir)
    
    def _create_synthetic_point_cloud(self, num_points=1000) -> np.ndarray:
        """创建合成点云数据"""
        np.random.seed(42)
        points = np.random.randn(num_points, 3) * 10
        return points
    
    def test_slam_initialization(self):
        """测试SLAM初始化"""
        self.assertIsNotNone(self.slam)
        self.assertEqual(self.slam.voxel_size, 0.05)
        self.assertEqual(self.slam.max_depth, 100.0)
        self.assertTrue(np.array_equal(self.slam.current_pose, np.eye(4)))
    
    def test_process_lidar_scan(self):
        """测试激光雷达扫描处理"""
        points = self._create_synthetic_point_cloud(500)
        cloud = self.slam.process_lidar_scan(points)
        
        self.assertIsNotNone(cloud)
        self.assertGreater(len(cloud.points), 0)
    
    def test_process_lidar_scan_with_intensity(self):
        """测试带强度值的激光雷达扫描处理"""
        points = self._create_synthetic_point_cloud(500)
        intensities = np.random.rand(len(points))
        
        cloud = self.slam.process_lidar_scan(points, intensities)
        
        self.assertIsNotNone(cloud)
        self.assertEqual(len(cloud.colors), len(cloud.points))
    
    def test_register_frame_single(self):
        """测试单帧配准"""
        points = self._create_synthetic_point_cloud(500)
        cloud = self.slam.process_lidar_scan(points)
        success = self.slam.register_frame(cloud)
        
        self.assertTrue(success)
        self.assertEqual(len(self.slam.keyframes), 1)
    
    def test_register_frame_multiple(self):
        """测试多帧配准"""
        for i in range(3):
            # 创建略微不同的点云
            points = self._create_synthetic_point_cloud(300)
            points[:, 0] += i * 2  # 沿x轴平移
            
            cloud = self.slam.process_lidar_scan(points)
            success = self.slam.register_frame(cloud)
            
            if i == 0:
                self.assertTrue(success)
        
        self.assertGreater(len(self.slam.pose_history), 1)
    
    def test_get_global_map(self):
        """测试获取全局地图"""
        points = self._create_synthetic_point_cloud(500)
        cloud = self.slam.process_lidar_scan(points)
        self.slam.register_frame(cloud)
        
        global_map = self.slam.get_global_map()
        self.assertIsNotNone(global_map)
        self.assertGreater(len(global_map.points), 0)
    
    def test_get_current_pose(self):
        """测试获取当前位姿"""
        pose = self.slam.get_current_pose()
        
        self.assertEqual(pose.shape, (4, 4))
        self.assertTrue(np.array_equal(pose, np.eye(4)))
    
    def test_save_and_load_map(self):
        """测试地图保存和加载"""
        points = self._create_synthetic_point_cloud(500)
        cloud = self.slam.process_lidar_scan(points)
        self.slam.register_frame(cloud)
        
        # 保存地图
        map_file = os.path.join(self.temp_dir, 'test_map.pcd')
        self.slam.save_map(map_file)
        
        self.assertTrue(os.path.exists(map_file))
        
        # 加载地图
        loaded_cloud = o3d.io.read_point_cloud(map_file)
        self.assertGreater(len(loaded_cloud.points), 0)
    
    def test_save_trajectory(self):
        """测试轨迹保存"""
        for i in range(3):
            points = self._create_synthetic_point_cloud(200)
            cloud = self.slam.process_lidar_scan(points)
            self.slam.register_frame(cloud)
        
        traj_file = os.path.join(self.temp_dir, 'test_trajectory.json')
        self.slam.save_trajectory(traj_file)
        
        self.assertTrue(os.path.exists(traj_file))


class TestSLAMPerformance(unittest.TestCase):
    """SLAM性能测试"""
    
    def test_large_point_cloud_processing(self):
        """测试大规模点云处理"""
        slam = LidarSLAM(voxel_size=0.1)
        
        # 创建大规模点云
        np.random.seed(42)
        large_points = np.random.randn(10000, 3) * 20
        
        cloud = slam.process_lidar_scan(large_points)
        
        self.assertIsNotNone(cloud)
        self.assertLess(len(cloud.points), len(large_points))  # 应该被下采样
    
    def test_processing_speed(self):
        """测试处理速度"""
        import time
        
        slam = LidarSLAM(voxel_size=0.05)
        
        np.random.seed(42)
        points = np.random.randn(5000, 3) * 15
        
        start_time = time.time()
        cloud = slam.process_lidar_scan(points)
        processing_time = time.time() - start_time
        
        # 处理应该在合理的时间内完成
        self.assertLess(processing_time, 5.0)


if __name__ == '__main__':
    unittest.main()
