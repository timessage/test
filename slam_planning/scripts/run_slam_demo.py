"""
SLAM建图演示脚本
演示如何使用LidarSLAM进行点云建图
"""

import sys
import numpy as np
import open3d as o3d
import logging
from pathlib import Path

# 添加父目录到路径
sys.path.insert(0, str(Path(__file__).parent.parent))

from core.lidar_slam import LidarSLAM
from visualization.map_visualization import MapVisualizer
from visualization.statistics import StatisticsPlotter
from utils.data_loader import DataLoader

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def generate_synthetic_scene() -> o3d.geometry.PointCloud:
    """生成合成场景"""
    logger.info("生成合成场景...")
    
    clouds = []
    
    # 地面
    ground = o3d.geometry.PointCloud()
    ground_points = np.random.uniform(-50, 50, (5000, 3))
    ground_points[:, 2] = np.random.uniform(-2, 0, len(ground_points))
    ground.points = o3d.utility.Vector3dVector(ground_points)
    clouds.append(ground)
    
    # 建筑物（立方体）
    for i in range(3):
        building = o3d.geometry.TriangleMesh.create_box(
            width=10, height=10, depth=15
        )
        building.translate([
            np.random.uniform(-30, 30),
            np.random.uniform(-30, 30),
            0
        ])
        building_cloud = building.sample_points_poisson_disk(800)
        clouds.append(building_cloud)
    
    # 合并
    scene = o3d.geometry.PointCloud()
    for cloud in clouds:
        scene += cloud
    
    logger.info(f"场景生成完成: {len(scene.points)} 个点")
    return scene


def run_slam_demo():
    """运行SLAM演示"""
    
    logger.info("=" * 60)
    logger.info("SLAM 建图演示")
    logger.info("=" * 60)
    
    # 初始化SLAM
    slam = LidarSLAM(voxel_size=0.1, max_depth=100.0)
    
    # 生成合成场景
    scene = generate_synthetic_scene()
    
    # 模拟多帧扫描
    num_scans = 15
    logger.info(f"模拟 {num_scans} 帧激光雷达扫描...")
    
    for scan_idx in range(num_scans):
        # 模拟无人机轨迹
        angle = 2 * np.pi * scan_idx / num_scans
        offset = np.array([
            25 * np.cos(angle),
            25 * np.sin(angle),
            10
        ])
        
        # 从点云中采样当前帧
        points = np.asarray(scene.points)
        distances = np.linalg.norm(points - offset, axis=1)
        mask = distances < 35
        
        if np.sum(mask) > 0:
            current_frame_points = points[mask]
            intensities = 1.0 - (distances[mask] / 35)  # 距离作为强度
            
            # 处理扫描
            cloud = slam.process_lidar_scan(current_frame_points, intensities)
            slam.register_frame(cloud)
            
            logger.info(f"扫描 {scan_idx+1}/{num_scans}: "
                       f"{len(current_frame_points)} 点 -> "
                       f"全局地图 {len(slam.get_global_map().points)} 点")
    
    # 获取最终地图
    global_map = slam.get_global_map()
    logger.info(f"SLAM完成! 最终地图: {len(global_map.points)} 个点")
    
    # 显示统计信息
    points = np.asarray(global_map.points)
    logger.info(f"地图边界:")
    logger.info(f"  X: [{points[:, 0].min():.2f}, {points[:, 0].max():.2f}]")
    logger.info(f"  Y: [{points[:, 1].min():.2f}, {points[:, 1].max():.2f}]")
    logger.info(f"  Z: [{points[:, 2].min():.2f}, {points[:, 2].max():.2f}]")
    
    # 保存结果
    output_dir = Path(__file__).parent.parent / "data" / "maps"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    map_file = output_dir / "slam_demo_map.pcd"
    traj_file = output_dir / "slam_demo_trajectory.json"
    
    slam.save_map(str(map_file))
    slam.save_trajectory(str(traj_file))
    
    logger.info(f"地图已保存到: {map_file}")
    logger.info(f"轨迹已保存到: {traj_file}")
    
    # 可视化
    logger.info("可视化地图（关闭窗口继续）...")
    MapVisualizer.visualize_point_cloud(global_map)
    
    # 绘制统计信息
    logger.info("绘制统计信息...")
    StatisticsPlotter.plot_cloud_statistics(global_map)
    
    logger.info("演示完成!")


if __name__ == "__main__":
    try:
        run_slam_demo()
    except KeyboardInterrupt:
        logger.info("用户中断")
    except Exception as e:
        logger.error(f"错误: {e}", exc_info=True)
