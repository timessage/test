"""
路径规划演示脚本
演示RRT*和A*算法的路径规划
"""

import sys
import numpy as np
import open3d as o3d
import logging
from pathlib import Path
import time

sys.path.insert(0, str(Path(__file__).parent.parent))

from integration.pegasus_integration import PegasusSLAMPlanner
from visualization.path_visualization import PathVisualizer
from visualization.statistics import StatisticsPlotter

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def generate_test_scene() -> o3d.geometry.PointCloud:
    """生成测试场景"""
    clouds = []
    
    # 地面
    ground = o3d.geometry.PointCloud()
    ground_points = np.random.uniform(-40, 40, (3000, 3))
    ground_points[:, 2] = np.random.uniform(-1, 0, len(ground_points))
    ground.points = o3d.utility.Vector3dVector(ground_points)
    clouds.append(ground)
    
    # 障碍物
    for i in range(4):
        box = o3d.geometry.TriangleMesh.create_box(8, 8, 12)
        box.translate([
            np.random.uniform(-20, 20),
            np.random.uniform(-20, 20),
            0
        ])
        box_cloud = box.sample_points_poisson_disk(600)
        clouds.append(box_cloud)
    
    # 合并
    scene = o3d.geometry.PointCloud()
    for cloud in clouds:
        scene += cloud
    
    return scene


def run_planning_demo():
    """运行规划演示"""
    
    logger.info("=" * 60)
    logger.info("路径规划演示")
    logger.info("=" * 60)
    
    # 初始化SLAM规划系统
    slam_planner = PegasusSLAMPlanner()
    
    # 生成测试场景
    logger.info("生成测试场景...")
    scene = generate_test_scene()
    
    # 模拟SLAM建图
    logger.info("执行SLAM建图...")
    num_frames = 12
    for frame_idx in range(num_frames):
        angle = 2 * np.pi * frame_idx / num_frames
        offset = np.array([
            20 * np.cos(angle),
            20 * np.sin(angle),
            8
        ])
        
        points = np.asarray(scene.points)
        distances = np.linalg.norm(points - offset, axis=1)
        mask = distances < 30
        
        if np.sum(mask) > 0:
            current_points = points[mask]
            intensities = 1.0 - (distances[mask] / 30)
            
            cloud = slam_planner.slam.process_lidar_scan(current_points, intensities)
            slam_planner.slam.register_frame(cloud)
        
        if (frame_idx + 1) % 3 == 0:
            logger.info(f"建图进度: {frame_idx+1}/{num_frames}")
    
    logger.info("建图完成!")
    
    # 构建碰撞检测器
    logger.info("构建碰撞检测器...")
    slam_planner.build_collision_detector()
    
    # 定义起点和目标
    start = np.array([0.0, 0.0, 5.0])
    goal = np.array([30.0, 30.0, 8.0])
    
    logger.info(f"起点: {start}")
    logger.info(f"目标: {goal}")
    
    # RRT*规划
    logger.info("\n执行RRT*路径规划...")
    start_time = time.time()
    result_rrt = slam_planner.plan_path(start, goal, algorithm='rrt')
    rrt_time = time.time() - start_time
    
    if result_rrt.success:
        logger.info(f"RRT*规划成功!")
        logger.info(f"  路径长度: {result_rrt.path_length:.2f} m")
        logger.info(f"  航点数: {result_rrt.num_waypoints}")
        logger.info(f"  规划时间: {rrt_time:.2f} s")
    else:
        logger.warning("RRT*规划失败")
    
    # A*规划
    logger.info("\n执行A*路径规划...")
    start_time = time.time()
    result_astar = slam_planner.plan_path(start, goal, algorithm='astar')
    astar_time = time.time() - start_time
    
    if result_astar.success:
        logger.info(f"A*规划成功!")
        logger.info(f"  路径长度: {result_astar.path_length:.2f} m")
        logger.info(f"  航点数: {result_astar.num_waypoints}")
        logger.info(f"  规划时间: {astar_time:.2f} s")
    else:
        logger.warning("A*规划失败")
    
    # 可视化路径
    if result_rrt.success:
        logger.info("\n可视化RRT*路径（关闭窗口继续）...")
        global_map = slam_planner.slam.get_global_map()
        PathVisualizer.visualize_path(
            global_map,
            result_rrt.path,
            start_color=[0, 1, 0],
            end_color=[1, 0, 0],
            path_color=[0, 0, 1]
        )
    
    logger.info("规划演示完成!")


if __name__ == "__main__":
    try:
        run_planning_demo()
    except KeyboardInterrupt:
        logger.info("用户中断")
    except Exception as e:
        logger.error(f"错误: {e}", exc_info=True)
