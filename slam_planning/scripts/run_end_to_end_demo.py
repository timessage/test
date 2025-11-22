"""
端到端演示脚本
完整的SLAM建图 + 路径规划 + 轨迹执行流程
"""

import sys
import numpy as np
import open3d as o3d
import logging
from pathlib import Path
import time

sys.path.insert(0, str(Path(__file__).parent.parent))

from integration.pegasus_integration import PegasusSLAMPlanner
from integration.drone_controller import PegasusDroneController
from integration.sensor_simulator import SimulatedLiDARSensor
from visualization.path_visualization import PathVisualizer
from visualization.statistics import StatisticsPlotter

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def generate_scenario() -> o3d.geometry.PointCloud:
    """生成演示场景"""
    clouds = []
    
    # 地面
    ground = o3d.geometry.PointCloud()
    ground_points = np.random.uniform(-50, 50, (4000, 3))
    ground_points[:, 2] = np.random.uniform(-1, 0, len(ground_points))
    ground.points = o3d.utility.Vector3dVector(ground_points)
    clouds.append(ground)
    
    # 多个建筑物
    for i in range(5):
        box = o3d.geometry.TriangleMesh.create_box(
            10 + i * 2,
            10 + i * 2,
            15 + i * 2
        )
        box.translate([
            np.random.uniform(-25, 25),
            np.random.uniform(-25, 25),
            0
        ])
        box_cloud = box.sample_points_poisson_disk(700)
        clouds.append(box_cloud)
    
    # 合并
    scene = o3d.geometry.PointCloud()
    for cloud in clouds:
        scene += cloud
    
    return scene


def run_end_to_end_demo():
    """运行端到端演示"""
    
    logger.info("=" * 70)
    logger.info("端到端SLAM + 路径规划演示")
    logger.info("=" * 70)
    
    # 初始化系统
    slam_planner = PegasusSLAMPlanner()
    drone_controller = PegasusDroneController(slam_planner)
    lidar_sensor = SimulatedLiDARSensor()
    
    # 生成场景
    logger.info("\n[1/5] 生成演示场景...")
    scene = generate_scenario()
    logger.info(f"场景已生成: {len(scene.points)} 个点")
    
    # SLAM建图阶段
    logger.info("\n[2/5] SLAM建图阶段...")
    num_exploration_frames = 20
    
    for frame_idx in range(num_exploration_frames):
        # 模拟无人机在场景中移动
        t = frame_idx / num_exploration_frames
        drone_pos = np.array([
            35 * np.sin(2 * np.pi * t),
            35 * np.cos(2 * np.pi * t),
            8 + 3 * np.sin(4 * np.pi * t)
        ])
        
        drone_controller.update_position(drone_pos, np.array([1.0, 1.0, 0.0]))
        
        # 模拟激光雷达扫描
        camera_pose = np.eye(4)
        camera_pose[:3, 3] = drone_pos
        
        lidar_data = lidar_sensor.scan(camera_pose, scene)
        
        if len(lidar_data['points']) > 0:
            drone_controller.process_lidar_data(lidar_data)
            
            if (frame_idx + 1) % 5 == 0:
                logger.info(f"建图进度: {frame_idx+1}/{num_exploration_frames}")
    
    logger.info("SLAM建图完成!")
    
    # 获取地图统计
    logger.info("\n[3/5] 地图统计分析...")
    stats = slam_planner.get_map_statistics()
    logger.info(f"地图统计:")
    logger.info(f"  总点数: {stats['total_points']}")
    logger.info(f"  密度: {stats['density']:.2e}")
    logger.info(f"  中心: {stats['center']}")
    
    # 路径规划阶段
    logger.info("\n[4/5] 路径规划阶段...")
    mission_start = np.array([-25.0, -25.0, 5.0])
    mission_goal = np.array([25.0, 25.0, 12.0])
    
    logger.info(f"任务起点: {mission_start}")
    logger.info(f"任务终点: {mission_goal}")
    
    drone_controller.update_position(mission_start, np.array([0.0, 0.0, 0.0]))
    
    # 规划路径
    start_time = time.time()
    waypoints = drone_controller.plan_waypoints(mission_goal, algorithm='rrt')
    planning_time = time.time() - start_time
    
    if waypoints is not None:
        logger.info(f"路径规划成功!")
        logger.info(f"  航点数: {len(waypoints)}")
        logger.info(f"  规划时间: {planning_time:.2f} s")
        
        # 计算路径长度
        path_length = sum(
            np.linalg.norm(waypoints[i+1] - waypoints[i])
            for i in range(len(waypoints) - 1)
        )
        logger.info(f"  路径长度: {path_length:.2f} m")
    else:
        logger.error("路径规划失败！")
        return
    
    # 轨迹执行和可视化
    logger.info("\n[5/5] 轨迹执行和可视化...")
    
    # 计算速度指令
    velocities = drone_controller.compute_trajectory_velocity(waypoints, target_speed=2.0)
    
    logger.info(f"执行轨迹:")
    for i, (waypoint, velocity) in enumerate(zip(waypoints, velocities)):
        if i % 5 == 0:
            logger.info(f"  航点 {i}: 位置={waypoint}, 速度={np.linalg.norm(velocity):.2f} m/s")
    
    # 可视化最终结果
    logger.info("可视化规划结果（关闭窗口继续）...")
    global_map = slam_planner.slam.get_global_map()
    
    PathVisualizer.visualize_path(
        global_map,
        waypoints,
        start_color=[0, 1, 0],
        end_color=[1, 0, 0],
        path_color=[0, 0, 1]
    )
    
    # 保存结果
    logger.info("\n保存演示结果...")
    output_dir = Path(__file__).parent.parent / "data" / "maps"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    slam_planner.save_map(str(output_dir / "end_to_end_demo_map.pcd"))
    slam_planner.save_trajectory(str(output_dir / "end_to_end_demo_trajectory.json"))
    
    # 演示统计
    logger.info("\n" + "=" * 70)
    logger.info("演示完成统计:")
    logger.info("=" * 70)
    logger.info(f"建图帧数: {num_exploration_frames}")
    logger.info(f"最终地图点数: {stats['total_points']}")
    logger.info(f"规划路径长度: {path_length:.2f} m")
    logger.info(f"规划算法耗时: {planning_time:.2f} s")
    logger.info(f"总航点数: {len(waypoints)}")
    logger.info("=" * 70)


if __name__ == "__main__":
    try:
        run_end_to_end_demo()
    except KeyboardInterrupt:
        logger.info("\n用户中断")
    except Exception as e:
        logger.error(f"错误: {e}", exc_info=True)
