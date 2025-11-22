"""
与PegasusSimulator集成的完整示例
需要安装PegasusSimulator和Isaac Sim
"""

import sys
import numpy as np
import logging
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from integration.pegasus_integration import PegasusSLAMPlanner
from integration.drone_controller import PegasusDroneController

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def run_with_pegasus_simulator():
    """
    与PegasusSimulator集成的完整任务执行
    
    这是一个模板，展示如何将SLAM和路径规划集成到
    PegasusSimulator的实际任务中
    """
    
    logger.info("=" * 70)
    logger.info("PegasusSimulator SLAM + 路径规划集成")
    logger.info("=" * 70)
    
    try:
        # 导入Pegasus SDK（需要安装）
        # from pegasus_sdk import Drone
        # drone = Drone()
        
        # 初始化SLAM和规划系统
        slam_planner = PegasusSLAMPlanner()
        drone_controller = PegasusDroneController(slam_planner)
        
        logger.info("\n[步骤1] 初始化无人机...")
        # drone.initialize()
        logger.info("✓ 无人机已初始化")
        
        logger.info("\n[步骤2] 无人机起飞...")
        # drone.takeoff(height=10)
        logger.info("✓ 无人机已起飞，高度: 10m")
        
        logger.info("\n[步骤3] 执行SLAM建图任务...")
        # 演示建图阶段
        num_mapping_frames = 30
        for frame in range(num_mapping_frames):
            # 获取激光雷达数据
            # lidar_data = drone.get_lidar_data()
            
            # 处理激光雷达数据
            # if lidar_data is not None:
            #     drone_controller.process_lidar_data(lidar_data)
            
            # 无人机移动
            # drone.move_forward(speed=1.0)
            
            if (frame + 1) % 10 == 0:
                logger.info(f"建图进度: {frame+1}/{num_mapping_frames}")
        
        logger.info("✓ SLAM建图完成")
        
        logger.info("\n[步骤4] 构建碰撞检测器...")
        slam_planner.build_collision_detector()
        logger.info("✓ 碰撞检测器已构建")
        
        logger.info("\n[步骤5] 规划路径...")
        # 定义任务目标
        mission_goal = np.array([50.0, 50.0, 15.0])
        
        # 获取当前位置
        current_pos = drone_controller.current_position
        logger.info(f"当前位置: {current_pos}")
        logger.info(f"目标位置: {mission_goal}")
        
        # 规划路径
        waypoints = drone_controller.plan_waypoints(
            mission_goal,
            algorithm='rrt'
        )
        
        if waypoints is not None:
            logger.info(f"✓ 路径规划成功")
            logger.info(f"  航点数: {len(waypoints)}")
            
            logger.info("\n[步骤6] 执行路径...")
            # 计算速度指令
            velocities = drone_controller.compute_trajectory_velocity(
                waypoints,
                target_speed=2.0
            )
            
            # 执行路径
            for i, waypoint in enumerate(waypoints[1:]):
                logger.info(f"前往航点 {i+1}: {waypoint}")
                
                # drone.goto(waypoint, speed=2.0)
                # 继续采集激光雷达数据用于验证
                # lidar_data = drone.get_lidar_data()
                # if lidar_data is not None:
                #     drone_controller.process_lidar_data(lidar_data)
                
                if (i + 1) % 5 == 0:
                    logger.info(f"执行进度: {i+1}/{len(waypoints)-1}")
            
            logger.info("✓ 路径执行完成")
        else:
            logger.error("✗ 路径规划失败")
        
        logger.info("\n[步骤7] 保存任务结果...")
        output_dir = Path(__file__).parent.parent / "data" / "maps"
        output_dir.mkdir(parents=True, exist_ok=True)
        
        slam_planner.save_map(str(output_dir / "pegasus_mission_map.pcd"))
        slam_planner.save_trajectory(str(output_dir / "pegasus_mission_trajectory.json"))
        logger.info("✓ 地图和轨迹已保存")
        
        logger.info("\n[步骤8] 无人机降落...")
        # drone.land()
        logger.info("✓ 无人机已降落")
        
        logger.info("\n" + "=" * 70)
        logger.info("任务完成！")
        logger.info("=" * 70)
        
    except ImportError:
        logger.error("错误: 无法导入PegasusSimulator SDK")
        logger.error("请确保已安装 PegasusSimulator 和 Isaac Sim")
        logger.info("\n示例流程展示:")
        
        # 显示演示流程
        logger.info("1. 初始化无人机")
        logger.info("2. 无人机起飞到设定高度")
        logger.info("3. 执行SLAM建图任务")
        logger.info("4. 构建环境碰撞检测模型")
        logger.info("5. 规划从当前位置到目标的安全路径")
        logger.info("6. 沿规划路径执行导航任务")
        logger.info("7. 保存建图结果和飞行轨迹")
        logger.info("8. 无人机返航降落")
        
    except Exception as e:
        logger.error(f"错误: {e}", exc_info=True)


if __name__ == "__main__":
    run_with_pegasus_simulator()
