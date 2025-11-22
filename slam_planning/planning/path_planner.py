"""
基于点云地图的路径规划模块
支持多种算法: RRT*, A*, Dijkstra
"""

import numpy as np
import open3d as o3d
from scipy.spatial import KDTree
import logging
from typing import List, Optional, Tuple
import heapq

logger = logging.getLogger(__name__)


class RRTPlanner:
    """RRT*路径规划算法"""
    
    def __init__(self, 
                 collision_checker,
                 step_size: float = 1.0,
                 max_iterations: int = 5000,
                 goal_sample_rate: float = 0.1):
        """
        初始化RRT*规划器
        
        Args:
            collision_checker: 碰撞检测器
            step_size: 扩展步长
            max_iterations: 最大迭代次数
            goal_sample_rate: 目标采样率
        """
        self.collision_checker = collision_checker
        self.step_size = step_size
        self.max_iterations = max_iterations
        self.goal_sample_rate = goal_sample_rate
        
        self.nodes = []
        self.edges = []
    
    def plan(self, 
            start: np.ndarray, 
            goal: np.ndarray,
            bounds: Tuple[Tuple[float, float], ...]) -> Optional[List[np.ndarray]]:
        """
        规划路径
        
        Args:
            start: 起点 (3,)
            goal: 终点 (3,)
            bounds: 搜索空间边界
            
        Returns:
            路径点列表
        """
        self.nodes = [start.copy()]
        
        for iteration in range(self.max_iterations):
            if np.random.rand() < self.goal_sample_rate:
                rand_point = goal.copy()
            else:
                rand_point = np.array([
                    np.random.uniform(bounds[0][0], bounds[0][1]),
                    np.random.uniform(bounds[1][0], bounds[1][1]),
                    np.random.uniform(bounds[2][0], bounds[2][1])
                ])
            
            nearest_idx = self._find_nearest(rand_point)
            nearest_node = self.nodes[nearest_idx]
            
            direction = rand_point - nearest_node
            direction_norm = np.linalg.norm(direction)
            
            if direction_norm < 1e-6:
                continue
            
            direction = direction / direction_norm
            new_node = nearest_node + direction * self.step_size
            
            if not self.collision_checker.is_path_collision_free(nearest_node, new_node):
                continue
            
            new_idx = len(self.nodes)
            self.nodes.append(new_node)
            
            self._rewire(new_idx)
            
            if np.linalg.norm(new_node - goal) < self.step_size:
                if self.collision_checker.is_path_collision_free(new_node, goal):
                    self.nodes.append(goal)
                    logger.info(f"路径规划成功，迭代次数: {iteration}")
                    return self._extract_path(len(self.nodes) - 1)
            
            if (iteration + 1) % 500 == 0:
                logger.info(f"RRT*规划进度: {iteration + 1}/{self.max_iterations}")
        
        logger.warning("RRT*规划失败：未找到路径")
        return None
    
    def _find_nearest(self, point: np.ndarray) -> int:
        """找到最近的节点索引"""
        distances = [np.linalg.norm(node - point) for node in self.nodes]
        return np.argmin(distances)
    
    def _rewire(self, new_idx: int):
        """RRT*重新连接机制"""
        new_node = self.nodes[new_idx]
        radius = min(10.0 * np.sqrt(np.log(len(self.nodes)) / len(self.nodes)), 5.0)
        
        candidates = []
        for i, node in enumerate(self.nodes[:-1]):
            if np.linalg.norm(node - new_node) < radius:
                candidates.append(i)
        
        best_parent = self._find_nearest(new_node)
        
        for candidate_idx in candidates:
            candidate = self.nodes[candidate_idx]
            if self.collision_checker.is_path_collision_free(candidate, new_node):
                best_parent = candidate_idx
                break
        
        self.edges.append((best_parent, new_idx))
    
    def _extract_path(self, goal_idx: int) -> List[np.ndarray]:
        """从编辑树中提取路径"""
        path = [self.nodes[goal_idx]]
        current_idx = goal_idx
        
        for start_idx, end_idx in reversed(self.edges):
            if end_idx == current_idx:
                current_idx = start_idx
                path.append(self.nodes[start_idx])
        
        path.reverse()
        return path


class AStarPlanner:
    """A*路径规划算法"""
    
    def __init__(self,
                 collision_checker,
                 grid_size: float = 0.5):
        """
        初始化A*规划器
        
        Args:
            collision_checker: 碰撞检测器
            grid_size: 网格大小
        """
        self.collision_checker = collision_checker
        self.grid_size = grid_size
    
    def plan(self,
            start: np.ndarray,
            goal: np.ndarray,
            bounds: Tuple[Tuple[float, float], ...]) -> Optional[List[np.ndarray]]:
        """规划路径"""
        open_set = []
        heapq.heappush(open_set, (self._heuristic(start, goal), 0, tuple(start)))
        
        came_from = {}
        g_score = {tuple(start): 0}
        
        while open_set:
            _, current_g, current_tuple = heapq.heappop(open_set)
            current = np.array(current_tuple)
            
            if np.linalg.norm(current - goal) < self.grid_size:
                return self._reconstruct_path(came_from, current, start)
            
            neighbors = self._get_neighbors(current)
            
            for neighbor in neighbors:
                if not self.collision_checker.is_path_collision_free(current, neighbor):
                    continue
                
                tentative_g = g_score[tuple(current)] + np.linalg.norm(neighbor - current)
                neighbor_tuple = tuple(neighbor)
                
                if neighbor_tuple not in g_score or tentative_g < g_score[neighbor_tuple]:
                    came_from[neighbor_tuple] = current
                    g_score[neighbor_tuple] = tentative_g
                    f_score = tentative_g + self._heuristic(neighbor, goal)
                    heapq.heappush(open_set, (f_score, tentative_g, neighbor_tuple))
        
        logger.warning("A*规划失败：未找到路径")
        return None
    
    def _get_neighbors(self, point: np.ndarray) -> List[np.ndarray]:
        """获取邻居点"""
        neighbors = []
        for dx in [-1, 0, 1]:
            for dy in [-1, 0, 1]:
                for dz in [-1, 0, 1]:
                    if dx == 0 and dy == 0 and dz == 0:
                        continue
                    neighbor = point + np.array([dx, dy, dz]) * self.grid_size
                    neighbors.append(neighbor)
        return neighbors
    
    def _heuristic(self, point: np.ndarray, goal: np.ndarray) -> float:
        """欧几里得距离启发函数"""
        return np.linalg.norm(point - goal)
    
    def _reconstruct_path(self, 
                         came_from: dict,
                         current: np.ndarray,
                         start: np.ndarray) -> List[np.ndarray]:
        """重建路径"""
        path = [current]
        current_tuple = tuple(current)
        
        while current_tuple in came_from:
            current = came_from[current_tuple]
            path.append(current)
            current_tuple = tuple(current)
        
        path.reverse()
        return path
