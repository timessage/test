"""
数学工具模块
提供SLAM和路径规划中使用的数学函数
"""

import numpy as np
from scipy.spatial.transform import Rotation as R
from scipy.spatial.distance import euclidean
from typing import Tuple, Optional, List
import logging

logger = logging.getLogger(__name__)


class MathUtils:
    """数学工具类"""
    
    # ======================== 距离和角度计算 ========================
    
    @staticmethod
    def euclidean_distance(p1: np.ndarray, p2: np.ndarray) -> float:
        """
        计算两点间的欧几里得距离
        
        Args:
            p1: 点1 (N,)
            p2: 点2 (N,)
            
        Returns:
            距离值
        """
        return float(np.linalg.norm(p1 - p2))
    
    @staticmethod
    def manhattan_distance(p1: np.ndarray, p2: np.ndarray) -> float:
        """
        计算曼哈顿距离
        
        Args:
            p1: 点1
            p2: 点2
            
        Returns:
            曼哈顿距离
        """
        return float(np.sum(np.abs(p1 - p2)))
    
    @staticmethod
    def chebyshev_distance(p1: np.ndarray, p2: np.ndarray) -> float:
        """
        计算切比雪夫距离
        
        Args:
            p1: 点1
            p2: 点2
            
        Returns:
            切比雪夫距离
        """
        return float(np.max(np.abs(p1 - p2)))
    
    @staticmethod
    def angle_between_vectors(v1: np.ndarray, v2: np.ndarray) -> float:
        """
        计算两个向量之间的夹角（弧度）
        
        Args:
            v1: 向量1
            v2: 向量2
            
        Returns:
            夹角（弧度）
        """
        v1_norm = v1 / np.linalg.norm(v1)
        v2_norm = v2 / np.linalg.norm(v2)
        cos_angle = np.clip(np.dot(v1_norm, v2_norm), -1, 1)
        return float(np.arccos(cos_angle))
    
    # ======================== 向量操作 ========================
    
    @staticmethod
    def normalize_vector(vector: np.ndarray) -> np.ndarray:
        """
        归一化向量
        
        Args:
            vector: 输入向量
            
        Returns:
            归一化后的向量
        """
        norm = np.linalg.norm(vector)
        if norm < 1e-10:
            return vector
        return vector / norm
    
    @staticmethod
    def dot_product(v1: np.ndarray, v2: np.ndarray) -> float:
        """
        计算向量点积
        
        Args:
            v1: 向量1
            v2: 向量2
            
        Returns:
            点积结果
        """
        return float(np.dot(v1, v2))
    
    @staticmethod
    def cross_product(v1: np.ndarray, v2: np.ndarray) -> np.ndarray:
        """
        计算向量叉积
        
        Args:
            v1: 向量1 (3,)
            v2: 向量2 (3,)
            
        Returns:
            叉积结果 (3,)
        """
        return np.cross(v1, v2)
    
    @staticmethod
    def projection_length(v: np.ndarray, direction: np.ndarray) -> float:
        """
        计算向量在某方向上的投影长度
        
        Args:
            v: 向量
            direction: 方向向量
            
        Returns:
            投影长度
        """
        direction_norm = MathUtils.normalize_vector(direction)
        return float(np.dot(v, direction_norm))
    
    # ======================== 矩阵操作 ========================
    
    @staticmethod
    def create_transformation_matrix(rotation: np.ndarray,
                                    translation: np.ndarray) -> np.ndarray:
        """
        创建4x4变换矩阵
        
        Args:
            rotation: (3, 3) 旋转矩阵或 (3,) 欧拉角
            translation: (3,) 平移向量
            
        Returns:
            (4, 4) 变换矩阵
        """
        if rotation.shape == (3,):
            # 从欧拉角创建旋转矩阵
            rotation = R.from_euler('xyz', rotation).as_matrix()
        
        T = np.eye(4)
        T[:3, :3] = rotation
        T[:3, 3] = translation
        return T
    
    @staticmethod
    def decompose_transformation(T: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        分解变换矩阵
        
        Args:
            T: (4, 4) 变换矩阵
            
        Returns:
            (旋转矩阵, 平移向量)
        """
        rotation = T[:3, :3]
        translation = T[:3, 3]
        return rotation, translation
    
    @staticmethod
    def matrix_inverse(T: np.ndarray) -> np.ndarray:
        """
        计算矩阵逆（特别针对变换矩阵优化）
        
        Args:
            T: 矩阵
            
        Returns:
            逆矩阵
        """
        return np.linalg.inv(T)
    
    @staticmethod
    def matrix_multiply(T1: np.ndarray, T2: np.ndarray) -> np.ndarray:
        """
        矩阵乘法（变换矩阵组合）
        
        Args:
            T1: 第一个矩阵
            T2: 第二个矩阵
            
        Returns:
            T1 @ T2
        """
        return T1 @ T2
    
    # ======================== 旋转操作 ========================
    
    @staticmethod
    def euler_to_rotation_matrix(euler_angles: np.ndarray) -> np.ndarray:
        """
        从欧拉角创建旋转矩阵
        
        Args:
            euler_angles: (3,) 欧拉角 [roll, pitch, yaw]
            
        Returns:
            (3, 3) 旋转矩阵
        """
        rotation = R.from_euler('xyz', euler_angles)
        return rotation.as_matrix()
    
    @staticmethod
    def quaternion_to_rotation_matrix(quaternion: np.ndarray) -> np.ndarray:
        """
        从四元数创建旋转矩阵
        
        Args:
            quaternion: (4,) 四元数 [x, y, z, w]
            
        Returns:
            (3, 3) 旋转矩阵
        """
        rotation = R.from_quat(quaternion)
        return rotation.as_matrix()
    
    @staticmethod
    def rotation_matrix_to_euler(rotation_matrix: np.ndarray) -> np.ndarray:
        """
        从旋转矩阵提取欧拉角
        
        Args:
            rotation_matrix: (3, 3) 旋转矩阵
            
        Returns:
            (3,) 欧拉角 [roll, pitch, yaw]
        """
        rotation = R.from_matrix(rotation_matrix)
        return rotation.as_euler('xyz')
    
    @staticmethod
    def rotation_matrix_to_quaternion(rotation_matrix: np.ndarray) -> np.ndarray:
        """
        从旋转矩阵提取四元数
        
        Args:
            rotation_matrix: (3, 3) 旋转矩阵
            
        Returns:
            (4,) 四元数 [x, y, z, w]
        """
        rotation = R.from_matrix(rotation_matrix)
        return rotation.as_quat()
    
    # ======================== 点云相关计算 ========================
    
    @staticmethod
    def point_to_line_distance(point: np.ndarray,
                              line_start: np.ndarray,
                              line_end: np.ndarray) -> float:
        """
        计算点到直线的距离
        
        Args:
            point: 点
            line_start: 直线起点
            line_end: 直线终点
            
        Returns:
            距离值
        """
        line_vec = line_end - line_start
        line_len = np.linalg.norm(line_vec)
        
        if line_len < 1e-10:
            return float(np.linalg.norm(point - line_start))
        
        t = np.dot(point - line_start, line_vec) / (line_len ** 2)
        t = np.clip(t, 0, 1)
        
        closest_point = line_start + t * line_vec
        return float(np.linalg.norm(point - closest_point))
    
    @staticmethod
    def point_to_plane_distance(point: np.ndarray,
                               plane_point: np.ndarray,
                               plane_normal: np.ndarray) -> float:
        """
        计算点到平面的距离
        
        Args:
            point: 点
            plane_point: 平面上的一点
            plane_normal: 平面法向量
            
        Returns:
            距离值
        """
        plane_normal_norm = MathUtils.normalize_vector(plane_normal)
        return float(abs(np.dot(point - plane_point, plane_normal_norm)))
    
    @staticmethod
    def fit_plane(points: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        对点云拟合平面（使用PCA）
        
        Args:
            points: (N, 3) 点云
            
        Returns:
            (法向量, 中心点)
        """
        center = points.mean(axis=0)
        covariance = np.cov((points - center).T)
        
        eigenvalues, eigenvectors = np.linalg.eig(covariance)
        
        # 最小特征值对应的特征向量是法向量
        normal = eigenvectors[:, np.argmin(eigenvalues)].real
        
        return normal, center
    
    # ======================== 插值和拟合 ========================
    
    @staticmethod
    def linear_interpolate(start: np.ndarray,
                          end: np.ndarray,
                          t: float) -> np.ndarray:
        """
        线性插值
        
        Args:
            start: 起点
            end: 终点
            t: 插值参数 [0, 1]
            
        Returns:
            插值结果
        """
        t = np.clip(t, 0, 1)
        return start * (1 - t) + end * t
    
    @staticmethod
    def bezier_curve(control_points: List[np.ndarray],
                    t: float) -> np.ndarray:
        """
        计算贝塞尔曲线上的点
        
        Args:
            control_points: 控制点列表
            t: 参数 [0, 1]
            
        Returns:
            曲线上的点
        """
        if len(control_points) == 1:
            return control_points[0]
        
        points = control_points[:]
        while len(points) > 1:
            new_points = []
            for i in range(len(points) - 1):
                new_point = (1 - t) * points[i] + t * points[i + 1]
                new_points.append(new_point)
            points = new_points
        
        return points[0]
    
    @staticmethod
    def catmull_rom_interpolate(p0: np.ndarray,
                               p1: np.ndarray,
                               p2: np.ndarray,
                               p3: np.ndarray,
                               t: float) -> np.ndarray:
        """
        Catmull-Rom样条插值
        
        Args:
            p0, p1, p2, p3: 4个控制点
            t: 参数 [0, 1]
            
        Returns:
            插值结果
        """
        t2 = t * t
        t3 = t2 * t
        
        return 0.5 * (
            2 * p1 +
            (-p0 + p2) * t +
            (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2 +
            (-p0 + 3 * p1 - 3 * p2 + p3) * t3
        )
    
    # ======================== 统计相关 ========================
    
    @staticmethod
    def mean_absolute_error(pred: np.ndarray, true: np.ndarray) -> float:
        """
        计算平均绝对误差
        
        Args:
            pred: 预测值
            true: 真实值
            
        Returns:
            MAE
        """
        return float(np.mean(np.abs(pred - true)))
    
    @staticmethod
    def root_mean_square_error(pred: np.ndarray, true: np.ndarray) -> float:
        """
        计算均方根误差
        
        Args:
            pred: 预测值
            true: 真实值
            
        Returns:
            RMSE
        """
        return float(np.sqrt(np.mean((pred - true) ** 2)))
    
    @staticmethod
    def covariance_matrix(points: np.ndarray) -> np.ndarray:
        """
        计算点云协方差矩阵
        
        Args:
            points: (N, 3) 点云
            
        Returns:
            (3, 3) 协方差矩阵
        """
        center = points.mean(axis=0)
        return np.cov((points - center).T)
    
    @staticmethod
    def principal_component_analysis(points: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        点云主成分分析
        
        Args:
            points: (N, 3) 点云
            
        Returns:
            (特征向量, 特征值)
        """
        cov = MathUtils.covariance_matrix(points)
        eigenvalues, eigenvectors = np.linalg.eig(cov)
        
        # 按特征值排序
        idx = eigenvalues.argsort()[::-1]
        
        return eigenvectors[:, idx], eigenvalues[idx]
