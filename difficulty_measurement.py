#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
完整的五维困难度量化系统实现
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import pandas as pd
from typing import Dict, Optional, Tuple


class CompleteDifficultyMeasurement:
    def __init__(self, args, data_loader_instance=None):
        self.args = args
        self.data_loader = data_loader_instance

        # 可学习权重参数 (对应论文中的 α_k)
        self.alpha_weights = nn.Parameter(torch.ones(5) * 0.2)  # 初始化为均等权重
        self.weight_optimizer = torch.optim.Adam([self.alpha_weights],
                                                 lr=getattr(args, 'sampling_learning_rate', 0.0011))

        # 加载相似性矩阵和邻居信息
        self._load_similarity_matrices()
        self._build_neighbor_maps()
        self.initial_mirna_features = np.hstack((self.mirna_sim, np.zeros((self.mirna_sim.shape[0], self.disease_sim.shape[0]))))
        self.initial_disease_features = np.hstack((np.zeros((self.disease_sim.shape[0], self.mirna_sim.shape[0])), self.disease_sim))
        self._neighbor_density_matrix = None

    def prepare_known_associations(self, known_associations: np.ndarray) -> None:
        """预计算所有候选对的邻域关联计数，保持原始 Dim3 定义不变。"""
        n_m = self.mirna_sim.shape[0]
        n_d = self.disease_sim.shape[0]
        known = np.zeros((n_m, n_d), dtype=np.float32)
        if known_associations is not None and len(known_associations) > 0:
            pairs = np.asarray(known_associations, dtype=int)
            valid = (pairs[:, 0] >= 0) & (pairs[:, 0] < n_m) & (pairs[:, 1] >= 0) & (pairs[:, 1] < n_d)
            known[pairs[valid, 0], pairs[valid, 1]] = 1.0
        mirna_inc = np.zeros((n_m, n_m), dtype=np.float32)
        disease_inc = np.zeros((n_d, n_d), dtype=np.float32)
        for node, neighbors in self.mirna_neighbors.items():
            mirna_inc[node, list(neighbors)] = 1.0
        for node, neighbors in self.disease_neighbors.items():
            disease_inc[node, list(neighbors)] = 1.0
        self._neighbor_density_matrix = mirna_inc @ known @ disease_inc.T

    def _load_similarity_matrices(self):
        """加载相似性矩阵"""
        try:
            dataset = self.args.dataset
            self.mirna_sim = pd.read_csv(f'../dataset/{dataset}/mi_final.csv', header=None).values
            self.disease_sim = pd.read_csv(f'../dataset/{dataset}/di_final.csv', header=None).values
            print(f"✅ 相似性矩阵加载成功: miRNA({self.mirna_sim.shape}), Disease({self.disease_sim.shape})")
        except Exception as e:
            print(f"⚠️ 相似性矩阵加载失败: {e}")
            # 使用默认值
            self.mirna_sim = np.eye(100)
            self.disease_sim = np.eye(100)

    def _build_neighbor_maps(self):
        """构建邻居节点映射"""
        k = getattr(self.args, 'k', 20)

        # 构建miRNA邻居映射
        self.mirna_neighbors = {}
        for i in range(len(self.mirna_sim)):
            neighbors = np.argsort(self.mirna_sim[i])[-k - 1:-1]  # 排除自己
            self.mirna_neighbors[i] = set(neighbors)

        # 构建disease邻居映射
        self.disease_neighbors = {}
        for i in range(len(self.disease_sim)):
            neighbors = np.argsort(self.disease_sim[i])[-k - 1:-1]
            self.disease_neighbors[i] = set(neighbors)

    def compute_five_dimensions(self, mirna_id: int, disease_id: int,
                                meta_paths: np.ndarray, known_associations: np.ndarray) -> np.ndarray:
        """计算五个维度的特征值"""
        features = np.zeros(5)

        # 维度1: 路径复杂度 PC(m_i,d_j) = (1/|Paths|) × Σ(weight(p)/length(p))
        features[0] = self._path_complexity(meta_paths)

        # 维度2: 节点唯一性 NU(m_i,d_j) = 2 / (|N(m_i)| + |N(d_j)| + 2)
        features[1] = self._node_uniqueness(mirna_id, disease_id)

        # 维度3: 关联密度 AD = |邻居间已知关联| / (|N(m_i)| × |N(d_j)|)
        features[2] = self._association_density(mirna_id, disease_id, known_associations)

        # 维度4: 结构复杂度 = ClusteringCoeff(m_i) + ClusteringCoeff(d_j)
        features[3] = self._structure_complexity(mirna_id, disease_id)

        # 维度5: 语义距离 = 1 - cosine_similarity(embedding_m, embedding_d)
        features[4] = self._semantic_distance(mirna_id, disease_id)

        return features

    def _path_complexity(self, meta_paths: np.ndarray) -> float:
        """计算路径复杂度"""
        if len(meta_paths) == 0:
            return 1.0

        total_complexity = 0.0
        for path in meta_paths:
            path_length = len(path)
            if path_length > 0:
                # 计算路径权重（基于相似性）
                path_weight = 1.0
                for i in range(0, len(path) - 2, 2):  # 每两步一个节点对
                    if i % 4 == 0:  # miRNA节点
                        node1, node2 = int(path[i]), int(path[i + 2]) if i + 2 < len(path) else int(path[i])
                        if node1 < len(self.mirna_sim) and node2 < len(self.mirna_sim):
                            path_weight *= max(self.mirna_sim[node1, node2], 0.1)

                total_complexity += path_weight / path_length

        return total_complexity / len(meta_paths)

    def _node_uniqueness(self, mirna_id: int, disease_id: int) -> float:
        """计算节点唯一性"""
        mirna_neighbor_count = len(self.mirna_neighbors.get(mirna_id, set()))
        disease_neighbor_count = len(self.disease_neighbors.get(disease_id, set()))

        # 论文公式：NU(m_i,d_j) = 2 / (|N(m_i)| + |N(d_j)| + 2)
        return 2.0 / (mirna_neighbor_count + disease_neighbor_count + 2)

    def _association_density(self, mirna_id: int, disease_id: int, known_associations: np.ndarray) -> float:
        """计算关联密度"""
        mirna_neighbors = self.mirna_neighbors.get(mirna_id, set())
        disease_neighbors = self.disease_neighbors.get(disease_id, set())

        if len(mirna_neighbors) == 0 or len(disease_neighbors) == 0:
            return 0.0

        if self._neighbor_density_matrix is not None:
            count = self._neighbor_density_matrix[mirna_id, disease_id]
            return float(count / (len(mirna_neighbors) * len(disease_neighbors)))

        # 统计邻居间的已知关联
        association_count = 0
        for m_neighbor in mirna_neighbors:
            for d_neighbor in disease_neighbors:
                if self._is_known_association(m_neighbor, d_neighbor, known_associations):
                    association_count += 1

        total_possible = len(mirna_neighbors) * len(disease_neighbors)
        return association_count / total_possible if total_possible > 0 else 0.0

    def _is_known_association(self, mirna_id: int, disease_id: int, known_associations: np.ndarray) -> bool:
        """检查是否为已知关联"""
        if len(known_associations) == 0:
            return False
        return any((assoc[0] == mirna_id and assoc[1] == disease_id) for assoc in known_associations)

    def _structure_complexity(self, mirna_id: int, disease_id: int) -> float:
        """计算结构复杂度"""
        mirna_clustering = self._clustering_coefficient(mirna_id, 'mirna')
        disease_clustering = self._clustering_coefficient(disease_id, 'disease')
        return mirna_clustering + disease_clustering

    def _clustering_coefficient(self, node_id: int, node_type: str) -> float:
        """计算聚类系数"""
        if node_type == 'mirna':
            neighbors = list(self.mirna_neighbors.get(node_id, set()))
            sim_matrix = self.mirna_sim
        else:
            neighbors = list(self.disease_neighbors.get(node_id, set()))
            sim_matrix = self.disease_sim

        if len(neighbors) < 2:
            return 0.0

        # 计算邻居间连接数
        edge_count = 0
        for i in range(len(neighbors)):
            for j in range(i + 1, len(neighbors)):
                if (neighbors[i] < len(sim_matrix) and neighbors[j] < len(sim_matrix) and
                        sim_matrix[neighbors[i], neighbors[j]] > 0.5):
                    edge_count += 1

        # 聚类系数 = 2 × 实际连接数 / (|N(v)| × (|N(v)| - 1))
        possible_edges = len(neighbors) * (len(neighbors) - 1) / 2
        return edge_count / possible_edges if possible_edges > 0 else 0.0

    def _semantic_distance(self, mirna_id: int, disease_id: int) -> float:
        """Dim5: 初始节点特征之间的语义距离。"""
        if mirna_id >= len(self.initial_mirna_features) or disease_id >= len(self.initial_disease_features):
            return 1.0
        m = self.initial_mirna_features[mirna_id]
        d = self.initial_disease_features[disease_id]
        denom = np.linalg.norm(m) * np.linalg.norm(d)
        cosine = float(np.dot(m, d) / denom) if denom > 1e-12 else 0.0
        return 1.0 - cosine

    def score_dimension_matrix(self, dimensions: np.ndarray) -> np.ndarray:
        """方向统一后逐维 min-max 归一化，再用 Softmax 权重加权。"""
        values = np.asarray(dimensions, dtype=float)
        lo = values.min(axis=0)
        hi = values.max(axis=0)
        normalized = (values - lo) / np.maximum(hi - lo, 1e-12)
        weights = torch.softmax(self.alpha_weights.detach(), dim=0).cpu().numpy()
        return normalized @ weights

    def compute_difficulty_score(self, mirna_id: int, disease_id: int,
                                 meta_paths: np.ndarray, known_associations: np.ndarray) -> float:
        """计算综合困难度评分"""
        # 计算五个维度
        dimensions = self.compute_five_dimensions(mirna_id, disease_id, meta_paths, known_associations)

        # 应用可学习权重
        weights = F.softmax(self.alpha_weights, dim=0)
        difficulty_score = torch.sum(torch.tensor(dimensions, dtype=torch.float32) * weights).item()

        return difficulty_score
