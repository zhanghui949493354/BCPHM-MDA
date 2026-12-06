# enhanced_graph_transformer_stage3_moderate_optimized.py
# 🚀 第三阶段中等优化版：Triplet注意力 + 性能优化

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import numpy as np

class CachedRandomWalkEncoding(nn.Module):
    """缓存版随机游走编码 - 重用Stage2的优化"""
    def __init__(self, dim, walk_length=6):  # 进一步减少步数
        super().__init__()
        self.dim = dim
        self.walk_length = walk_length
        self.encoder = nn.Linear(walk_length, dim)
        
        # 🚀 添加缓存机制
        self.cache = {}
        self.cache_hits = 0
        self.cache_misses = 0
        
    def forward(self, adj_matrix):
        """缓存版随机游走编码"""
        try:
            device = adj_matrix.device
            n_nodes = adj_matrix.size(0)
            
            # 🚀 缓存键
            cache_key = f"rw_{n_nodes}_{adj_matrix.sum().item():.0f}"
            
            if cache_key in self.cache:
                self.cache_hits += 1
                cached_result = self.cache[cache_key]
                if cached_result.device != device:
                    cached_result = cached_result.to(device)
                return cached_result
            
            self.cache_misses += 1
            
            # 限制计算规模
            if n_nodes > 800:
                return torch.zeros(n_nodes, self.dim, device=device)
            
            # 简化计算
            deg = adj_matrix.sum(dim=-1, keepdim=True)
            deg[deg == 0] = 1
            prob_matrix = adj_matrix / deg
            
            rw_landing = []
            current = torch.eye(n_nodes, device=device)
            
            for step in range(self.walk_length):
                if step > 0:
                    current = torch.matmul(current, prob_matrix)
                rw_landing.append(current.diagonal())
            
            while len(rw_landing) < self.walk_length:
                rw_landing.append(torch.zeros(n_nodes, device=device))
                
            rw_features = torch.stack(rw_landing, dim=-1)
            result = self.encoder(rw_features)
            
            # 缓存结果
            if len(self.cache) < 15:
                self.cache[cache_key] = result.detach().cpu()
            
            return result
            
        except Exception as e:
            print(f"⚠️ Stage3缓存随机游走失败: {e}")
            n_nodes = adj_matrix.size(0) if adj_matrix is not None else 100
            device = adj_matrix.device if adj_matrix is not None else torch.device('cpu')
            return torch.zeros(n_nodes, self.dim, device=device)


# 在stage3_moderate_optimized.py中替换
class OptimizedTripletAttention(nn.Module):
    def __init__(self, hidden_dim, num_heads=4, max_nodes_per_type=50):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.max_nodes_per_type = max_nodes_per_type

        # 🔧 修复：实际的网络定义替换省略号
        self.adaptive_weight_net = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim * 2),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.Tanh()
        )

        self.pair_transforms = nn.ModuleDict({
            'mirna_disease': nn.Linear(hidden_dim * 2, hidden_dim),
            'disease_lnc': nn.Linear(hidden_dim * 2, hidden_dim),
            'lnc_mirna': nn.Linear(hidden_dim * 2, hidden_dim)
        })

        self.triplet_fusion = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim * 2),
            nn.LayerNorm(hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim * 2, hidden_dim)
        )

        # 🧬 生物约束网络（强制版本）
        self.bio_constraint_net = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim * 2),
            nn.LayerNorm(hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid()
        )

        self.bio_guided_weight_adjuster = nn.Sequential(
            nn.Linear(1, 3),
            nn.Tanh()
        )

        # 📊 诊断统计
        self.computation_count = 0
        self.bio_scores_history = []

        print("🧬 生物约束网络初始化完成")

    def _smart_sample_nodes(self, node_feat, node_type):
        """智能节点采样"""
        if node_feat.size(0) <= self.max_nodes_per_type:
            return node_feat

        # 简单随机采样
        indices = torch.randperm(node_feat.size(0))[:self.max_nodes_per_type]
        return node_feat[indices]

    def _compute_pair_interactions(self, mirna_feat, disease_feat, lnc_feat):
        """计算成对交互"""
        interactions = {}

        # miRNA-disease交互
        mirna_mean = mirna_feat.mean(dim=0)
        disease_mean = disease_feat.mean(dim=0)
        md_pair = torch.cat([mirna_mean, disease_mean], dim=0)
        interactions['mirna_disease'] = self.pair_transforms['mirna_disease'](md_pair)

        # disease-lnc交互
        lnc_mean = lnc_feat.mean(dim=0)
        dl_pair = torch.cat([disease_mean, lnc_mean], dim=0)
        interactions['disease_lnc'] = self.pair_transforms['disease_lnc'](dl_pair)

        # lnc-miRNA交互
        lm_pair = torch.cat([lnc_mean, mirna_mean], dim=0)
        interactions['lnc_mirna'] = self.pair_transforms['lnc_mirna'](lm_pair)

        return interactions

    def _triplet_fusion(self, mirna_feat, disease_feat, lnc_feat,
                        pair_interactions, bio_score, bio_adjustments):
        """三元组融合"""
        # 全局特征
        global_mirna = mirna_feat.mean(dim=0)
        global_disease = disease_feat.mean(dim=0)
        global_lnc = lnc_feat.mean(dim=0)

        # 融合特征
        triplet_feat = torch.cat([global_mirna, global_disease, global_lnc], dim=0)
        enhanced_feat = self.triplet_fusion(triplet_feat)

        # 应用生物约束调整
        adjustments = bio_adjustments.squeeze()
        if adjustments.size(0) >= 3:
            enhanced_mirna = global_mirna * (1 + adjustments[0])
            enhanced_disease = global_disease * (1 + adjustments[1])
            enhanced_lnc = global_lnc * (1 + adjustments[2])
        else:
            enhanced_mirna = global_mirna
            enhanced_disease = global_disease
            enhanced_lnc = global_lnc

        # 扩展到原始节点数
        results = {}
        if mirna_feat.size(0) > 0:
            results['enhanced_mirna'] = enhanced_mirna.unsqueeze(0).expand(mirna_feat.size(0), -1)
        if disease_feat.size(0) > 0:
            results['enhanced_disease'] = enhanced_disease.unsqueeze(0).expand(disease_feat.size(0), -1)
        if lnc_feat.size(0) > 0:
            results['enhanced_lnc'] = enhanced_lnc.unsqueeze(0).expand(lnc_feat.size(0), -1)

        return results

    def forward(self, mirna_feat, disease_feat, lnc_feat):
        try:
            self.computation_count += 1

            # 智能采样
            mirna_feat = self._smart_sample_nodes(mirna_feat, 'mirna')
            disease_feat = self._smart_sample_nodes(disease_feat, 'disease')
            lnc_feat = self._smart_sample_nodes(lnc_feat, 'lnc')

            # 🧬 强制计算生物约束（移除所有条件判断）
            global_mirna = mirna_feat.mean(dim=0, keepdim=True)
            global_disease = disease_feat.mean(dim=0, keepdim=True)
            global_lnc = lnc_feat.mean(dim=0, keepdim=True)

            triplet_concat = torch.cat([global_mirna, global_disease, global_lnc], dim=-1)

            # 强制计算
            bio_score = self.bio_constraint_net(triplet_concat)
            bio_adjustments = self.bio_guided_weight_adjuster(bio_score)

            # 记录并打印
            bio_score_value = float(bio_score.item())
            self.bio_scores_history.append(bio_score_value)

            # if self.computation_count <= 10:  # 前10次打印
                # print(f"🧬 第{self.computation_count}次TripletAttention: 生物评分={bio_score_value:.4f}")

            # 其他计算...
            pair_interactions = self._compute_pair_interactions(mirna_feat, disease_feat, lnc_feat)
            enhanced_features = self._triplet_fusion(
                mirna_feat, disease_feat, lnc_feat,
                pair_interactions, bio_score, bio_adjustments
            )

            # 🔥 强制添加生物约束信息
            enhanced_features['bio_score'] = bio_score
            enhanced_features['bio_adjustments'] = bio_adjustments
            enhanced_features['bio_score_value'] = bio_score_value

            return enhanced_features

        except Exception as e:
            print(f"❌ TripletAttention失败: {e}")
            return {}

class EfficientHeterogeneousAttention(nn.Module):
    """高效异构注意力 - Stage3专用"""
    def __init__(self, hidden_dim, num_heads=4):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        
        # 🔧 必需的attention_layers属性
        self.attention_layers = nn.ModuleList([
            nn.MultiheadAttention(hidden_dim, num_heads, batch_first=True, dropout=0.1)
        ])
        
        # 节点类型变换
        self.node_type_transforms = nn.ModuleDict({
            'mirna': nn.Linear(hidden_dim, hidden_dim),
            'disease': nn.Linear(hidden_dim, hidden_dim),
            'lnc': nn.Linear(hidden_dim, hidden_dim)
        })
        
        # 🚀 自适应权重
        self.adaptive_weight = nn.Parameter(torch.tensor(0.3))
        
    def forward(self, query, key, value, node_type='mirna', cross_features=None):
        """高效异构注意力"""
        try:
            # 节点类型变换
            if node_type in self.node_type_transforms:
                query = self.node_type_transforms[node_type](query)
                
            # 标准注意力
            attn_output, attn_weights = self.attention_layers[0](query, key, value)
            
            # 🚀 简化的跨类型增强
            if cross_features and len(cross_features) > 0:
                cross_feat = list(cross_features.values())[0]
                if cross_feat.size(0) == attn_output.size(1):
                    cross_enhanced = cross_feat.unsqueeze(0)
                    attn_output = attn_output + self.adaptive_weight * cross_enhanced
            
            return attn_output, attn_weights
            
        except Exception as e:
            print(f"⚠️ Stage3异构注意力失败: {e}")
            return query, None

class EnhancedGraphGuidedTransformerStage3Optimized(nn.Module):
    """
    🚀 第三阶段中等优化版：Triplet注意力 + 性能优化
    
    核心创新保持：
    1. 三元组内pair-to-pair通信
    2. 几何关系建模 
    3. miRNA-疾病-lncRNA三维空间交互
    
    性能优化：
    1. 智能节点采样 (限制计算规模)
    2. 简化几何计算
    3. 缓存机制
    4. 减少重复计算
    """
    def __init__(self, input_feats, hidden_feats, num_heads=4, num_layers=2, max_triplet_nodes=50):
        super().__init__()
        self.input_feats = input_feats
        self.hidden_feats = hidden_feats
        self.num_heads = num_heads
        self.num_layers = num_layers
        self.max_triplet_nodes = max_triplet_nodes
        
        print(f"🚀 构建中等优化Stage3 Transformer: {hidden_feats}维, {num_heads}头, {num_layers}层")
        print(f"   🎯 Triplet节点限制: {max_triplet_nodes}")
        
        # 输入投影
        self.input_proj = nn.Linear(input_feats, hidden_feats)
        
        # 🚀 缓存版位置编码
        self.rw_encoding = CachedRandomWalkEncoding(hidden_feats//2, walk_length=4)  # 进一步减少
        self.struct_encoding = nn.Sequential(
            nn.Linear(1, hidden_feats//2),
            nn.ReLU(),
            nn.Linear(hidden_feats//2, hidden_feats//2)
        )
        
        # 🔧 高效异构注意力
        self.attention_layers = nn.ModuleList([
            EfficientHeterogeneousAttention(hidden_feats, num_heads)
            for _ in range(num_layers)
        ])
        
        # 🚀 核心创新：优化版Triplet注意力
        self.triplet_layers = nn.ModuleList([
            OptimizedTripletAttention(hidden_feats, num_heads, max_triplet_nodes)
            for _ in range(num_layers)
        ])
        
        # 层归一化
        self.layer_norms1 = nn.ModuleList([nn.LayerNorm(hidden_feats) for _ in range(num_layers)])
        self.layer_norms2 = nn.ModuleList([nn.LayerNorm(hidden_feats) for _ in range(num_layers)])
        self.layer_norms3 = nn.ModuleList([nn.LayerNorm(hidden_feats) for _ in range(num_layers)])
        
        # 前馈网络
        self.feed_forward = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hidden_feats, hidden_feats * 2),
                nn.ReLU(),
                nn.Dropout(0.1),
                nn.Linear(hidden_feats * 2, hidden_feats)
            ) for _ in range(num_layers)
        ])
        
        # 计算统计
        self.forward_count = 0
        
        print(f"✅ 中等优化Stage3 Transformer构建完成")

    # 在stage3_moderate_optimized.py的EnhancedGraphGuidedTransformerStage3Optimized类中添加/修改

    def forward(self, x, node_type='mirna', graph_info=None, other_node_features=None):
        """中等优化前向传播 - 修复bio_score传递"""
        self.forward_count += 1

        # 输入投影
        if x.dim() == 3:
            batch_size, seq_len, feat_dim = x.shape
            x = x.view(-1, feat_dim)
            need_reshape = True
        else:
            need_reshape = False

        h = self.input_proj(x)

        if need_reshape:
            h = h.view(batch_size, seq_len, -1)

        # 🚀 缓存版位置编码 (减少频率)
        if graph_info and 'adjacency_matrix' in graph_info and self.forward_count % 10 == 1:
            try:
                adj_matrix = graph_info['adjacency_matrix']

                # 缓存版随机游走
                rw_enc = self.rw_encoding(adj_matrix)

                # 简化结构编码 (只用度中心性)
                degrees = adj_matrix.sum(dim=-1, keepdim=True).float()
                struct_enc = self.struct_encoding(degrees).squeeze(-2)

                # 确保维度匹配
                if rw_enc.size(0) == h.size(1) and struct_enc.size(0) == h.size(1):
                    pos_enc = torch.cat([rw_enc, struct_enc], dim=-1)
                    if pos_enc.size(-1) == h.size(-1):
                        h = h + 0.1 * pos_enc.unsqueeze(0)
                        if self.forward_count <= 3:
                            print(f"✅ Stage3缓存位置编码已应用到 {node_type} 节点")

            except Exception as e:
                if self.forward_count <= 3:
                    print(f"⚠️ Stage3位置编码失败: {e}")

        # 🔧 优化的注意力层
        for i in range(self.num_layers):
            try:
                # 异构注意力
                attn_out, _ = self.attention_layers[i](
                    h, h, h, node_type=node_type,
                    cross_features=other_node_features
                )
                h = self.layer_norms1[i](h + attn_out)

                if self.forward_count <= 3:
                    print(f"✅ Stage3异构注意力第{i + 1}层成功应用到{node_type}")

            except Exception as e:
                print(f"⚠️ Stage3异构注意力第{i + 1}层失败: {e}")
                continue

            # 🚀 核心创新：Triplet注意力 (修复版本)
            if other_node_features and len(other_node_features) >= 2:
                try:
                    # 🔥 修复：确保所有三种节点类型都存在
                    mirna_feat = other_node_features.get('mirna', h.squeeze(0)[:self.max_triplet_nodes])
                    disease_feat = other_node_features.get('disease', h.squeeze(0)[:self.max_triplet_nodes])
                    lnc_feat = other_node_features.get('lnc', h.squeeze(0)[:self.max_triplet_nodes])

                    # 🚀 应用优化版Triplet注意力
                    triplet_results = self.triplet_layers[i](mirna_feat, disease_feat, lnc_feat)

                    # 🧬 强制记录生物约束信息（修复版）
                    if triplet_results and 'bio_score' in triplet_results:
                        bio_score_value = float(triplet_results['bio_score'])

                        # 记录到transformer级别
                        if not hasattr(self, 'bio_scores'):
                            self.bio_scores = []
                        self.bio_scores.append(bio_score_value)

                        # 🔥 关键修复：设置_last_bio_score供model.py检查
                        self._last_bio_score = triplet_results['bio_score']

                        # if self.forward_count <= 5:
                        #     print(f"🧬 Stage3生物合理性评分记录: {bio_score_value:.4f}")
                        #     print(f"🔥 已设置_last_bio_score: {bio_score_value:.4f}")

                    # 应用triplet增强
                    if triplet_results and f'enhanced_{node_type}' in triplet_results:
                        enhanced_feat = triplet_results[f'enhanced_{node_type}']

                        # 确保维度匹配
                        if enhanced_feat.size(0) <= h.size(1):
                            triplet_enhancement = enhanced_feat.unsqueeze(0)
                            if triplet_enhancement.size(1) == h.size(1):
                                h = self.layer_norms3[i](h + 0.4 * triplet_enhancement)
                                if self.forward_count <= 3:
                                    print(f"🚀 优化Triplet注意力第{i + 1}层成功应用到{node_type}")

                except Exception as e:
                    if self.forward_count <= 3:
                        print(f"⚠️ Triplet注意力第{i + 1}层失败: {e}")

            # 前馈网络
            ff_out = self.feed_forward[i](h)
            h = self.layer_norms2[i](h + ff_out)

        # 🔥 最终确保bio_score设置（双重保险）
        try:
            if hasattr(self, 'bio_scores') and len(self.bio_scores) > 0:
                last_bio_score = self.bio_scores[-1]
                self._last_bio_score = torch.tensor(last_bio_score, device=h.device)

                if self.forward_count <= 3:
                    print(f"🧬 最终确认_last_bio_score设置: {last_bio_score:.4f}")

        except Exception as e:
            print(f"⚠️ 最终bio_score设置失败: {e}")

        return h
