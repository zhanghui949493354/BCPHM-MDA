from layer import (HeteroLinear, Node_Embedding, LayerAttention, MetaPathAggregator,MILNet,MLP, HGCNLayer)
from inspect import signature
import torch
import torch.nn as nn
import torch.nn.functional as F
import math
# 在现有导入的基础上添加
from heterogeneous_dynamic_gcn import create_hdgcn_channel


class NodeLevelAdaptiveFusion(nn.Module):
    """修复版：动态适配通道数量"""

    def __init__(self, hidden_feats, num_channels=3, dropout=0.13):
        super().__init__()
        self.hidden_feats = hidden_feats
        self.max_channels = num_channels  # 最大期望通道数
        self.dropout = dropout

        # 🔧 关键修复：不再预设固定通道数，而是动态创建
        self.channel_fusers = nn.ModuleDict()

        print(f"✅ 动态通道融合初始化: {hidden_feats}维, 最大{num_channels}通道")

    def _get_or_create_fuser(self, num_actual_channels):
        """根据实际通道数动态创建融合器"""
        fuser_key = f'fuser_{num_actual_channels}ch'

        if fuser_key not in self.channel_fusers:
            print(f"🔧 创建{num_actual_channels}通道融合器")

            # 为实际通道数创建融合器
            self.channel_fusers[fuser_key] = nn.ModuleDict({
                'mirna': self._create_channel_attention(num_actual_channels),
                'disease': self._create_channel_attention(num_actual_channels),
                'lnc': self._create_channel_attention(num_actual_channels)
            })

        return self.channel_fusers[fuser_key]

    def _create_channel_attention(self, num_channels):
        class AdditiveChannelAttention(nn.Module):
            def __init__(self, hidden_dim, num_channels, dropout):
                super().__init__()
                self.score_fn = nn.Sequential(
                    nn.Linear(hidden_dim, hidden_dim),
                    nn.Tanh(),
                    nn.Linear(hidden_dim, 1)
                )
                self.dropout = nn.Dropout(dropout)
                self.norm = nn.LayerNorm(hidden_dim)
                self.gate = nn.Parameter(torch.tensor(0.1))  # 可学习残差系数

            def forward(self, features):
                # features: [N, C, D]
                scores = self.score_fn(features)  # [N, C, 1]
                weights = torch.softmax(scores, dim=1)  # [N, C, 1]

                fused = (features * weights).sum(dim=1)  # [N, D]
                residual = features.mean(dim=1)  # [N, D]

                fused = fused + self.gate * residual  # 残差连接
                return self.norm(self.dropout(fused))  # LayerNorm + Dropout

        return AdditiveChannelAttention(self.hidden_feats, num_channels, self.dropout)

    def forward(self, channel_outputs):
        """动态适配通道数量的前向传播"""
        if len(channel_outputs) == 1:
            return channel_outputs[0]

    # ✅ 修复：在方法开头就定义device
        try:
            device = next(self.parameters()).device
        except StopIteration:
            # 如果还没有参数，从输入张量获取设备
            device = next(iter(channel_outputs[0].values())).device
        num_actual_channels = len(channel_outputs)

        # print(f"🔍 实际通道数: {num_actual_channels}")

        # 获取对应的融合器
        channel_fuser = self._get_or_create_fuser(num_actual_channels)

        all_node_types = set()
        for output in channel_outputs:
            all_node_types.update(output.keys())

        fused_h = {}

        for ntype in all_node_types:
            try:
                # 收集该节点类型的所有通道特征
                ntype_features = []
                for output in channel_outputs:
                    if ntype in output:
                        feat = output[ntype].to(device)
                        ntype_features.append(feat)

                if len(ntype_features) == 1:
                    fused_h[ntype] = ntype_features[0]
                    continue

                # 对齐特征维度
                aligned_features = self._align_features(ntype_features)

                # 使用对应节点类型的融合器
                if ntype in channel_fuser:
                    fusion_net = channel_fuser[ntype].to(device)
                    fused_feat = self._smart_fusion(aligned_features, fusion_net)
                else:
                    # 备用：简单平均
                    fused_feat = torch.stack(aligned_features).mean(dim=0)

                fused_h[ntype] = fused_feat

            except Exception as e:
                print(f"⚠️ {ntype}节点融合失败: {e}")
                # 使用第一个可用特征作为备用
                for output in channel_outputs:
                    if ntype in output:
                        fused_h[ntype] = output[ntype].to(device)
                        break

        return fused_h

    def _align_features(self, features):
        """对齐特征维度"""
        max_nodes = max(feat.size(0) for feat in features)
        aligned_features = []

        for feat in features:
            if feat.size(0) == max_nodes:
                aligned_features.append(feat)
            elif feat.size(0) < max_nodes:
                if feat.size(0) == 1:
                    expanded = feat.expand(max_nodes, -1)
                else:
                    repeat_times = max_nodes // feat.size(0) + 1
                    expanded = feat.repeat(repeat_times, 1)[:max_nodes]
                aligned_features.append(expanded)
            else:
                aligned_features.append(feat[:max_nodes])

        return aligned_features

    def _smart_fusion(self, channel_features, fusion_net):
        # 堆叠成 [N, C, D]
        stacked = torch.stack(channel_features, dim=1)  # [num_nodes, num_channels, hidden_feats]
        fused = fusion_net(stacked)  # [num_nodes, hidden_feats]
        return fused

class GraphGuidedAttention(nn.Module):
    """图结构引导的注意力机制

    关键创新：让Transformer的注意力权重受到图结构的指导，
    而不是纯粹基于特征相似性
    """

    def __init__(self, hidden_feats, num_heads=4, dropout=0.1, use_structure_bias=True):
        super().__init__()
        self.hidden_feats = hidden_feats
        self.num_heads = num_heads
        self.head_dim = hidden_feats // num_heads
        self.scale = math.sqrt(self.head_dim)
        self.use_structure_bias = use_structure_bias

        # 标准的QKV投影
        self.q_proj = nn.Linear(hidden_feats, hidden_feats)
        self.k_proj = nn.Linear(hidden_feats, hidden_feats)
        self.v_proj = nn.Linear(hidden_feats, hidden_feats)
        self.out_proj = nn.Linear(hidden_feats, hidden_feats)

        # 结构偏置网络（关键创新）
        if use_structure_bias:
            self.structure_bias_net = nn.Sequential(
                nn.Linear(hidden_feats * 2, hidden_feats),
                nn.ReLU(),
                nn.Linear(hidden_feats, num_heads),
                nn.Tanh()  # 限制偏置范围
            )

        # 节点类型嵌入
        self.node_type_embedding = nn.Embedding(3, hidden_feats)  # 3种节点类型
        self.type_mapping = {'mirna': 0, 'disease': 1, 'lnc': 2}

        # 🆕 新增：Graphormer风格空间编码
        self.max_dist = 20  # 最大距离
        self.spatial_encoder = nn.Embedding(self.max_dist + 1, num_heads)

        # 🆕 新增：随机游走位置编码
        self.rw_dim = 16
        self.rw_encoder = nn.Linear(self.rw_dim, hidden_feats)

        # 🆕 新增：度中心性编码
        self.centrality_encoder = nn.Embedding(100, hidden_feats)

        print(f"✅ 增强GraphGuidedAttention: 空间编码(max_dist={self.max_dist}), 随机游走编码(dim={self.rw_dim})")
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, node_type='mirna', attention_mask=None, graph_info=None):
        """
        Args:
            x: [num_nodes, hidden_feats]
            node_type: str, 节点类型
            attention_mask: [num_nodes, num_nodes], 可选的注意力掩码
        """
        batch_size = 1
        seq_len, hidden_feats = x.shape

        # 添加batch维度
        x = x.unsqueeze(0)  # [1, num_nodes, hidden_feats]

        # 获取节点类型嵌入
        type_id = self.type_mapping.get(node_type, 0)
        type_emb = self.node_type_embedding(torch.tensor(type_id, device=x.device))
        type_emb = type_emb.unsqueeze(0).unsqueeze(0).expand(batch_size, seq_len, -1)

        # 融合节点类型信息
        x_with_type = x + 0.1 * type_emb  # 轻微的类型信息融合

        # QKV投影
        Q = self.q_proj(x_with_type).view(batch_size, seq_len, self.num_heads, self.head_dim)
        K = self.k_proj(x_with_type).view(batch_size, seq_len, self.num_heads, self.head_dim)
        V = self.v_proj(x).view(batch_size, seq_len, self.num_heads, self.head_dim)

        # 转置为 [batch_size, num_heads, seq_len, head_dim]
        Q = Q.transpose(1, 2)
        K = K.transpose(1, 2)
        V = V.transpose(1, 2)

        # 计算注意力分数
        scores = torch.matmul(Q, K.transpose(-2, -1)) / self.scale

        # 图结构引导的偏置（关键创新）
        if self.use_structure_bias:
            structure_bias = self.compute_structure_bias(x.squeeze(0), graph_info)  # [num_nodes, num_nodes, num_heads]
            structure_bias = structure_bias.unsqueeze(0).permute(0, 3, 1, 2)  # [1, num_heads, num_nodes, num_nodes]
            scores = scores + structure_bias

        # 应用注意力掩码
        if attention_mask is not None:
            mask_value = -1e9
            attention_mask = attention_mask.unsqueeze(0).unsqueeze(0)  # [1, 1, num_nodes, num_nodes]
            scores = scores.masked_fill(attention_mask == 0, mask_value)

        # Softmax和dropout
        attn_weights = F.softmax(scores, dim=-1)
        attn_weights = self.dropout(attn_weights)

        # 应用注意力
        out = torch.matmul(attn_weights, V)  # [batch_size, num_heads, seq_len, head_dim]

        # 重组和投影
        out = out.transpose(1, 2).contiguous().view(batch_size, seq_len, hidden_feats)
        out = self.out_proj(out)

        return out.squeeze(0)  # [num_nodes, hidden_feats]

    def compute_structure_bias(self, x, graph_info=None):
        """增强的结构偏置计算 - 集成多种编码策略"""
        device = x.device
        n_nodes = x.size(0)

        # 收集所有偏置
        biases = []

        # 🔧 保留原有特征相似性偏置
        try:
            # 计算所有节点对之间的特征相似性
            x_expanded_i = x.unsqueeze(1).expand(-1, n_nodes, -1)
            x_expanded_j = x.unsqueeze(0).expand(n_nodes, -1, -1)
            feature_pairs = torch.cat([x_expanded_i, x_expanded_j], dim=-1)

            original_bias = self.structure_bias_net(feature_pairs)  # [n_nodes, n_nodes, num_heads]
            original_bias = original_bias.permute(2, 0, 1)  # [num_heads, n_nodes, n_nodes]
            biases.append(original_bias)
        except Exception as e:
            print(f"⚠️ 原始结构偏置计算失败: {e}")

        # 🆕 新增：空间编码偏置
        if graph_info and 'dist_matrix' in graph_info:
            try:
                dist_matrix = graph_info['dist_matrix']
                spatial_bias = self.spatial_encoder(dist_matrix)  # [n, n, heads]
                spatial_bias = spatial_bias.permute(2, 0, 1)  # [heads, n, n]
                biases.append(spatial_bias * 0.5)  # 降低权重避免过强影响
            except Exception as e:
                print(f"⚠️ 空间编码偏置计算失败: {e}")

        # 🆕 新增：随机游走编码偏置
        if graph_info and 'adj_matrix' in graph_info:
            try:
                adj_matrix = graph_info['adj_matrix']
                rw_encoding = self.compute_rw_encoding(adj_matrix)
                rw_features = self.rw_encoder(rw_encoding)  # [n_nodes, hidden_feats]

                # 转换为偏置矩阵
                rw_bias = torch.matmul(rw_features, rw_features.t())  # [n_nodes, n_nodes]
                rw_bias = rw_bias.unsqueeze(0).expand(self.num_heads, -1, -1)  # [heads, n, n]
                biases.append(rw_bias * 0.3)  # 降低权重避免过强影响
            except Exception as e:
                print(f"⚠️ 随机游走偏置计算失败: {e}")

        # 🔧 融合所有偏置
        if biases:
            if len(biases) == 1:
                return biases[0]
            else:
                # 简单平均融合（稳定策略）
                final_bias = torch.stack(biases).mean(dim=0)
                return final_bias
        else:
            # Fallback：返回零偏置
            return torch.zeros(self.num_heads, n_nodes, n_nodes, device=device)

    def compute_rw_encoding(self, adj_matrix, num_steps=16):
        """计算随机游走位置编码"""
        try:
            device = adj_matrix.device
            n_nodes = adj_matrix.size(0)

            # 归一化邻接矩阵为转移概率矩阵
            deg = adj_matrix.sum(dim=-1, keepdim=True)
            deg[deg == 0] = 1  # 避免除零
            prob_matrix = adj_matrix / deg

            # 多步随机游走
            rw_landing = []
            current = torch.eye(n_nodes, device=device)

            for step in range(min(num_steps, self.rw_dim)):
                current = torch.matmul(current, prob_matrix)
                rw_landing.append(current.diagonal(dim1=-2, dim2=-1))

            # 如果步数不够，用零填充
            while len(rw_landing) < self.rw_dim:
                rw_landing.append(torch.zeros(n_nodes, device=device))

            return torch.stack(rw_landing, dim=-1)  # [n_nodes, rw_dim]

        except Exception as e:
            print(f"⚠️ 随机游走编码计算失败: {e}")
            n_nodes = adj_matrix.size(0)
            return torch.zeros(n_nodes, self.rw_dim, device=adj_matrix.device)

    def compute_shortest_path_distances(self, adj_matrix):
        """计算最短路径距离矩阵（简化版）"""
        try:
            n_nodes = adj_matrix.size(0)
            device = adj_matrix.device

            # 初始化距离矩阵
            dist_matrix = torch.full((n_nodes, n_nodes), self.max_dist,
                                     device=device, dtype=torch.long)

            # 自己到自己距离为0
            dist_matrix.fill_diagonal_(0)

            # 直接相邻距离为1
            direct_neighbors = (adj_matrix > 0).long()
            dist_matrix = torch.where(direct_neighbors == 1,
                                      torch.ones_like(dist_matrix), dist_matrix)

            # 简化的Floyd-Warshall（只计算前几层）
            for k in range(min(n_nodes, 5)):  # 限制计算范围
                for i in range(min(n_nodes, 50)):  # 限制节点数避免计算过慢
                    for j in range(min(n_nodes, 50)):
                        if dist_matrix[i, k] + dist_matrix[k, j] < dist_matrix[i, j]:
                            dist_matrix[i, j] = dist_matrix[i, k] + dist_matrix[k, j]

            # 截断到最大距离
            return torch.clamp(dist_matrix, 0, self.max_dist)

        except Exception as e:
            print(f"⚠️ 最短路径计算失败: {e}")
            n_nodes = adj_matrix.size(0)
            fallback = torch.zeros(n_nodes, n_nodes, device=adj_matrix.device, dtype=torch.long)
            fallback.fill_diagonal_(0)
            return fallback


class MultiScaleAttention(nn.Module):
    """多尺度注意力机制

    在不同的特征尺度上应用注意力，然后融合结果
    """

    def __init__(self, hidden_feats, num_heads=4, num_scales=3, dropout=0.1):
        super().__init__()
        self.hidden_feats = hidden_feats
        self.num_heads = num_heads
        self.num_scales = num_scales

        # 不同尺度的注意力
        self.scale_attentions = nn.ModuleList([
            GraphGuidedAttention(
                hidden_feats=hidden_feats,
                num_heads=max(1, num_heads // (i + 1)),  # 不同尺度使用不同的头数
                dropout=dropout,
                use_structure_bias=(i == 0)  # 只在第一个尺度使用结构偏置
            ) for i in range(num_scales)
        ])

        # 尺度融合网络
        self.scale_fusion = nn.Sequential(
            nn.Linear(hidden_feats * num_scales, hidden_feats),
            nn.LayerNorm(hidden_feats),
            nn.ReLU(),
            nn.Linear(hidden_feats, hidden_feats)
        )

        # 可学习的尺度权重
        self.scale_weights = nn.Parameter(torch.ones(num_scales) / num_scales)

    def forward(self, x, node_type='mirna'):
        """多尺度注意力前向传播"""
        scale_outputs = []

        for i, attention in enumerate(self.scale_attentions):
            # 不同尺度可以有不同的输入处理
            if i == 0:
                scale_input = x  # 原始尺度
            elif i == 1:
                # 中等尺度：轻微平滑
                scale_input = F.avg_pool1d(x.unsqueeze(0), kernel_size=3, stride=1, padding=1).squeeze(0)
            else:
                # 大尺度：更多平滑
                scale_input = F.avg_pool1d(x.unsqueeze(0), kernel_size=5, stride=1, padding=2).squeeze(0)

            scale_out = attention(scale_input, node_type)
            scale_outputs.append(scale_out)

        # 加权融合不同尺度
        weighted_outputs = []
        weights = F.softmax(self.scale_weights, dim=0)

        for i, (output, weight) in enumerate(zip(scale_outputs, weights)):
            weighted_outputs.append(output * weight)

        # 拼接后融合
        concatenated = torch.cat(scale_outputs, dim=-1)
        fused_output = self.scale_fusion(concatenated)

        # 残差连接
        return fused_output + x


class GraphGuidedTransformerFeatureExtractor(nn.Module):
    """图结构引导的Transformer特征提取器

    专门为您的三通道架构设计：
    - Original Channel: 处理图卷积
    - Transformer Channel: 处理长程依赖（这个类）
    - Core Channel: 处理超图卷积
    """

    def __init__(self, input_feats, hidden_feats, num_heads=4, num_layers=2,
                 dropout=0.1, use_multiscale=True):
        super().__init__()
        self.input_feats = input_feats
        self.hidden_feats = hidden_feats
        self.num_heads = num_heads
        self.num_layers = num_layers
        self.use_multiscale = use_multiscale

        # 确保兼容性
        if hidden_feats % num_heads != 0:
            self.num_heads = 4
            print(f"调整图引导注意力头数为{self.num_heads}以确保兼容性")

        # 输入投影
        if input_feats != hidden_feats:
            self.input_projection = nn.Linear(input_feats, hidden_feats)
        else:
            self.input_projection = nn.Identity()

        # 选择注意力类型
        if use_multiscale:
            self.attention_layers = nn.ModuleList([
                MultiScaleAttention(
                    hidden_feats=hidden_feats,
                    num_heads=self.num_heads,
                    num_scales=3,
                    dropout=dropout
                ) for _ in range(num_layers)
            ])
        else:
            self.attention_layers = nn.ModuleList([
                GraphGuidedAttention(
                    hidden_feats=hidden_feats,
                    num_heads=self.num_heads,
                    dropout=dropout,
                    use_structure_bias=True
                ) for _ in range(num_layers)
            ])

        # 前馈网络
        self.feed_forward = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hidden_feats, hidden_feats * 2),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_feats * 2, hidden_feats),
                nn.Dropout(dropout)
            ) for _ in range(num_layers)
        ])

        # 层归一化
        self.layer_norms1 = nn.ModuleList([nn.LayerNorm(hidden_feats) for _ in range(num_layers)])
        self.layer_norms2 = nn.ModuleList([nn.LayerNorm(hidden_feats) for _ in range(num_layers)])

        # 节点类型特定的后处理
        self.type_specific_projection = nn.ModuleDict({
            'mirna': nn.Linear(hidden_feats, hidden_feats),
            'disease': nn.Linear(hidden_feats, hidden_feats),
            'lnc': nn.Linear(hidden_feats, hidden_feats)
        })

    def forward(self, node_features, node_type='mirna'):
        """
        Args:
            node_features: [num_nodes, input_feats]
            node_type: str, 节点类型
        Returns:
            enhanced_features: [num_nodes, hidden_feats]
        """
        # 输入投影
        x = self.input_projection(node_features)

        # 逐层处理
        for i in range(self.num_layers):
            # 图引导注意力
            attn_out = self.attention_layers[i](x, node_type)
            x = self.layer_norms1[i](x + attn_out)

            # 前馈网络
            ff_out = self.feed_forward[i](x)
            x = self.layer_norms2[i](x + ff_out)

        # 节点类型特定的后处理
        if node_type in self.type_specific_projection:
            x = self.type_specific_projection[node_type](x)

        return x


# 简化版本（推荐先用这个）
class SimpleGraphGuidedTransformer(nn.Module):
    """简化版图引导Transformer - 最小改动版本"""

    def __init__(self, input_feats, hidden_feats, num_heads=4, num_layers=2):
        super().__init__()
        self.input_feats = input_feats
        self.hidden_feats = hidden_feats
        self.num_heads = num_heads
        self.num_layers = num_layers

        # 确保兼容性
        if hidden_feats % num_heads != 0:
            self.num_heads = 1

        # 输入投影
        if input_feats != hidden_feats:
            self.input_projection = nn.Linear(input_feats, hidden_feats)
        else:
            self.input_projection = nn.Identity()

        # 标准多头注意力
        self.attention_layers = nn.ModuleList([
            nn.MultiheadAttention(
                embed_dim=hidden_feats,
                num_heads=self.num_heads,
                dropout=0.1,
                batch_first=True
            ) for _ in range(num_layers)
        ])

        # 节点类型嵌入（关键改进）
        self.node_type_embedding = nn.Embedding(3, hidden_feats)
        self.type_mapping = {'mirna': 0, 'disease': 1, 'lnc': 2}

        # 前馈网络
        self.feed_forward = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hidden_feats, hidden_feats * 2),
                nn.GELU(),
                nn.Dropout(0.1),
                nn.Linear(hidden_feats * 2, hidden_feats),
                nn.Dropout(0.1)
            ) for _ in range(num_layers)
        ])

        # 层归一化
        self.layer_norms1 = nn.ModuleList([nn.LayerNorm(hidden_feats) for _ in range(num_layers)])
        self.layer_norms2 = nn.ModuleList([nn.LayerNorm(hidden_feats) for _ in range(num_layers)])

    def forward(self, node_features, node_type='mirna', graph_info=None):
        """简化版前向传播"""
        # 输入投影
        x = self.input_projection(node_features)

        # 添加节点类型信息（关键改进）
        type_id = self.type_mapping.get(node_type, 0)
        type_emb = self.node_type_embedding(torch.tensor(type_id, device=x.device))
        x = x + 0.1 * type_emb.unsqueeze(0).expand(x.size(0), -1)

        # 添加batch维度
        if x.dim() == 2:
            x = x.unsqueeze(0)
            need_squeeze = True
        else:
            need_squeeze = False

        # 逐层处理
        for i in range(self.num_layers):
            # 自注意力
            attn_out, _ = self.attention_layers[i](x, x, x)
            x = self.layer_norms1[i](x + attn_out)

            # 前馈网络
            ff_out = self.feed_forward[i](x)
            x = self.layer_norms2[i](x + ff_out)

        # 恢复维度
        if need_squeeze:
            x = x.squeeze(0)

        return x


class CompleteMiRNADiseaseModel(nn.Module):
    def __init__(self, etypes, in_feats, hidden_feats, num_emb_layers, agg_type='mean',
                 k=3, dropout=0.3, bn=True, skip=True, mil=True,
                 use_core_channel=False,use_original_channel=True,
                 use_transformer=False, use_metapath_augmentation_lnc=False,
                 use_HGCN=False,
                  args=None, device='cuda:0'):

        super(CompleteMiRNADiseaseModel, self).__init__()

        # 🔧 配置验证（如果可用）
        if args is not None:
            try:
                from config_validator import validate_config
                validate_config(args, "model_init", "CompleteMiRNADiseaseModel.__init__")
            except ImportError:
                pass  # 配置验证器不可用时跳过

        # 基本参数设置
        self.etypes = etypes
        self.in_feats = in_feats
        self.hidden_feats = hidden_feats
        self.num_emb_layers = num_emb_layers
        self.agg_type = agg_type
        self.k = k
        self.dropout = dropout
        self.bn = bn
        self.skip = skip
        self.mil = mil
        self.device = device
        self.args = args if args is not None else type('Args', (), {})()

        # 🔧 从args获取通道配置
        if args is not None:
            self.use_original_channel = getattr(args, 'use_original_channel', use_original_channel)
            self.use_transformer = getattr(args, 'use_transformer', use_transformer)
            self.use_core_channel = getattr(args, 'use_core_channel', use_core_channel)
            self.use_HGCN = getattr(args, 'use_HGCN', use_HGCN)
            self.use_HDGCN = getattr(args, 'use_HDGCN', False)
        else:
            self.use_original_channel = use_original_channel
            self.use_transformer = use_transformer
            self.use_core_channel = use_core_channel
            self.use_HGCN = use_HGCN
            self.use_HDGCN = False  # 🔥 添加这行


        self.use_metapath_augmentation_lnc = use_metapath_augmentation_lnc


        # ========== 特征投影层 ==========
        self.feature_projection = HeteroLinear(in_feats, hidden_feats, dropout, bn)

        # ========== 多通道架构初始化 ==========
        self.channels = {}
        self.num_channels = 0

        # 原始通道 - 异构图卷积
        if self.use_original_channel:
            self.channels['original'] = self._build_original_channel()
            self.num_channels += 1

        # 核心通道 - 超图卷积
        if self.use_core_channel or self.use_HGCN:
            self.channels['core'] = self._build_core_channel()
            self.num_channels += 1

        if self.use_HDGCN:
            self.channels['hdgcn'] = self._build_hdgcn_channel()
            self.num_channels += 1
            print("🔥 已添加异构动态图卷积通道")


        # Transformer通道
        if self.use_transformer:
            self.channels['transformer'] = self._build_transformer_channel()
            self.num_channels += 1

        # 如果没有启用任何通道，默认启用原始通道
        if self.num_channels == 0:
            self.channels['original'] = self._build_original_channel()
            self.num_channels = 1
            self.use_original_channel = True

        self.node_level_fusion = NodeLevelAdaptiveFusion(
            hidden_feats=hidden_feats,
            num_channels=2,  # 最大期望通道数，实际会动态适配
            dropout=getattr(args, 'fusion_dropout', 0.13)
        )

        # ========== 元路径聚合器 ==========
        self.meta_path_aggregator = MetaPathAggregator(
            hidden_feats, hidden_feats, agg_type, dropout, bn
        )

        # ========== 多实例学习 ==========
        if mil:
            self.mil_net = MILNet(hidden_feats, hidden_feats)

        self.bio_scores = []
        # ========== 最终预测器 ==========
        self.predictor = MLP(hidden_feats, dropout)

        # 权重初始化
        self.apply(self._init_weights)

        # 确保所有模块在正确设备上
        self.to(device)

    def _init_weights(self, module):
        """权重初始化"""
        if isinstance(module, nn.Linear):
            nn.init.xavier_uniform_(module.weight, gain=0.5)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, (nn.LayerNorm, nn.BatchNorm1d)):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)

    def _build_original_channel(self):
        """构建原始通道 - 异构图卷积"""
        layers = nn.ModuleList()
        for _ in range(self.num_emb_layers):
            layer = Node_Embedding(
                self.etypes, self.hidden_feats, self.hidden_feats,
                self.dropout, self.bn
            )
            layers.append(layer)

        layer_attention = LayerAttention(self.hidden_feats)

        return nn.ModuleDict({
            'layers': layers,
            'layer_attention': layer_attention
        })

    def _build_core_channel(self):
        """构建核心通道 - 超图卷积"""
        layers = nn.ModuleList()
        for _ in range(self.num_emb_layers):
            layer = HGCNLayer(self.hidden_feats, self.hidden_feats)
            layers.append(layer)

        return nn.ModuleDict({
            'layers': layers
        })



    def _build_transformer_channel(self):
        """构建增强图引导Transformer - 保守微调版"""
        num_heads = getattr(self.args, 'trans_num_heads', 8)  # 从4增加到6
        num_layers = getattr(self.args, 'trans_num_layers', 2)
        dropout = getattr(self.args, 'trans_dropout', 0.08)  # 从0.1减少到0.08

        if self.hidden_feats % num_heads != 0:
            num_heads = 4
            print(f"⚠️ 头数从{getattr(self.args, 'trans_num_heads', 6)}降级到{num_heads}")

        # 保持您现有的Transformer类，只调参数
        # transformer = SimpleGraphGuidedTransformer(  # 或您当前使用的类名
        #     input_feats=self.hidden_feats,
        #     hidden_feats=self.hidden_feats,
        #     num_heads=num_heads,
        #     num_layers=num_layers
        #
        # )

        # from enhanced_transformer_stage1 import EnhancedGraphGuidedTransformer
        #
        # transformer = EnhancedGraphGuidedTransformer(  # ← 新的增强版
        #     input_feats=self.hidden_feats,
        #     hidden_feats=self.hidden_feats,
        #     num_heads=num_heads,
        #     num_layers=num_layers
        # )
        #
        # # 🔄 从第一阶段切换到第二阶段
        # from enhanced_transformer_stage2 import EnhancedGraphGuidedTransformerStage2Fixed
        #
        # transformer = EnhancedGraphGuidedTransformerStage2Fixed(  # ← 使用第二阶段
        #     input_feats=self.hidden_feats,
        #     hidden_feats=self.hidden_feats,
        #     num_heads=num_heads,
        #     num_layers=num_layers
        # )


        # # 🚀 导入第三阶段增强版
        # from enhanced_transformer_stage3 import EnhancedGraphGuidedTransformerStage3
        #
        # transformer = EnhancedGraphGuidedTransformerStage3(
        #     input_feats=self.hidden_feats,
        #     hidden_feats=self.hidden_feats,
        #     num_heads=num_heads,
        #     num_layers=num_layers
        # )

        from stage3_moderate_optimized import \
                EnhancedGraphGuidedTransformerStage3Optimized as EnhancedGraphGuidedTransformerStage3

        transformer = EnhancedGraphGuidedTransformerStage3(  input_feats=self.hidden_feats,
            hidden_feats=self.hidden_feats,
            num_heads=num_heads,
            num_layers=num_layers)
        return nn.ModuleDict({
            'transformer': transformer
        })

    def _build_hdgcn_channel(self):
        """构建异构动态图卷积通道（新增）"""

        print(f"🔥 构建HDGCN: steps={getattr(self.args, 'dynamic_steps', 3)}")

        return create_hdgcn_channel(
            in_feats=self.hidden_feats,  # 使用投影后的特征维度
            hidden_feats=self.hidden_feats,
            args=self.args
        )
    def _safe_tensor_operation(self, tensor, operation_name="tensor_op"):
        """简化的安全张量操作 - 减少性能开销"""
        if tensor is None:
            return tensor

        # 🔧 简化：只处理严重的NaN/Inf，减少检查频率
        try:
            if torch.isnan(tensor).any() or torch.isinf(tensor).any():
                # 使用F.nan_to_num的替代方案，保持F的使用
                tensor = torch.nan_to_num(tensor, nan=0.0, posinf=1.0, neginf=-1.0)
        except Exception as e:
            # 如果检查失败，直接返回
            pass

        return tensor

    def _ensure_gradient_simple(self, tensor):
        """简化的梯度确保方法"""
        if tensor is None or tensor.requires_grad:
            return tensor

        try:
            if tensor.is_leaf:
                tensor.requires_grad_(True)
            else:
                tensor = tensor.detach().requires_grad_(True)
        except:
            pass

        return tensor

    def _process_original_channel(self, g, h):
        """处理原始通道 - 简化版"""
        device = next(self.parameters()).device
        channel = self.channels['original']

        # 确保通道在正确设备上
        channel = channel.to(device)

        # 多层图卷积
        layer_outputs = []
        current_h = h

        for i, layer in enumerate(channel['layers']):
            try:
                # 确保每个层都在正确设备上
                layer = layer.to(device)
                current_h = layer(g, current_h)
                # 简化的安全性检查
                for ntype in current_h:
                    current_h[ntype] = self._safe_tensor_operation(current_h[ntype])
                layer_outputs.append(current_h)
            except Exception as e:
                layer_outputs.append(current_h)
                break

        # 层注意力聚合
        if len(layer_outputs) > 1:
            aggregated_h = {}
            layer_attention = channel['layer_attention'].to(device)

            for ntype in h.keys():
                try:
                    ntype_layers = torch.stack([layer_h[ntype] for layer_h in layer_outputs])
                    aggregated_h[ntype] = layer_attention(ntype_layers)
                except Exception as e:
                    aggregated_h[ntype] = layer_outputs[-1][ntype]
        else:
            aggregated_h = layer_outputs[0]

        return aggregated_h

    def _process_core_channel(self, g, h):
        """处理核心通道(HGCN) - 简化版"""
        device = next(self.parameters()).device
        channel = self.channels['core']

        # 确保通道和输入在正确设备上
        channel = channel.to(device)
        h = {ntype: tensor.to(device) for ntype, tensor in h.items()}
        if g is not None:
            g = g.to(device)

        core_h = {}

        for ntype in h.keys():
            try:
                if g is not None and 'G' in g.nodes[ntype].data:
                    G = g.nodes[ntype].data['G'].to(device)
                    current_feat = h[ntype].to(device)

                    for i, layer in enumerate(channel['layers']):
                        layer = layer.to(device)
                        current_feat = layer(G, current_feat)
                        current_feat = self._safe_tensor_operation(current_feat).to(device)

                    core_h[ntype] = current_feat
                else:
                    core_h[ntype] = h[ntype]

            except Exception as e:
                core_h[ntype] = h[ntype]

        return core_h



    def _extract_graph_info(self, g, ntype):
        """为指定节点类型提取图结构信息"""
        graph_info = {}

        try:
            if g is not None and ntype in g.ntypes:
                # 获取同质边的邻接矩阵
                adj_matrix = self._get_adjacency_matrix(g, ntype)
                if adj_matrix is not None:
                    graph_info['adj_matrix'] = adj_matrix

                    # 计算最短路径距离矩阵
                    if hasattr(self.channels['transformer']['transformer'].attention_layers[0],
                               'compute_shortest_path_distances'):
                        dist_matrix = self.channels['transformer']['transformer'].attention_layers[
                            0].compute_shortest_path_distances(adj_matrix)
                        graph_info['dist_matrix'] = dist_matrix

        except Exception as e:
            print(f"⚠️ 提取{ntype}图信息失败: {e}")

        return graph_info

    def _get_adjacency_matrix(self, g, ntype):
        """获取指定节点类型的邻接矩阵"""
        try:
            # 查找同质边类型
            homo_edge_types = [etype for etype in g.etypes if f'{ntype}-{ntype}' in etype]

            if homo_edge_types:
                etype = homo_edge_types[0]
                src, dst = g.edges(etype=etype)
                n_nodes = g.num_nodes(ntype)

                # 创建邻接矩阵
                adj_matrix = torch.zeros(n_nodes, n_nodes, device=g.device)
                adj_matrix[src, dst] = 1.0

                # 确保对称性（无向图）
                adj_matrix = adj_matrix + adj_matrix.t()
                adj_matrix = (adj_matrix > 0).float()

                return adj_matrix

        except Exception as e:
            print(f"⚠️ 获取{ntype}邻接矩阵失败: {e}")

        return None

    def _process_transformer_channel(self, g, h):
        """处理图结构引导的Transformer通道 - 修复生物约束激活"""
        device = next(self.parameters()).device
        channel = self.channels['transformer']
        transformer = channel['transformer'].to(device)

        trans_h = {}

        for ntype in h.keys():
            try:
                node_feat = h[ntype].to(device)

                # 🆕 提取图结构信息
                graph_info = self._extract_graph_info(g, ntype)

                # 🔥 关键修复：准备其他节点特征用于Triplet注意力
                other_node_features = {}
                for other_ntype in h.keys():
                    if other_ntype != ntype:  # 排除当前节点类型
                        other_node_features[other_ntype] = h[other_ntype].to(device)

                # 🧬 确保所有三种节点类型都存在（生物约束必需）
                node_type_mapping = {
                    'mirna': 'mirna',
                    'disease': 'disease',
                    'lnc': 'lnc'
                }

                # 标准化节点类型名称并填充缺失的节点类型
                standardized_features = {}
                for std_name, possible_names in [
                    ('mirna', ['mirna', 'miRNA']),
                    ('disease', ['disease', 'dis']),
                    ('lnc', ['lnc', 'lncRNA'])
                ]:
                    found = False
                    for possible_name in possible_names:
                        if possible_name in h:
                            standardized_features[std_name] = h[possible_name].to(device)
                            found = True
                            break

                    if not found:
                        # 创建占位符特征
                        standardized_features[std_name] = torch.randn(
                            10, self.hidden_feats, device=device, requires_grad=True
                        )

                # 🔥 调用transformer并传递完整的节点特征
                if len(signature(transformer.forward).parameters) > 3:
                    trans_feat = transformer(
                        node_feat,
                        node_type=ntype,
                        graph_info=graph_info,
                        other_node_features=standardized_features  # 🔥 关键：传递所有节点特征
                    )
                else:
                    trans_feat = transformer(node_feat, node_type=ntype)

                # 🧬 检查并收集生物约束信息
                if hasattr(transformer, 'triplet_layers'):
                    for i, triplet_layer in enumerate(transformer.triplet_layers):
                        if hasattr(triplet_layer, 'bio_scores_history') and triplet_layer.bio_scores_history:
                            if not hasattr(self, 'bio_scores'):
                                self.bio_scores = []
                            # 收集最新的bio_scores
                            recent_scores = triplet_layer.bio_scores_history[-3:]  # 最近3个
                            self.bio_scores.extend(recent_scores)
                            # print(f"🧬 收集到Triplet层{i + 1}的生物约束评分: {recent_scores}")

                trans_feat = self._safe_tensor_operation(trans_feat).to(device)
                trans_h[ntype] = trans_feat

                # print(f"✅ {ntype}节点Transformer处理完成，特征形状: {trans_feat.shape}")

            except Exception as e:
                print(f"❌ 图引导Transformer处理{ntype}失败: {e}")
                trans_h[ntype] = h[ntype]

        return trans_h

    def _simple_fusion(self, channel_outputs):
        """改进的简单融合策略 - 使用节点级自适应融合"""

        # 检查是否启用节点级融合
        use_node_fusion = getattr(self.args, 'use_node_level_fusion', True)

        if use_node_fusion and hasattr(self, 'node_level_fusion'):
            try:
                # 🔧 添加详细的调试信息
                # # print(f"🔍 融合调试: 收到{len(channel_outputs)}个通道输出")
                # for i, output in enumerate(channel_outputs):
                #     # print(f"   通道{i + 1}: {list(output.keys()) if isinstance(output, dict) else type(output)}")
                #     if isinstance(output, dict):
                #         for ntype, feat in output.items():
                #             if isinstance(feat, torch.Tensor):
                #                 print(f"     {ntype}: {feat.shape}")

                # 使用新的节点级自适应融合
                fused_h = self.node_level_fusion(channel_outputs)
                # print("✅ 使用节点级自适应融合")
                return fused_h

            except Exception as e:
                print(f"⚠️ 节点级融合失败: {e}")
                print(f"   错误类型: {type(e).__name__}")
                import traceback
                print(f"   详细错误: {traceback.format_exc()[:500]}...")

        # 原有的简单融合逻辑（作为备份）
        print("🔄 使用简单平均融合")

        if len(channel_outputs) == 1:
            return channel_outputs[0]

        device = next(self.parameters()).device
        all_node_types = set()
        for output in channel_outputs:
            all_node_types.update(output.keys())

        fused_h = {}

        for ntype in all_node_types:
            ntype_features = []
            for output in channel_outputs:
                if ntype in output:
                    ntype_features.append(output[ntype])

            if ntype_features:
                if len(ntype_features) == 1:
                    fused_h[ntype] = ntype_features[0]
                else:
                    try:
                        max_nodes = max(feat.size(0) for feat in ntype_features)
                        aligned_features = []
                        for feat in ntype_features:
                            if feat.size(0) == max_nodes:
                                aligned_features.append(feat)
                            elif feat.size(0) < max_nodes:
                                if feat.size(0) == 1:
                                    expanded = feat.expand(max_nodes, -1)
                                else:
                                    repeat_times = max_nodes // feat.size(0)
                                    remainder = max_nodes % feat.size(0)
                                    expanded = feat.repeat(repeat_times, 1)
                                    if remainder > 0:
                                        expanded = torch.cat([expanded, feat[:remainder]], dim=0)
                                aligned_features.append(expanded)
                            else:
                                aligned_features.append(feat[:max_nodes])

                        stacked = torch.stack(aligned_features)
                        fused_h[ntype] = stacked.mean(dim=0)
                    except Exception as e:
                        fused_h[ntype] = ntype_features[0]
            else:
                fused_h[ntype] = torch.zeros(100, self.hidden_feats, device=device, requires_grad=True)

        return fused_h

    def _sequential_parallel_forward(self, g, h):
        """序列化+并行前向传播 - 简化版"""
        device = next(self.parameters()).device

        # ========== 第一阶段：Transformer特征提取 ==========
        if 'transformer' not in self.channels:
            return self._traditional_multichannel_forward(g, h)

        try:
            transformer_h = self._process_transformer_channel(g, h)
            if not isinstance(transformer_h, dict):
                transformer_h = h
        except Exception as e:
            transformer_h = h

        # ========== 第二阶段：并行通道处理Transformer输出 ==========
        parallel_outputs = []

        # Origin通道
        if 'original' in self.channels:
            try:
                origin_output = self._process_original_channel(g, transformer_h)
                if isinstance(origin_output, dict):
                    parallel_outputs.append(origin_output)
            except Exception as e:
                pass

        # Core通道
        if 'core' in self.channels:
            try:
                core_output = self._process_core_channel(g, transformer_h)
                if isinstance(core_output, dict):
                    parallel_outputs.append(core_output)
            except Exception as e:
                pass

        # 保存通道输出用于对比学习
        self._last_channel_outputs = parallel_outputs

        # ========== 第三阶段：简化融合 ==========
        if len(parallel_outputs) >= 2:
            try:
                # 使用简化融合而不是复杂的智能融合
                fused_output = self._simple_fusion(parallel_outputs)
                return fused_output
            except Exception as e:
                pass

        # 兜底处理
        if len(parallel_outputs) == 1:
            return parallel_outputs[0]
        else:
            return transformer_h

    def _path_instance_diversity_loss(self, instance_embeddings):
        """Compute a stable normalized form of the path-diversity loss.

        This is algebraically equivalent to explicitly constructing all
        K*(K-1) ordered pairs, but avoids a [batch, K, K] distance matrix.
        The returned value is non-positive.  L2 normalization preserves the
        intended separation objective while preventing unbounded norm growth.
        """
        if not isinstance(instance_embeddings, torch.Tensor) or instance_embeddings.dim() != 3:
            return torch.tensor(0.0, device=next(self.parameters()).device)

        num_instances = instance_embeddings.size(1)
        if num_instances < 2:
            return instance_embeddings.sum() * 0.0

        # Bound the regularizer by normalizing every path representation.
        # Without this step, the negative-distance objective is unbounded and
        # can be minimized simply by increasing embedding norms.
        normalized_embeddings = F.normalize(instance_embeddings, p=2, dim=-1, eps=1e-12)
        mean_squared_norm = normalized_embeddings.pow(2).sum(dim=-1).mean(dim=1)
        squared_mean_norm = normalized_embeddings.mean(dim=1).pow(2).sum(dim=-1)
        mean_pairwise_squared_distance = (
            2.0 * num_instances / (num_instances - 1.0)
            * (mean_squared_norm - squared_mean_norm)
        )
        return -mean_pairwise_squared_distance.mean()

    def _traditional_multichannel_forward(self, g, h):
        """传统的多通道并行前向传播 - 简化版"""

        # 🔧 添加device定义
        device = next(self.parameters()).device

        # ========== 多通道特征提取 ==========
        channel_outputs = []

        # 原始通道
        if 'original' in self.channels:
            try:
                original_h = self._process_original_channel(g, h)
                channel_outputs.append(original_h)
            except Exception as e:
                channel_outputs.append(h)

        # 核心通道
        if 'core' in self.channels:
            try:
                core_h = self._process_core_channel(g, h)
                channel_outputs.append(core_h)
            except Exception as e:
                channel_outputs.append(h)

       # Transformer通道
        if 'transformer' in self.channels:
            try:
                transformer_h = self._process_transformer_channel(g, h)
                channel_outputs.append(transformer_h)
            except Exception as e:
                channel_outputs.append(h)
        if 'hdgcn' in self.channels:
            try:
                print("🔄 处理hdgcn通道...")

                # 准备输入（转换为统一张量格式）
                if isinstance(h, dict):
                    # 如果是字典格式，合并所有节点类型
                    combined_features = self._combine_node_features(h)
                else:
                    combined_features = h

                # 调用HDGCN
                hdgcn_result = self.channels['hdgcn'](g, combined_features)
                channel_outputs.append(hdgcn_result)

                print("✅ hdgcn通道处理完成")

            except Exception as e:
                print(f"⚠️ HDGCN通道处理失败: {e}")
                channel_outputs.append(h)

        # 确保至少有一个通道输出
        if not channel_outputs:
            channel_outputs = [h]

        # 保存通道输出用于对比学习
        self._last_channel_outputs = channel_outputs

        # ========== 简化融合 ==========
        if len(channel_outputs) == 1:
            fused_h = channel_outputs[0]
            diversity_loss = torch.tensor(0.0, device=device)
            fusion_quality = torch.tensor(1.0, device=device)
        else:
            # 使用简化融合
            fused_h = self._simple_fusion(channel_outputs)
            diversity_loss = torch.tensor(0.0, device=device)
            fusion_quality = torch.tensor(1.0, device=device)

        return fused_h, diversity_loss, fusion_quality

    def forward(self, g, features, mp_ins, subgraph=None):
        """完整的前向传播方法 - 简化优化版"""
        device = next(self.parameters()).device

        if not hasattr(self, 'bio_scores'):
            self.bio_scores = []

        # 确保输入在正确设备上
        if g is not None:
            g = g.to(device)
            for ntype in g.ntypes:
                for key in g.nodes[ntype].data:
                    g.nodes[ntype].data[key] = g.nodes[ntype].data[key].to(device)

        graph_features = {k: v.to(device) for k, v in features.items()}
        mp_ins = mp_ins.to(device).long()

        try:
            # ========== 1. 特征投影 ==========
            h = self.feature_projection(graph_features)

            # 简化的梯度确保
            for ntype, feat in h.items():
                h[ntype] = self._ensure_gradient_simple(feat)

            # ========== 2. 架构路由选择 ==========
            use_sequential_parallel = getattr(self.args, 'use_sequential_parallel', False)

            # 自动检测三通道配置
            if (self.use_transformer and self.use_original_channel and
                    (self.use_core_channel or self.use_HGCN) and
                    not getattr(self.args, 'use_supplement_channel', False)):
                use_sequential_parallel = True

            if use_sequential_parallel:
                fused_h = self._sequential_parallel_forward(g, h)
                diversity_loss = torch.tensor(0.0, device=device)
                fusion_quality = torch.tensor(1.0, device=device)
            else:
                fused_h, diversity_loss, fusion_quality = self._traditional_multichannel_forward(g, h)
  # 🔥 新增：检查和记录生物约束信息
            if hasattr(self, 'channels') and 'transformer' in self.channels:
                try:
                    # 获取transformer的最后一层输出
                    transformer = self.channels['transformer']['transformer']
                    if hasattr(transformer, '_last_bio_score'):
                        bio_score = getattr(transformer, '_last_bio_score', None)
                        if bio_score is not None:
                            # 记录生物合理性评分
                            if not hasattr(self, 'bio_scores'):
                                self.bio_scores = []
                            self.bio_scores.append(bio_score.detach().item())
                            # print(f"🧬 记录生物合理性评分: {bio_score.item():.4f}")
                except Exception as e:
                    print(f"⚠️ 生物约束记录失败: {e}")
            # ========== 3. 后续处理 ==========


            # 验证输出格式
            if not isinstance(fused_h, dict):
                fused_h = h

            # 验证字典中的值都是tensor
            for ntype, feat in fused_h.items():
                if not isinstance(feat, torch.Tensor):
                    fused_h[ntype] = h.get(ntype, torch.zeros(100, self.hidden_feats, device=device))

            # 简化的梯度确保
            for ntype, feat in fused_h.items():
                if isinstance(feat, torch.Tensor):
                    fused_h[ntype] = self._ensure_gradient_simple(feat)

            # 元路径聚合
            try:
                ins_emb = self.meta_path_aggregator(fused_h, mp_ins)
                ins_emb = self._safe_tensor_operation(ins_emb)
                ins_emb = self._ensure_gradient_simple(ins_emb)

                # 检查embedding是否有效
                if ins_emb is None or ins_emb.numel() == 0:
                    batch_size, num_instances = mp_ins.shape[0], mp_ins.shape[1]
                    ins_emb = torch.randn(batch_size, num_instances, self.hidden_feats,
                                          device=device, requires_grad=True) * 0.01

            except Exception as e:
                batch_size, num_instances = mp_ins.shape[0], mp_ins.shape[1]
                ins_emb = torch.randn(batch_size, num_instances, self.hidden_feats,
                                      device=device, requires_grad=True) * 0.01

            # Eq. (25): path-instance diversity regularization.  It is kept
            # behind an explicit flag so the historical configuration remains
            # reproducible and only the dedicated sensitivity run enables it.
            if getattr(self.args, 'use_path_diversity_loss', False):
                diversity_loss = self._path_instance_diversity_loss(ins_emb)

            # 自适应池化增强（如果启用）
            if hasattr(self, 'adaptive_pooling') and self.adaptive_pooling is not None:
                try:
                    pooling_ratio = getattr(self, 'adaptive_pooling_ratio', 0.3)
                    original_shape = ins_emb.shape

                    if ins_emb.dim() == 3:
                        ins_emb_pooled = self.adaptive_pooling(ins_emb)
                        enhanced_ins_emb = ins_emb + pooling_ratio * ins_emb_pooled
                        ins_emb = enhanced_ins_emb

                except Exception as e:
                    pass  # 自适应池化失败时跳过

            # MIL处理
            if self.mil:
                bag_emb, attn = self.mil_net(ins_emb)
                bag_emb = self._safe_tensor_operation(bag_emb)
            else:
                bag_emb = ins_emb.mean(dim=1)
                attn = None



            # 最终预测
            pred = self.predictor(bag_emb)
            pred = self._safe_tensor_operation(pred)
            pred = torch.clamp(pred, min=-10, max=10)




            # 返回结果
            results = {
                'prediction': pred,
                'attention': attn,
                'bag_embedding': bag_emb,
                'instance_embedding': ins_emb,
                'diversity_loss': diversity_loss,
                'fusion_quality': fusion_quality
            }

            return results

        except Exception as e:
            # 返回安全的默认值
            batch_size = mp_ins.shape[0]
            safe_pred = torch.randn(batch_size, 1, device=device, requires_grad=True) * 0.01

            safe_results = {
                'prediction': safe_pred,
                'attention': torch.ones(batch_size, mp_ins.shape[1], 1, device=device) / mp_ins.shape[1],
                'bag_embedding': torch.randn(batch_size, self.hidden_feats, device=device, requires_grad=True) * 0.01,
                'instance_embedding': torch.randn(batch_size, mp_ins.shape[1], self.hidden_feats, device=device,
                                                  requires_grad=True) * 0.01,
                'diversity_loss': torch.tensor(0.0, device=device),
                'fusion_quality': torch.tensor(1.0, device=device)
            }
            return safe_results

    def _combine_node_features(self, node_features_dict):
        """将节点特征字典转换为统一张量（新增辅助方法）"""

        if isinstance(node_features_dict, dict):
            # 按节点类型顺序拼接
            feature_list = []
            for ntype in ['miRNA', 'disease', 'lncRNA']:
                if ntype in node_features_dict:
                    feature_list.append(node_features_dict[ntype])

            if feature_list:
                combined = torch.cat(feature_list, dim=0)
                return combined
            else:
                return torch.zeros(1, self.hidden_feats, device=self.device)
        else:
            return node_features_dict

# ========== 损失函数定义 ==========
class CompleteLoss(nn.Module):
    """完整的损失函数，包含主任务损失和辅助损失"""

    def __init__(self, loss_type='bce',  pos_weight=None):
        super(CompleteLoss, self).__init__()


        # 主任务损失
        if loss_type == 'focal':
            from utils import FocalLoss
            self.main_loss = FocalLoss(alpha=0.25, gamma=2.0)
        elif loss_type == 'balanced_bce':
            from utils import BalancedBCELoss
            self.main_loss = BalancedBCELoss()
        elif loss_type == 'adaptive_focal':
            from utils import AdaptiveFocalLoss
            self.main_loss = AdaptiveFocalLoss(gamma=2.0)
        else:  # 'bce'
            if pos_weight is not None:
                self.main_loss = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
            else:
                self.main_loss = nn.BCEWithLogitsLoss()


    def forward(self, results, targets):
        """计算总损失"""
        device = targets.device

        # 主预测损失
        main_pred = results['prediction']
        if main_pred.dim() > 1:
            main_pred = main_pred.squeeze(1)

        loss_main = self.main_loss(main_pred, targets)
        total_loss = loss_main

        loss_dict = {'main_loss': loss_main.item()}




        loss_dict['total_loss'] = total_loss.item()

        return total_loss, loss_dict


class EnhancedLossWrapper(nn.Module):
    """增强的损失函数包装器，支持diversity_loss"""

    def __init__(self, base_loss_fn, diversity_weight=0.1):
        super().__init__()
        self.base_loss_fn = base_loss_fn
        self.diversity_weight = diversity_weight

    def forward(self, results, targets):
        # 计算主损失
        main_loss, loss_dict = self.base_loss_fn(results, targets)

        # 添加多样性损失
        diversity_loss = results.get('diversity_loss', torch.tensor(0.0))
        if isinstance(diversity_loss, torch.Tensor) and diversity_loss > 0:
            total_loss = main_loss + self.diversity_weight * diversity_loss
            loss_dict['diversity_loss'] = diversity_loss.item()
            loss_dict['total_loss'] = total_loss.item()
        else:
            total_loss = main_loss
            loss_dict['diversity_loss'] = 0.0

        return total_loss, loss_dict


# ========== 模型工厂函数 ==========
def create_complete_model(g, args, device = 'cuda:0'):
    """创建完整模型的工厂函数"""

    # 动态获取图信息
    etypes = g.canonical_etypes
    in_feats = {}
    for ntype in g.ntypes:
        if 'h' in g.nodes[ntype].data:
            feat_tensor = g.nodes[ntype].data['h']
            in_feats[ntype] = feat_tensor.shape[1]
        else:
            in_feats[ntype] = 128

    # 创建模型
    model = CompleteMiRNADiseaseModel(etypes, in_feats=in_feats,
                                      hidden_feats=args.hidden_feats,
                                      num_emb_layers=args.num_layer,
                                      agg_type=args.aggregate_type,
                                      k=args.topk,
                                      dropout=args.dropout,
                                      bn=getattr(args, 'use_bn', True),
                                      skip=args.skip,
                                      mil=args.mil,
                                      use_core_channel=args.use_core_channel,
                                      use_original_channel=args.use_original_channel,
                                      use_transformer=args.use_transformer,
                                      use_metapath_augmentation_lnc=args.use_metapath_augmentation_lnc,
                                      use_HGCN=args.use_HGCN,
                                      args=args,  # 🔥 确保args正确传递
                                      device=device
                                      ).to(device)

    return model


def create_complete_loss(args, train_labels=None):
    """创建完整损失函数的工厂函数"""

    # 计算正样本权重
    pos_weight = None
    if train_labels is not None:
        pos_count = (train_labels == 1).sum().float()
        neg_count = (train_labels == 0).sum().float()
        if pos_count > 0:
            pos_weight = neg_count / pos_count
            pos_weight = torch.clamp(pos_weight, 0.1, 10.0)

    loss_fn = CompleteLoss(
        loss_type=args.loss_type,
        pos_weight=pos_weight
    )

    return loss_fn


def create_enhanced_complete_loss(args, train_labels=None):
    """创建增强版完整损失函数"""

    # 使用原有的损失函数创建逻辑
    base_loss_fn = create_complete_loss(args, train_labels)

    # 包装为增强版本，支持diversity_loss
    enhanced_loss_fn = EnhancedLossWrapper(
        base_loss_fn,
        diversity_weight=getattr(args, 'diversity_loss_weight', 0.1)
    )

    return enhanced_loss_fn


# ========== 兼容性别名 ==========
Model = CompleteMiRNADiseaseModel  # 保持与原代码的兼容性
