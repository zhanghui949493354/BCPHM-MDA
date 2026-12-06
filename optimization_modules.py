#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
optimization_modules.py - 统一优化模块库

整合了所有优化相关的类和函数：
- AdaptiveChannelFusion：自适应通道融合
- EnhancedSamplingModule：增强采样策略
- OptimizedHierarchicalAttention：GLU层次化注意力
- OptimizedMultiScaleFusion：多尺度融合
- apply_optimized_enhancements_to_model：模型增强器

"""

import torch
import torch.nn as nn
import torch.nn.functional as F

class AdaptiveChannelFusion(nn.Module):
    """自适应通道融合模块"""

    def __init__(self, hidden_dim, num_channels=3, dropout=0.13):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_channels = num_channels

        # 通道质量评估器
        self.quality_predictors = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim // 4),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim // 4, 1),
                nn.Sigmoid()
            ) for _ in range(num_channels)
        ])

        # 自适应权重生成器
        self.weight_generator = nn.Sequential(
            nn.Linear(hidden_dim * num_channels, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_channels),
            nn.Softmax(dim=-1)
        )

        # 通道间交互建模
        self.channel_interaction = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=min(4, hidden_dim // 16),
            dropout=dropout,
            batch_first=True
        )

        # 增强融合层
        self.enhanced_fusion = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        )

        # 最终投影层
        self.final_proj = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim)
        )

    def forward(self, channel_features):
        if len(channel_features) == 1:
            return self.final_proj(channel_features[0]), torch.tensor(1.0)

        # 评估通道质量
        channel_qualities = []
        for i, channel_feat in enumerate(channel_features):
            quality = self.quality_predictors[i](channel_feat)
            channel_qualities.append(quality)

        # 生成自适应权重
        concatenated = torch.cat(channel_features, dim=-1)
        adaptive_weights = self.weight_generator(concatenated)

        # 质量加权
        quality_weights = torch.stack(channel_qualities, dim=-1).squeeze(-2)
        combined_weights = adaptive_weights * quality_weights
        combined_weights = F.softmax(combined_weights, dim=-1)

        # 通道间交互建模
        channel_stack = torch.stack(channel_features, dim=1)
        interacted, attn_weights = self.channel_interaction(
            channel_stack, channel_stack, channel_stack
        )

        # 加权融合
        weighted_features = interacted * combined_weights.unsqueeze(-1)
        fused = weighted_features.sum(dim=1)

        # 增强处理
        enhanced = self.enhanced_fusion(fused)
        final_output = self.final_proj(enhanced)

        fusion_quality = torch.stack(channel_qualities).mean()
        return final_output, fusion_quality

class EnhancedSamplingModule(nn.Module):
    """增强采样策略模块"""

    def __init__(self, hidden_dim, sampling_type='enhanced',args=None):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.sampling_type = sampling_type

        # 从args读取参数
        if args is not None:
            self.complexity_threshold = getattr(args, 'complexity_threshold', 0.66)
            self.hard_mining_ratio = getattr(args, 'hard_mining_ratio', 0.365)
            print(f"🔧 从args读取参数成功!")
            print(f"   📊 hard_mining_ratio: {self.hard_mining_ratio}")
            print(f"   🎯 complexity_threshold: {self.complexity_threshold}")
        else:
            self.complexity_threshold = 0.66
            self.hard_mining_ratio = 0.365
            print(f"⚠️ args为None，使用默认参数!")
            print(f"   📊 hard_mining_ratio: {self.hard_mining_ratio}")
            print(f"   🎯 complexity_threshold: {self.complexity_threshold}")

        if sampling_type == 'enhanced':
            # 可学习的采样权重预测器
            self.sampling_predictor = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim // 2),
                nn.ReLU(),
                nn.Dropout(0.1),
                nn.Linear(hidden_dim // 2, 1),
                nn.Sigmoid()
            )

            # 动态难度评估器
            self.difficulty_estimator = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim // 4),
                nn.ReLU(),
                nn.Dropout(0.1),
                nn.Linear(hidden_dim // 4, 1),
                nn.Sigmoid()
            )

    def forward(self, embeddings, targets=None):
        if self.sampling_type == 'original':
            batch_size = embeddings.size(0)
            return torch.ones(batch_size, device=embeddings.device), None, None

        # 预测采样权重
        sampling_weights = self.sampling_predictor(embeddings).squeeze(-1)
        difficulty_scores = self.difficulty_estimator(embeddings).squeeze(-1)

        enhanced_info = {
            'sampling_weights': sampling_weights,
            'difficulty_scores': difficulty_scores,
        }

        # 训练时的动态调整
        if self.training and targets is not None:
            uncertainty = torch.abs(difficulty_scores - targets.float())
            threshold = self.complexity_threshold
            ratio = self.hard_mining_ratio

            hard_samples = uncertainty > threshold
            enhanced_weights = sampling_weights.clone()
            enhanced_weights[hard_samples] *= (1 + ratio)

            enhanced_info['enhanced_weights'] = enhanced_weights
            enhanced_info['hard_samples'] = hard_samples
            enhanced_info['uncertainty'] = uncertainty

        return sampling_weights, difficulty_scores, enhanced_info

class OptimizedHierarchicalAttention(nn.Module):
    """优化的层次化注意力模块"""

    def __init__(self, hidden_feats, num_heads=6, num_layers=2, glu_dropout=0.145, residual_weight=0.26):
        super().__init__()
        self.hidden_feats = hidden_feats
        self.num_heads = num_heads
        self.num_layers = num_layers
        self.residual_weight = residual_weight

        # 验证维度兼容性
        if hidden_feats % num_heads != 0:
            raise ValueError(f"hidden_feats ({hidden_feats}) 必须能被 num_heads ({num_heads}) 整除！")

        # GLU投影层
        self.glu_projections = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hidden_feats, hidden_feats * 2),
                nn.GLU(dim=-1),
                nn.Dropout(glu_dropout),
                nn.Linear(hidden_feats, hidden_feats),
                nn.LayerNorm(hidden_feats),
                nn.Dropout(glu_dropout * 0.8)
            ) for _ in range(num_layers)
        ])

        # 多头注意力层
        self.attention_layers = nn.ModuleList([
            nn.MultiheadAttention(
                embed_dim=hidden_feats,
                num_heads=num_heads,
                dropout=glu_dropout,
                batch_first=True
            ) for _ in range(num_layers)
        ])

        # 跨层融合注意力
        cross_heads = min(max(1, hidden_feats // 64), num_heads)
        if hidden_feats % cross_heads != 0:
            cross_heads = 1

        self.cross_layer_attention = nn.MultiheadAttention(
            embed_dim=hidden_feats,
            num_heads=cross_heads,
            dropout=glu_dropout * 0.8,
            batch_first=True
        )

        # 最终整合层
        self.final_integration = nn.Sequential(
            nn.Linear(hidden_feats, hidden_feats * 2),
            nn.LayerNorm(hidden_feats * 2),
            nn.GELU(),
            nn.Dropout(glu_dropout),
            nn.Linear(hidden_feats * 2, hidden_feats),
            nn.LayerNorm(hidden_feats),
            nn.Dropout(glu_dropout * 0.8)
        )

    def forward(self, features):
        """GLU层次化注意力前向传播"""
        try:
            layer_outputs = []
            x = features

            # 多层GLU + 多头注意力处理
            for i, (glu_proj, attention) in enumerate(zip(self.glu_projections, self.attention_layers)):
                # GLU特征变换
                glu_features = glu_proj(x)

                # 多头注意力
                attn_input = glu_features.unsqueeze(1)
                attn_output, _ = attention(attn_input, attn_input, attn_input)
                attn_output = attn_output.squeeze(1)

                # 残差连接
                x = glu_features + self.residual_weight * attn_output
                layer_outputs.append(x.clone())

            # 跨层融合
            if len(layer_outputs) >= 2:
                min_batch_size = min(layer.size(0) for layer in layer_outputs)
                layer_stack = []

                for layer in layer_outputs:
                    layer_stack.append(layer[:min_batch_size])

                # 跨层注意力
                stacked_features = torch.stack(layer_stack, dim=1)
                attended_features, _ = self.cross_layer_attention(
                    stacked_features, stacked_features, stacked_features
                )
                final_features = attended_features.mean(dim=1)
            else:
                final_features = layer_outputs[0]

            # 最终整合
            integrated = self.final_integration(final_features)

            # 全局残差连接
            final_output = features + 0.2 * integrated

            return final_output

        except Exception as e:
            print(f"GLU注意力失败: {e}")
            return features

class OptimizedMultiScaleFusion(nn.Module):
    """优化的多尺度融合模块"""

    def __init__(self, hidden_feats, fusion_dropout=0.13):
        super().__init__()
        self.hidden_feats = hidden_feats

        # 局部特征提取器
        self.local_extractor = nn.Sequential(
            nn.Linear(hidden_feats, hidden_feats // 2),
            nn.LayerNorm(hidden_feats // 2),
            nn.GELU(),
            nn.Dropout(fusion_dropout),
            nn.Linear(hidden_feats // 2, hidden_feats // 4)
        )

        # 全局特征提取器
        self.global_extractor = nn.Sequential(
            nn.Linear(hidden_feats, hidden_feats * 2),
            nn.LayerNorm(hidden_feats * 2),
            nn.GELU(),
            nn.Dropout(fusion_dropout),
            nn.Linear(hidden_feats * 2, hidden_feats // 4)
        )

        # 尺度注意力
        self.scale_attention = nn.Sequential(
            nn.Linear(hidden_feats, hidden_feats // 2),
            nn.LayerNorm(hidden_feats // 2),
            nn.GELU(),
            nn.Dropout(fusion_dropout * 0.8),
            nn.Linear(hidden_feats // 2, hidden_feats // 4),
            nn.GELU(),
            nn.Linear(hidden_feats // 4, 2),
            nn.Softmax(dim=-1)
        )

        # 特征重构器
        self.feature_reconstructor = nn.Sequential(
            nn.Linear(hidden_feats // 2, hidden_feats),
            nn.LayerNorm(hidden_feats),
            nn.GELU(),
            nn.Dropout(fusion_dropout),
            nn.Linear(hidden_feats, hidden_feats),
            nn.LayerNorm(hidden_feats)
        )

    def forward(self, features):
        """多尺度融合前向传播"""
        try:
            # 提取局部和全局特征
            local_feat = self.local_extractor(features)
            global_feat = self.global_extractor(features)

            # 计算尺度权重
            scale_weights = self.scale_attention(features)
            local_weight = scale_weights[:, 0:1]
            global_weight = scale_weights[:, 1:2]

            # 加权融合
            fused_feat = torch.cat([local_weight * local_feat, global_weight * global_feat], dim=-1)
            reconstructed = self.feature_reconstructor(fused_feat)

            # 残差连接
            output = features + 0.2 * reconstructed

            return output

        except Exception as e:
            print(f"多尺度融合失败: {e}")
            return features
