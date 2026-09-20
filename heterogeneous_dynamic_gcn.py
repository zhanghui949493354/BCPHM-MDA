"""
异构动态图卷积网络 - 简化版本，易于集成到现有代码
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import dgl
import math
from typing import Dict, List, Optional

class SimplifiedHDGCN(nn.Module):
    """
    简化的异构动态图卷积 - 专门为现有代码集成设计
    """

    def __init__(self,
                 in_feats: int,
                 hidden_feats: int,
                 num_layers: int = 2,
                 num_dynamic_steps: int = 3,
                 dropout: float = 0.2):
        super().__init__()

        self.in_feats = in_feats
        self.hidden_feats = hidden_feats
        self.num_layers = num_layers
        self.num_dynamic_steps = num_dynamic_steps
        self.dropout = dropout

        # 初始化组件
        self._init_components()

    def _init_components(self):
        """初始化核心组件"""

        # 1. 输入投影
        self.input_projection = nn.Linear(self.in_feats, self.hidden_feats)

        # 2. 动态权重学习器
        self.dynamic_learner = nn.Sequential(
            nn.Linear(self.hidden_feats, self.hidden_feats // 2),
            nn.ReLU(),
            nn.Dropout(self.dropout),
            nn.Linear(self.hidden_feats // 2, 1),
            nn.Sigmoid()
        )

        # 3. 消息传递层
        self.message_layers = nn.ModuleList([
            nn.Sequential(
                nn.Linear(self.hidden_feats, self.hidden_feats),
                nn.ReLU(),
                nn.Dropout(self.dropout),
                nn.LayerNorm(self.hidden_feats)
            ) for _ in range(self.num_layers)
        ])

        # 4. 时序建模
        self.temporal_encoder = nn.LSTM(
            self.hidden_feats, self.hidden_feats,
            num_layers=1, batch_first=True, dropout=self.dropout
        )

        # 5. 最终投影
        self.output_projection = nn.Sequential(
            nn.Linear(self.hidden_feats * 2, self.hidden_feats),
            nn.ReLU(),
            nn.Dropout(self.dropout),
            nn.Linear(self.hidden_feats, self.hidden_feats)
        )

    def forward(self, g, x):
        """
        前向传播 - 兼容现有代码接口

        Args:
            g: DGL图（兼容现有接口）
            x: 输入特征张量 [num_nodes, in_feats]

        Returns:
            output: 输出特征张量 [num_nodes, hidden_feats]
        """

        batch_size = x.size(0)

        # 步骤1: 输入投影
        projected = self.input_projection(x)

        # 步骤2: 多步动态演化
        dynamic_states = [projected]

        for step in range(self.num_dynamic_steps):
            current_state = dynamic_states[-1]

            # 学习动态权重
            dynamic_weights = self.dynamic_learner(current_state)

            # 消息传递
            updated_state = current_state
            for layer in self.message_layers:
                updated_state = layer(updated_state)

            # 应用动态权重
            weighted_state = updated_state * dynamic_weights

            dynamic_states.append(weighted_state)

        # 步骤3: 时序建模
        if len(dynamic_states) > 1:
            # 堆叠时序状态
            temporal_input = torch.stack(dynamic_states, dim=1)  # [batch, steps, hidden]

            # LSTM时序建模
            lstm_out, _ = self.temporal_encoder(temporal_input)
            temporal_output = lstm_out[:, -1, :]  # 取最后时间步
        else:
            temporal_output = dynamic_states[0]

        # 步骤4: 最终融合
        initial_features = projected
        combined = torch.cat([initial_features, temporal_output], dim=-1)
        output = self.output_projection(combined)

        return output


def create_hdgcn_channel(in_feats, hidden_feats, args):
    """
    工厂函数 - 创建HDGCN通道，兼容现有代码结构
    """

    return SimplifiedHDGCN(
        in_feats=in_feats,
        hidden_feats=hidden_feats,
        num_layers=getattr(args, 'num_layer', 2),
        num_dynamic_steps=getattr(args, 'dynamic_steps', 3),
        dropout=getattr(args, 'dropout', 0.2)
    )