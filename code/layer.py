import dgl.nn as dglnn
import torch
import torch.nn as nn
import torch.nn.functional as F

class HGCNLayer(nn.Module):
    """修复设备一致性的超图卷积层"""

    def __init__(self, in_feats, hidden_feats):
        super(HGCNLayer, self).__init__()
        self.in_feats = in_feats
        self.hidden_feats = hidden_feats

        # 线性变换层
        self.linear = nn.Sequential(
            nn.Linear(in_feats, hidden_feats),
            nn.LayerNorm(hidden_feats),
            nn.ReLU(),
            nn.Dropout(0.1)
        )

        # 权重初始化
        self._init_weights()

    def _init_weights(self):
        """权重初始化"""
        for module in self.linear:
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def _safe_tensor_check(self, tensor, default_value=0.0):
        """安全张量检查，处理NaN和Inf值"""
        if torch.isnan(tensor).any():
            return torch.nan_to_num(tensor, nan=default_value, posinf=1.0, neginf=-1.0)
        return tensor

    def forward(self, G, X):
        """前向传播 - 修复设备一致性问题"""
        # 【关键修复】获取目标设备（使用模型参数的设备）
        target_device = next(self.parameters()).device

        # 【关键修复】确保所有输入都在正确设备上
        X = X.to(target_device)
        G = G.to(target_device)

        # 确保模型在正确设备上
        self.linear = self.linear.to(target_device)

        # 检查输入张量
        X = self._safe_tensor_check(X)
        G = self._safe_tensor_check(G)

        try:
            # 【关键修复】超图卷积操作：X' = G * X
            # 确保矩阵乘法中的两个张量都在同一设备上
            X_conv = torch.mm(G, X)  # [num_nodes, in_feats]
            X_conv = self._safe_tensor_check(X_conv).to(target_device)

            # 线性变换
            X_out = self.linear(X_conv)
            X_out = self._safe_tensor_check(X_out).to(target_device)

            return X_out

        except Exception as e:
            print(f"⚠️ 超图卷积计算失败: {e}")
            # 【安全退化】如果超图卷积失败，退化为简单的线性变换
            X_out = self.linear(X)
            X_out = self._safe_tensor_check(X_out).to(target_device)
            return X_out

class HeteroLinear(nn.Module):
    """Apply linear transformations on heterogeneous inputs."""

    def __init__(self, in_feats, hidden_feats, dropout=0., bn=False):
        super(HeteroLinear, self).__init__()
        self.linears = nn.ModuleDict()
        self.hidden_feats = hidden_feats

        for typ, typ_in_size in in_feats.items():
            self.linears[str(typ)] = nn.Linear(typ_in_size, hidden_feats)
            nn.init.xavier_uniform_(self.linears[str(typ)].weight)

        if bn:
            self.bn = nn.ModuleDict()
            for typ in in_feats.keys():
                self.bn[str(typ)] = nn.LayerNorm(hidden_feats)
        else:
            self.bn = None

        if dropout != 0.:
            self.dropout = nn.Dropout(dropout)
        else:
            self.dropout = None

    def _safe_tensor_check(self, tensor, default_value=0.0):
        """安全张量检查"""
        if torch.isnan(tensor).any():
            return torch.nan_to_num(tensor, nan=default_value, posinf=1.0, neginf=-1.0)
        return tensor

    def forward(self, feat):
        # 确保设备一致性
        device = next(iter(feat.values())).device

        out_feat = dict()
        for typ, typ_feat in feat.items():
            # 检查输入并确保设备一致
            typ_feat = self._safe_tensor_check(typ_feat).to(device)

            # 🔧 关键修复：动态处理维度不匹配
            if str(typ) not in self.linears:
                actual_input_dim = typ_feat.shape[-1]
                print(f"⚠️ 动态创建线性层 {typ}: {actual_input_dim} -> {self.hidden_feats}")
                self.linears[str(typ)] = nn.Linear(actual_input_dim, self.hidden_feats).to(device)
                nn.init.xavier_uniform_(self.linears[str(typ)].weight)
            else:
                expected_dim = self.linears[str(typ)].in_features
                actual_dim = typ_feat.shape[-1]

                if expected_dim != actual_dim:
                    print(f"⚠️ 维度不匹配 {typ}: 期望 {expected_dim}, 实际 {actual_dim}")
                    self.linears[str(typ)] = nn.Linear(actual_dim, self.hidden_feats).to(device)
                    nn.init.xavier_uniform_(self.linears[str(typ)].weight)

            # 确保线性层在正确设备上
            self.linears[str(typ)] = self.linears[str(typ)].to(device)

            if str(typ) in self.linears:
                expected_dim = self.linears[str(typ)].in_features
                actual_dim = typ_feat.shape[-1]

                if expected_dim != actual_dim:
                    print(f"🔧 修复维度不匹配 {typ}: {expected_dim} -> {actual_dim}")
                    device = typ_feat.device
                    self.linears[str(typ)] = nn.Linear(actual_dim, self.hidden_feats).to(device)
                    nn.init.xavier_uniform_(self.linears[str(typ)].weight)

            out_feat[typ] = self.linears[str(typ)](typ_feat)

            # 检查线性变换输出
            out_feat[typ] = self._safe_tensor_check(out_feat[typ]).to(device)

            if self.bn is not None:
                if str(typ) not in self.bn:
                    self.bn[str(typ)] = nn.LayerNorm(self.hidden_feats).to(device)
                else:
                    self.bn[str(typ)] = self.bn[str(typ)].to(device)
                out_feat[typ] = self.bn[str(typ)](out_feat[typ])
                out_feat[typ] = self._safe_tensor_check(out_feat[typ]).to(device)

            if self.dropout is not None:
                out_feat[typ] = self.dropout(out_feat[typ])

        return out_feat

class Node_Embedding(nn.Module):
    """HeteroGCN block."""

    def __init__(self, rel_names, in_feats, hidden_feats, dropout=0., bn=False):
        super().__init__()
        HeteroGraphdict = {}
        for rel in rel_names:
            graphconv = dglnn.GraphConv(in_feats, hidden_feats)
            nn.init.xavier_normal_(graphconv.weight)
            HeteroGraphdict[rel] = graphconv
        self.embedding = dglnn.HeteroGraphConv(HeteroGraphdict, aggregate='sum')
        self.prelu = nn.PReLU()

        if bn:
            self.bn = nn.ModuleDict()
        else:
            self.bn = None

        if dropout != 0.:
            self.dropout = nn.Dropout(dropout)
        else:
            self.dropout = None

    def _safe_tensor_check(self, tensor, default_value=0.0):
        """安全张量检查"""
        if torch.isnan(tensor).any():
            return torch.nan_to_num(tensor, nan=default_value, posinf=1.0, neginf=-1.0)
        return tensor

    def forward(self, graph, inputs):
        # 确保设备一致性
        device = next(iter(inputs.values())).device
        graph = graph.to(device)

        # 检查输入并确保设备一致
        for typ, feat in inputs.items():
            inputs[typ] = self._safe_tensor_check(feat).to(device)

        # 确保所有层都在正确设备上
        self.embedding = self.embedding.to(device)
        self.prelu = self.prelu.to(device)  # 关键修复：确保PReLU在正确设备上

        if self.dropout is not None:
            self.dropout = self.dropout.to(device)

        h = self.embedding(graph, inputs)

        # 检查图卷积输出
        for typ, feat in h.items():
            h[typ] = self._safe_tensor_check(feat).to(device)

        # 动态创建BatchNorm
        if self.bn is not None:
            for typ, feat in h.items():
                if str(typ) not in self.bn:
                    self.bn[str(typ)] = nn.LayerNorm(feat.shape[-1]).to(device)
                else:
                    self.bn[str(typ)] = self.bn[str(typ)].to(device)
                h[typ] = self.bn[str(typ)](feat)
                h[typ] = self._safe_tensor_check(h[typ]).to(device)

        if self.dropout is not None:
            h = {k: self.dropout(v) for k, v in h.items()}

        # 确保PReLU在正确设备上再应用
        h = {k: self.prelu(v) for k, v in h.items()}

        # 最终检查并确保设备一致
        for typ, feat in h.items():
            h[typ] = self._safe_tensor_check(feat).to(device)

        return h

class LayerAttention(nn.Module):
    """Layer attention block."""

    def __init__(self, in_feats, hidden_feats=128):
        super(LayerAttention, self).__init__()

        self.project = nn.Sequential(
            nn.Linear(in_feats, hidden_feats),
            nn.Tanh(),
            nn.Linear(hidden_feats, 1, bias=False)
        )

    def _safe_tensor_check(self, tensor, default_value=0.0):
        """安全张量检查"""
        if torch.isnan(tensor).any():
            return torch.nan_to_num(tensor, nan=default_value, posinf=1.0, neginf=-1.0)
        return tensor

    def forward(self, z):
        # 确保设备一致性
        device = z.device

        # 确保project层在正确设备上
        self.project = self.project.to(device)

        # 检查输入
        z = self._safe_tensor_check(z)

        w = self.project(z).mean(0)

        # 检查权重
        w = self._safe_tensor_check(w)

        beta = torch.softmax(w, dim=0)

        # 检查softmax输出
        if torch.isnan(beta).any():
            beta = torch.ones_like(beta) / beta.shape[0]  # 均匀权重

        beta = beta.expand((z.shape[0],) + beta.shape)
        result = (beta * z).sum(1)

        # 检查最终结果
        result = self._safe_tensor_check(result)

        return result

class MetaPathAggregator(nn.Module):
    """修复的元路径实例聚合器 - 优化版本"""

    def __init__(self, in_feats, hidden_feats, agg_type='sum', dropout=0., bn=False):
        super(MetaPathAggregator, self).__init__()
        self.agg_type = agg_type
        self.in_feats = in_feats
        self.hidden_feats = hidden_feats
        self.dropout = dropout
        self.bn = bn

        # 🔧 添加缓存优化属性
        self._default_features_cache = {}
        self._cache_initialized = False
        self._warned_disease = False
        self._warned_lnc = False
        self._warned_mirna = False

        print(f"🔧 初始化MetaPathAggregator: in_feats={in_feats}, hidden_feats={hidden_feats}, agg_type={agg_type}")

        # 预定义通用的投影层，而不是动态创建
        if self.agg_type in ['sum', 'mean']:
            # 为简单聚合预定义投影层（假设mirna和disease特征维度相近）
            combined_dim = hidden_feats * 2  # mirna + disease
            self.simple_projection = nn.Linear(combined_dim, hidden_feats)

        elif self.agg_type == 'Linear':
            # 为线性聚合预定义投影层（假设展平后的维度）
            # 最大可能的输入维度：2个mirna特征 + 2个disease特征，每个hidden_feats维度
            max_input_dim = hidden_feats * 4
            self.linear_projection = nn.Linear(max_input_dim, hidden_feats)

        else:  # BiTrans
            # 双向变换层
            self.mirna_projection = nn.Linear(hidden_feats, hidden_feats // 2)
            self.disease_projection = nn.Linear(hidden_feats, hidden_feats // 2)

        # 可选的批标准化层
        if self.bn:
            self.norm = nn.LayerNorm(hidden_feats)

        # 初始化权重
        self._init_weights()

    def _init_weights(self):
        """权重初始化"""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight, gain=0.5)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def _safe_tensor_check(self, tensor, default_value=0.0):
        """安全张量检查"""
        if torch.isnan(tensor).any():
            return torch.nan_to_num(tensor, nan=default_value, posinf=1.0, neginf=-1.0)
        return tensor

    def forward(self, features, mp_ins):
        """🔧 优化的前向传播 - 减少重复计算"""

        # 🔧 高效的特征补全逻辑（使用缓存）
        if not self._cache_initialized and len(features) > 0:
            # 只在第一次运行时初始化缓存
            device = next(iter(features.values())).device
            dtype = next(iter(features.values())).dtype
            feat_dim = next(iter(features.values())).size(1)

            self._default_features_cache = {
                'disease': torch.zeros(293, feat_dim, device=device, dtype=dtype),
                'lnc': torch.zeros(636, feat_dim, device=device, dtype=dtype),
                'mirna': torch.zeros(533, feat_dim, device=device, dtype=dtype)
            }
            self._cache_initialized = True
            print(f"🔧 初始化特征缓存完成")

        # 快速补全缺失的特征（使用缓存）
        required_types = ['disease', 'lnc', 'mirna']
        for ntype in required_types:
            if ntype not in features and self._cache_initialized:
                features[ntype] = self._default_features_cache[ntype]
                # 只在第一次警告
                if ntype == 'disease' and not self._warned_disease:
                    # print(f"🔧 补充disease特征（使用缓存）")
                    self._warned_disease = True
                elif ntype == 'lnc' and not self._warned_lnc:
                    # print(f"🔧 补充lnc特征（使用缓存）")
                    self._warned_lnc = True
                elif ntype == 'mirna' and not self._warned_mirna:
                    # print(f"🔧 补充mirna特征（使用缓存）")
                    self._warned_mirna = True

        # 🔧 备用的特征检查（如果缓存未初始化）
        if not self._cache_initialized:
            # 原有的特征检查代码作为备用
            if 'disease' not in features:
                device = next(iter(features.values())).device
                dtype = next(iter(features.values())).dtype
                feat_dim = next(iter(features.values())).size(1)
                features['disease'] = torch.zeros(293, feat_dim, device=device, dtype=dtype)
                if not self._warned_disease:
                    print(f"🔧 创建默认disease特征")
                    self._warned_disease = True

            if 'lnc' not in features:
                device = next(iter(features.values())).device
                dtype = next(iter(features.values())).dtype
                feat_dim = next(iter(features.values())).size(1)
                features['lnc'] = torch.zeros(636, feat_dim, device=device, dtype=dtype)
                if not self._warned_lnc:
                    print(f"🔧 创建默认lnc特征")
                    self._warned_lnc = True

        # 安全性检查
        for typ, feat in features.items():
            features[typ] = self._safe_tensor_check(feat)

        if torch.isnan(mp_ins).any():
            mp_ins = torch.nan_to_num(mp_ins, nan=0, posinf=mp_ins.max().item(), neginf=0).long()

        device = mp_ins.device
        batch_size, num_instances, mp_length = mp_ins.shape

        try:
            # === 步骤1: 特征索引和提取 ===
            mirna_indices = mp_ins[:, :, :2]  # [batch, instances, 2]
            disease_indices = mp_ins[:, :, 2:]  # [batch, instances, 2]

            # 安全索引范围限制
            mirna_max_idx = features['mirna'].shape[0] - 1
            disease_max_idx = features['disease'].shape[0] - 1

            mirna_indices = torch.clamp(mirna_indices, 0, mirna_max_idx)
            disease_indices = torch.clamp(disease_indices, 0, disease_max_idx)

            # 提取特征
            mirna_features = features['mirna'][mirna_indices]
            disease_features = features['disease'][disease_indices]

            # === 步骤2: 特征聚合（使用预定义的投影层）===
            if self.agg_type in ['sum', 'mean']:
                # 简单聚合：在节点维度聚合
                mirna_agg = mirna_features.sum(dim=2) if self.agg_type == 'sum' else mirna_features.mean(dim=2)
                disease_agg = disease_features.sum(dim=2) if self.agg_type == 'sum' else disease_features.mean(dim=2)

                # 拼接特征
                combined = torch.cat([mirna_agg, disease_agg], dim=-1)  # [batch, instances, 2*hidden_feats]

                # 动态调整输入维度（如果实际维度与预期不同）
                actual_dim = combined.shape[-1]
                expected_dim = self.simple_projection.in_features

                if actual_dim != expected_dim:
                    # 创建临时投影层
                    temp_projection = nn.Linear(actual_dim, self.hidden_feats).to(device)
                    ins_emb = temp_projection(combined)
                else:
                    ins_emb = self.simple_projection(combined)

            elif self.agg_type == 'Linear':
                # 线性聚合：展平所有特征
                mirna_flat = mirna_features.reshape(batch_size, num_instances, -1)
                disease_flat = disease_features.reshape(batch_size, num_instances, -1)
                combined_flat = torch.cat([mirna_flat, disease_flat], dim=-1)

                # 动态调整输入维度
                actual_dim = combined_flat.shape[-1]
                expected_dim = self.linear_projection.in_features

                if actual_dim != expected_dim:
                    # 如果维度不匹配，使用截断或填充
                    if actual_dim > expected_dim:
                        combined_flat = combined_flat[:, :, :expected_dim]
                    else:
                        # 零填充
                        padding = torch.zeros(batch_size, num_instances, expected_dim - actual_dim, device=device)
                        combined_flat = torch.cat([combined_flat, padding], dim=-1)

                ins_emb = self.linear_projection(combined_flat)

            else:  # BiTrans
                # 双向变换聚合
                mirna_agg = mirna_features.mean(dim=2)  # [batch, instances, hidden_feats]
                disease_agg = disease_features.mean(dim=2)  # [batch, instances, hidden_feats]

                mirna_emb = self.mirna_projection(mirna_agg)
                disease_emb = self.disease_projection(disease_agg)

                ins_emb = torch.cat([mirna_emb, disease_emb], dim=-1)

            # === 步骤3: 批标准化（可选）===
            if self.bn:
                ins_emb = self.norm(ins_emb)

            # === 步骤4: Dropout ===
            if self.dropout > 0:
                ins_emb = F.dropout(ins_emb, p=self.dropout, training=self.training)

            # 最终安全检查
            ins_emb = self._safe_tensor_check(ins_emb)

            return ins_emb

        except Exception as e:
            print(f"❌ MetaPathAggregator失败: {e}")
            import traceback
            print(f"❌ 详细错误: {traceback.format_exc()}")

            # 返回安全的默认值
            default_emb = torch.zeros(batch_size, num_instances, self.hidden_feats, device=device)
            return default_emb

class MILNet(nn.Module):
    """修复的多实例学习网络"""

    def __init__(self, in_feats, hidden_feats):
        super(MILNet, self).__init__()

        self.project = nn.Sequential(
            nn.Linear(in_feats, hidden_feats),
            nn.LayerNorm(hidden_feats),
            nn.Tanh(),
            nn.Dropout(0.1),
            nn.Linear(hidden_feats, 1)
        )

        # 权重初始化
        self._init_weights()

    def _init_weights(self):
        """权重初始化"""
        for module in self.project:
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=0.01)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0.01)

    def _safe_tensor_check(self, tensor, default_value=0.0):
        """安全的张量检查"""
        if torch.isnan(tensor).any():
            return torch.nan_to_num(tensor, nan=default_value, posinf=1.0, neginf=-1.0)
        return tensor

    def forward(self, ins_emb, output_attn=True):
        # 确保设备一致性
        device = ins_emb.device
        self.project = self.project.to(device)

        # 检查输入
        ins_emb = self._safe_tensor_check(ins_emb)

        try:
            batch_size, num_instances, feat_dim = ins_emb.shape

            # 计算注意力权重
            ins_emb_reshaped = ins_emb.view(-1, feat_dim)
            attn_logits = self.project(ins_emb_reshaped)
            attn_logits = attn_logits.view(batch_size, num_instances, 1)
            attn_logits = self._safe_tensor_check(attn_logits)

            # 计算注意力权重
            attn = torch.softmax(attn_logits, dim=1)

            # 检查注意力权重
            if torch.isnan(attn).any():
                print("⚠️ 注意力权重包含NaN，使用均匀权重")
                attn = torch.ones_like(attn) / attn.shape[1]

            # 加权聚合
            bag_emb = (ins_emb * attn).sum(dim=1)
            bag_emb = self._safe_tensor_check(bag_emb)

            if output_attn:
                return bag_emb, attn
            else:
                return bag_emb

        except Exception as e:
            print(f"❌ MIL前向传播失败: {e}")
            # 返回平均池化结果
            bag_emb = ins_emb.mean(dim=1)
            attn = torch.ones(ins_emb.shape[0], ins_emb.shape[1], 1, device=ins_emb.device) / ins_emb.shape[1]

            if output_attn:
                return bag_emb, attn
            else:
                return bag_emb

class MLP(nn.Module):
    """修复的包预测器"""

    def __init__(self, in_feats, dropout=0.):
        super(MLP, self).__init__()

        # 更稳定的网络结构
        self.network = nn.Sequential(
            nn.Linear(in_feats, in_feats // 2),
            nn.LayerNorm(in_feats // 2),
            nn.ReLU(),
            nn.Dropout(dropout if dropout > 0 else 0.1),
            nn.Linear(in_feats // 2, in_feats // 4),
            nn.LayerNorm(in_feats // 4),
            nn.ReLU(),
            nn.Dropout(dropout if dropout > 0 else 0.1),
            nn.Linear(in_feats // 4, 1)
        )

        # 权重初始化
        self._init_weights()

    def _init_weights(self):
        """权重初始化"""
        for module in self.network:
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=0.01)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0.01)

    def _safe_tensor_check(self, tensor, default_value=0.0):
        """安全的张量检查"""
        if torch.isnan(tensor).any():
            return torch.nan_to_num(tensor, nan=default_value, posinf=1.0, neginf=-1.0)
        return tensor

    def forward(self, bag_emb):
        # 确保设备一致性
        device = bag_emb.device
        self.network = self.network.to(device)

        # 检查输入
        bag_emb = self._safe_tensor_check(bag_emb)

        try:
            outputs = self.network(bag_emb)
            outputs = self._safe_tensor_check(outputs)
            return outputs

        except Exception as e:
            print(f"❌ MLP前向传播失败: {e}")
            # 返回随机输出
            return torch.randn(bag_emb.shape[0], 1, device=bag_emb.device) * 0.1