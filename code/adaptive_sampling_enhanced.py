import numpy as np
from sklearn.preprocessing import StandardScaler

class EnhancedAdaptiveSampling:
    """
    增强的自适应采样策略 - 修复版
    🔧 修复了策略选择逻辑和参数传递问题
    """

    def __init__(self, args):
        self.args = args
        self.sampling_history = []
        self.performance_history = []
        self.scaler = StandardScaler()

        # 采样策略配置
        self.strategies = {
            'association_based': self._association_based_sampling,
            'focal_hard_mining': self._focal_hard_mining,
            'dynamic_weighted': self._dynamic_weighted_sampling,
            'self_paced_enhanced': self._self_paced_enhanced,
            'hybrid_adaptive': self._hybrid_adaptive_sampling
        }

        print(f"🎯 EnhancedAdaptiveSampling initialized with {len(self.strategies)} strategies")

        try:
            from difficulty_measurement import CompleteDifficultyMeasurement
            self.difficulty_system = CompleteDifficultyMeasurement(args)
            self.use_complete_difficulty = True
            print("✅ 完整五维困难度量化系统已加载")
        except ImportError as e:
            print(f"⚠️ 完整困难度量化系统不可用: {e}")
            self.use_complete_difficulty = False

    def _focal_hard_mining(self, positive_indices, negative_indices, data, labels, epoch):
        """修改后的困难样本挖掘"""
        num_positive = len(positive_indices)
        print(f"   🎯 困难样本挖掘: 需要选择 {num_positive} 个负样本")

        if self.use_complete_difficulty:
            return self._enhanced_difficulty_mining(positive_indices, negative_indices, data, labels, epoch)
        else:
            return self._original_difficulty_mining(positive_indices, negative_indices, data, labels, epoch)

    def _enhanced_difficulty_mining(self, positive_indices, negative_indices, data, labels, epoch):
        """使用完整五维困难度量化的挖掘方法"""
        num_positive = len(positive_indices)
        try:
            # 构建已知关联列表
            known_associations = []
            for idx in positive_indices:
                mp_instance = data[idx]
                if len(mp_instance) > 0 and len(mp_instance[0]) >= 4:
                    mirna_id = int(mp_instance[0][0])
                    disease_id = int(mp_instance[0][2])
                    known_associations.append([mirna_id, disease_id])
            known_associations = np.array(known_associations)
            self.difficulty_system.prepare_known_associations(known_associations)

            # 计算每个负样本的困难度
            difficulty_dimensions = []
            for idx in negative_indices:
                mp_instance = data[idx]
                if len(mp_instance) > 0 and len(mp_instance[0]) >= 4:
                    mirna_id = int(mp_instance[0][0])
                    disease_id = int(mp_instance[0][2])

                    dimensions = self.difficulty_system.compute_five_dimensions(
                        mirna_id, disease_id, mp_instance, known_associations
                    )
                    difficulty_dimensions.append(dimensions)
                else:
                    difficulty_dimensions.append(np.zeros(5))

            difficulty_scores = self.difficulty_system.score_dimension_matrix(
                np.asarray(difficulty_dimensions)
            )

            # 选择中等困难度样本
            percentile_25 = np.percentile(difficulty_scores, 25)
            percentile_75 = np.percentile(difficulty_scores, 75)

            medium_mask = (difficulty_scores >= percentile_25) & (difficulty_scores <= percentile_75)
            medium_indices = negative_indices[medium_mask]

            print(f"   📊 完整困难度分布: 中等困难 {len(medium_indices)}/{len(negative_indices)}")

            if len(medium_indices) >= num_positive:
                selected = np.random.choice(medium_indices, num_positive, replace=False)
            else:
                # 补充策略
                selected = list(medium_indices)
                remaining = num_positive - len(selected)

                # 从困难样本补充
                hard_mask = difficulty_scores > percentile_75
                hard_indices = negative_indices[hard_mask]

                if len(hard_indices) >= remaining:
                    additional = np.random.choice(hard_indices, remaining, replace=False)
                    selected.extend(additional)
                else:
                    selected.extend(hard_indices)
                    still_remaining = remaining - len(hard_indices)
                    if still_remaining > 0:
                        easy_mask = difficulty_scores < percentile_25
                        easy_indices = negative_indices[easy_mask]
                        if len(easy_indices) >= still_remaining:
                            additional = np.random.choice(easy_indices, still_remaining, replace=False)
                            selected.extend(additional)

            return np.array(selected[:num_positive])

        except Exception as e:
            print(f"   ❌ 完整困难度挖掘失败: {e}，回退到原方法")
            return self._original_difficulty_mining(positive_indices, negative_indices, data, labels, epoch)

    def _original_difficulty_mining(self, positive_indices, negative_indices, data, labels, epoch):
        """保留原有的简化困难度挖掘方法"""
        # ... 这里放置您现有的 _focal_hard_mining 实现 ...
        num_positive = len(positive_indices)

        # 现有的简化实现
        difficulty_features = []
        for idx in negative_indices:
            mp_instance = data[idx]

            unique_mirnas = len(np.unique(mp_instance[:, [0, 1]]))
            unique_diseases = len(np.unique(mp_instance[:, [2, 3]]))
            path_length = len(mp_instance)

            path_complexity = (unique_mirnas + unique_diseases) / (path_length + 1e-8)
            mirna_std = np.std(mp_instance[:, [0, 1]].flatten()) if path_length > 1 else 0
            disease_std = np.std(mp_instance[:, [2, 3]].flatten()) if path_length > 1 else 0
            path_diversity = path_complexity * (1 + mirna_std + disease_std)

            difficulty_features.append([
                path_complexity, mirna_std, disease_std, path_diversity,
                unique_mirnas / (path_length + 1e-8),
                unique_diseases / (path_length + 1e-8),
                path_length
            ])

        difficulty_features = np.array(difficulty_features)
        difficulty_scores = np.mean(difficulty_features, axis=1)

        # 选择中等困难度样本
        percentile_25 = np.percentile(difficulty_scores, 25)
        percentile_75 = np.percentile(difficulty_scores, 75)

        medium_mask = (difficulty_scores >= percentile_25) & (difficulty_scores <= percentile_75)
        medium_indices = negative_indices[medium_mask]

        if len(medium_indices) >= num_positive:
            return np.random.choice(medium_indices, num_positive, replace=False)
        else:
            return negative_indices[:num_positive]  # 简单回退
    def select_and_sample(self, positive_indices, negative_indices, data, labels,
                          epoch=0, validation_auc=None, strategy_override=None):
        """
        🔧 修复版采样接口 - 正确处理策略选择逻辑
        """
        # 🔧 修复1: 优先使用args中的策略设置
        if hasattr(self.args, 'sampling_strategy_override') and self.args.sampling_strategy_override:
            strategy = self.args.sampling_strategy_override
            print(f"🎯 使用args配置的策略: {strategy}")
        elif strategy_override:
            strategy = strategy_override
            print(f"🎯 使用传入的策略: {strategy}")
        else:
            strategy = self._select_strategy(epoch, validation_auc)
            print(f"🎯 动态选择策略: {strategy}")

        # 🔧 修复2: 确保策略存在
        if strategy not in self.strategies:
            print(f"⚠️ 策略 {strategy} 不存在，回退到 association_based")
            strategy = 'association_based'

        # 执行采样
        try:
            selected_negatives = self.strategies[strategy](
                positive_indices, negative_indices, data, labels, epoch
            )

            # 记录采样历史
            self.sampling_history.append({
                'epoch': epoch,
                'strategy': strategy,
                'num_positives': len(positive_indices),
                'num_negatives_selected': len(selected_negatives),
                'validation_auc': validation_auc
            })

            print(f"✅ Epoch {epoch}: {strategy} sampling -> {len(selected_negatives)} negatives selected")

            return selected_negatives, strategy

        except Exception as e:
            print(f"❌ {strategy} sampling failed: {e}, fallback to association_based")
            # Fallback到基线策略
            selected_negatives = self._association_based_sampling(
                positive_indices, negative_indices, data, labels, epoch
            )
            return selected_negatives, 'association_based'

    def _select_strategy(self, epoch, validation_auc):
        """🔧 修复版动态策略选择 - 更激进地使用创新策略"""
        total_epochs = getattr(self.args, 'epoch', 150)
        progress = epoch / total_epochs if total_epochs > 0 else 0

        # 🔧 修复：更早地使用创新策略，减少基线策略使用
        if progress < 0.05:  # 只有前5%使用基线（原来是20%！）
            return 'association_based'
        elif progress < 0.3:  # 30%之前主要使用困难挖掘
            return 'focal_hard_mining'
        elif progress < 0.6:  # 60%之前使用动态加权
            if validation_auc and validation_auc > 0.93:
                return 'dynamic_weighted'
            else:
                return 'focal_hard_mining'
        elif progress < 0.8:  # 80%之前使用自定节拍
            return 'self_paced_enhanced'
        else:  # 最后阶段使用混合策略
            return 'hybrid_adaptive'

    def _association_based_sampling(self, positive_indices, negative_indices, data, labels, epoch):
        """基于关联的采样 - 基线策略"""
        num_positive = len(positive_indices)

        if len(negative_indices) <= num_positive:
            return negative_indices
        else:
            return np.random.choice(negative_indices, num_positive, replace=False)

    def _legacy_focal_hard_mining(self, positive_indices, negative_indices, data, labels, epoch):
        """🔧 改进版困难样本挖掘"""
        num_positive = len(positive_indices)
        print(f"   🎯 困难样本挖掘: 需要选择 {num_positive} 个负样本")

        try:
            # 🔧 改进的困难度特征计算
            difficulty_features = []
            for idx in negative_indices:
                mp_instance = data[idx]  # [num_instances, 4]

                # 基本特征
                unique_mirnas = len(np.unique(mp_instance[:, [0, 1]]))
                unique_diseases = len(np.unique(mp_instance[:, [2, 3]]))
                path_length = len(mp_instance)

                # 复杂度特征
                path_complexity = (unique_mirnas + unique_diseases) / (path_length + 1e-8)

                # ID分布特征
                mirna_std = np.std(mp_instance[:, [0, 1]].flatten()) if path_length > 1 else 0
                disease_std = np.std(mp_instance[:, [2, 3]].flatten()) if path_length > 1 else 0

                # 路径多样性
                path_diversity = path_complexity * (1 + mirna_std + disease_std)

                difficulty_features.append([
                    path_complexity,
                    mirna_std,
                    disease_std,
                    path_diversity,
                    unique_mirnas / (path_length + 1e-8),
                    unique_diseases / (path_length + 1e-8),
                    path_length
                ])

            difficulty_features = np.array(difficulty_features)

            # 🔧 改进的困难度分数计算
            difficulty_scores = np.mean(difficulty_features, axis=1)

            # 🔧 选择中等困难度样本（更精确的范围）
            percentile_25 = np.percentile(difficulty_scores, 25)
            percentile_75 = np.percentile(difficulty_scores, 75)

            # 优先选择中等困难度样本
            medium_mask = (difficulty_scores >= percentile_25) & (difficulty_scores <= percentile_75)
            medium_indices = negative_indices[medium_mask]

            print(f"   📊 困难度分布: 中等困难样本 {len(medium_indices)}/{len(negative_indices)}")

            if len(medium_indices) >= num_positive:
                selected = np.random.choice(medium_indices, num_positive, replace=False)
                print(f"   ✅ 从中等困难样本中选择 {num_positive} 个")
            else:
                # 补充其他样本
                selected = list(medium_indices)
                remaining = num_positive - len(selected)

                # 先从困难样本补充
                hard_mask = difficulty_scores > percentile_75
                hard_indices = negative_indices[hard_mask]

                if len(hard_indices) >= remaining:
                    additional = np.random.choice(hard_indices, remaining, replace=False)
                    selected.extend(additional)
                    print(f"   📈 补充困难样本 {remaining} 个")
                else:
                    selected.extend(hard_indices)
                    remaining -= len(hard_indices)

                    if remaining > 0:
                        # 最后从简单样本补充
                        easy_mask = difficulty_scores < percentile_25
                        easy_indices = negative_indices[easy_mask]
                        if len(easy_indices) >= remaining:
                            additional = np.random.choice(easy_indices, remaining, replace=False)
                            selected.extend(additional)
                            print(f"   📉 补充简单样本 {remaining} 个")
                        else:
                            # 如果还不够，从所有剩余样本中选择
                            all_remaining = np.setdiff1d(negative_indices, selected)
                            if len(all_remaining) >= remaining:
                                additional = np.random.choice(all_remaining, remaining, replace=False)
                                selected.extend(additional)

                selected = np.array(selected[:num_positive])

            print(f"   ✅ 困难样本挖掘完成，选择了 {len(selected)} 个样本")
            return selected

        except Exception as e:
            print(f"   ⚠️ 困难样本挖掘失败: {e}")
            return self._association_based_sampling(positive_indices, negative_indices, data, labels, epoch)

    def _dynamic_weighted_sampling(self, positive_indices, negative_indices, data, labels, epoch):
        """🔧 改进版动态加权采样"""
        num_positive = len(positive_indices)
        print(f"   ⚖️ 动态加权采样: 需要选择 {num_positive} 个负样本")

        try:
            # 🔧 改进的权重计算
            weights = []
            for idx in negative_indices:
                mp_instance = data[idx]

                # 节点频率权重（稀有性）
                mirna_ids = mp_instance[:, [0, 1]].flatten()
                disease_ids = mp_instance[:, [2, 3]].flatten()

                # 计算稀有性权重
                mirna_rarity = 1.0 / (1.0 + len(np.unique(mirna_ids)))
                disease_rarity = 1.0 / (1.0 + len(np.unique(disease_ids)))

                # 路径长度权重（长路径权重更高）
                path_length = len(mp_instance)
                path_weight = path_length / (1.0 + path_length)

                # 🔧 综合权重计算
                total_weight = (mirna_rarity + disease_rarity) * path_weight
                weights.append(total_weight)

            weights = np.array(weights)

            # 🔧 权重归一化和平滑
            weights = weights + 1e-8  # 避免零权重
            weights = weights / np.sum(weights)

            # 🔧 权重平滑（避免过度倾斜）
            min_weight = 1.0 / (len(weights) * 2)  # 最小权重
            weights = np.maximum(weights, min_weight)
            weights = weights / np.sum(weights)  # 重新归一化

            print(f"   📊 权重统计: min={weights.min():.4f}, max={weights.max():.4f}, mean={weights.mean():.4f}")

            # 加权采样
            selected = np.random.choice(
                negative_indices,
                num_positive,
                replace=False,
                p=weights
            )

            print(f"   ✅ 动态加权采样完成，选择了 {len(selected)} 个样本")
            return selected

        except Exception as e:
            print(f"   ⚠️ 动态加权采样失败: {e}")
            return self._association_based_sampling(positive_indices, negative_indices, data, labels, epoch)

    def _self_paced_enhanced(self, positive_indices, negative_indices, data, labels, epoch):
        """🔧 改进版自定节拍采样"""
        num_positive = len(positive_indices)
        total_epochs = getattr(self.args, 'epoch', 150)
        print(f"   📚 自定节拍采样: epoch {epoch}/{total_epochs}")

        try:
            # 🔧 改进的节拍计算
            progress = epoch / total_epochs

            # 动态调整简单/困难样本比例（更平滑的衰减）
            easy_ratio = max(0.1, 0.9 * (1 - progress) ** 2)  # 二次衰减
            hard_ratio = 1.0 - easy_ratio

            num_easy = int(num_positive * easy_ratio)
            num_hard = num_positive - num_easy

            print(f"   📊 样本分配: 简单样本 {num_easy}, 困难样本 {num_hard} (比例 {easy_ratio:.2f}:{hard_ratio:.2f})")

            # 🔧 改进的样本分割
            # 根据索引排序来分割（假设索引越大越困难）
            sorted_indices = np.sort(negative_indices)
            split_point = len(sorted_indices) // 2

            easy_candidates = sorted_indices[:split_point]
            hard_candidates = sorted_indices[split_point:]

            selected_samples = []

            # 简单样本采样
            if num_easy > 0 and len(easy_candidates) > 0:
                num_easy_select = min(num_easy, len(easy_candidates))
                easy_samples = np.random.choice(easy_candidates, num_easy_select, replace=False)
                selected_samples.extend(easy_samples)
                print(f"   📉 选择简单样本: {num_easy_select}")

            # 困难样本采样
            remaining_needed = num_positive - len(selected_samples)
            if remaining_needed > 0 and len(hard_candidates) > 0:
                # 对困难候选样本使用困难挖掘策略
                hard_samples = self._focal_hard_mining(
                    positive_indices, hard_candidates, data, labels, epoch
                )

                num_hard_select = min(remaining_needed, len(hard_samples))
                selected_samples.extend(hard_samples[:num_hard_select])
                print(f"   📈 选择困难样本: {num_hard_select}")

            # 如果还不够，随机补充
            if len(selected_samples) < num_positive:
                remaining_indices = np.setdiff1d(negative_indices, selected_samples)
                remaining_needed = num_positive - len(selected_samples)
                if len(remaining_indices) >= remaining_needed:
                    additional = np.random.choice(remaining_indices, remaining_needed, replace=False)
                    selected_samples.extend(additional)
                    print(f"   🔄 随机补充: {remaining_needed}")

            selected = np.array(selected_samples[:num_positive])
            print(f"   ✅ 自定节拍采样完成，选择了 {len(selected)} 个样本")
            return selected

        except Exception as e:
            print(f"   ⚠️ 自定节拍采样失败: {e}")
            return self._association_based_sampling(positive_indices, negative_indices, data, labels, epoch)

    def _hybrid_adaptive_sampling(self, positive_indices, negative_indices, data, labels, epoch):
        """🔧 改进版混合自适应采样"""
        num_positive = len(positive_indices)
        print(f"   🤝 混合自适应采样: 需要选择 {num_positive} 个负样本")

        try:
            # 🔧 智能权重分配（基于历史性能）
            if len(self.sampling_history) > 0:
                # 根据历史表现动态调整权重
                recent_history = self.sampling_history[-5:]  # 最近5次
                strategy_performance = {}

                for record in recent_history:
                    strategy = record['strategy']
                    auc = record.get('validation_auc', 0.5)
                    if strategy not in strategy_performance:
                        strategy_performance[strategy] = []
                    strategy_performance[strategy].append(auc)

                # 计算平均性能
                if 'focal_hard_mining' in strategy_performance:
                    hard_mining_perf = np.mean(strategy_performance['focal_hard_mining'])
                else:
                    hard_mining_perf = 0.5

                # 动态调整权重
                if hard_mining_perf > 0.92:
                    weights = [0.2, 0.5, 0.3]  # 偏向困难挖掘
                else:
                    weights = [0.4, 0.3, 0.3]  # 平衡分配
            else:
                weights = [0.4, 0.3, 0.3]  # 默认权重

            print(f"   📊 策略权重: 关联{weights[0]:.1f}, 困难挖掘{weights[1]:.1f}, 动态加权{weights[2]:.1f}")

            # 将负样本分为三个子集
            np.random.shuffle(negative_indices)  # 先打乱
            total = len(negative_indices)

            split1 = int(total * 0.4)
            split2 = int(total * 0.7)

            subset1 = negative_indices[:split1]  # 关联采样
            subset2 = negative_indices[split1:split2]  # 困难挖掘
            subset3 = negative_indices[split2:]  # 动态加权

            # 分配采样数量
            num1 = int(num_positive * weights[0])
            num2 = int(num_positive * weights[1])
            num3 = num_positive - num1 - num2

            print(
                f"   📋 子集分配: 子集1({len(subset1)})选{num1}, 子集2({len(subset2)})选{num2}, 子集3({len(subset3)})选{num3}")

            selected_parts = []

            # 从子集1：关联采样
            if len(subset1) > 0 and num1 > 0:
                part1 = self._association_based_sampling(positive_indices, subset1, data, labels, epoch)
                selected_parts.extend(part1[:num1])
                print(f"   ✅ 关联采样: {min(len(part1), num1)}")

            # 从子集2：困难挖掘
            if len(subset2) > 0 and num2 > 0:
                part2 = self._focal_hard_mining(positive_indices, subset2, data, labels, epoch)
                selected_parts.extend(part2[:num2])
                print(f"   ✅ 困难挖掘: {min(len(part2), num2)}")

            # 从子集3：动态加权
            if len(subset3) > 0 and num3 > 0:
                part3 = self._dynamic_weighted_sampling(positive_indices, subset3, data, labels, epoch)
                selected_parts.extend(part3[:num3])
                print(f"   ✅ 动态加权: {min(len(part3), num3)}")

            # 确保数量正确
            if len(selected_parts) < num_positive:
                remaining = np.setdiff1d(negative_indices, selected_parts)
                needed = num_positive - len(selected_parts)
                if len(remaining) >= needed:
                    additional = np.random.choice(remaining, needed, replace=False)
                    selected_parts.extend(additional)
                    print(f"   🔄 补充样本: {needed}")

            selected = np.array(selected_parts[:num_positive])
            print(f"   ✅ 混合自适应采样完成，选择了 {len(selected)} 个样本")
            return selected

        except Exception as e:
            print(f"   ⚠️ 混合自适应采样失败: {e}")
            return self._association_based_sampling(positive_indices, negative_indices, data, labels, epoch)

def integrate_adaptive_sampling_to_load_data(args, positive_indices, negative_indices, data, labels):
    """
    🔧 修复版集成函数 - 确保采样策略正确生效
    """

    print(f"🔧 修复版增强采样策略集成")
    print(f"   use_enhanced_sampling: {getattr(args, 'use_enhanced_sampling', False)}")
    print(f"   sampling_strategy_override: {getattr(args, 'sampling_strategy_override', None)}")

    # 🔧 修复：更严格的启用条件检查
    if not hasattr(args, 'use_enhanced_sampling'):
        print("❌ args 缺少 use_enhanced_sampling 属性")
        return None

    if not args.use_enhanced_sampling:
        print("📱 增强采样未启用，使用传统采样")
        return None

    # 🔧 修复：确保有策略配置
    if not hasattr(args, 'sampling_strategy_override') or not args.sampling_strategy_override:
        print("⚠️ 未指定采样策略，使用动态选择")
        args.sampling_strategy_override = 'focal_hard_mining'  # 默认策略

    print("🚀 启用修复版增强自适应采样策略")

    # 初始化修复版采样器
    enhanced_sampler = EnhancedAdaptiveSampling(args)

    # 执行采样
    selected_negatives, strategy_used = enhanced_sampler.select_and_sample(
        positive_indices, negative_indices, data, labels,
        epoch=0, validation_auc=None
    )

    # 构建最终数据集
    final_indices = np.concatenate([positive_indices, selected_negatives])
    np.random.shuffle(final_indices)

    final_data = data[final_indices]
    final_labels = labels[final_indices]

    print(f"✅ 修复版增强采样完成，使用策略: {strategy_used}")
    print(f"   最终数据集: {len(final_data)} 样本")
    print(f"   正样本: {np.sum(final_labels == 1)}, 负样本: {np.sum(final_labels == 0)}")

    return final_data, final_labels, strategy_used
