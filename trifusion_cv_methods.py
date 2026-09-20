# trifusion_cv_methods.py - TriFusion论文中三种交叉验证方法的实现 + 疾病感知划分 + 增强采样集成

import numpy as np
from sklearn.model_selection import KFold, StratifiedKFold
from collections import defaultdict
import random
from typing import Tuple, List, Dict, Any

# 🔥 新增：集成增强采样策略
try:
    from adaptive_sampling_enhanced import EnhancedAdaptiveSampling
    ENHANCED_SAMPLING_AVAILABLE = True
    print("✅ 增强采样模块导入成功")
except ImportError:
    ENHANCED_SAMPLING_AVAILABLE = False
    print("⚠️ 增强采样模块不可用，使用基础采样")


def create_trifusion_cv_splits(data: np.ndarray, labels: np.ndarray,
                               cv_type: str = 'random_zero',
                               n_splits: int = 5,
                               seed: int = 42,
                               args=None) -> List[Tuple[np.ndarray, np.ndarray]]:
    """
    实现TriFusion论文中的三种交叉验证方法 + 疾病感知划分 + 增强采样策略

    Args:
        data: 样本数据 (N, features) 或元路径实例
        labels: 标签 (N,)
        cv_type: 交叉验证类型 {
            'disease_aware',     # 🔥 疾病感知的分层划分
            'random_zero',       # 增强版随机零交叉验证
            'multi_column_zero', # 增强版多列零交叉验证
            'multi_row_zero'     # 增强版多行零交叉验证
        }
        n_splits: 折数
        seed: 随机种子
        args: 参数配置（用于增强采样）

    Returns:
        List of (train_indices, test_indices) tuples
    """
    np.random.seed(seed)
    random.seed(seed)

    print(f"🔄 创建 {cv_type} 交叉验证 ({n_splits}折) - 增强采样版本")

    # 🔥 关键修改：先进行增强负样本选择，再进行CV划分
    if cv_type == 'disease_aware':
        splits = create_disease_aware_split(data, labels, n_splits, seed)
    else:
        # 对TriFusion三种方法使用增强采样预处理
        enhanced_data, enhanced_labels = _apply_enhanced_sampling_preprocessing(
            data, labels, cv_type, args, seed
        )

        if cv_type == 'random_zero':
            splits = _create_random_zero_cv_enhanced(enhanced_data, enhanced_labels, n_splits, seed)
        elif cv_type == 'multi_column_zero':
            splits = _create_multi_column_zero_cv_enhanced(enhanced_data, enhanced_labels, n_splits, seed)
        elif cv_type == 'multi_row_zero':
            splits = _create_multi_row_zero_cv_enhanced(enhanced_data, enhanced_labels, n_splits, seed)
        else:
            raise ValueError(f"Unknown cv_type: {cv_type}")

    # 🔍 数据泄露分析
    print(f"\n🔍 {cv_type.upper()} 数据泄露分析:")
    print("=" * 60)

    leakage_results = _analyze_data_leakage(splits, data, labels, cv_type)
    _print_leakage_results_for_paper(leakage_results, cv_type)

    return splits


def _apply_enhanced_sampling_preprocessing(data, labels, cv_type, args, seed):
    """
    🔥 新增：对TriFusion方法应用增强采样预处理
    """
    print(f"🚀 对{cv_type}方法应用增强采样预处理...")

    # 提取正负样本索引
    positive_indices = np.where(labels == 1)[0]
    negative_indices = np.where(labels == 0)[0]

    print(f"   原始正样本: {len(positive_indices):,}")
    print(f"   原始负样本: {len(negative_indices):,}")

    # 如果有增强采样模块且参数配置正确，使用增强采样
    if ENHANCED_SAMPLING_AVAILABLE and args is not None:
        try:
            # 创建临时args对象（如果没有传入）
            if not hasattr(args, 'sampling_strategy_override'):
                args.sampling_strategy_override = 'focal_hard_mining'
            if not hasattr(args, 'use_enhanced_sampling'):
                args.use_enhanced_sampling = True

            print(f"   🎯 使用增强采样策略: {args.sampling_strategy_override}")

            # 初始化增强采样器
            enhanced_sampler = EnhancedAdaptiveSampling(args)

            # 执行增强采样
            selected_negatives, strategy_used = enhanced_sampler.select_and_sample(
                positive_indices, negative_indices, data, labels,
                epoch=0, validation_auc=None
            )

            print(f"   ✅ 增强采样完成，策略: {strategy_used}")
            print(f"   选择的负样本: {len(selected_negatives):,}")

            # 构建增强后的数据集
            enhanced_indices = np.concatenate([positive_indices, selected_negatives])
            enhanced_data = data[enhanced_indices]
            enhanced_labels = labels[enhanced_indices]

            print(f"   🎯 增强数据集: {len(enhanced_data)} 样本 (正:{len(positive_indices)}, 负:{len(selected_negatives)})")

            return enhanced_data, enhanced_labels

        except Exception as e:
            print(f"   ⚠️ 增强采样失败: {e}，回退到基础采样")

    # 回退到基础的等量负样本选择
    print(f"   📊 使用基础等量负样本选择")
    num_positive = len(positive_indices)

    if len(negative_indices) >= num_positive:
        selected_negatives = np.random.choice(negative_indices, num_positive, replace=False)
    else:
        selected_negatives = negative_indices

    # 构建平衡数据集
    enhanced_indices = np.concatenate([positive_indices, selected_negatives])
    enhanced_data = data[enhanced_indices]
    enhanced_labels = labels[enhanced_indices]

    print(f"   🎯 基础平衡数据集: {len(enhanced_data)} 样本 (正:{len(positive_indices)}, 负:{len(selected_negatives)})")

    return enhanced_data, enhanced_labels


def _create_random_zero_cv_enhanced(data: np.ndarray, labels: np.ndarray,
                                    n_splits: int, seed: int) -> List[Tuple[np.ndarray, np.ndarray]]:
    """
    增强版随机零交叉验证 - 在预处理过的平衡数据集上进行标准K折划分
    """
    print("   📊 实施增强版Random Zero Cross-Validation")
    print("   特点: 增强采样预处理 + 标准K折划分")

    # 在预处理后的数据上直接进行K折划分
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    splits = []

    for fold, (train_idx, test_idx) in enumerate(kf.split(data)):
        splits.append((train_idx, test_idx))

        # 统计信息
        train_pos = np.sum(labels[train_idx] == 1)
        test_pos = np.sum(labels[test_idx] == 1)
        print(f"   Fold {fold + 1}: 训练集 {len(train_idx)} (正: {train_pos}), "
              f"测试集 {len(test_idx)} (正: {test_pos})")

    return splits


def _create_multi_column_zero_cv_enhanced(data: np.ndarray, labels: np.ndarray,
                                          n_splits: int, seed: int) -> List[Tuple[np.ndarray, np.ndarray]]:
    """
    增强版多列零交叉验证 - 在预处理过的数据上按疾病分组
    """
    print("   📊 实施增强版Multi-Column Zero Cross-Validation")
    print("   特点: 增强采样预处理 + 疾病级别分组")

    # 从增强后的数据中提取miRNA-疾病对
    mirna_disease_pairs = _extract_mirna_disease_pairs(data)

    # 构建疾病列表
    disease_ids = sorted(set(pair[1] for pair in mirna_disease_pairs))
    print(f"   发现 {len(disease_ids)} 个疾病")

    # 创建疾病到样本的映射
    disease_to_samples = defaultdict(list)
    for i, (mirna_id, disease_id) in enumerate(mirna_disease_pairs):
        disease_to_samples[disease_id].append(i)

    # 随机划分疾病
    np.random.shuffle(disease_ids)
    fold_size = len(disease_ids) // n_splits

    splits = []
    for fold in range(n_splits):
        # 确定测试疾病
        start_idx = fold * fold_size
        end_idx = (fold + 1) * fold_size if fold < n_splits - 1 else len(disease_ids)
        test_disease_ids = set(disease_ids[start_idx:end_idx])

        # 根据疾病归属分配样本
        train_indices = []
        test_indices = []

        for disease_id, sample_indices in disease_to_samples.items():
            if disease_id in test_disease_ids:
                test_indices.extend(sample_indices)
            else:
                train_indices.extend(sample_indices)

        splits.append((np.array(train_indices), np.array(test_indices)))

        print(f"   Fold {fold + 1}: 训练疾病 {len(disease_ids) - len(test_disease_ids)}, "
              f"测试疾病 {len(test_disease_ids)}")
        print(f"            训练样本 {len(train_indices)}, 测试样本 {len(test_indices)}")

    return splits


def _create_multi_row_zero_cv_enhanced(data: np.ndarray, labels: np.ndarray,
                                       n_splits: int, seed: int) -> List[Tuple[np.ndarray, np.ndarray]]:
    """
    增强版多行零交叉验证 - 在预处理过的数据上按miRNA分组
    """
    print("   📊 实施增强版Multi-Row Zero Cross-Validation")
    print("   特点: 增强采样预处理 + miRNA级别分组")

    # 从增强后的数据中提取miRNA-疾病对
    mirna_disease_pairs = _extract_mirna_disease_pairs(data)

    # 构建miRNA列表
    mirna_ids = sorted(set(pair[0] for pair in mirna_disease_pairs))
    print(f"   发现 {len(mirna_ids)} 个miRNA")

    # 创建miRNA到样本的映射
    mirna_to_samples = defaultdict(list)
    for i, (mirna_id, disease_id) in enumerate(mirna_disease_pairs):
        mirna_to_samples[mirna_id].append(i)

    # 随机划分miRNA
    np.random.shuffle(mirna_ids)
    fold_size = len(mirna_ids) // n_splits

    splits = []
    for fold in range(n_splits):
        # 确定测试miRNA
        start_idx = fold * fold_size
        end_idx = (fold + 1) * fold_size if fold < n_splits - 1 else len(mirna_ids)
        test_mirna_ids = set(mirna_ids[start_idx:end_idx])

        # 根据miRNA归属分配样本
        train_indices = []
        test_indices = []

        for mirna_id, sample_indices in mirna_to_samples.items():
            if mirna_id in test_mirna_ids:
                test_indices.extend(sample_indices)
            else:
                train_indices.extend(sample_indices)

        splits.append((np.array(train_indices), np.array(test_indices)))

        print(f"   Fold {fold + 1}: 训练miRNA {len(mirna_ids) - len(test_mirna_ids)}, "
              f"测试miRNA {len(test_mirna_ids)}")
        print(f"            训练样本 {len(train_indices)}, 测试样本 {len(test_indices)}")

    return splits


# ==================== 以下为原有的疾病感知方法和工具函数 ====================

def create_disease_aware_split(data, labels, n_splits=5, seed=42):
    """
    🔥 疾病感知的分层划分，减少数据泄露风险
    """
    np.random.seed(seed)

    print("🎯 创建疾病感知的交叉验证划分...")

    # 从元路径实例中提取疾病信息
    disease_info = []
    for i, sample in enumerate(data):
        if len(sample) > 0 and len(sample[0]) >= 4:
            disease_id = int(sample[0][2])  # 提取疾病ID
        else:
            disease_id = i % 100  # 默认假设
        disease_info.append(disease_id)

    disease_info = np.array(disease_info)

    # 统计疾病分布
    unique_diseases, disease_counts = np.unique(disease_info, return_counts=True)
    print(f"   发现 {len(unique_diseases)} 个不同疾病")
    print(f"   疾病关联数分布: min={disease_counts.min()}, max={disease_counts.max()}, mean={disease_counts.mean():.1f}")

    # 创建组合标签：疾病类别 + 原始标签
    disease_freq_groups = np.zeros_like(disease_info)

    # 按疾病频率分为3组：高频、中频、低频
    high_threshold = np.percentile(disease_counts, 75)
    low_threshold = np.percentile(disease_counts, 25)

    disease_count_map = dict(zip(unique_diseases, disease_counts))

    for i, disease_id in enumerate(disease_info):
        count = disease_count_map[disease_id]
        if count >= high_threshold:
            disease_freq_groups[i] = 2  # 高频疾病
        elif count >= low_threshold:
            disease_freq_groups[i] = 1  # 中频疾病
        else:
            disease_freq_groups[i] = 0  # 低频疾病

    # 组合标签：标签(0/1) * 3 + 疾病频率组(0/1/2) = 6种组合
    combined_labels = labels.astype(int) * 3 + disease_freq_groups

    print(f"   组合标签分布: {np.bincount(combined_labels)}")

    # 使用分层K折
    try:
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        splits = list(skf.split(data, combined_labels))
        print(f"✅ 成功创建{n_splits}折疾病感知划分")

        # 验证划分质量
        for fold, (train_idx, val_idx) in enumerate(splits):
            train_diseases = set(disease_info[train_idx])
            val_diseases = set(disease_info[val_idx])
            overlap = train_diseases & val_diseases
            overlap_ratio = len(overlap) / len(val_diseases) if len(val_diseases) > 0 else 0
            print(f"   Fold {fold + 1}: 疾病重叠率 {overlap_ratio:.1%}")

        return splits

    except Exception as e:
        print(f"⚠️ 分层划分失败: {e}，使用改进的随机划分")

        # 改进的随机划分：确保每个fold的疾病分布相对均匀
        indices = np.arange(len(data))

        # 按疾病分组
        disease_to_indices = defaultdict(list)
        for idx, disease_id in enumerate(disease_info):
            disease_to_indices[disease_id].append(idx)

        # 为每个疾病分配到不同的fold
        fold_assignments = np.zeros(len(data), dtype=int)

        for disease_id, disease_indices in disease_to_indices.items():
            # 随机打乱该疾病的样本
            np.random.shuffle(disease_indices)
            # 尽可能均匀分配到各个fold
            for i, idx in enumerate(disease_indices):
                fold_assignments[idx] = i % n_splits

        # 生成分割
        splits = []
        for fold in range(n_splits):
            val_idx = np.where(fold_assignments == fold)[0]
            train_idx = np.where(fold_assignments != fold)[0]
            splits.append((train_idx, val_idx))

        print(f"✅ 使用改进随机划分创建{n_splits}折")
        return splits


def _extract_mirna_disease_pairs(data: np.ndarray) -> List[Tuple[int, int]]:
    """从数据中提取miRNA-疾病对"""
    pairs = []
    for sample in data:
        mirna_id, disease_id = _extract_mirna_disease_from_sample(sample)
        pairs.append((mirna_id, disease_id))
    return pairs


def _extract_mirna_disease_from_sample(sample) -> Tuple[int, int]:
    """从单个样本中提取miRNA ID和疾病ID"""
    if len(sample.shape) == 2 and sample.shape[0] > 0:
        # 2D数组，取第一个元路径实例
        mirna_id = int(sample[0, 0])
        disease_id = int(sample[0, 2])
    elif len(sample) >= 4:
        # 1D数组或列表
        mirna_id = int(sample[0])
        disease_id = int(sample[2])
    else:
        # 默认值
        mirna_id = 0
        disease_id = 0

    return mirna_id, disease_id


# ==================== 数据泄露分析函数 ====================

def _analyze_data_leakage(splits, data, labels, cv_method_name):
    """内部数据泄露分析函数"""
    all_mirna_overlaps = []
    all_disease_overlaps = []
    all_feature_correlations = []
    all_pattern_leakages = []

    total_mirnas = set()
    total_diseases = set()

    print("   正在分析各fold的数据泄露...")

    for fold, (train_idx, val_idx) in enumerate(splits):
        train_data = data[train_idx]
        val_data = data[val_idx]
        train_labels = labels[train_idx]
        val_labels = labels[val_idx]

        # 1. miRNA重叠分析
        mirna_overlap, train_mirnas, val_mirnas = _calculate_mirna_overlap(train_data, val_data)
        all_mirna_overlaps.append(mirna_overlap)
        total_mirnas.update(train_mirnas)
        total_mirnas.update(val_mirnas)

        # 2. 疾病重叠分析
        disease_overlap, train_diseases, val_diseases = _calculate_disease_overlap(train_data, val_data)
        all_disease_overlaps.append(disease_overlap)
        total_diseases.update(train_diseases)
        total_diseases.update(val_diseases)

        # 3. 特征相关性分析
        feature_corr = _calculate_feature_correlation(train_data, val_data)
        all_feature_correlations.append(feature_corr)

        # 4. 模式泄露分析
        pattern_leakage = _calculate_pattern_leakage(train_data, val_data, train_labels, val_labels)
        all_pattern_leakages.append(pattern_leakage)

        print(f"      Fold {fold + 1}: miRNA重叠={mirna_overlap:.1%}, 疾病重叠={disease_overlap:.1%}, 特征相关={feature_corr:.3f}, 模式泄露={pattern_leakage:.1%}")

    return {
        'method_name': cv_method_name,
        'mirna_overlap_rates': all_mirna_overlaps,
        'disease_overlap_rates': all_disease_overlaps,
        'feature_correlations': all_feature_correlations,
        'pattern_leakage_rates': all_pattern_leakages,
        'dataset_stats': {
            'total_mirnas': len(total_mirnas),
            'total_diseases': len(total_diseases)
        }
    }


def _calculate_mirna_overlap(train_data, val_data):
    """计算miRNA重叠率"""
    train_mirnas = set()
    val_mirnas = set()

    for sample in train_data:
        mirna_id = _extract_mirna_id(sample)
        if mirna_id is not None:
            train_mirnas.add(mirna_id)

    for sample in val_data:
        mirna_id = _extract_mirna_id(sample)
        if mirna_id is not None:
            val_mirnas.add(mirna_id)

    if len(val_mirnas) == 0:
        overlap_rate = 0.0
    else:
        overlap_count = len(train_mirnas & val_mirnas)
        overlap_rate = overlap_count / len(val_mirnas)

    return overlap_rate, train_mirnas, val_mirnas


def _calculate_disease_overlap(train_data, val_data):
    """计算疾病重叠率"""
    train_diseases = set()
    val_diseases = set()

    for sample in train_data:
        disease_id = _extract_disease_id(sample)
        if disease_id is not None:
            train_diseases.add(disease_id)

    for sample in val_data:
        disease_id = _extract_disease_id(sample)
        if disease_id is not None:
            val_diseases.add(disease_id)

    if len(val_diseases) == 0:
        overlap_rate = 0.0
    else:
        overlap_count = len(train_diseases & val_diseases)
        overlap_rate = overlap_count / len(val_diseases)

    return overlap_rate, train_diseases, val_diseases


def _calculate_feature_correlation(train_data, val_data):
    """计算特征空间相关性"""
    try:
        train_mirna_dist = _get_entity_distribution(train_data, 'mirna')
        val_mirna_dist = _get_entity_distribution(val_data, 'mirna')
        train_disease_dist = _get_entity_distribution(train_data, 'disease')
        val_disease_dist = _get_entity_distribution(val_data, 'disease')

        mirna_corr = _calculate_distribution_correlation(train_mirna_dist, val_mirna_dist)
        disease_corr = _calculate_distribution_correlation(train_disease_dist, val_disease_dist)

        combined_corr = (mirna_corr + disease_corr) / 2
        return max(0.0, min(1.0, combined_corr))
    except:
        return 0.1


def _calculate_pattern_leakage(train_data, val_data, train_labels, val_labels):
    """计算关联模式泄露率"""
    try:
        train_positive_patterns = set()
        for sample, label in zip(train_data, train_labels):
            if label == 1:
                mirna_id = _extract_mirna_id(sample)
                disease_id = _extract_disease_id(sample)
                if mirna_id is not None and disease_id is not None:
                    train_positive_patterns.add((mirna_id, disease_id))

        val_positive_count = 0
        leaked_pattern_count = 0

        for sample, label in zip(val_data, val_labels):
            if label == 1:
                val_positive_count += 1
                mirna_id = _extract_mirna_id(sample)
                disease_id = _extract_disease_id(sample)
                if mirna_id is not None and disease_id is not None:
                    if (mirna_id, disease_id) in train_positive_patterns:
                        leaked_pattern_count += 1

        if val_positive_count == 0:
            return 0.0
        return leaked_pattern_count / val_positive_count
    except:
        return 0.0


def _get_entity_distribution(data, entity_type):
    """获取实体分布"""
    from collections import defaultdict
    entity_counts = defaultdict(int)

    for sample in data:
        if entity_type == 'mirna':
            entity_id = _extract_mirna_id(sample)
        else:
            entity_id = _extract_disease_id(sample)

        if entity_id is not None:
            entity_counts[entity_id] += 1

    return dict(entity_counts)


def _calculate_distribution_correlation(dist1, dist2):
    """计算两个分布的相关性"""
    try:
        from scipy.stats import spearmanr
        common_entities = set(dist1.keys()) & set(dist2.keys())

        if len(common_entities) < 2:
            return 0.0

        freq1 = [dist1.get(entity, 0) for entity in common_entities]
        freq2 = [dist2.get(entity, 0) for entity in common_entities]

        correlation, _ = spearmanr(freq1, freq2)
        return 0.0 if np.isnan(correlation) else abs(correlation)
    except:
        return 0.0


def _extract_mirna_id(sample):
    """提取miRNA ID"""
    try:
        if hasattr(sample, 'shape') and len(sample.shape) == 2 and sample.shape[0] > 0:
            return int(sample[0, 0])
        elif hasattr(sample, '__len__') and len(sample) >= 1:
            return int(sample[0])
        else:
            return int(sample)
    except:
        return None


def _extract_disease_id(sample):
    """提取疾病ID"""
    try:
        if hasattr(sample, 'shape') and len(sample.shape) == 2 and sample.shape[0] > 0:
            if sample.shape[1] >= 3:
                return int(sample[0, 2])
        elif hasattr(sample, '__len__') and len(sample) >= 3:
            return int(sample[2])
        return None
    except:
        return None


def _print_leakage_results_for_paper(results, method_name):
    """打印论文用的数据泄露结果"""
    print(f"\n📊 {method_name.upper()} 最终结果 (复制到论文):")

    mirna_mean = np.mean(results['mirna_overlap_rates'])
    mirna_std = np.std(results['mirna_overlap_rates'])

    disease_mean = np.mean(results['disease_overlap_rates'])
    disease_std = np.std(results['disease_overlap_rates'])

    feature_mean = np.mean(results['feature_correlations'])
    feature_std = np.std(results['feature_correlations'])

    pattern_mean = np.mean(results['pattern_leakage_rates'])
    pattern_std = np.std(results['pattern_leakage_rates'])

    print(f"| {method_name} | {mirna_mean:.1%} ± {mirna_std:.1%} | {disease_mean:.1%} ± {disease_std:.1%} | {feature_mean:.3f} ± {feature_std:.3f} | {pattern_mean:.1%} ± {pattern_std:.1%} |")
    print("=" * 60)

