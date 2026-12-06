import os
import dgl
import random
from tqdm import tqdm
from torch.utils.data import DataLoader
from imblearn.over_sampling import RandomOverSampler, SMOTE
from imblearn.under_sampling import RandomUnderSampler
import pandas as pd
import numpy as np
import torch
from Metapath_Augmentation import Metapath_Augmentation
try:
    from adaptive_sampling_enhanced import EnhancedAdaptiveSampling, integrate_adaptive_sampling_to_load_data
    ADAPTIVE_SAMPLING_AVAILABLE = True
    print("✅ Adaptive sampling module loaded successfully")
except ImportError as e:
    print(f"⚠️ Adaptive sampling not available: {e}")
    ADAPTIVE_SAMPLING_AVAILABLE = False



# 调整超图构建参数
def build_hypergraph(sim, num_neighbor):
    # 🔧 增加邻居数量，提高连通性
    if num_neighbor > sim.shape[0] or num_neighbor < 0:
        num_neighbor = min(sim.shape[0], 10)  # 至少保留10个邻居

    # 🔧 添加自连接权重
    neighbor = np.argpartition(-sim, kth=num_neighbor, axis=1)[:, :num_neighbor]
    row_index = np.arange(neighbor.shape[0]).repeat(neighbor.shape[1])
    col_index = neighbor.reshape(-1)
    zero = np.zeros((sim.shape[0], sim.shape[1]))
    zero[row_index, col_index] = sim[row_index, col_index]

    # 🔧 增强对角线，确保自连接
    np.fill_diagonal(zero, 1.0)

    return zero


def loadGR1(mm):
    dig = np.ones(mm.shape[0])
    I = np.diag(dig)
    H = mm + I
    G = _generate_G_from_H(H)
    return G


def _generate_G_from_H(H, variable_weight=False):
    H = np.array(H)
    n_edge = H.shape[1]
    W = np.ones(n_edge)
    DV = np.sum(H * W, axis=1)
    DE = np.sum(H, axis=0)
    new_matrix = np.diag(np.power(DE, -1))
    new_matrix[np.isnan(new_matrix) | np.isinf(new_matrix)] = 0.0
    invDE = np.mat(new_matrix)
    new_matrix = np.diag(np.power(DV, -0.5))
    new_matrix[np.isnan(new_matrix) | np.isinf(new_matrix)] = 0.0
    DV2 = np.mat(new_matrix)
    W = np.mat(np.diag(W))
    H = np.mat(H)
    HT = H.T

    if variable_weight:
        DV2_H = DV2 * H
        invDE_HT_DV2 = invDE * HT * DV2
        return DV2_H, W, invDE_HT_DV2
    else:
        G = DV2 * H * W * invDE * HT * DV2
        return G


def load_data(args):
    dataset = args.dataset
    k = args.k

    # 加载数据
    mirna_mirna = pd.read_csv(f'../dataset/{dataset}/mi_final.csv', header=None, low_memory=False)
    mirna_mirna_link = topk_filtering(mirna_mirna.values, k)
    print(f"mirna_mirna_link: {mirna_mirna_link.shape}")
    disease_disease = pd.read_csv(f'../dataset/{dataset}/di_final.csv', header=None, low_memory=False)
    disease_disease_link = topk_filtering(disease_disease.values, k)
    print(f"disease_disease_link: {disease_disease_link.shape}")
    mirna_disease = pd.read_csv(f'../dataset/{dataset}/MDA.csv', header=None, low_memory=False)
    mirna_disease_link = np.array(np.where(mirna_disease == 1)).T
    print(f"mirna_disease_link: {mirna_disease_link.shape}")
    disease_mirna_link = np.array(np.where(mirna_disease.T == 1)).T

    # 新增：加载 di-lnc 关联数据
    lnc_disease = pd.read_csv(f'../dataset/lncRNA/{dataset}/6-lncRNA_disease_association_matrix.csv', index_col=0,
                              low_memory=False)
    disease_lnc = lnc_disease.T
    print(f"----疾病-lncRNA关联矩阵维度: {disease_lnc.shape}")
    disease_lnc_link = np.array(np.where(disease_lnc.values == 1)).T
    print(f"disease_lnc_link: {disease_lnc_link.shape}")
    lnc_disease_link = np.array(np.where(disease_lnc.values.T == 1)).T

    # 新增：加载 lnc-mi 关联数据
    mirna_lnc = pd.read_csv(f'../dataset/lncRNA/{dataset}/6-miRNA_lncRNA_association_matrix.csv', index_col=0,
                            low_memory=False)
    lnc_mirna = mirna_lnc.T
    print(f"-----lncRNA-miRNA关联矩阵维度: {lnc_mirna.shape}")
    lnc_mirna_link = np.array(np.where(lnc_mirna.values == 1)).T
    print(f"lnc_mirna_link: {lnc_mirna_link.shape}")
    mirna_lnc_link = np.array(np.where(lnc_mirna.values.T == 1)).T

    # 新增：加载 lnc-lnc 相似性矩阵
    lnc_lnc = pd.read_csv(f'../dataset/lncRNA/data4 similarity network/LCS.csv', header=0, low_memory=False)
    lnc_lnc_link = topk_filtering(lnc_lnc.values, k)
    print(f"lnc_lnc_link: {lnc_lnc_link.shape}")

    # 构建图数据
    graph_data = {
        ('mirna', 'mirna-mirna', 'mirna'): (torch.tensor(mirna_mirna_link[:, 0]),
                                            torch.tensor(mirna_mirna_link[:, 1])),
        ('mirna', 'mirna-disease', 'disease'): (torch.tensor(mirna_disease_link[:, 0]),
                                                torch.tensor(mirna_disease_link[:, 1])),
        ('disease', 'disease-mirna', 'mirna'): (torch.tensor(mirna_disease_link[:, 1]),
                                                torch.tensor(mirna_disease_link[:, 0])),
        ('disease', 'disease-disease', 'disease'): (torch.tensor(disease_disease_link[:, 0]),
                                                    torch.tensor(disease_disease_link[:, 1])),
        ('disease', 'disease-lnc', 'lnc'): (torch.tensor(disease_lnc_link[:, 0]),
                                            torch.tensor(disease_lnc_link[:, 1])),
        ('lnc', 'lnc-disease', 'disease'): (torch.tensor(lnc_disease_link[:, 0]),
                                            torch.tensor(lnc_disease_link[:, 1])),
        ('lnc', 'lnc-mirna', 'mirna'): (torch.tensor(lnc_mirna_link[:, 0]),
                                        torch.tensor(lnc_mirna_link[:, 1])),
        ('mirna', 'mirna-lnc', 'lnc'): (torch.tensor(mirna_lnc_link[:, 0]),
                                        torch.tensor(mirna_lnc_link[:, 1])),
        ('lnc', 'lnc-lnc', 'lnc'): (torch.tensor(lnc_lnc_link[:, 0]),
                                    torch.tensor(lnc_lnc_link[:, 1]))
    }
    g = dgl.heterograph(graph_data)
    print(f"Graph nodes: {g.ntypes}, Num nodes: {g.num_nodes()}, Num edges: {g.num_edges()}")

    # 确保特征矩阵的维度与图中节点的数量一致
    mirna_feature = np.hstack((mirna_mirna.values, np.zeros(mirna_disease.shape)))
    dis_feature = np.hstack((np.zeros(mirna_disease.T.shape), disease_disease.values))
    lnc_feature = lnc_lnc.values

    # 打印特征矩阵和图中节点的数量，确保一致
    print("mirna_feature.shape:", mirna_feature.shape)
    print("g.num_nodes('mirna'):", g.num_nodes('mirna'))
    print("dis_feature.shape:", dis_feature.shape)
    print("g.num_nodes('disease'):", g.num_nodes('disease'))
    print("lnc_feature.shape:", lnc_feature.shape)
    print("g.num_nodes('lnc'):", g.num_nodes('lnc'))

    # 将特征矩阵分配给图中的节点
    g.nodes['mirna'].data['h'] = torch.from_numpy(mirna_feature).to(torch.float32)
    g.nodes['disease'].data['h'] = torch.from_numpy(dis_feature).to(torch.float32)
    g.nodes['lnc'].data['h'] = torch.from_numpy(lnc_feature).to(torch.float32)

    links = {
        'mirna-mirna': mirna_mirna_link,
        'disease-disease': disease_disease_link,
        'mirna-disease': mirna_disease_link,
        'disease-mirna': disease_mirna_link,
        'disease-lnc': disease_lnc_link,
        'lnc-disease': lnc_disease_link,
        'lnc-mirna': lnc_mirna_link,
        'mirna-lnc': mirna_lnc_link
    }

    # 生成采样策略标识
    strategy_tag = ""
    if args.oversample:
        strategy_tag += "_oversample"
    if args.undersample:
        strategy_tag += "_undersample"
    if args.association_based_sampling:
        strategy_tag += "_association_based_sampling"

    # Dedicated sensitivity jobs may run concurrently.  Give each job a
    # separate cache directory to prevent one process from observing another
    # process's partially generated data.npy/label.npy files.
    cache_tag = getattr(args, 'temp_cache_tag', '')
    cache_suffix = '_{}'.format(cache_tag) if cache_tag else ''
    temp_dir = '{}_temp_{}k{}{}'.format(
        args.dataset, args.k, strategy_tag, cache_suffix
    )

    if temp_dir in os.listdir():
        print('Load data and label(It takes time)...')
        data = np.load('{}/data.npy'.format(temp_dir))
        label = np.load('{}/label.npy'.format(temp_dir))
    else:
        os.mkdir(temp_dir)
        data, label = [], []
        print('Generating Meta-Path Instances(It takes time)...')

        with tqdm(total=mirna_disease.shape[0] * mirna_disease.shape[1]) as pbar:
            pbar.set_description('mirna {} * Disease {}'.format(mirna_disease.shape[0],
                                                                mirna_disease.shape[1]))
            for mirna_id in range(mirna_disease.shape[0]):
                for disease_id in range(mirna_disease.shape[1]):
                    data.append(meta_path_instance(args, mirna_id, disease_id, links, k))
                    label.append(int(mirna_disease.iloc[mirna_id, disease_id]))
                pbar.update(mirna_disease.shape[1])
        print('Preparing dataset...')
        data = np.array(data)
        label = np.array(label)
        np.save('{}/data.npy'.format(temp_dir), data)
        np.save('{}/label.npy'.format(temp_dir), label)

    print("Final data shape before sampling:", data.shape)
    print("Final label shape before sampling:", label.shape)
    print("Positive samples in final data before sampling:", (label == 1).sum())
    print("Negative samples in final data before sampling:", (label == 0).sum())

    # 提取正负样本
    positive_indices = np.where(label == 1)[0]
    negative_indices = np.where(label == 0)[0]
    positive_samples = data[positive_indices]
    negative_samples = data[negative_indices]

    # ========== 🔧 修复版：增强自适应采样策略 ==========
    use_enhanced_sampling_completed = False

    if hasattr(args, 'use_enhanced_sampling') and args.use_enhanced_sampling and ADAPTIVE_SAMPLING_AVAILABLE:
        print("🚀 启用修复版增强自适应采样策略")

        # 🔧 确保有必要的参数
        if not hasattr(args, 'sampling_strategy_override') or not args.sampling_strategy_override:
            print("⚠️ 未指定采样策略，设置默认策略")
            args.sampling_strategy_override = 'focal_hard_mining'

        try:
            # 使用修复版增强采样
            result = integrate_adaptive_sampling_to_load_data(
                args, positive_indices, negative_indices, data, label
            )

            if result is not None:
                final_data, final_labels, strategy_used = result

                print(f"✅ Enhanced sampling SUCCESS using {strategy_used}")
                print(f"   Final dataset: {len(final_data)} samples")
                print(f"   Positive: {np.sum(final_labels == 1)}, Negative: {np.sum(final_labels == 0)}")

                # 🔧 关键修复：直接替换数据
                data = final_data
                label = final_labels
                use_enhanced_sampling_completed = True

                print("🎯 增强采样策略生效！跳过传统采样...")

            else:
                print("❌ Enhanced sampling returned None")
                use_enhanced_sampling_completed = False

        except Exception as e:
            print(f"❌ Enhanced sampling FAILED: {e}")
            import traceback
            traceback.print_exc()
            use_enhanced_sampling_completed = False

        print(f"🔧 增强采样完成状态: {use_enhanced_sampling_completed}")

# 🔧 检查是否已经完成增强采样
    if not use_enhanced_sampling_completed:
        # ==================== 新增：自定节拍负样本采样 ====================
        if args.oversample:
            # 策略1：正样本的过采样
            print("Using oversampling strategy...")
            num_positive = positive_samples.shape[0]
            num_negative = negative_samples.shape[0]

            if num_positive < num_negative:
                # 需要过采样正样本
                ros = RandomOverSampler(random_state=args.seed)
                positive_samples_reshaped = positive_samples.reshape(positive_samples.shape[0], -1)
                negative_samples_reshaped = negative_samples.reshape(negative_samples.shape[0], -1)

                X_resampled, y_resampled = ros.fit_resample(
                    np.vstack((positive_samples_reshaped, negative_samples_reshaped)),
                    np.concatenate((np.ones(positive_samples.shape[0]), np.zeros(negative_samples.shape[0])))
                )

                data_resampled = X_resampled.reshape(-1, data.shape[1], data.shape[2])
                label_resampled = y_resampled

                # 确保正负样本数量相同
                positive_indices = np.where(label_resampled == 1)[0]
                negative_indices = np.where(label_resampled == 0)[0]

                if len(positive_indices) > len(negative_indices):
                    positive_indices = positive_indices[:len(negative_indices)]
                else:
                    negative_indices = negative_indices[:len(positive_indices)]

                final_indices = np.concatenate([positive_indices, negative_indices])
                np.random.shuffle(final_indices)

                data = data_resampled[final_indices]
                label = label_resampled[final_indices]

            print("After oversampling - Positive:", (label == 1).sum(), "Negative:", (label == 0).sum())

        elif args.undersample:
            # 策略2：欠采样负样本
            print("Using undersampling strategy...")
            num_positive = positive_samples.shape[0]
            num_negative = negative_samples.shape[0]

            if num_negative > num_positive:
                # 需要欠采样负样本
                rus = RandomUnderSampler(random_state=args.seed)
                positive_samples_reshaped = positive_samples.reshape(positive_samples.shape[0], -1)
                negative_samples_reshaped = negative_samples.reshape(negative_samples.shape[0], -1)

                # 确保欠采样后的负样本数量与正样本数量相同
                rus = RandomUnderSampler(sampling_strategy={0: num_positive}, random_state=args.seed)
                X_resampled, y_resampled = rus.fit_resample(
                    np.vstack((positive_samples_reshaped, negative_samples_reshaped)),
                    np.concatenate((np.ones(positive_samples.shape[0]), np.zeros(negative_samples.shape[0])))
                )

                data = X_resampled.reshape(-1, data.shape[1], data.shape[2])
                label = y_resampled

            print("After undersampling - Positive:", (label == 1).sum(), "Negative:", (label == 0).sum())

        elif args.association_based_sampling:
            # 策略3：基于关联的负样本选择
            print("Using association-based sampling strategy...")
            num_positive = positive_samples.shape[0]

            def generate_negative_samples(positive_samples, mirna_disease, num_samples):
                negative_samples = []
                while len(negative_samples) < num_samples:
                    mirna_id = random.randint(0, mirna_disease.shape[0] - 1)
                    disease_id = random.randint(0, mirna_disease.shape[1] - 1)
                    if mirna_disease.iloc[mirna_id, disease_id] == 0:
                        negative_samples.append([mirna_id, disease_id])
                return np.array(negative_samples)

            # 基于正样本数量选择相同数量的负样本
            negative_samples_based_on_association = generate_negative_samples(
                positive_samples, mirna_disease, num_positive)

            # 为这些负样本生成元路径实例
            negative_meta_path_instances = []
            for mirna_id, disease_id in negative_samples_based_on_association:
                negative_meta_path_instances.append(
                    meta_path_instance(args, mirna_id, disease_id, links, k)
                )
            negative_meta_path_instances = np.array(negative_meta_path_instances)

            # 合并正负样本
            data = np.vstack((positive_samples, negative_meta_path_instances))
            label = np.hstack((np.ones(num_positive), np.zeros(num_positive)))

            # 打乱数据顺序
            indices = np.arange(data.shape[0])
            np.random.shuffle(indices)
            data = data[indices]
            label = label[indices]

            print("After association-based sampling - Positive:", (label == 1).sum(),
                  "Negative:", (label == 0).sum())

        else:
            # 默认情况：如果没有指定采样策略，尝试平衡样本
            print("Using default sampling strategy...")
            num_positive = positive_samples.shape[0]
            num_negative = negative_samples.shape[0]

            if num_negative > num_positive:
                # 欠采样负样本
                indices = np.random.choice(negative_indices, size=num_positive, replace=False)
                negative_samples = data[indices]

                # 合并正负样本
                data = np.vstack((positive_samples, negative_samples))
                label = np.hstack((np.ones(num_positive), np.zeros(num_positive)))

                # 打乱数据顺序
                indices = np.arange(data.shape[0])
                np.random.shuffle(indices)
                data = data[indices]
                label = label[indices]

            print("After default sampling - Positive:", (label == 1).sum(), "Negative:", (label == 0).sum())
    # 🔧 增强采样完成检查的结束括号
    else:
        print("✅ 增强采样已完成，跳过传统采样策略")

    print("Final data shape after sampling:", data.shape)
    print("Final label shape after sampling:", label.shape)
    print("Positive samples in final data:", (label == 1).sum())
    print("Negative samples in final data:", (label == 0).sum())

    # 元路径增强处理
    if args.use_metapath_augmentation_lnc:
        # 修改元路径定义，将节点类型转换为边类型
        meta_paths_lnc = {
            'DRLRD': ['disease-lnc', 'lnc-disease'],
            'DRLMRD': ['disease-lnc', 'lnc-mirna', 'mirna-disease'],
            'DRLMR': ['disease-lnc', 'lnc-mirna']
        }

        edge_types_lnc = {
            'mirna-mirna': ('mirna', 'mirna-mirna', 'mirna'),
            'mirna-disease': ('mirna', 'mirna-disease', 'disease'),
            'disease-disease': ('disease', 'disease-disease', 'disease'),
            'disease-lnc': ('disease', 'disease-lnc', 'lnc'),
            'lnc-disease': ('lnc', 'lnc-disease', 'disease'),
            'lnc-mirna': ('lnc', 'lnc-mirna', 'mirna'),
            'mirna-lnc': ('mirna', 'mirna-lnc', 'lnc')
        }

        # 提取核心图的节点索引
        core_disease_indices = np.arange(g.num_nodes('disease'))
        core_mirna_indices = np.arange(g.num_nodes('mirna'))
        core_lnc_indices = np.arange(g.num_nodes('lnc'))

        # 元路径增强
        try:
            augmentation_lnc = Metapath_Augmentation(g, meta_paths_lnc, edge_types_lnc, args)
            g_m_disease_1_lnc, g_adj_d_1_lnc, g_m_disease_2_lnc, g_adj_d_2_lnc = augmentation_lnc.get_results()

            print(f"元路径增强结果:")
            print(f"  g_m_disease_1_lnc shape: {g_m_disease_1_lnc.shape}")
            print(f"  g_m_disease_2_lnc shape: {g_m_disease_2_lnc.shape}")
            print(f"  疾病节点数量: {g.num_nodes('disease')}")

            # 确保增强矩阵的维度与疾病节点数量一致
            num_disease_nodes = g.num_nodes('disease')

            if g_m_disease_1_lnc.shape[0] != num_disease_nodes:
                print(
                    f"警告: 调整 g_m_disease_1_lnc 维度从 {g_m_disease_1_lnc.shape} 到 ({num_disease_nodes}, {num_disease_nodes})")
                if g_m_disease_1_lnc.shape[0] > num_disease_nodes:
                    g_m_disease_1_lnc = g_m_disease_1_lnc[:num_disease_nodes, :num_disease_nodes]
                else:
                    # 如果矩阵太小，用零填充
                    padded_matrix = np.zeros((num_disease_nodes, num_disease_nodes))
                    padded_matrix[:g_m_disease_1_lnc.shape[0], :g_m_disease_1_lnc.shape[1]] = g_m_disease_1_lnc
                    g_m_disease_1_lnc = padded_matrix

            if g_m_disease_2_lnc.shape[0] != num_disease_nodes:
                print(
                    f"警告: 调整 g_m_disease_2_lnc 维度从 {g_m_disease_2_lnc.shape} 到 ({num_disease_nodes}, {num_disease_nodes})")
                if g_m_disease_2_lnc.shape[0] > num_disease_nodes:
                    g_m_disease_2_lnc = g_m_disease_2_lnc[:num_disease_nodes, :num_disease_nodes]
                else:
                    # 如果矩阵太小，用零填充
                    padded_matrix = np.zeros((num_disease_nodes, num_disease_nodes))
                    padded_matrix[:g_m_disease_2_lnc.shape[0], :g_m_disease_2_lnc.shape[1]] = g_m_disease_2_lnc
                    g_m_disease_2_lnc = padded_matrix

            # 重新构建图对象（如原始代码）
            graph_data = {
                ('mirna', 'mirna-mirna', 'mirna'): (
                    torch.tensor(mirna_mirna_link[np.isin(mirna_mirna_link[:, 0], core_mirna_indices) &
                                                  np.isin(mirna_mirna_link[:, 1], core_mirna_indices)][:, 0]),
                    torch.tensor(mirna_mirna_link[np.isin(mirna_mirna_link[:, 0], core_mirna_indices) &
                                                  np.isin(mirna_mirna_link[:, 1], core_mirna_indices)][:, 1])),
                ('mirna', 'mirna-disease', 'disease'): (
                    torch.tensor(mirna_disease_link[np.isin(mirna_disease_link[:, 0], core_mirna_indices) &
                                                    np.isin(mirna_disease_link[:, 1], core_disease_indices)][:, 0]),
                    torch.tensor(mirna_disease_link[np.isin(mirna_disease_link[:, 0], core_mirna_indices) &
                                                    np.isin(mirna_disease_link[:, 1], core_disease_indices)][:, 1])),
                ('disease', 'disease-mirna', 'mirna'): (
                    torch.tensor(mirna_disease_link[np.isin(mirna_disease_link[:, 1], core_disease_indices) &
                                                    np.isin(mirna_disease_link[:, 0], core_mirna_indices)][:, 1]),
                    torch.tensor(mirna_disease_link[np.isin(mirna_disease_link[:, 1], core_disease_indices) &
                                                    np.isin(mirna_disease_link[:, 0], core_mirna_indices)][:, 0])),
                ('disease', 'disease-disease', 'disease'): (
                    torch.tensor(disease_disease_link[np.isin(disease_disease_link[:, 0], core_disease_indices) &
                                                      np.isin(disease_disease_link[:, 1], core_disease_indices)][:, 0]),
                    torch.tensor(disease_disease_link[np.isin(disease_disease_link[:, 0], core_disease_indices) &
                                                      np.isin(disease_disease_link[:, 1], core_disease_indices)][:,
                                 1])),
                ('disease', 'disease-lnc', 'lnc'): (
                    torch.tensor(disease_lnc_link[np.isin(disease_lnc_link[:, 0], core_disease_indices) &
                                                  np.isin(disease_lnc_link[:, 1], core_lnc_indices)][:, 0]),
                    torch.tensor(disease_lnc_link[np.isin(disease_lnc_link[:, 0], core_disease_indices) &
                                                  np.isin(disease_lnc_link[:, 1], core_lnc_indices)][:, 1])),
                ('lnc', 'lnc-disease', 'disease'): (
                    torch.tensor(lnc_disease_link[np.isin(lnc_disease_link[:, 0], core_lnc_indices) &
                                                  np.isin(lnc_disease_link[:, 1], core_disease_indices)][:, 0]),
                    torch.tensor(lnc_disease_link[np.isin(lnc_disease_link[:, 0], core_lnc_indices) &
                                                  np.isin(lnc_disease_link[:, 1], core_disease_indices)][:, 1])),
                ('lnc', 'lnc-mirna', 'mirna'): (
                    torch.tensor(lnc_mirna_link[np.isin(lnc_mirna_link[:, 0], core_lnc_indices) &
                                                np.isin(lnc_mirna_link[:, 1], core_mirna_indices)][:, 0]),
                    torch.tensor(lnc_mirna_link[np.isin(lnc_mirna_link[:, 0], core_lnc_indices) &
                                                np.isin(lnc_mirna_link[:, 1], core_mirna_indices)][:, 1])),
                ('mirna', 'mirna-lnc', 'lnc'): (
                    torch.tensor(mirna_lnc_link[np.isin(mirna_lnc_link[:, 0], core_mirna_indices) &
                                                np.isin(mirna_lnc_link[:, 1], core_lnc_indices)][:, 0]),
                    torch.tensor(mirna_lnc_link[np.isin(mirna_lnc_link[:, 0], core_mirna_indices) &
                                                np.isin(mirna_lnc_link[:, 1], core_lnc_indices)][:, 1]))
            }

            # 重新创建图
            g = dgl.heterograph(graph_data)

            # 正确添加元路径增强生成的邻接矩阵特征
            g.nodes['disease'].data['h1'] = torch.from_numpy(g_m_disease_1_lnc).to(torch.float32)
            g.nodes['disease'].data['h2'] = torch.from_numpy(g_m_disease_2_lnc).to(torch.float32)

            # 确保特征矩阵的维度与核心图的节点数量一致
            g.nodes['mirna'].data['h'] = torch.from_numpy(mirna_feature[core_mirna_indices, :]).to(torch.float32)
            g.nodes['disease'].data['h'] = torch.from_numpy(dis_feature[core_disease_indices, :]).to(torch.float32)
            g.nodes['lnc'].data['h'] = torch.from_numpy(lnc_feature[core_lnc_indices, :]).to(torch.float32)

            print(f"最终图结构:")
            print(f"  疾病节点特征 h: {g.nodes['disease'].data['h'].shape}")
            print(f"  疾病增强特征 h1: {g.nodes['disease'].data['h1'].shape}")
            print(f"  疾病增强特征 h2: {g.nodes['disease'].data['h2'].shape}")

        except Exception as e:
            print(f"元路径增强失败: {e}")
            print("使用原始图结构继续...")
            # 如果元路径增强失败，继续使用原始图

    if args.use_HGCN:
        # 构建超图
        num_neighbor = 5  # 你可以根据需要调整邻居数量
        hypergraph_adj = build_hypergraph(mirna_mirna.values, num_neighbor)
        G = loadGR1(hypergraph_adj)
        G = torch.from_numpy(G).to(torch.float32)
        g.nodes['mirna'].data['G'] = G

        # 构建疾病节点的超图
        disease_hypergraph_adj = build_hypergraph(disease_disease.values, num_neighbor)
        disease_G = loadGR1(disease_hypergraph_adj)
        disease_G = torch.from_numpy(disease_G).to(torch.float32)
        g.nodes['disease'].data['G'] = disease_G

        # 🔧 新增：构建lncRNA节点的超图
        if 'lnc' in g.ntypes:
            try:
                # 加载lncRNA相似性矩阵
                lnc_lnc_sim = pd.read_csv(f'../dataset/lncRNA/data4 similarity network/LCS.csv', header=0)
                lnc_hypergraph_adj = build_hypergraph(lnc_lnc_sim.values, num_neighbor)
                lnc_G = loadGR1(lnc_hypergraph_adj)
                lnc_G = torch.from_numpy(lnc_G).to(torch.float32)
                g.nodes['lnc'].data['G'] = lnc_G
                # print(f"✅ lncRNA超图构建完成: {lnc_G.shape}")
            except Exception as e:
                print(f"⚠️ lncRNA超图构建失败: {e}")

    return g, data, label


def topk_filtering(d_d: np.array, k: int):
    """Convert the Topk similarities to 1 and generate the Topk interactions."""
    for i in range(len(d_d)):
        sorted_idx = np.argpartition(d_d[i], -k - 1)
        d_d[i, sorted_idx[-k - 1:-1]] = 1
    return np.array(np.where(d_d == 1)).T


def meta_path_instance(args, mirna_id: int, disease_id: int, links: dict, k: int):
    """Generate the pseudo meta-path instances."""
    mpi = [[mirna_id, mirna_id, disease_id, disease_id]]
    mpi.extend([[mirna_id, mirna, disease_id, disease_id]
                for mirna in links['mirna-mirna'][links['mirna-mirna'][:, 0] == mirna_id][:, 1]])
    mpi.extend([[mirna_id, mirna_id, dis, disease_id]
                for dis in links['disease-disease'][links['disease-disease'][:, 0] == disease_id][:, 1]])
    mpi.extend([[mirna_id, mirna, dis, disease_id]
                for mirna in links['mirna-mirna'][links['mirna-mirna'][:, 0] == mirna_id][:, 1]
                for dis in links['disease-disease'][links['disease-disease'][:, 0] == disease_id][:, 1]])
    if len(mpi) < k * (k + 2) + 1:
        for i in range(k * (k + 2) + 1 - len(mpi)):
            random.seed(args.seed)
            mpi.append(random.choice(mpi))
    elif len(mpi) > k * (k + 2) + 1:
        mpi = mpi[:k * (k + 2) + 1]
    return mpi


def remove_graph(g, test_mirna_id, test_disease_id):
    etype = ('mirna', 'mirna-disease', 'disease')
    edges_id = g.edge_ids(torch.tensor(test_mirna_id),
                          torch.tensor(test_disease_id),
                          etype=etype)
    g = dgl.remove_edges(g, edges_id, etype=etype)
    etype = ('disease', 'disease-mirna', 'mirna')
    edges_id = g.edge_ids(torch.tensor(test_disease_id),
                          torch.tensor(test_mirna_id),
                          etype=etype)
    g = dgl.remove_edges(g, edges_id, etype=etype)
    return g


def get_data_loaders(data, batch_size, shuffle, drop=False):
    """Build data loader for train data and test data."""
    return DataLoader(data, batch_size=batch_size, shuffle=shuffle, drop_last=drop)


