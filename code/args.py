import argparse

parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)

# ========== 基础配置 ==========
parser.add_argument('-id', '--device_id', default='0', type=str,
                    help='GPU设备ID (设为cpu使用CPU)')
parser.add_argument('-da', '--dataset', default='3.2', type=str,
                    help='数据集编号')
parser.add_argument('-sp', '--saved_path', default='results/baseline', type=str,
                    help='结果保存路径')
parser.add_argument('-se', '--seed', default=42, type=int,
                    help='随机种子')

# ========== 训练参数 ==========
parser.add_argument('-pr', '--print_every', default=5, type=int,
                    help='每隔多少轮打印一次结果')
parser.add_argument('-fo', '--nfold', default=5, type=int,
                    help='交叉验证折数')
parser.add_argument('-ep', '--epoch', default=300, type=int,
                    help='最大训练轮数')
parser.add_argument('-bs', '--batch_size', default=128, type=int,
                    help='批次大小')
parser.add_argument('-lr', '--learning_rate', default=1e-5, type=float,
                    help='初始学习率')
parser.add_argument('-wd', '--weight_decay', default=0, type=float,
                    help='权重衰减（L2正则化）')
parser.add_argument('-ck', '--check_metric', default='loss', type=str,
                    choices=['loss', 'auc', 'aupr'],
                    help='模型选择的指标')

# ========== 模型参数 ==========
parser.add_argument('-k', '--k', default=20, type=int,
                    help='topk相似度阈值')
parser.add_argument('-ag', '--aggregate_type', default='mean', type=str,
                    choices=['sum', 'mean', 'Linear', 'BiTrans'],
                    help='元路径聚合方式')
parser.add_argument('-tk', '--topk', default=3, type=int,
                    help='topk实例预测数量')
parser.add_argument('-hf', '--hidden_feats', default=128, type=int,
                    help='隐藏层维度')
parser.add_argument('-nl', '--num_layer', default=1, type=int,
                    help='图嵌入层数')
parser.add_argument('-dp', '--dropout', default=0.2, type=float,
                    help='Dropout比例')

# ========== 损失函数配置 ==========
parser.add_argument('--loss_type', default='balanced_bce', type=str,
                    choices=['bce', 'focal', 'balanced_bce', 'adaptive_focal'],
                    help='损失函数类型')
parser.add_argument('--focal_loss', action='store_true', default=False,
                    help='使用Focal Loss代替BCE Loss')
parser.add_argument('--focal_alpha', default=0.25, type=float,
                    help='Focal Loss的alpha参数')
parser.add_argument('--focal_gamma', default=2.0, type=float,
                    help='Focal Loss的gamma参数')

# ========== 数据划分策略 ==========
parser.add_argument('--stratify_method', default='label_only', type=str,
                    choices=['label_only', 'label_disease', 'label_mirna', 'comprehensive'],
                    help='分层采样方法')
parser.add_argument('--use_stratified_split', action='store_true', default=True,
                    help='使用分层采样而不是冷启动')

# ========== 数据采样策略 ==========
parser.add_argument('--oversample', action='store_true', default=False,
                    help='启用正样本过采样')
parser.add_argument('--undersample', action='store_true', default=False,
                    help='启用负样本欠采样')
parser.add_argument('--association_based_sampling', action='store_true', default=True,
                    help='启用基于关联的负样本采样')


# ========== 多通道架构配置 ==========
parser.add_argument('--use_core_channel', action='store_true', default=False,
                    help='使用核心通道（HGCN超图卷积）')

parser.add_argument('--use_original_channel', action='store_true', default=True,
                    help='使用原始异构图通道（HeteroGCN）')
parser.add_argument('--use_transformer', action='store_true', default=False,
                    help='使用Transformer特征提取器')

# ========== 高级图神经网络 ==========
parser.add_argument('--use_HGCN', action='store_true', default=False,
                    help='使用超图卷积网络')
# 🔥 新增：异构动态图卷积参数
parser.add_argument('--use_HDGCN', action='store_true', default=False,
                    help='使用异构动态图卷积网络（新增选项）')
parser.add_argument('--dynamic_steps', default=3, type=int,
                    help='动态演化步数')
parser.add_argument('--dynamic_heads', default=4, type=int,
                    help='动态注意力头数')

# 🔥 新增：对比实验参数
parser.add_argument('--compare_hgcn_hdgcn', action='store_true', default=False,
                    help='对比HGCN和HDGCN性能')

# ========== 元路径增强配置 ==========
parser.add_argument('--use_metapath_augmentation_lnc', action='store_true', default=False,
                    help='使用lncRNA元路径增强')
parser.add_argument('--graphon_method', default='SAS', type=str,
                    choices=['SAS', 'LG', 'MC', 'USVT'],
                    help='Graphon估计方法')
parser.add_argument('--block_size', default=10, type=int,
                    help='SAS方法的块大小')
parser.add_argument('--num_blocks', default=10, type=int,
                    help='LG方法的块数量')
parser.add_argument('--threshold_usvt', default=0.1, type=float,
                    help='USVT方法的阈值')
parser.add_argument('--resolution', default=50, type=int,
                    help='Graphon分辨率')


# ========== Transformer配置参数 ==========
parser.add_argument('--trans_num_heads', default=4, type=int,
                    help='Transformer多头注意力头数')
parser.add_argument('--trans_num_layers', default=2, type=int,
                    help='Transformer层数')



# ========== 高级训练配置 ==========
parser.add_argument('--use_scheduler', action='store_true', default=False,
                    help='使用学习率调度器')
parser.add_argument('--scheduler_patience', default=8, type=int,
                    help='学习率调度器的耐心值')
parser.add_argument('--early_stop_patience', default=20, type=int,
                    help='早停的耐心值')
parser.add_argument('--grad_clip', default=1.0, type=float,
                    help='梯度裁剪阈值')

# ========== 批归一化和激活函数 ==========
parser.add_argument('--use_bn', action='store_true', default=True,
                    help='使用批归一化')
parser.add_argument('--activation', default='relu', type=str,
                    choices=['relu', 'prelu', 'leaky_relu', 'elu'],
                    help='激活函数类型')

# ========== 验证和测试配置 ==========
parser.add_argument('--save_model', action='store_true', default=True,
                    help='保存最佳模型')
parser.add_argument('--plot_curves', action='store_true', default=True,
                    help='绘制ROC和PR曲线')
parser.add_argument('--verbose', action='store_true', default=True,
                    help='详细输出训练信息')

# ========== 🔧 优化模块参数 (实际使用的) ==========
# 自适应融合参数（对应optimization_modules.py中的AdaptiveChannelFusion）
parser.add_argument('--use_adaptive_fusion', action='store_true', default=False,
                    help='启用自适应通道融合（optimization_modules.py）')
parser.add_argument('--fusion_dropout', default=0.13, type=float,
                    help='融合层Dropout比例')

# 🔧 增强采样策略参数 (你在使用的)
parser.add_argument('--use_enhanced_sampling', action='store_true', default=False,
                    help='启用增强自适应采样策略')
parser.add_argument('--sampling_strategy_override', default=None, type=str,
                    choices=['focal_hard_mining', 'dynamic_weighted', 'self_paced_enhanced',
                             'hybrid_adaptive', 'association_based'],
                    help='强制使用指定的采样策略')

# 困难样本挖掘参数
parser.add_argument('--hard_mining_ratio', default=0.365, type=float,
                    help='困难样本比例')
parser.add_argument('--complexity_threshold', default=0.66, type=float,
                    help='复杂度阈值')
parser.add_argument('--path_diversity_weight', default=0.49, type=float,
                    help='路径多样性权重')

# GLU层次化注意力参数 (如果在optimization_modules中使用)
parser.add_argument('--use_glu_activation', action='store_true', default=False,
                    help='启用GLU层次化注意力增强')
parser.add_argument('--hierarchical_num_heads', default=6, type=int,
                    help='层次化注意力头数')
parser.add_argument('--hierarchical_num_layers', default=4, type=int,
                    help='层次化注意力层数')
parser.add_argument('--glu_dropout', default=0.145, type=float,
                    help='GLU层Dropout比例')
parser.add_argument('--glu_residual_weight', default=0.26, type=float,
                    help='GLU残差连接权重')

# 学习采样参数
parser.add_argument('--use_learnable_sampling', action='store_true', default=False,
                    help='启用可学习采样权重')
parser.add_argument('--use_dynamic_difficulty', action='store_true', default=False,
                    help='启用动态难度评估')
parser.add_argument('--sampling_learning_rate', default=0.0011, type=float,
                    help='采样策略学习率')
parser.add_argument('--difficulty_weight', default=0.11, type=float,
                    help='难度权重')
# ========== 节点级融合参数（在现有参数后面添加） ==========
parser.add_argument('--use_node_level_fusion', action='store_true', default=True,
                    help='使用节点级自适应融合（保持节点差异）')
parser.add_argument('--node_fusion_dropout', default=0.13, type=float,
                    help='节点级融合的dropout率')

# 在parser中添加EHGCN相关参数
parser.add_argument('--use_EHGCN', action='store_true', default=False,
                    help='使用增强超图卷积网络（Enhanced Hypergraph GCN）')

# EHGCN专用参数
parser.add_argument('--ehgcn_num_layers', default=2, type=int,
                    help='EHGCN层数')
parser.add_argument('--ehgcn_num_heads', default=4, type=int,
                    help='EHGCN注意力头数')
parser.add_argument('--ehgcn_dropout', default=0.1, type=float,
                    help='EHGCN dropout率')
parser.add_argument('--ehgcn_use_residual', action='store_true', default=True,
                    help='EHGCN是否使用残差连接')

# 生物约束相关参数
parser.add_argument('--bio_constraint_weight', default=0.3, type=float,
                    help='生物学约束权重')
parser.add_argument('--bio_score_threshold', default=0.5, type=float,
                    help='生物学合理性评分阈值')

# 五维困难度量化参数
parser.add_argument('--use_complete_difficulty', action='store_true', default=True,
                    help='使用完整五维困难度量化体系')
parser.add_argument('--difficulty_similarity_threshold', default=0.5, type=float,
                    help='聚类系数计算的相似性阈值')
parser.add_argument('--difficulty_weight_update', action='store_true', default=True,
                    help='启用困难度权重参数更新')

# ========== 解析参数 ==========
args = parser.parse_args()

# ========== 参数后处理和验证 ==========
if args.use_node_level_fusion:
    # 如果启用节点级融合，自动禁用旧的自适应融合避免冲突
    if hasattr(args, 'use_adaptive_fusion'):
        args.use_adaptive_fusion = False
    print("✅ 启用节点级融合，自动禁用旧自适应融合")
else:
    print("📌 使用原有融合策略")

# ========== 融合dropout参数统一 ==========
if not hasattr(args, 'fusion_dropout'):
    args.fusion_dropout = args.node_fusion_dropout
# 兼容性处理：如果使用focal_loss标志，则设置loss_type
if args.focal_loss and args.loss_type == 'bce':
    args.loss_type = 'focal'

# 动态路径生成（简化版）
def generate_config_name():
    """生成配置名称（简化版）"""
    parts = []

    # 基础配置
    parts.append(f'h{args.hidden_feats}')
    parts.append(f'l{args.num_layer}')
    parts.append(f'lr{args.learning_rate:.0e}')
    parts.append(f'bs{args.batch_size}')
    parts.append(f'dp{int(args.dropout * 100)}')

    # 聚合策略
    if args.aggregate_type != 'mean':
        parts.append(f'ag{args.aggregate_type}')

    # 通道配置
    channels = []
    if args.use_original_channel:
        channels.append('orig')
    if args.use_core_channel:
        channels.append('core')

    if args.use_transformer:
        channels.append('trans')

    if len(channels) > 1:
        channel_str = "_".join(channels)
        # 简化的融合策略标识
        if args.use_adaptive_fusion:
            channel_str += '_adaptive'
        else:
            channel_str += '_simple'
        parts.append(f'ch{channel_str}')

    # 优化功能标识
    enhancements = []
    if args.use_adaptive_fusion and len(channels) > 1:
        enhancements.append('adaptive')

    if args.use_enhanced_sampling:
        enhancements.append('sampling')

    if args.use_glu_activation:
        enhancements.append('glu')

    if enhancements:
        parts.append('_'.join(enhancements))



    if args.use_metapath_augmentation_lnc:
        parts.append('mp_aug')

    # 损失函数
    if args.loss_type != 'bce':
        parts.append(args.loss_type)

    return '_'.join(parts)


# 生成保存路径
config_name = generate_config_name()
args.saved_path = f'result/{args.dataset}/simplified_{config_name}_seed{args.seed}'


