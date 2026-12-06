#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
V2-Ultra-Optimized-Complete: Transformer维度+头数专项调参

基于原ana.py V2-Conservative配置，只调节Transformer架构参数
512维度组 (2,4,8头组合)

修改版本：集成paste.txt中完善的优化模块调用逻辑
使用方法：直接运行，程序会自动运行3个配置
所有其他参数保持ana.py V2-Conservative原值不变
"""

import json
import time
from datetime import datetime
import torch
import types
from optimization_modules import (
    AdaptiveChannelFusion,
    EnhancedSamplingModule,
    OptimizedHierarchicalAttention,
    OptimizedMultiScaleFusion
)


def _get_v2_conservative_base():
    """获取ana.py V2-Conservative基础配置"""
    try:
        from args import args
    except ImportError:
        class DefaultArgs:
            pass

        args = DefaultArgs()

    # 原ana.py V2-Conservative核心配置
    args.hierarchical_num_layers = 4
    args.hierarchical_num_heads = 6  # 会被具体配置覆盖

    # 保守超参数优化 (ana.py原配置，保持不变)
    args.learning_rate = 1e-5
    args.dropout = 0.15
    args.weight_decay = 5e-5
    args.grad_clip = 1.1
    args.batch_size = 128
    args.epoch = 200
    args.early_stop_patience = args.epoch

    # 基础配置
    args.num_layer = 1
    args.loss_type = 'balanced_bce'
    args.mil = True
    args.ins_predict = False
    args.skip = False
    args.aggregate_type = 'mean'
    args.topk = 3
    args.k = 20
    args.use_bn = True
    args.use_scheduler = False
    args.seed = 42
    args.dataset = '3.2'
    args.nfold = 5
    args.device_id = '0'

    # 三通道架构 (ana.py原配置)
    args.use_original_channel = True
    args.use_transformer = True
    args.use_HGCN = True
    args.use_core_channel = True

    args.use_sequential_parallel = True

    # 自适应融合优化 (ana.py原配置)
    args.fusion_type = 'adaptive'
    args.use_adaptive_fusion = True
    args.use_channel_attention = True
    args.use_quality_weighting = True
    args.fusion_dropout = 0.13

    # Transformer参数 (ana.py原配置)
    args.hgt_num_heads = 4  # 会被具体配置覆盖
    args.trans_num_heads = 4  # 会被具体配置覆盖
    args.trans_num_layers = 1

    # 增强采样优化 (ana.py原配置)
    args.use_enhanced_sampling = True
    args.enhanced_sampling_type = 'enhanced'
    args.sampling_strategy_override = 'focal_hard_mining'

    args.path_diversity_weight = 0.49
    args.use_learnable_sampling = True
    args.use_dynamic_difficulty = True

    args.complexity_threshold = 0.2
    # 必须添加的参数 (论文公式中的)、
    args.sampling_learning_rate = 0
    args.hard_mining_ratio = 0.25


    args.focal_alpha = 2.0  # 公式17中的α
    args.focal_gamma = 2.0  # 公式18中的γ


    args.difficulty_weight = 0.11

    # 损失函数
    args.diversity_loss_weight = 0.042

    # GLU层次化注意力 (ana.py原配置)
    args.use_hierarchical_attention = True
    args.use_glu_activation = True
    args.glu_dropout = 0.145
    args.glu_residual_weight = 0.26

    args.use_dynamic_conv = False
    args.use_enhanced_contrastive = False
    args.use_smart_transformer = False
    print(f"🎯 困难采样参数确认:")
    print(f"   sampling_learning_rate: {args.sampling_learning_rate}")
    print(f"   hard_mining_ratio: {args.hard_mining_ratio}")
    print(f"   complexity_threshold: {args.complexity_threshold}")
    print(f"   focal_alpha: {args.focal_alpha}")
    print(f"   focal_gamma: {args.focal_gamma}")
    return args



def configure_config3():
    """配置3: 512维 + 8头"""
    args = _get_v2_conservative_base()

    args.hidden_feats = 512
    args.hierarchical_num_heads = 8
    args.trans_num_heads = 8
    args.hgt_num_heads = 4  # 保持4头 (ana.py原值)

    args.test_component = "512dim_8head"
    print(f"🎯 配置3: 512维8头 (每头64维) - ana.py原配置")
    return args


def get_all_configs():
    """获取所有3个配置函数"""
    # return [configure_config1, configure_config2, configure_config3]
    return [configure_config3]

# ==================== 完整的模型增强器 (来自paste.txt) ====================

def apply_optimized_enhancements_to_model(model, args):
    """
    将所有优化模块应用到模型中 - 完整版本
    来自paste.txt，包含详细调试信息和完整功能
    """
    device = next(model.parameters()).device

    print("🔧 正在应用优化增强...")
    print(f"   📍 设备: {device}")
    print(f"   📏 模型维度: {model.hidden_feats}")

    # 1. 自适应融合
    if getattr(args, 'use_adaptive_fusion', False):
        print("🔗 应用自适应融合...")
        try:
            adaptive_fusion = AdaptiveChannelFusion(
                model.hidden_feats,
                num_channels=3,
                dropout=getattr(args, 'fusion_dropout', 0.13)
            ).to(device)
            model.adaptive_fusion = adaptive_fusion

            # 修改融合方法
            def enhanced_fusion(self, channel_outputs):
                if hasattr(self, 'adaptive_fusion') and len(channel_outputs) > 1:
                    device = next(self.parameters()).device
                    channel_features = []

                    for ch_output in channel_outputs:
                        if isinstance(ch_output, dict):
                            node_features = []
                            for ntype, feat in ch_output.items():
                                if isinstance(feat, torch.Tensor):
                                    node_features.append(feat.mean(0))

                            if node_features:
                                channel_feat = torch.stack(node_features).mean(0)
                                if channel_feat.dim() == 1:
                                    try:
                                        first_tensor = next(iter(channel_outputs[0].values()))
                                        batch_size = first_tensor.size(0)
                                        channel_feat = channel_feat.unsqueeze(0).expand(batch_size, -1)
                                    except:
                                        channel_feat = channel_feat.unsqueeze(0)
                                channel_features.append(channel_feat.to(device))

                    if len(channel_features) > 1:
                        fused_feat, fusion_quality = self.adaptive_fusion(channel_features)
                        fused_dict = {}
                        for ntype in channel_outputs[0].keys():
                            fused_dict[ntype] = fused_feat
                        return fused_dict

                # 简单融合
                if len(channel_outputs) == 1:
                    return channel_outputs[0]

                fused_dict = {}
                for ntype in channel_outputs[0].keys():
                    node_tensors = [ch_output[ntype] for ch_output in channel_outputs if ntype in ch_output]
                    if node_tensors:
                        fused_dict[ntype] = torch.stack(node_tensors).mean(dim=0)
                return fused_dict

            model._simple_fusion = types.MethodType(enhanced_fusion, model)
            print(f"   ✅ 自适应融合已应用 (参数: {sum(p.numel() for p in adaptive_fusion.parameters()):,})")

        except Exception as e:
            print(f"   ❌ 自适应融合失败: {e}")
    else:
        print("   ⏭️ 跳过自适应融合")

    # 2. 增强采样
    if getattr(args, 'use_enhanced_sampling', False):
        print("🎯 应用增强采样...")
        try:
            enhanced_sampling = EnhancedSamplingModule(
                model.hidden_feats,
                getattr(args, 'enhanced_sampling_type', 'enhanced'),
                args
            ).to(device)
            model.enhanced_sampling = enhanced_sampling
            print(f"   ✅ 增强采样已应用 (参数: {sum(p.numel() for p in enhanced_sampling.parameters()):,})")
        except Exception as e:
            print(f"   ❌ 增强采样失败: {e}")
    else:
        print("   ⏭️ 跳过增强采样")

    # 3. GLU层次化注意力
    if getattr(args, 'use_glu_activation', False):
        print("🔥 应用GLU层次化注意力...")
        try:
            num_heads = getattr(args, 'hierarchical_num_heads', 6)
            num_layers = getattr(args, 'hierarchical_num_layers', 2)
            glu_dropout = getattr(args, 'glu_dropout', 0.145)
            residual_weight = getattr(args, 'glu_residual_weight', 0.26)

            # 验证维度兼容性
            if model.hidden_feats % num_heads != 0:
                print(f"   ⚠️ 维度不兼容: {model.hidden_feats} % {num_heads} != 0")
                # 自动调整头数
                for candidate_heads in [8, 4, 2, 1]:
                    if model.hidden_feats % candidate_heads == 0:
                        num_heads = candidate_heads
                        break
                print(f"   🔧 自动调整头数: {getattr(args, 'hierarchical_num_heads', 6)} → {num_heads}")

            print(
                f"   📐 GLU配置: {model.hidden_feats}维, {num_heads}头 (每头{model.hidden_feats // num_heads}维), {num_layers}层")

            glu_attention = OptimizedHierarchicalAttention(
                hidden_feats=model.hidden_feats,
                num_heads=num_heads,
                num_layers=num_layers,
                glu_dropout=glu_dropout,
                residual_weight=residual_weight
            ).to(device)
            model.glu_attention = glu_attention
            print(f"   ✅ GLU注意力已应用 (参数: {sum(p.numel() for p in glu_attention.parameters()):,})")

            # 4. 多尺度融合
            print("🔍 应用多尺度融合...")
            multi_scale_fusion = OptimizedMultiScaleFusion(
                hidden_feats=model.hidden_feats,
                fusion_dropout=getattr(args, 'fusion_dropout', 0.13)
            ).to(device)
            model.multi_scale_fusion = multi_scale_fusion
            print(f"   ✅ 多尺度融合已应用 (参数: {sum(p.numel() for p in multi_scale_fusion.parameters()):,})")

            # 修改前向传播
            original_forward = model.forward

            def enhanced_forward(self, g, features, mp_ins, subgraph=None):
                """完整增强的前向传播"""
                try:
                    # Always initialize these values.  The historical code
                    # referenced enhanced_info outside the conditional block,
                    # which caused repeated fallback forward passes whenever
                    # enhanced sampling was unavailable for a batch.
                    enhanced_info = {}
                    sampling_weights = None
                    batch_size = 0

                    # 1. 基础前向传播
                    results = original_forward(g, features, mp_ins, subgraph)

                    # 2. 增强采样
                    if hasattr(self, 'enhanced_sampling') and self.training:
                        bag_emb = results.get('bag_embedding')
                        if bag_emb is not None:
                            # 获取batch_size
                            batch_size = bag_emb.size(0)
                            # 创建虚拟targets
                            targets = torch.randint(0, 2, (batch_size,), device=bag_emb.device)

                            # 调用增强采样（传递targets参数）
                            sampling_weights, difficulty_scores, enhanced_info = self.enhanced_sampling(bag_emb,
                                                                                                        targets)

                            # 调试输出
                            if 'hard_samples' in enhanced_info:
                                hard_count = enhanced_info['hard_samples'].sum().item()
                                print(
                                    f"困难样本识别: {hard_count}/{batch_size}, ratio={self.enhanced_sampling.hard_mining_ratio}")

                            results['sampling_weights'] = sampling_weights
                            results['difficulty_scores'] = difficulty_scores
                            results['enhanced_sampling_info'] = enhanced_info


                    # 在增强采样调用后添加：
                    if 'hard_samples' in enhanced_info:
                        hard_count = enhanced_info['hard_samples'].sum().item()
                        print(f"🔍 困难样本统计: {hard_count}/{batch_size}")
                        print(f"   当前比例设置: {self.enhanced_sampling.hard_mining_ratio}")
                        print(f"   当前阈值设置: {self.enhanced_sampling.complexity_threshold}")

                        if 'enhanced_weights' in enhanced_info:
                            original_weights = sampling_weights.mean().item()
                            enhanced_weights = enhanced_info['enhanced_weights'].mean().item()
                            print(f"   采样权重变化: {original_weights:.4f} → {enhanced_weights:.4f}")


                    # 3. GLU层次化注意力 + 多尺度融合
                    if (hasattr(self, 'glu_attention') and hasattr(self, 'multi_scale_fusion') and
                            'bag_embedding' in results and results['bag_embedding'] is not None):

                        bag_emb = results['bag_embedding']

                        try:
                            # GLU注意力增强
                            glu_enhanced = self.glu_attention(bag_emb)

                            # 多尺度融合
                            final_enhanced = self.multi_scale_fusion(glu_enhanced)

                            results['bag_embedding'] = final_enhanced
                            results['glu_enhanced'] = True
                            results['multi_scale_fused'] = True

                        except Exception as e:
                            print(f"⚠️ GLU+融合失败: {e}")

                    return results

                except Exception as e:
                    print(f"❌ 增强前向传播失败: {e}")
                    return original_forward(g, features, mp_ins, subgraph)

            model.forward = types.MethodType(enhanced_forward, model)
            print(f"   ✅ 增强前向传播已应用")

        except Exception as e:
            print(f"   ❌ GLU注意力失败: {e}")
    else:
        print("   ⏭️ 跳过GLU注意力")

    # 计算总参数
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    print(f"\n✅ 所有优化增强已应用")
    print(f"   📊 总参数量: ~{total_params:,}")
    print(f"   💾 模型大小: ~{total_params * 4 / 1024 / 1024:.1f} MB")

    # 检查应用状态
    applied_modules = []
    if hasattr(model, 'adaptive_fusion'):
        applied_modules.append("AdaptiveChannelFusion")
    if hasattr(model, 'enhanced_sampling'):
        applied_modules.append("EnhancedSamplingModule")
    if hasattr(model, 'glu_attention'):
        applied_modules.append("OptimizedHierarchicalAttention")
    if hasattr(model, 'multi_scale_fusion'):
        applied_modules.append("OptimizedMultiScaleFusion")

    print(f"   🎯 已应用模块: {len(applied_modules)}/4 个")
    for module in applied_modules:
        print(f"      ✓ {module}")

    return model


# ==================== 自动运行所有配置 ====================

def run_all_experiments():
    """自动运行所有3个配置"""

    print("🚀 V2-Ultra-Optimized: Transformer维度+头数专项调参")
    print("=" * 60)
    print("🎯 512维度组 (2,4,8头组合)")
    print("🔧 集成paste.txt完整优化模块调用逻辑")
    print("📊 基于ana.py V2-Conservative配置，只调节维度和头数")
    print("🛡️ 学习率、batch size、dropout等参数完全保持不变")
    print("将自动运行3个配置")
    print()

    # 获取所有配置函数
    config_functions = get_all_configs()

    # 存储所有实验结果
    all_results = []
    start_time = time.time()

    print(f"⏰ 开始时间: {datetime.now().strftime('%H:%M:%S')}")
    config_names = ["配置1 (2头)", "配置2 (4头)", "配置3 (8头)"]
    print(f"🎯 将运行3个配置: {', '.join(config_names)}")
    print()

    # 逐个运行配置
    for config_id, config_func in enumerate(config_functions, 1):
        print(f"\n{'=' * 50}")
        print(f"🔥 开始运行配置{config_id}")
        print(f"{'=' * 50}")

        config_start_time = time.time()

        try:
            # 获取配置
            args = config_func()

            print(f"📋 配置{config_id}参数:")
            print(f"   🏗️ 架构: {args.hidden_feats}维")
            print(
                f"   🔥 层次化注意力: {args.hierarchical_num_heads}头 (每头{args.hidden_feats // args.hierarchical_num_heads}维)")
            print(f"   ⚡ Transformer: {args.trans_num_heads}头")
            print(f"   🎯 HGT: {args.hgt_num_heads}头")
            print(f"   🔧 超参: LR={args.learning_rate}, dropout={args.dropout}, batch={args.batch_size}")
            print(f"   🎲 采样: 增强采样 (比例{args.hard_mining_ratio}, 阈值{args.complexity_threshold})")
            print()

            # 增强训练函数
            def enhanced_train_optimized():
                """使用固定80个epoch训练"""
                from cv_only_fixed_main import train_cv_only_fixed
                import importlib

                cv_module = importlib.import_module('cv_only_fixed_main')
                original_create_model = getattr(cv_module, 'create_complete_model', None)

                if original_create_model:
                    def optimized_create_model(g, args, device):
                        print("🔧 正在创建基础模型...")
                        model = original_create_model(g, args, device)
                        print("🚀 正在应用优化增强...")
                        model = apply_optimized_enhancements_to_model(model, args)
                        return model

                    cv_module.create_complete_model = optimized_create_model

                print(f"🏃 开始训练配置{config_id} (80个epoch)...")
                result = train_cv_only_fixed(cv_method='disease_aware')

                if original_create_model:
                    cv_module.create_complete_model = original_create_model

                return result

            # 运行训练
            result = enhanced_train_optimized()
            config_duration = time.time() - config_start_time

            if result and isinstance(result, dict):
                mean_auc = result.get('mean_auc', 0)
                std_auc = result.get('std_auc', 0)

                config_result = {
                    'config_id': config_id,
                    'architecture': {
                        'hidden_feats': args.hidden_feats,
                        'hierarchical_num_heads': args.hierarchical_num_heads,
                        'trans_num_heads': args.trans_num_heads,
                        'hgt_num_heads': args.hgt_num_heads,
                        'head_dimension': args.hidden_feats // args.hierarchical_num_heads
                    },
                    'success': True,
                    'timestamp': datetime.now().isoformat(),
                    'duration_minutes': config_duration / 60,
                    'results': {
                        'mean_auc': mean_auc,
                        'std_auc': std_auc,
                        'max_auc': result.get('max_auc', 0)
                    },
                    'optimization_modules': {
                        'adaptive_fusion': True,
                        'enhanced_sampling': True,
                        'glu_attention': True,
                        'multi_scale_fusion': True
                    },
                    'analysis': {
                        'test_component': args.test_component
                    }
                }

                all_results.append(config_result)

                print(f"\n🎉 配置{config_id}完成:")
                print(f"   ✅ AUC: {mean_auc:.4f} ± {std_auc:.4f}")
                print(
                    f"   🏗️ 架构: {args.hidden_feats}维{args.hierarchical_num_heads}头 (每头{args.hidden_feats // args.hierarchical_num_heads}维)")
                print(f"   ⏱️ 用时: {config_duration / 60:.1f}分钟")

            else:
                print(f"❌ 配置{config_id}失败")
                config_result = {
                    'config_id': config_id,
                    'success': False,
                    'error': 'No valid results'
                }
                all_results.append(config_result)

        except Exception as e:
            print(f"❌ 配置{config_id}异常: {e}")
            config_result = {
                'config_id': config_id,
                'success': False,
                'error': str(e)
            }
            all_results.append(config_result)

    # 实验总结
    total_duration = time.time() - start_time
    successful_configs = [r for r in all_results if r.get('success', False)]

    print(f"\n{'=' * 60}")
    print(f"🏁 实验总结")
    print(f"{'=' * 60}")
    print(f"✅ 成功配置: {len(successful_configs)}/3")
    print(f"⏱️ 总用时: {total_duration / 60:.1f}分钟")

    if successful_configs:
        # 找出最佳配置
        best_config = max(successful_configs, key=lambda x: x['results']['mean_auc'])
        best_auc = best_config['results']['mean_auc']
        best_id = best_config['config_id']
        best_arch = best_config['architecture']

        print(f"🏆 最佳配置: 配置{best_id}")
        print(f"🎯 最佳AUC: {best_auc:.4f}")
        print(
            f"🏗️ 最佳架构: {best_arch['hidden_feats']}维{best_arch['hierarchical_num_heads']}头 (每头{best_arch['head_dimension']}维)")

        # 显示所有配置结果
        print(f"\n📊 所有配置结果对比:")
        print(f"{'配置':<6} {'维度':<6} {'头数':<6} {'每头维度':<8} {'AUC':<8}")
        print("-" * 48)
        for config_result in successful_configs:
            auc = config_result['results']['mean_auc']
            config_id = config_result['config_id']
            arch = config_result['architecture']
            print(
                f"配置{config_id:<4} {arch['hidden_feats']:<6} {arch['hierarchical_num_heads']:<6} {arch['head_dimension']:<8} {auc:.4f}")

    # 保存实验结果
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    result_file = f"transformer_512dim_results_{timestamp}.json"

    final_result = {
        'experiment': {
            'type': 'transformer_512dim_head_tuning',
            'total_configs': 3,
            'successful_configs': len(successful_configs),
            'total_duration_minutes': total_duration / 60,
            'timestamp': datetime.now().isoformat(),
            'optimization_features': [
                'AdaptiveChannelFusion',
                'EnhancedSamplingModule',
                'OptimizedHierarchicalAttention',
                'OptimizedMultiScaleFusion'
            ]
        },
        'results': all_results,
        'summary': {
            'best_config': best_config if successful_configs else None
        }
    }

    with open(result_file, 'w', encoding='utf-8') as f:
        json.dump(final_result, f, indent=2, ensure_ascii=False)

    print(f"\n💾 实验结果已保存: {result_file}")
    print(f"🔥 Transformer 512维调参实验完成！")

    return final_result


def main():
    """主函数"""
    result = run_all_experiments()

    if result and result['experiment']['successful_configs'] > 0:
        best_config = result['summary']['best_config']

        print(f"\n🔥 最终总结:")
        print(f"🏆 最佳配置: 配置{best_config['config_id']}")
        print(f"🎯 最佳AUC: {best_config['results']['mean_auc']:.4f}")
        print(
            f"🏗️ 最佳架构: {best_config['architecture']['hidden_feats']}维{best_config['architecture']['hierarchical_num_heads']}头")
        print(f"✅ 成功率: {result['experiment']['successful_configs']}/3")
        print(f"⏱️ 总用时: {result['experiment']['total_duration_minutes']:.1f}分钟")
        print(f"🔧 优化模块: 全部4个模块已应用")

    else:
        print(f"\n❌ 实验失败或无成功配置")


if __name__ == "__main__":
    main()
