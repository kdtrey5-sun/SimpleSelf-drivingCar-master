#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Chapter 4 RQ2 Visualization: Batch Size Sensitivity Analysis

Research Questions:
- RQ2.1: 在不同 batch size 下，buffer size 的相对性能排名是否一致？
- RQ2.2: Buffer size 和 batch size 是否存在显著交互效应？

Usage:
    python plot_chapter4.py --csv ./v5_exp_data/chapter4/rb133k/grid_summary.csv --output ./plots/rq2
"""

import argparse
import os
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from collections import defaultdict
from typing import Dict, List, Tuple
import csv
from scipy import stats as scipy_stats
from scipy.stats import spearmanr, kendalltau
try:
    import statsmodels.api as sm
    from statsmodels.formula.api import ols
    from statsmodels.stats.anova import anova_lm
    HAS_STATSMODELS = True
except ImportError:
    HAS_STATSMODELS = False
    print("[WARN] statsmodels not available, using manual ANOVA calculation")

# 设置绘图风格
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")
COLORS = plt.cm.tab10.colors


def metric_higher_is_better(metric: str) -> bool:
    """Return True if higher metric values mean better performance."""
    lower_is_better = {
        'episodes_to_convergence',
        'samples_to_convergence',
        'avg_loss',
        'update_loss_variance',
        'loss_variance_last100',
    }
    return metric not in lower_is_better


def interpret_eta2(eta2: float) -> str:
    """Heuristic interpretation of eta-squared effect size."""
    if eta2 < 0.01:
        return 'negligible'
    if eta2 < 0.06:
        return 'small'
    if eta2 < 0.14:
        return 'medium'
    return 'large'


def load_grid_data(csv_path: str) -> Tuple[List[Dict], List[int], List[int]]:
    """加载 grid_summary.csv 数据"""
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"CSV file not found: {csv_path}")

    int_fields = {
        'buffer_size', 'batch_size', 'rep', 'episodes', 'successes',
        'episodes_to_convergence', 'samples_to_convergence',
        'total_samples_collected', 'buffer_capacity', 'final_buffer_occupancy',
        'samples_dropped_overwritten', 'effective_learn_starts',
        'first_success_episode', 'samples_at_first_success', 'eps_min_reached_at_samples',
        'learning_steps_to_first_success',
    }
    float_fields = {
        'success_rate', 'avg_score', 'std_score', 'avg_loss',
        'avg_epsilon', 'avg_tries', 'tries_std',
        'update_loss_variance', 'loss_variance_last100',
        'update_loss_variance_last100', 'td_mean_last100', 'td_std_last100',
        'time_min', 'episodes_per_min', 'avg_samples_per_episode',
        'mem_start_mb', 'mem_end_mb', 'mem_peak_mb',
    }

    def _is_na(v: str) -> bool:
        return v in ['N/A', 'None', '']

    def _to_int(v: str):
        if _is_na(v):
            return None
        try:
            return int(float(v))
        except Exception:
            return None

    def _to_float(v: str):
        if _is_na(v):
            return None
        try:
            return float(v)
        except Exception:
            return None
    
    data = []
    with open(csv_path, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            # 转换数据类型
            processed_row = {}
            for key, value in row.items():
                if value is None or _is_na(value):
                    processed_row[key] = None
                elif key in int_fields:
                    processed_row[key] = _to_int(value)
                elif key in float_fields:
                    processed_row[key] = _to_float(value)
                else:
                    # 尝试自动解析数值（避免遗漏导致后续 np.mean 报错）
                    v_num = _to_float(value)
                    processed_row[key] = v_num if v_num is not None else value
            data.append(processed_row)
    
    # 提取唯一的 buffer sizes 和 batch sizes
    buffer_sizes = sorted(list(set(row['buffer_size'] for row in data if row['buffer_size'])))
    batch_sizes = sorted(list(set(row['batch_size'] for row in data if row['batch_size'])))
    
    print(f"[Data] Loaded {len(data)} runs")
    print(f"[Data] Buffer sizes: {buffer_sizes}")
    print(f"[Data] Batch sizes: {batch_sizes}")
    print(f"[Data] Repeats per config: {len([d for d in data if d['buffer_size']==buffer_sizes[0] and d['batch_size']==batch_sizes[0]])}")
    
    return data, buffer_sizes, batch_sizes


def compute_statistics(data: List[Dict], buffer_sizes: List[int], batch_sizes: List[int], 
                       metric: str = 'success_rate') -> Dict:
    """计算每个 (buffer_size, batch_size) 组合的统计量"""
    stats_dict = defaultdict(lambda: {'values': [], 'mean': 0, 'std': 0})
    
    for row in data:
        key = (row['buffer_size'], row['batch_size'])
        value = row.get(metric)
        if value is not None:
            stats_dict[key]['values'].append(value)
    
    # 计算均值和标准差
    for key in stats_dict:
        values = stats_dict[key]['values']
        stats_dict[key]['mean'] = np.mean(values)
        stats_dict[key]['std'] = np.std(values, ddof=1) if len(values) > 1 else 0
        stats_dict[key]['count'] = len(values)
    
    return dict(stats_dict)


def plot_interaction_heatmap(data: List[Dict], buffer_sizes: List[int], batch_sizes: List[int],
                             metric: str, output_dir: str, title_suffix: str = '') -> str:
    """交互热力图：展示 buffer × batch 的性能"""
    stats = compute_statistics(data, buffer_sizes, batch_sizes, metric)
    
    # 构建矩阵 (rows=buffer_sizes, cols=batch_sizes)
    matrix = np.zeros((len(buffer_sizes), len(batch_sizes)))
    for i, buf in enumerate(buffer_sizes):
        for j, bat in enumerate(batch_sizes):
            matrix[i, j] = stats.get((buf, bat), {}).get('mean', np.nan)
    
    plt.figure(figsize=(12, 8))
    sns.heatmap(matrix, 
                xticklabels=batch_sizes,
                yticklabels=buffer_sizes,
                annot=True, 
                fmt='.3f', 
                cmap='YlGnBu',
                cbar_kws={'label': metric},
                linewidths=1,
                linecolor='gray')
    
    plt.title(f'Interaction Heatmap: {metric}{title_suffix}', fontsize=14, fontweight='bold')
    plt.xlabel('Batch Size', fontsize=12, fontweight='bold')
    plt.ylabel('Buffer Size', fontsize=12, fontweight='bold')
    plt.tight_layout()
    
    output_path = os.path.join(output_dir, f'heatmap_{metric}.png')
    plt.savefig(output_path, dpi=200, bbox_inches='tight')
    plt.close()
    
    print(f"[Plot] Saved heatmap: {output_path}")
    return output_path


def plot_interaction_lines(data: List[Dict], buffer_sizes: List[int], batch_sizes: List[int],
                           metric: str, output_dir: str) -> str:
    """交互线图：每条线代表一个 buffer size，横轴为 batch size"""
    stats = compute_statistics(data, buffer_sizes, batch_sizes, metric)
    
    plt.figure(figsize=(14, 8))
    
    for i, buf_size in enumerate(buffer_sizes):
        means = []
        stds = []
        valid_batches = []
        
        for bat_size in batch_sizes:
            stat = stats.get((buf_size, bat_size))
            if stat and stat['count'] > 0:
                means.append(stat['mean'])
                stds.append(stat['std'])
                valid_batches.append(bat_size)
        
        if means:
            plt.errorbar(valid_batches, means, yerr=stds, 
                        marker='o', markersize=10, linewidth=2.5, capsize=6,
                        label=f'Buffer={buf_size:,}', alpha=0.85, color=COLORS[i % len(COLORS)])
    
    plt.xlabel('Batch Size', fontsize=13, fontweight='bold')
    plt.ylabel(f'{metric} (mean ± std)', fontsize=13, fontweight='bold')
    plt.title(f'Interaction Plot: {metric} vs Batch Size by Buffer Size', 
             fontsize=14, fontweight='bold', pad=15)
    plt.legend(loc='best', fontsize=11, framealpha=0.9)
    plt.grid(True, alpha=0.3, linestyle='--')
    plt.xscale('log')
    plt.xticks(batch_sizes, [str(b) for b in batch_sizes])
    
    output_path = os.path.join(output_dir, f'interaction_lines_{metric}.png')
    plt.tight_layout()
    plt.savefig(output_path, dpi=200, bbox_inches='tight')
    plt.close()
    
    print(f"[Plot] Saved interaction lines: {output_path}")
    return output_path


def plot_interaction_lines_reversed(data: List[Dict], buffer_sizes: List[int], batch_sizes: List[int],
                                   metric: str, output_dir: str) -> str:
    """反向交互线图：每条线代表一个 batch size，横轴为 buffer size"""
    stats = compute_statistics(data, buffer_sizes, batch_sizes, metric)
    
    plt.figure(figsize=(14, 8))
    
    for i, bat_size in enumerate(batch_sizes):
        means = []
        stds = []
        valid_buffers = []
        
        for buf_size in buffer_sizes:
            stat = stats.get((buf_size, bat_size))
            if stat and stat['count'] > 0:
                means.append(stat['mean'])
                stds.append(stat['std'])
                valid_buffers.append(buf_size)
        
        if means:
            plt.errorbar(valid_buffers, means, yerr=stds,
                        marker='s', markersize=10, linewidth=2.5, capsize=6,
                        label=f'Batch={bat_size}', alpha=0.85, color=COLORS[i % len(COLORS)])
    
    plt.xlabel('Buffer Size', fontsize=13, fontweight='bold')
    plt.ylabel(f'{metric} (mean ± std)', fontsize=13, fontweight='bold')
    plt.title(f'Interaction Plot: {metric} vs Buffer Size by Batch Size',
             fontsize=14, fontweight='bold', pad=15)
    plt.legend(loc='best', fontsize=11, framealpha=0.9)
    plt.grid(True, alpha=0.3, linestyle='--')
    plt.xscale('log')
    plt.xticks(buffer_sizes, [f'{b//1000}K' if b >= 1000 else str(b) for b in buffer_sizes])
    
    output_path = os.path.join(output_dir, f'interaction_lines_reversed_{metric}.png')
    plt.tight_layout()
    plt.savefig(output_path, dpi=200, bbox_inches='tight')
    plt.close()
    
    print(f"[Plot] Saved reversed interaction lines: {output_path}")
    return output_path


def compute_spearman_correlation(data: List[Dict], buffer_sizes: List[int], 
                                batch_sizes: List[int], metric: str) -> Dict:
    """
    RQ2.1: 计算不同 batch size 下 buffer size 排名的 Spearman 相关系数
    
    如果相关系数高（> 0.7），说明 buffer 的相对性能在不同 batch 下保持一致
    """
    stats = compute_statistics(data, buffer_sizes, batch_sizes, metric)
    
    higher_is_better = metric_higher_is_better(metric)

    # 为每个 batch size 计算 buffer 的排名
    rankings = {}
    for bat_size in batch_sizes:
        buf_means = []
        for buf_size in buffer_sizes:
            stat = stats.get((buf_size, bat_size))
            if stat and stat['count'] > 0:
                buf_means.append((buf_size, stat['mean']))
        
        # 按性能排序（success_rate/avg_score 越高越好；episodes_to_convergence 越低越好）
        buf_means.sort(key=lambda x: x[1], reverse=higher_is_better)
        rankings[bat_size] = {buf: rank+1 for rank, (buf, _) in enumerate(buf_means)}
    
    # 计算所有 batch size 对之间的相关性（Spearman + Kendall）
    correlations = []
    taus = []
    spearman_pairs = []
    kendall_pairs = []
    
    for i, bat1 in enumerate(batch_sizes):
        for bat2 in batch_sizes[i+1:]:
            # 提取共同的 buffer sizes
            common_bufs = set(rankings[bat1].keys()) & set(rankings[bat2].keys())
            if len(common_bufs) < 3:  # 至少需要 3 个点
                continue
            
            rank1 = [rankings[bat1][buf] for buf in sorted(common_bufs)]
            rank2 = [rankings[bat2][buf] for buf in sorted(common_bufs)]
            
            rho, p_value = spearmanr(rank1, rank2)
            correlations.append(rho)
            spearman_pairs.append({
                'batch1': bat1,
                'batch2': bat2,
                'rho': float(rho) if rho is not None else np.nan,
                'p_value': float(p_value) if p_value is not None else np.nan,
                'significant': (p_value is not None) and (p_value < 0.05),
                'n_common': int(len(common_bufs)),
            })

            tau, p_tau = kendalltau(rank1, rank2)
            taus.append(tau)
            kendall_pairs.append({
                'batch1': bat1,
                'batch2': bat2,
                'tau': float(tau) if tau is not None else np.nan,
                'p_value': float(p_tau) if p_tau is not None else np.nan,
                'significant': (p_tau is not None) and (p_tau < 0.05),
                'n_common': int(len(common_bufs)),
            })
    
    avg_rho = np.nanmean(correlations) if correlations else 0.0
    avg_tau = np.nanmean(taus) if taus else 0.0
    sig_ratio = (
        sum(1 for p in spearman_pairs if p['significant']) / len(spearman_pairs)
        if spearman_pairs else 0.0
    )
    # “一致”判定：rho 足够高，并且大多数配对显著
    rankings_consistent = (avg_rho > 0.7) and (sig_ratio >= 0.8)
    
    result = {
        'metric': metric,
        'higher_is_better': higher_is_better,
        'spearman_pairs': spearman_pairs,
        'kendall_pairs': kendall_pairs,
        'avg_rho': avg_rho,
        'avg_tau': avg_tau,
        'significant_ratio': sig_ratio,
        'rankings_consistent': rankings_consistent,
        'all_rhos': correlations,
        'rankings': rankings,
    }
    
    return result


def plot_ranking_consistency(spearman_result: Dict, buffer_sizes: List[int], 
                            batch_sizes: List[int], metric: str, output_dir: str) -> str:
    """绘制排名一致性可视化"""
    rankings = spearman_result['rankings']
    
    # 创建排名矩阵
    rank_matrix = np.zeros((len(buffer_sizes), len(batch_sizes)))
    for i, buf in enumerate(buffer_sizes):
        for j, bat in enumerate(batch_sizes):
            rank_matrix[i, j] = rankings[bat].get(buf, np.nan)
    
    plt.figure(figsize=(12, 8))
    
    # 热力图显示排名（1=最好，值越大越差）
    sns.heatmap(rank_matrix,
                xticklabels=batch_sizes,
                yticklabels=[f'{b//1000}K' if b >= 1000 else str(b) for b in buffer_sizes],
                annot=True,
                fmt='.0f',
                cmap='RdYlGn_r',  # 反向色图：绿色=排名靠前
                cbar_kws={'label': 'Rank (1=Best)'},
                linewidths=1,
                linecolor='gray')
    
    plt.title(
        f'Buffer Size Ranking Consistency Across Batch Sizes\n'
        f'{metric} (Avg Spearman ρ = {spearman_result["avg_rho"]:.3f}, Avg Kendall τ = {spearman_result.get("avg_tau", 0.0):.3f})',
             fontsize=13, fontweight='bold')
    plt.xlabel('Batch Size', fontsize=12, fontweight='bold')
    plt.ylabel('Buffer Size', fontsize=12, fontweight='bold')
    
    output_path = os.path.join(output_dir, f'ranking_consistency_{metric}.png')
    plt.tight_layout()
    plt.savefig(output_path, dpi=200, bbox_inches='tight')
    plt.close()
    
    print(f"[Plot] Saved ranking consistency: {output_path}")
    return output_path


def compute_two_way_anova(data: List[Dict], metric: str) -> Dict:
    """
    RQ2.2: 双因素 ANOVA 分析 buffer × batch 交互效应
    
    H2.2: 批量与缓冲区弱交互 (η²_interaction < 0.1)
    
    返回主效应和交互效应的 η² (effect size)、F 统计量、p 值
    """
    # 准备数据
    values = []
    buffer_groups = []
    batch_groups = []
    
    for row in data:
        value = row.get(metric)
        if value is not None:
            values.append(value)
            buffer_groups.append(row['buffer_size'])
            batch_groups.append(row['batch_size'])
    
    values = np.array(values)
    buffer_groups = np.array(buffer_groups)
    batch_groups = np.array(batch_groups)
    
    # 计算总平均
    grand_mean = np.mean(values)
    n_total = len(values)
    
    # SS Total
    ss_total = np.sum((values - grand_mean) ** 2)
    
    # SS Buffer (主效应)
    buffer_means = {}
    buffer_counts = {}
    for buf in np.unique(buffer_groups):
        mask = buffer_groups == buf
        buffer_means[buf] = np.mean(values[mask])
        buffer_counts[buf] = np.sum(mask)
    
    ss_buffer = sum(buffer_counts[buf] * (buffer_means[buf] - grand_mean) ** 2 
                   for buf in buffer_means)
    
    # SS Batch (主效应)
    batch_means = {}
    batch_counts = {}
    for bat in np.unique(batch_groups):
        mask = batch_groups == bat
        batch_means[bat] = np.mean(values[mask])
        batch_counts[bat] = np.sum(mask)
    
    ss_batch = sum(batch_counts[bat] * (batch_means[bat] - grand_mean) ** 2
                  for bat in batch_means)
    
    # SS Interaction
    cell_means = {}
    cell_counts = {}
    for buf in np.unique(buffer_groups):
        for bat in np.unique(batch_groups):
            mask = (buffer_groups == buf) & (batch_groups == bat)
            if np.sum(mask) > 0:
                cell_means[(buf, bat)] = np.mean(values[mask])
                cell_counts[(buf, bat)] = np.sum(mask)
    
    ss_cells = sum(cell_counts[cell] * (cell_means[cell] - grand_mean) ** 2
                  for cell in cell_means)
    
    ss_interaction = ss_cells - ss_buffer - ss_batch
    
    # SS Error (within groups)
    ss_error = ss_total - ss_cells
    
    # Effect sizes (η²)
    eta2_buffer = ss_buffer / ss_total if ss_total > 0 else 0
    eta2_batch = ss_batch / ss_total if ss_total > 0 else 0
    eta2_interaction = ss_interaction / ss_total if ss_total > 0 else 0
    
    # F-statistics (自由度：支持不完全格子)
    unique_buffers = np.unique(buffer_groups)
    unique_batches = np.unique(batch_groups)
    n_buffers = len(unique_buffers)
    n_batches = len(unique_batches)

    df_buffer = n_buffers - 1
    df_batch = n_batches - 1

    n_cells = len(cell_means)
    df_cells = n_cells - 1
    df_interaction = max(0, df_cells - df_buffer - df_batch)
    df_error = max(0, n_total - n_cells)
    
    ms_buffer = ss_buffer / df_buffer if df_buffer > 0 else 0
    ms_batch = ss_batch / df_batch if df_batch > 0 else 0
    ms_interaction = ss_interaction / df_interaction if df_interaction > 0 else 0
    ms_error = ss_error / df_error if df_error > 0 else 0
    
    f_buffer = ms_buffer / ms_error if ms_error > 0 else np.nan
    f_batch = ms_batch / ms_error if ms_error > 0 else np.nan
    f_interaction = ms_interaction / ms_error if ms_error > 0 else np.nan
    
    # p-values
    from scipy.stats import f as f_dist
    p_buffer = 1 - f_dist.cdf(f_buffer, df_buffer, df_error) if not np.isnan(f_buffer) else np.nan
    p_batch = 1 - f_dist.cdf(f_batch, df_batch, df_error) if not np.isnan(f_batch) else np.nan
    p_interaction = 1 - f_dist.cdf(f_interaction, df_interaction, df_error) if not np.isnan(f_interaction) else np.nan

    interaction_significant = (not np.isnan(p_interaction)) and (p_interaction < 0.05)
    
    result = {
        'ss_total': ss_total,
        'ss_buffer': ss_buffer,
        'ss_batch': ss_batch,
        'ss_interaction': ss_interaction,
        'ss_error': ss_error,
        'eta2_buffer': eta2_buffer,
        'eta2_batch': eta2_batch,
        'eta2_interaction': eta2_interaction,
        'interpretation_buffer': interpret_eta2(float(eta2_buffer)),
        'interpretation_batch': interpret_eta2(float(eta2_batch)),
        'interpretation_interaction': interpret_eta2(float(eta2_interaction)),
        'f_buffer': f_buffer,
        'f_batch': f_batch,
        'f_interaction': f_interaction,
        'p_buffer': p_buffer,
        'p_batch': p_batch,
        'p_interaction': p_interaction,
        'interaction_significant': interaction_significant,
        'df_buffer': df_buffer,
        'df_batch': df_batch,
        'df_interaction': df_interaction,
        'df_error': df_error
    }
    
    return result


def plot_effect_sizes(anova_results: Dict, metrics: List[str], output_dir: str) -> str:
    """绘制不同指标的效应大小对比"""
    eta2_data = {
        'Buffer': [anova_results[m]['eta2_buffer'] for m in metrics],
        'Batch': [anova_results[m]['eta2_batch'] for m in metrics],
        'Buffer×Batch': [anova_results[m]['eta2_interaction'] for m in metrics]
    }
    
    x = np.arange(len(metrics))
    width = 0.25
    
    fig, ax = plt.subplots(figsize=(14, 8))
    
    for i, (label, values) in enumerate(eta2_data.items()):
        ax.bar(x + i * width, values, width, label=label, alpha=0.8)
    
    ax.set_xlabel('Metrics', fontsize=13, fontweight='bold')
    ax.set_ylabel('Effect Size (η²)', fontsize=13, fontweight='bold')
    ax.set_title('Two-Way ANOVA Effect Sizes: Buffer × Batch Interaction',
                fontsize=14, fontweight='bold', pad=15)
    ax.set_xticks(x + width)
    ax.set_xticklabels(metrics, rotation=15, ha='right')
    ax.legend(fontsize=11, loc='best')
    ax.axhline(y=0.06, color='red', linestyle='--', linewidth=2, 
              label='η²=0.06 (small effect)', alpha=0.7)
    ax.axhline(y=0.14, color='orange', linestyle='--', linewidth=2,
              label='η²=0.14 (medium effect)', alpha=0.7)
    ax.grid(True, alpha=0.3, axis='y')
    
    # 添加数值标签
    for i, (label, values) in enumerate(eta2_data.items()):
        for j, v in enumerate(values):
            ax.text(x[j] + i * width, v + 0.01, f'{v:.3f}', 
                   ha='center', va='bottom', fontsize=9)
    
    output_path = os.path.join(output_dir, 'effect_sizes_comparison.png')
    plt.tight_layout()
    plt.savefig(output_path, dpi=200, bbox_inches='tight')
    plt.close()
    
    print(f"[Plot] Saved effect sizes: {output_path}")
    return output_path


def write_analysis_summary(spearman_results: Dict, anova_results: Dict, 
                          metrics: List[str], output_dir: str) -> str:
    """写入分析摘要文本文件"""
    output_path = os.path.join(output_dir, 'rq2_analysis_summary.txt')
    
    with open(output_path, 'w') as f:
        f.write("=" * 80 + "\n")
        f.write("Chapter 4 RQ2: Batch Size Sensitivity Analysis\n")
        f.write("=" * 80 + "\n\n")
        
        f.write("Research Questions:\n")
        f.write("  RQ2.1: 在不同 batch size 下，buffer size 的相对性能排名是否一致？\n")
        f.write("         → 使用 Spearman 秩相关系数衡量 (目标: ρ > 0.7)\n\n")
        f.write("  RQ2.2: Buffer size 和 batch size 是否存在显著交互效应？\n")
        f.write("         → Two-way ANOVA 的交互项：p < 0.05 视为显著；同时报告效应大小 η²\n\n")
        
        f.write("-" * 80 + "\n")
        f.write("RQ2.1 Results: Ranking Consistency (Spearman + Kendall)\n")
        f.write("-" * 80 + "\n\n")
        
        for metric in metrics:
            result = spearman_results[metric]
            f.write(f"Metric: {metric}\n")
            f.write(f"  Average Spearman ρ: {result['avg_rho']:.4f}\n")
            f.write(f"  Average Kendall τ:  {result.get('avg_tau', 0.0):.4f}\n")
            f.write(f"  Significant pairs (Spearman p<0.05): {result.get('significant_ratio', 0.0)*100:.1f}%\n")
            if not result.get('higher_is_better', True):
                f.write("  Note: Lower values are better for this metric; rankings computed accordingly.\n")
            f.write(f"  Interpretation: ")
            if result.get('rankings_consistent', False):
                f.write("✓ CONSISTENT - Buffer rankings are stable across batch sizes\n")
            elif result['avg_rho'] > 0.5:
                f.write("△ MODERATE - Rankings are partially consistent\n")
            else:
                f.write("✗ INCONSISTENT - Rankings change substantially with batch size\n")
            
            f.write(f"  Pairwise Spearman correlations:\n")
            for pair in result.get('spearman_pairs', []):
                p = pair['p_value']
                sig = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "ns"
                f.write(
                    f"    Batch {pair['batch1']} vs {pair['batch2']}: "
                    f"ρ={pair['rho']:.4f} (p={p:.4f}) {sig}\n"
                )
            f.write("\n")
        
        f.write("-" * 80 + "\n")
        f.write("RQ2.2 Results: Interaction Effect (Two-Way ANOVA)\n")
        f.write("-" * 80 + "\n\n")
        
        for metric in metrics:
            result = anova_results[metric]
            f.write(f"Metric: {metric}\n")
            f.write(f"  Effect Sizes (η²):\n")
            f.write(
                f"    Buffer main effect:       η²={result['eta2_buffer']:.4f} ({result.get('interpretation_buffer', 'n/a')}) "
                f"(F={result['f_buffer']:.2f}, p={result['p_buffer']:.4f})\n"
            )
            f.write(
                f"    Batch main effect:        η²={result['eta2_batch']:.4f} ({result.get('interpretation_batch', 'n/a')}) "
                f"(F={result['f_batch']:.2f}, p={result['p_batch']:.4f})\n"
            )
            f.write(
                f"    Buffer×Batch interaction: η²={result['eta2_interaction']:.4f} ({result.get('interpretation_interaction', 'n/a')}) "
                f"(F={result['f_interaction']:.2f}, p={result['p_interaction']:.4f})\n"
            )
            
            f.write(f"  Interpretation: ")
            if result.get('interaction_significant', False):
                f.write("✗ SIGNIFICANT INTERACTION (p<0.05) - Batch significantly interacts with buffer size\n")
            else:
                f.write("✓ NO SIGNIFICANT INTERACTION (p≥0.05) - Interaction not statistically significant\n")
            f.write(f"  Effect size note: interaction η² is {result.get('interpretation_interaction', 'n/a')}\n")
            f.write("\n")
        
        f.write("-" * 80 + "\n")
        f.write("Overall Conclusions\n")
        f.write("-" * 80 + "\n\n")
        
        # 综合判断
        avg_rho = np.mean([spearman_results[m]['avg_rho'] for m in metrics])
        avg_eta2 = np.mean([anova_results[m]['eta2_interaction'] for m in metrics])
        any_sig_interaction = any(anova_results[m].get('interaction_significant', False) for m in metrics)
        
        f.write(f"Average Spearman ρ across metrics: {avg_rho:.4f}\n")
        f.write(f"Average interaction η² across metrics: {avg_eta2:.4f}\n\n")
        
        if avg_rho > 0.7 and not any_sig_interaction:
            f.write("✓✓ Conclusion: Rankings largely consistent and interaction not significant\n")
            f.write("   Recommendation: Tune buffer size first, then batch size (separable tuning)\n")
        elif avg_rho > 0.7 and any_sig_interaction:
            f.write("△△ Conclusion: Rankings consistent but interaction is statistically significant\n")
            f.write("   Recommendation: Consider joint tuning; the strength depends on η²\n")
        else:
            f.write("✗✗ Conclusion: Rankings not consistent across batch sizes\n")
            f.write("   Recommendation: Joint tuning is required; optimal buffer depends on batch\n")
    
    print(f"[Summary] Written to {output_path}")
    return output_path


def main():
    parser = argparse.ArgumentParser(
        description='Chapter 4 RQ2: Batch Size Sensitivity Visualization',
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument('--csv', required=True, help='Path to grid_summary.csv')
    parser.add_argument('--output', default=None, help='Output directory (default: <csv_dir>/plots_rq2)')
    parser.add_argument('--metrics', nargs='+', 
                       default=['success_rate', 'avg_score', 'episodes_to_convergence'],
                       help='Metrics to analyze')
    
    args = parser.parse_args()
    
    # 如果未指定输出目录，自动使用 CSV 同级目录
    if args.output is None:
        csv_dir = os.path.dirname(os.path.abspath(args.csv))
        args.output = os.path.join(csv_dir, 'plots_rq2')
    
    # 创建输出目录
    os.makedirs(args.output, exist_ok=True)
    
    print("\n" + "=" * 80)
    print("Chapter 4 RQ2: Batch Size Sensitivity Analysis")
    print("=" * 80 + "\n")
    
    # 加载数据
    data, buffer_sizes, batch_sizes = load_grid_data(args.csv)
    
    # 为每个指标生成可视化
    spearman_results = {}
    anova_results = {}
    
    for metric in args.metrics:
        print(f"\n[Analysis] Processing metric: {metric}")
        
        # 1. 交互热力图
        plot_interaction_heatmap(data, buffer_sizes, batch_sizes, metric, args.output)
        
        # 2. 交互线图（两个方向）
        plot_interaction_lines(data, buffer_sizes, batch_sizes, metric, args.output)
        plot_interaction_lines_reversed(data, buffer_sizes, batch_sizes, metric, args.output)
        
        # 3. RQ2.1: Spearman 相关分析
        spearman_result = compute_spearman_correlation(data, buffer_sizes, batch_sizes, metric)
        spearman_results[metric] = spearman_result
        plot_ranking_consistency(spearman_result, buffer_sizes, batch_sizes, metric, args.output)
        
        print(f"  [RQ2.1] Avg Spearman ρ: {spearman_result['avg_rho']:.4f} | Avg Kendall τ: {spearman_result.get('avg_tau', 0.0):.4f} | Consistent: {'YES' if spearman_result.get('rankings_consistent', False) else 'NO'}")
        
        # 4. RQ2.2: ANOVA 分析
        anova_result = compute_two_way_anova(data, metric)
        anova_results[metric] = anova_result
        
        print(
            f"  [RQ2.2] Interaction: p={anova_result['p_interaction']:.4f} | "
            f"η²={anova_result['eta2_interaction']:.4f} ({anova_result.get('interpretation_interaction', 'n/a')}) | "
            f"Significant: {'YES' if anova_result.get('interaction_significant', False) else 'NO'}"
        )
        print(f"           Buffer η²: {anova_result['eta2_buffer']:.4f}")
        print(f"           Batch η²: {anova_result['eta2_batch']:.4f}")
    
    # 5. 效应大小对比图
    plot_effect_sizes(anova_results, args.metrics, args.output)
    
    # 6. 写入分析摘要
    write_analysis_summary(spearman_results, anova_results, args.metrics, args.output)
    
    print("\n" + "=" * 80)
    print(f"[Complete] All visualizations saved to: {args.output}")
    print("=" * 80 + "\n")
    
    # 打印关键结论
    print("\nKey Findings:")
    for metric in args.metrics:
        rho = spearman_results[metric]['avg_rho']
        eta2 = anova_results[metric]['eta2_interaction']
        p_int = anova_results[metric]['p_interaction']
        print(f"  {metric}:")
        print(f"    - Ranking consistency (ρ): {rho:.4f} {'✓' if spearman_results[metric].get('rankings_consistent', False) else '✗'}")
        print(f"    - Interaction significance (p): {p_int:.4f} {'✓' if p_int >= 0.05 else '✗'}")
        print(f"    - Interaction effect size (η²): {eta2:.4f} ({anova_results[metric].get('interpretation_interaction', 'n/a')})")


if __name__ == '__main__':
    main()
