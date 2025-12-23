#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Plot replay buffer sweep results for v5_faster.

Features
- Auto-discover runs under base_dir/tag: size_<N>/rep_<i>/{curve_data.txt, summary.txt}
- Parse curve_data.txt for episode-wise series: reward, loss, epsilon, success_rate
- Parse summary.txt for run-level metrics
- Aggregate across reps for each buffer size and draw:
  1) success_rate vs episode (mean ± std)
  2) reward vs episode (mean ± std)
  3) epsilon vs episode (mean ± std)
  4) Final success rate per run boxplot by size
  5) Bars with error bars for key summary metrics by size: success_rate, episodes_per_min, avg_score, avg_loss,
     total_samples_collected, avg_samples_per_episode, first_success_episode (lower is better)
  6) Optional scatter: buffer size vs success_rate/episodes_per_min

Notes
- Works without pandas; if pandas is present, it will be used for convenience in CSV export only.
- Uses a headless Matplotlib backend (Agg) so it can run on servers without a display.

Usage
    python plot_chapter3.py \
        --base_dir ./v5_exp_data/chapter3 \
        --tag rb122k \
        --max_ep 1000 \
        --smooth 5

Outputs
- All figures saved under: <base_dir>/<tag>/plots/
- Optionally writes derived CSVs when pandas is available.
"""
from __future__ import annotations
import os
import re
import math
import argparse
from dataclasses import dataclass, field
from collections import defaultdict
from typing import Dict, List, Tuple, Optional

import numpy as np
import matplotlib
matplotlib.use('Agg')  # headless backend
import matplotlib.pyplot as plt

# Try optional pandas
try:
    import pandas as pd  # type: ignore
    HAS_PD = True
except Exception:
    HAS_PD = False

# --------------------------
# Data structures
# --------------------------

Series = Dict[str, List[Tuple[int, float]]]

@dataclass
class RunCurves:
    size: int
    rep: int
    series: Series = field(default_factory=dict)

    def get(self, key: str) -> List[Tuple[int, float]]:
        return self.series.get(key, [])

@dataclass
class RunSummary:
    size: int
    rep: int
    metrics: Dict[str, float | int | str | None] = field(default_factory=dict)

# --------------------------
# Parsing helpers
# --------------------------

def parse_curve_data(path: str) -> Series:
    """Parse curve_data.txt into a dict: metric -> list[(episode, value)]."""
    series: Series = defaultdict(list)
    if not os.path.isfile(path):
        return dict(series)
    with open(path, 'r') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            # Expected: v5,<metric>,<episode>,<value>
            parts = line.split(',')
            if len(parts) != 4:
                continue
            _, metric, ep_str, val_str = parts
            try:
                ep = int(ep_str)
                val = float(val_str)
            except ValueError:
                continue
            series[metric].append((ep, val))
    # Sort by episode
    for k in list(series.keys()):
        series[k].sort(key=lambda x: x[0])
    return dict(series)

_SUMMARY_KEY_FLOAT = {
    'success_rate','avg_score','std_score','avg_loss','avg_epsilon','avg_tries','tries_std',
    'time_min','episodes_per_min','avg_samples_per_episode','time_sec',
    'update_loss_variance','update_loss_variance_last100','td_mean_last100','td_std_last100',
    # 收敛与方差指标（浮点）
    'convergence_speed','reward_variance_full','reward_variance_last100',
    'success_rate_variance_full','success_rate_variance_last100',
    'loss_variance_full','loss_variance_last100',
    'convergence_threshold'
}
_SUMMARY_KEY_INT = {
    'episodes','successes','total_samples_collected','first_success_episode','samples_at_first_success',
    'eps_min_reached_at_samples','buffer_capacity','final_buffer_occupancy','samples_dropped_overwritten',
    'effective_learn_starts','learning_steps_to_first_success',
    # 收敛相关整数指标
    'episodes_to_convergence','samples_to_convergence',
    'convergence_patience','convergence_min_episodes','early_stop_episode','overwritten_count'
}
# 布尔型 (0/1) 指标
_SUMMARY_KEY_BOOL = {'early_stop_triggered'}


def parse_summary(path: str) -> Dict[str, float | int | str | None]:
    """Parse summary.txt block produced by DQN_CAR_v5_Chapter3.py."""
    if not os.path.isfile(path):
        return {}
    out: Dict[str, float | int | str | None] = {}
    with open(path, 'r') as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('===='):
                continue
            if ':' not in line:
                continue
            k, v = [x.strip() for x in line.split(':', 1)]
            if v == 'N/A':
                out[k] = None
                continue
            if k in _SUMMARY_KEY_BOOL:
                try:
                    out[k] = 1 if float(v) != 0 else 0
                except Exception:
                    lv = v.strip().lower()
                    out[k] = 1 if lv in ('true', 'yes') else 0
                continue
            elif k in _SUMMARY_KEY_INT:
                try:
                    out[k] = int(v)
                except Exception:
                    # Some keys could be floats but look like ints; be tolerant
                    try:
                        out[k] = int(float(v))
                    except Exception:
                        out[k] = None
            elif k in _SUMMARY_KEY_FLOAT:
                try:
                    out[k] = float(v)
                except Exception:
                    out[k] = None
            else:
                # For unknown keys keep raw string
                try:
                    out[k] = float(v)
                except Exception:
                    out[k] = v
    return out

# --------------------------
# Discovery
# --------------------------

def discover_runs(base_dir: str, tag: Optional[str]) -> Tuple[str, List[Tuple[int,int,str]]]:
    """Return (tag_dir, runs) where runs is list of (size, rep, run_dir)."""
    if tag:
        tag_dir = os.path.join(base_dir, str(tag))
    else:
        # If tag not provided, use the single directory under base_dir (if unique)
        candidates = [d for d in os.listdir(base_dir) if os.path.isdir(os.path.join(base_dir, d))]
        if len(candidates) == 1:
            tag_dir = os.path.join(base_dir, candidates[0])
        else:
            raise RuntimeError(f"Multiple tags found under {base_dir}, please specify --tag")
    if not os.path.isdir(tag_dir):
        raise FileNotFoundError(f"Tag directory not found: {tag_dir}")

    runs: List[Tuple[int,int,str]] = []
    size_pat = re.compile(r'^size_(\d+)$')
    rep_pat = re.compile(r'^rep_(\d+)$')
    for d in sorted(os.listdir(tag_dir)):
        m = size_pat.match(d)
        if not m:
            continue
        size = int(m.group(1))
        size_dir = os.path.join(tag_dir, d)
        for rd in sorted(os.listdir(size_dir)):
            mr = rep_pat.match(rd)
            if not mr:
                continue
            rep = int(mr.group(1))
            run_dir = os.path.join(size_dir, rd)
            runs.append((size, rep, run_dir))
    if not runs:
        raise RuntimeError(f"No runs discovered in {tag_dir}")
    # Structured logging: group by size and list repeats
    by_size: Dict[int, List[int]] = defaultdict(list)
    for size, rep, _ in runs:
        by_size[size].append(rep)
    print(f"[discover] total_runs={len(runs)} tag_dir={tag_dir}")
    for size in sorted(by_size.keys()):
        reps_sorted = sorted(by_size[size])
        print(f"[discover] size={size} repeats={len(reps_sorted)} reps={reps_sorted}")
    return tag_dir, runs

# --------------------------
# Aggregation
# --------------------------

@dataclass
class AggregatedSeries:
    size: int
    metric: str
    episodes: np.ndarray  # int
    mean: np.ndarray      # float
    std: np.ndarray       # float
    count: np.ndarray     # int


def aggregate_metric(runs: List[RunCurves], metric: str, max_episode: Optional[int] = None,
                     min_rep_threshold: int = 1,
                     align_mode: str = 'median',  # 默认使用中位数对齐，避免显示稀疏数据
                     min_sample_coverage: float = 0.5) -> List[AggregatedSeries]:
    """Aggregate metric across reps per size by episode index.

    Args:
        runs: List of RunCurves
        metric: Metric name to aggregate
        max_episode: Maximum episode to include
        min_rep_threshold: Minimum number of reps required per episode
        align_mode: How to align different run lengths:
            'min': Truncate to shortest run length (most conservative)
            'median': Truncate to median run length (balanced)
            'quantile': Truncate to quantile (e.g., 75th percentile)
            'coverage': Truncate where coverage drops below min_sample_coverage
            'max': Use all available data (current behavior)
        min_sample_coverage: For 'coverage' mode, minimum fraction of runs required

    For each episode index e, we average values from all runs that have that index.
    """
    # Group runs by size
    by_size: Dict[int, List[RunCurves]] = defaultdict(list)
    for r in runs:
        by_size[r.size].append(r)

    agg_list: List[AggregatedSeries] = []
    for size, rs in sorted(by_size.items()):
        # Step 1: Collect max episode for each run
        run_max_episodes = []
        ep_vals: Dict[int, List[float]] = defaultdict(list)
        
        for r in rs:
            run_eps = [ep for ep, _ in r.get(metric)]
            if run_eps:
                run_max_episodes.append(max(run_eps))
            
            for ep, val in r.get(metric):
                if max_episode is not None and ep > max_episode:
                    continue
                ep_vals[ep].append(float(val))
        
        if not ep_vals or not run_max_episodes:
            continue
        
        # Step 2: Determine cutoff episode based on align_mode
        total_runs = len(rs)
        cutoff_ep = None
        
        if align_mode == 'min':
            cutoff_ep = min(run_max_episodes)
        elif align_mode == 'median':
            cutoff_ep = int(np.median(run_max_episodes))
        elif align_mode == 'quantile':
            cutoff_ep = int(np.percentile(run_max_episodes, 75))  # 75th percentile
        elif align_mode == 'coverage':
            # Find episode where sample count drops below threshold
            episodes_sorted_temp = sorted(ep_vals.keys())
            for ep in episodes_sorted_temp:
                coverage = len(ep_vals[ep]) / total_runs
                if coverage < min_sample_coverage:
                    cutoff_ep = ep - 1
                    break
            if cutoff_ep is None:
                cutoff_ep = max(episodes_sorted_temp)
        elif align_mode == 'max':
            cutoff_ep = None  # No truncation
        else:
            cutoff_ep = None
        
        # Step 3: Apply cutoff
        if cutoff_ep is not None:
            ep_vals = {ep: vals for ep, vals in ep_vals.items() if ep <= cutoff_ep}
        
        if not ep_vals:
            continue
        
        episodes_sorted = sorted(ep_vals.keys())
        vals_mean, vals_std, vals_cnt = [], [], []
        valid_episodes = []
        
        for ep in episodes_sorted:
            vs = ep_vals[ep]
            if len(vs) < min_rep_threshold:
                continue
            arr = np.asarray(vs, dtype=float)
            vals_mean.append(float(np.mean(arr)))
            vals_std.append(float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0)
            vals_cnt.append(int(len(arr)))
            valid_episodes.append(ep)
        
        if not vals_mean:
            continue
        
        # Log truncation info
        if cutoff_ep is not None:
            orig_max = max(run_max_episodes) if run_max_episodes else 0
            print(f"  [align] size={size} metric={metric}: truncated from {orig_max} to {cutoff_ep} episodes (mode={align_mode})")
        
        agg_list.append(AggregatedSeries(
            size=size,
            metric=metric,
            episodes=np.asarray(valid_episodes, dtype=int),
            mean=np.asarray(vals_mean, dtype=float),
            std=np.asarray(vals_std, dtype=float),
            count=np.asarray(vals_cnt, dtype=int),
        ))
    return agg_list

# --------------------------
# Plotting
# --------------------------

COLORS = ['#1f77b4','#ff7f0e','#2ca02c','#d62728','#9467bd','#8c564b','#e377c2','#7f7f7f','#bcbd22','#17becf']


def _maybe_smooth(y: np.ndarray, window: int) -> np.ndarray:
    if window <= 1:
        return y
    w = min(window, len(y))
    if w <= 1:
        return y
    kernel = np.ones(w, dtype=float) / float(w)
    return np.convolve(y, kernel, mode='same')


def plot_aggregated_series(aggs: List[AggregatedSeries], metric: str, out_dir: str,
                           title: str, ylabel: str, smooth: int = 1,
                           ylimit: Optional[Tuple[float, float]] = None,
                           show_sample_count: bool = True,
                           show_std_band: bool = False) -> str:
    os.makedirs(out_dir, exist_ok=True)
    plt.figure(figsize=(12, 7))
    
    for i, agg in enumerate(sorted(aggs, key=lambda a: a.size)):
        ys = _maybe_smooth(agg.mean, smooth)
        color = COLORS[i % len(COLORS)]
        
        # Main line with optional sample count info in legend
        if show_sample_count:
            label = f'size={agg.size} (n={agg.count[0]}→{agg.count[-1]})'
        else:
            label = f'size={agg.size}'
        line, = plt.plot(agg.episodes, ys, label=label, 
                        color=color, linewidth=2.5, alpha=0.9)
        
        # Optional std band
        if show_std_band:
            ylo = ys - agg.std
            yhi = ys + agg.std
            plt.fill_between(agg.episodes, ylo, yhi, color=color, alpha=0.15, linewidth=0)
        
        # Mark endpoint with sample count
        if show_sample_count and len(agg.episodes) > 0:
            last_ep = agg.episodes[-1]
            last_y = ys[-1]
            last_n = agg.count[-1]
            plt.scatter([last_ep], [last_y], color=color, s=100, zorder=5, 
                       edgecolors='black', linewidths=1.5)
            plt.text(last_ep * 1.02, last_y, f'n={last_n}', 
                    fontsize=9, color=color, fontweight='bold',
                    bbox=dict(boxstyle='round,pad=0.3', facecolor='white', 
                             edgecolor=color, alpha=0.8))
    
    plt.title(title, fontsize=13, fontweight='bold', pad=15)
    plt.xlabel('Episode', fontsize=12)
    plt.ylabel(ylabel, fontsize=12)
    if ylimit:
        plt.ylim(*ylimit)
    plt.legend(loc='best', fontsize=10, framealpha=0.9)
    plt.grid(True, alpha=0.3, linestyle='--')
    out_path = os.path.join(out_dir, f'{metric}_by_size.png')
    plt.tight_layout()
    plt.savefig(out_path, dpi=200, bbox_inches='tight')
    plt.close()
    return out_path


def plot_box_final_success_rate(curves: List[RunCurves], out_dir: str) -> str:
    os.makedirs(out_dir, exist_ok=True)
    by_size_vals: Dict[int, List[float]] = defaultdict(list)
    for r in curves:
        sr = r.get('success_rate')
        if not sr:
            continue
        last_val = float(sr[-1][1])
        by_size_vals[r.size].append(last_val)
    if not by_size_vals:
        return ''
    sizes = sorted(by_size_vals.keys())
    data = [by_size_vals[s] for s in sizes]

    plt.figure(figsize=(10,6))
    b = plt.boxplot(data, tick_labels=[str(s) for s in sizes], patch_artist=True)
    for patch, color in zip(b['boxes'], COLORS):
        patch.set_facecolor(color)
        patch.set_alpha(0.4)
    plt.title('Final success_rate distribution by replay size')
    plt.xlabel('Replay buffer size')
    plt.ylabel('Final success_rate')
    plt.grid(True, axis='y', alpha=0.3)
    out_path = os.path.join(out_dir, 'final_success_rate_boxplot.png')
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    return out_path


def plot_bars_from_summary(summaries: List[RunSummary], metric: str, out_dir: str,
                           title: Optional[str] = None, lower_is_better: bool = False) -> str:
    os.makedirs(out_dir, exist_ok=True)
    by_size: Dict[int, List[float]] = defaultdict(list)
    for s in summaries:
        val = s.metrics.get(metric, None)
        if isinstance(val, (int, float)):
            by_size[s.size].append(float(val))
    if not by_size:
        return ''
    sizes = sorted(by_size.keys())
    means = []
    stds = []
    for s in sizes:
        arr = np.asarray(by_size[s], dtype=float)
        means.append(float(np.mean(arr)))
        stds.append(float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0)

    x = np.arange(len(sizes))
    plt.figure(figsize=(10,6))
    bars = plt.bar(x, means, yerr=stds, capsize=4, color=[COLORS[i % len(COLORS)] for i in range(len(sizes))], alpha=0.8)
    # Annotate values
    for xi, m in zip(x, means):
        plt.text(xi, m, f"{m:.3f}", ha='center', va='bottom', fontsize=8)
    plt.xticks(x, [str(s) for s in sizes])
    plt.xlabel('Replay buffer size')
    plt.ylabel(metric)
    plt.title(title or f'{metric} by size (mean ± std over reps)')
    if lower_is_better:
        plt.gca().invert_yaxis()
    plt.grid(True, axis='y', alpha=0.3)
    out_path = os.path.join(out_dir, f'summary_{metric}_by_size.png')
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    return out_path


def plot_scatter_size_vs_metrics(summaries: List[RunSummary], metrics: List[str], out_dir: str) -> str:
    os.makedirs(out_dir, exist_ok=True)
    sizes = sorted({s.size for s in summaries})
    plt.figure(figsize=(10,6))
    for i, m in enumerate(metrics):
        xs, ys = [], []
        for s in summaries:
            v = s.metrics.get(m, None)
            if isinstance(v, (int, float)):
                xs.append(s.size)
                ys.append(float(v))
        if xs:
            plt.scatter(xs, ys, color=COLORS[i % len(COLORS)], alpha=0.6, label=m)
    plt.xlabel('Replay buffer size')
    plt.ylabel('Metric value')
    plt.title('Replay size vs metrics (per run points)')
    plt.grid(True, alpha=0.3)
    plt.legend(loc='best')
    out_path = os.path.join(out_dir, 'scatter_size_vs_metrics.png')
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    return out_path


def plot_performance_stability_dual_axis(summaries: List[RunSummary], metric: str, out_dir: str,
                                        performance_threshold: float = 0.7,
                                        cv_threshold: float = 0.1) -> str:
    """双轴图：左轴显示性能均值，右轴显示CoV，同时标注阈值线
    
    用途：避免单看CoV误判"低均值+低CoV"为稳定配置
    """
    os.makedirs(out_dir, exist_ok=True)
    
    by_size_vals = defaultdict(list)
    for s in summaries:
        v = s.metrics.get(metric, None)
        if isinstance(v, (int, float)):
            by_size_vals[s.size].append(float(v))
    
    if not by_size_vals:
        return ''
    
    sizes = sorted(by_size_vals.keys())
    means, stds, cvs = [], [], []
    
    for sz in sizes:
        arr = np.array(by_size_vals[sz])
        mean_val = np.mean(arr)
        std_val = np.std(arr, ddof=1) if len(arr) > 1 else 0.0
        means.append(mean_val)
        stds.append(std_val)
        cvs.append(std_val / mean_val if mean_val > 1e-9 else 0.0)
    
    fig, ax1 = plt.subplots(figsize=(14, 8))
    ax2 = ax1.twinx()
    
    # 左轴：性能均值（带误差棒）
    color1 = '#1f77b4'  # 蓝色
    ax1.errorbar(sizes, means, yerr=stds, fmt='o-', color=color1, 
                 linewidth=3, markersize=12, capsize=6, capthick=2,
                 label=f'{metric} (mean ± std)', alpha=0.85, zorder=3)
    ax1.set_ylabel(f'{metric} (Performance)', fontsize=14, fontweight='bold', color=color1)
    ax1.tick_params(axis='y', labelcolor=color1, labelsize=12)
    ax1.set_ylim(0, max(means) * 1.15 if means else 1.0)
    
    # 性能阈值线
    ax1.axhline(y=performance_threshold, color='green', linestyle='--', 
               linewidth=2.5, alpha=0.7, label=f'Target: {performance_threshold}', zorder=2)
    ax1.fill_between(sizes, performance_threshold, max(means) * 1.15 if means else 1.0, 
                    color='green', alpha=0.08, zorder=1)
    
    # 右轴：CoV
    color2 = '#d62728'  # 红色
    ax2.plot(sizes, cvs, 's--', color=color2, linewidth=2.5,
            markersize=10, label='CoV (Stability)', alpha=0.75, zorder=3)
    ax2.set_ylabel('CoV (Lower = More Stable)', fontsize=14, fontweight='bold', color=color2)
    ax2.tick_params(axis='y', labelcolor=color2, labelsize=12)
    ax2.set_ylim(0, max(cvs) * 1.2 if cvs else 0.5)
    
    # CoV 阈值线
    ax2.axhline(y=cv_threshold, color='orange', linestyle=':', 
               linewidth=2.5, alpha=0.7, label=f'CoV={cv_threshold}', zorder=2)
    ax2.fill_between(sizes, 0, cv_threshold, color='orange', alpha=0.08, zorder=1)
    
    ax1.set_xlabel('Buffer Size', fontsize=14, fontweight='bold')
    ax1.set_xscale('log')
    ax1.grid(True, alpha=0.35, linestyle='--', linewidth=1.2, zorder=0)
    
    # 合并图例
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, 
              loc='upper left', fontsize=11, framealpha=0.95)
    
    plt.title(f'{metric}: Performance vs Stability Trade-off', 
             fontsize=16, fontweight='bold', pad=20)
    plt.tight_layout()
    
    out_path = os.path.join(out_dir, f'{metric}_performance_stability_dual_axis.png')
    plt.savefig(out_path, dpi=250, bbox_inches='tight')
    plt.close()
    return out_path


def plot_pareto_classification(summaries: List[RunSummary], metric: str, out_dir: str,
                               performance_threshold: float = 0.7,
                               cv_threshold: float = 0.1) -> str:
    """Pareto前沿四象限分类图：区分'稳定但性能差'和'稳定且性能好'"""
    os.makedirs(out_dir, exist_ok=True)
    
    by_size_vals = defaultdict(list)
    for s in summaries:
        v = s.metrics.get(metric, None)
        if isinstance(v, (int, float)):
            by_size_vals[s.size].append(float(v))
    
    if not by_size_vals:
        return ''
    
    sizes = sorted(by_size_vals.keys())
    means, cvs = [], []
    
    for sz in sizes:
        arr = np.array(by_size_vals[sz])
        mean_val = np.mean(arr)
        std_val = np.std(arr, ddof=1) if len(arr) > 1 else 0.0
        means.append(mean_val)
        cvs.append(std_val / mean_val if mean_val > 1e-9 else 0.0)
    
    fig, ax = plt.subplots(figsize=(14, 10))
    
    # 四象限背景
    ax.axhline(y=cv_threshold, color='gray', linestyle='--', alpha=0.6, linewidth=2.5)
    ax.axvline(x=performance_threshold, color='gray', linestyle='--', alpha=0.6, linewidth=2.5)
    
    ax.fill_between([performance_threshold, 1.05], 0, cv_threshold, 
                    color='green', alpha=0.18, label='High Perf + Stable')
    ax.fill_between([performance_threshold, 1.05], cv_threshold, 1.0, 
                    color='yellow', alpha=0.18, label='High Perf + Unstable')
    ax.fill_between([0, performance_threshold], 0, cv_threshold, 
                    color='orange', alpha=0.18, label='Low Perf + Stable')
    ax.fill_between([0, performance_threshold], cv_threshold, 1.0, 
                    color='red', alpha=0.18, label='Low Perf + Unstable')
    
    # 散点 - 使用viridis colormap根据buffer size着色
    log_sizes = np.log10(sizes)
    sc = ax.scatter(means, cvs, c=log_sizes, s=400, cmap='viridis',
                   edgecolors='black', linewidths=3, zorder=10, alpha=0.9)
    
    # 标注
    for m, c, sz in zip(means, cvs, sizes):
        if m >= performance_threshold and c <= cv_threshold:
            bbox_color = 'lightgreen'
        elif m >= performance_threshold:
            bbox_color = 'yellow'
        elif c <= cv_threshold:
            bbox_color = 'wheat'
        else:
            bbox_color = 'lightcoral'
        
        ax.text(m, c, f'{sz}', ha='center', va='center', 
               fontsize=11, fontweight='bold',
               bbox=dict(boxstyle='circle,pad=0.35', facecolor=bbox_color, 
                        edgecolor='black', linewidth=1.5, alpha=0.9))
    
    ax.set_xlabel(f'{metric} (Mean)', fontsize=15, fontweight='bold')
    ax.set_ylabel('CoV (Lower = More Stable)', fontsize=15, fontweight='bold')
    ax.set_title(f'{metric}: Pareto Classification (Performance × Stability)', 
                fontsize=17, fontweight='bold', pad=25)
    
    # 添加colorbar显示buffer size
    cbar = plt.colorbar(sc, ax=ax, pad=0.02)
    cbar.set_label('log₁₀(Buffer Size)', fontsize=13, fontweight='bold')
    
    ax.legend(loc='upper right', fontsize=12, framealpha=0.95)
    ax.set_xlim(0, 1.05)
    ax.set_ylim(0, max(cvs) * 1.15 if cvs else 1.0)
    ax.grid(True, alpha=0.4, linestyle='--', linewidth=1.2)
    
    if any(m >= performance_threshold and c <= cv_threshold for m, c in zip(means, cvs)):
        ax.text(0.85, 0.04, '🎯 TARGET\nZONE', ha='center', va='center',
               fontsize=15, fontweight='bold', color='darkgreen',
               bbox=dict(boxstyle='round,pad=0.7', facecolor='white', 
                        edgecolor='green', linewidth=3.5, alpha=0.95))
    
    plt.tight_layout()
    out_path = os.path.join(out_dir, f'{metric}_pareto_classification.png')
    plt.savefig(out_path, dpi=250, bbox_inches='tight')
    plt.close()
    return out_path


def plot_performance_stability_dual_axis(summaries: List[RunSummary], metric: str, out_dir: str,
                                        performance_threshold: float = 0.7,
                                        cv_threshold: float = 0.1) -> str:
    """双轴图：左轴显示性能均值±std，右轴显示CoV，同时标注阈值线
    
    用途：避免单看CoV误判'低均值+低CoV'为稳定配置
    阈值：performance >= 0.7 且 CoV <= 0.1 才算optimal
    """
    os.makedirs(out_dir, exist_ok=True)
    
    by_size_vals = defaultdict(list)
    for s in summaries:
        v = s.metrics.get(metric, None)
        if isinstance(v, (int, float)):
            by_size_vals[s.size].append(float(v))
    
    if not by_size_vals:
        return ''
    
    sizes = sorted(by_size_vals.keys())
    means, stds, cvs = [], [], []
    
    for sz in sizes:
        arr = np.array(by_size_vals[sz])
        mean_val = np.mean(arr)
        std_val = np.std(arr, ddof=1) if len(arr) > 1 else 0.0
        means.append(mean_val)
        stds.append(std_val)
        cvs.append(std_val / mean_val if mean_val > 1e-9 else 0.0)
    
    fig, ax1 = plt.subplots(figsize=(14, 8))
    
    # 左轴：性能均值±std
    log_sizes = np.log10(sizes)
    color1 = '#1f77b4'  # 蓝色
    ax1.errorbar(sizes, means, yerr=stds, fmt='o-', color=color1, 
                linewidth=3, markersize=12, capsize=8, capthick=2.5,
                label=f'{metric} (mean±std)', zorder=10, alpha=0.9)
    ax1.set_ylabel(f'{metric} (Mean ± Std)', fontsize=14, fontweight='bold', color=color1)
    ax1.tick_params(axis='y', labelcolor=color1, labelsize=12)
    ax1.axhline(y=performance_threshold, color=color1, linestyle='--', 
               linewidth=2.5, alpha=0.7, label=f'Performance Threshold={performance_threshold}')
    
    # 标注数值
    for sz, m, s in zip(sizes, means, stds):
        ax1.text(sz, m + s * 1.1, f'{m:.3f}', ha='center', va='bottom', 
                fontsize=10, fontweight='bold', color=color1)
    
    # 右轴：CoV
    ax2 = ax1.twinx()
    color2 = '#d62728'  # 红色
    ax2.plot(sizes, cvs, 's--', color=color2, linewidth=2.5, 
            markersize=14, markerfacecolor='white', markeredgewidth=2.5,
            label='CoV (Stability)', zorder=5, alpha=0.9)
    ax2.set_ylabel('CoV (Lower = More Stable)', fontsize=14, fontweight='bold', color=color2)
    ax2.tick_params(axis='y', labelcolor=color2, labelsize=12)
    ax2.axhline(y=cv_threshold, color=color2, linestyle='--', 
               linewidth=2.5, alpha=0.7, label=f'CoV Threshold={cv_threshold}')
    
    # 标注CoV数值
    for sz, cv in zip(sizes, cvs):
        ax2.text(sz, cv * 1.05, f'{cv:.3f}', ha='center', va='bottom',
                fontsize=10, fontweight='bold', color=color2)
    
    # 标注最优区间（高性能+低CoV）
    for sz, m, cv in zip(sizes, means, cvs):
        if m >= performance_threshold and cv <= cv_threshold:
            ax1.scatter([sz], [m], s=500, marker='*', color='green', 
                       edgecolors='darkgreen', linewidths=3, zorder=20,
                       label='OPTIMAL' if sz == sizes[0] else '')
    
    ax1.set_xlabel('Buffer Size', fontsize=14, fontweight='bold')
    ax1.set_xscale('log')
    ax1.grid(True, alpha=0.35, linestyle='--', linewidth=1.2, zorder=0)
    
    # 合并图例
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, 
              loc='upper left', fontsize=11, framealpha=0.95)
    
    plt.title(f'{metric}: Performance vs Stability Trade-off', 
             fontsize=16, fontweight='bold', pad=20)
    plt.tight_layout()
    
    out_path = os.path.join(out_dir, f'{metric}_performance_stability_dual_axis.png')
    plt.savefig(out_path, dpi=250, bbox_inches='tight')
    plt.close()
    return out_path


def plot_pareto_classification(summaries: List[RunSummary], metric: str, out_dir: str,
                               performance_threshold: float = 0.7,
                               cv_threshold: float = 0.1) -> str:
    """优化版性能-稳定性散点图：清晰区分接近的点
    
    优化要点：
    - 取消四象限背景色（仅保留参考线）
    - 使用渐变色映射buffer size
    - 文本标签带偏移和连接线，避免重叠
    - 增大marker以便区分
    """
    os.makedirs(out_dir, exist_ok=True)
    
    by_size_vals = defaultdict(list)
    for s in summaries:
        v = s.metrics.get(metric, None)
        if isinstance(v, (int, float)):
            by_size_vals[s.size].append(float(v))
    
    if not by_size_vals:
        return ''
    
    sizes = sorted(by_size_vals.keys())
    means, cvs = [], []
    
    for sz in sizes:
        arr = np.array(by_size_vals[sz])
        mean_val = np.mean(arr)
        std_val = np.std(arr, ddof=1) if len(arr) > 1 else 0.0
        means.append(mean_val)
        cvs.append(std_val / mean_val if mean_val > 1e-9 else 0.0)
    
    fig, ax = plt.subplots(figsize=(16, 11))
    
    # 仅保留参考线（不绘制背景色）
    ax.axhline(y=cv_threshold, color='gray', linestyle='--', alpha=0.5, linewidth=2, 
              label=f'CoV threshold = {cv_threshold}')
    ax.axvline(x=performance_threshold, color='dimgray', linestyle='--', alpha=0.5, linewidth=2,
              label=f'Performance threshold = {performance_threshold}')
    
    # 散点：使用离散颜色和不同marker大小
    colors_scatter = [COLORS[i % len(COLORS)] for i in range(len(sizes))]
    log_sizes = np.log10(sizes)
    # 将buffer size映射到marker size（小buffer→小点，大buffer→大点）
    marker_sizes = 200 + 600 * (log_sizes - log_sizes.min()) / (log_sizes.max() - log_sizes.min() + 1e-9)
    
    for i, (m, c, sz, color, msize) in enumerate(zip(means, cvs, sizes, colors_scatter, marker_sizes)):
        ax.scatter(m, c, c=color, s=msize,
                  edgecolors='black', linewidths=2.5, zorder=5, alpha=0.85)
    
    # 智能标注：计算距离矩阵，为接近的点添加径向偏移
    points = np.array(list(zip(means, cvs)))
    
    # 计算每个点的最优标签位置（避免重叠）
    from matplotlib.patches import FancyBboxPatch
    for i, (m, c, sz) in enumerate(zip(means, cvs, sizes)):
        # 计算与其他点的距离，决定标签偏移方向
        if len(points) > 1:
            distances = np.sqrt(np.sum((points - points[i])**2, axis=1))
            distances[i] = np.inf  # 忽略自己
            nearest_idx = np.argmin(distances)
            
            # 向远离最近点的方向偏移
            dx = m - means[nearest_idx]
            dy = c - cvs[nearest_idx]
            dist = np.sqrt(dx**2 + dy**2) + 1e-9
            
            # 根据距离动态调整偏移量
            if dist < 0.05:  # 点很接近
                offset_scale = 0.08
            else:
                offset_scale = 0.04
                
            offset_x = (dx / dist) * offset_scale
            offset_y = (dy / dist) * offset_scale
        else:
            offset_x, offset_y = 0.03, 0.03
        
        label_x = m + offset_x
        label_y = c + offset_y
        
        # 绘制连接线
        ax.plot([m, label_x], [c, label_y], 'k-', linewidth=1.2, alpha=0.6, zorder=3)
        
        # 标签框（使用对应的离散颜色）
        label_color = colors_scatter[i]
        
        ax.text(label_x, label_y, f' {sz} ', ha='center', va='center', 
               fontsize=12, fontweight='bold', color='white',
               bbox=dict(boxstyle='round,pad=0.5', facecolor=label_color, 
                        edgecolor='black', linewidth=2, alpha=0.95),
               zorder=10)
    
    ax.set_xlabel(f'{metric} (Mean)', fontsize=16, fontweight='bold')
    ax.set_ylabel('Coefficient of Variation (Lower = More Stable)', fontsize=16, fontweight='bold')
    ax.set_title(f'{metric}: Performance-Stability Trade-off by Buffer Size', 
                fontsize=18, fontweight='bold', pad=20)
    
    # 不再需要colorbar，因为使用离散颜色
    
    ax.legend(loc='upper right', fontsize=13, framealpha=0.95, edgecolor='black', fancybox=True)
    
    # 动态设置坐标轴范围
    x_margin = (max(means) - min(means)) * 0.15 if len(means) > 1 else 0.1
    y_margin = (max(cvs) - min(cvs)) * 0.2 if len(cvs) > 1 else 0.05
    
    ax.set_xlim(max(0, min(means) - x_margin), min(1.0, max(means) + x_margin))
    ax.set_ylim(max(0, min(cvs) - y_margin), max(cvs) + y_margin)
    
    ax.grid(True, alpha=0.35, linestyle=':', linewidth=1)
    
    plt.tight_layout(pad=2.0, rect=[0.02, 0.02, 0.98, 0.98])
    out_path = os.path.join(out_dir, f'{metric}_pareto_classification.png')
    plt.savefig(out_path, dpi=300, bbox_inches='tight')
    plt.close()
    return out_path


def write_performance_stability_summary_csv(summaries: List[RunSummary], metric: str, out_dir: str,
                                            performance_threshold: float = 0.7,
                                            cv_threshold: float = 0.1) -> str:
    """输出分类汇总CSV：size, n_runs, mean, std, cov, class, perf_ok, stable_ok
    
    class分类：
    - optimal: 高性能+低CoV
    - stable-but-poor: 低性能+低CoV (避免误判为稳定)
    - performant-but-unstable: 高性能+高CoV
    - poor: 低性能+高CoV
    """
    os.makedirs(out_dir, exist_ok=True)
    by_size_vals = defaultdict(list)
    for s in summaries:
        v = s.metrics.get(metric, None)
        if isinstance(v, (int, float)):
            by_size_vals[s.size].append(float(v))
    
    rows = []
    for size in sorted(by_size_vals.keys()):
        vals = np.asarray(by_size_vals[size], dtype=float)
        if vals.size == 0:
            continue
        m = float(np.mean(vals))
        sd = float(np.std(vals, ddof=1)) if vals.size > 1 else 0.0
        cov = float(sd / m) if m != 0.0 else float('inf')
        perf_ok = bool(m >= performance_threshold)
        stable_ok = bool(cov <= cv_threshold)
        if perf_ok and stable_ok:
            klass = 'optimal'
        elif (not perf_ok) and stable_ok:
            klass = 'stable-but-poor'
        elif perf_ok and (not stable_ok):
            klass = 'performant-but-unstable'
        else:
            klass = 'poor'
        rows.append({
            'size': int(size),
            'n_runs': int(vals.size),
            'mean': m,
            'std': sd,
            'cov': cov,
            'class': klass,
            'perf_ok': int(perf_ok),
            'stable_ok': int(stable_ok),
        })
    
    out_csv = os.path.join(out_dir, f'classification_{metric}.csv')
    headers = ['size','n_runs','mean','std','cov','class','perf_ok','stable_ok']
    with open(out_csv, 'w') as f:
        f.write(','.join(headers) + '\n')
        for r in rows:
            f.write(','.join([
                str(r['size']), str(r['n_runs']),
                f"{r['mean']:.6f}", f"{r['std']:.6f}", f"{r['cov']:.6f}",
                r['class'], str(r['perf_ok']), str(r['stable_ok'])
            ]) + '\n')
    print(f"[write_csv] saved {out_csv} with {len(rows)} rows")
    return out_csv


# ===========================
# 新增核心绘图函数 (按照chapter3_graph.txt要求)
# ===========================

def plot_learning_curves_comprehensive(curves: List[RunCurves], aggs_success: List[AggregatedSeries],
                                      aggs_td_mean: List[AggregatedSeries], out_dir: str,
                                      smooth: int = 5) -> str:
    """
    Figure 1: Learning Curves - Multi-Metric Overview (3-panel)
    Panel A: Average Episodic Return (NEW!)
    Panel B: Success Rate
    Panel C: TD Error Mean
    """
    os.makedirs(out_dir, exist_ok=True)
    
    fig, axes = plt.subplots(1, 3, figsize=(20, 5))
    
    # 获取所有buffer sizes
    buffer_sizes = sorted({c.size for c in curves})
    colors = plt.cm.viridis(np.linspace(0, 1, len(buffer_sizes)))
    
    # Panel A: Average Return (从reward数据中提取)
    by_size_return = defaultdict(lambda: defaultdict(list))
    for r in curves:
        reward_data = r.get('reward')
        for ep, val in reward_data:
            by_size_return[r.size][ep].append(float(val))
    
    for i, bsize in enumerate(buffer_sizes):
        if bsize not in by_size_return:
            continue
        episodes = sorted(by_size_return[bsize].keys())
        mean_return = [np.mean(by_size_return[bsize][ep]) for ep in episodes]
        sem_return = [np.std(by_size_return[bsize][ep]) / np.sqrt(len(by_size_return[bsize][ep])) 
                      for ep in episodes]
        
        # 平滑
        if smooth > 1 and len(mean_return) >= smooth:
            mean_return = _maybe_smooth(np.array(mean_return), smooth)
            sem_return = _maybe_smooth(np.array(sem_return), smooth)
            episodes = episodes[:len(mean_return)]
        
        axes[0].plot(episodes, mean_return, color=colors[i], 
                    linewidth=2.5, label=f'{bsize//1000}K', alpha=0.9)
        axes[0].fill_between(episodes, 
                            np.array(mean_return) - np.array(sem_return),
                            np.array(mean_return) + np.array(sem_return),
                            color=colors[i], alpha=0.2)
    
    axes[0].set_xlabel('Training Episodes', fontsize=12)
    axes[0].set_ylabel('Mean Episodic Return', fontsize=12)
    axes[0].set_title('(A) Learning Curves', fontsize=13, fontweight='bold')
    axes[0].legend(title='Buffer Size', loc='lower right', fontsize=10)
    axes[0].grid(alpha=0.3)
    
    # Panel B: Success Rate (使用已有的aggregated数据)
    for i, agg in enumerate(sorted(aggs_success, key=lambda a: a.size)):
        ys = _maybe_smooth(agg.mean, smooth)
        sem = agg.std / np.sqrt(agg.count)
        axes[1].plot(agg.episodes, ys, color=colors[i], linewidth=2.5, alpha=0.9)
        axes[1].fill_between(agg.episodes, ys - sem, ys + sem,
                            color=colors[i], alpha=0.2)
    
    axes[1].axhline(y=0.7, linestyle='--', color=COLORS[3], 
                   linewidth=1.5, alpha=0.6, label='Target (70%)')
    axes[1].set_xlabel('Training Episodes', fontsize=12)
    axes[1].set_ylabel('Success Rate (100-ep window)', fontsize=12)
    axes[1].set_title('(B) Task Success Rate', fontsize=13, fontweight='bold')
    axes[1].set_ylim(0, 1.05)
    axes[1].legend(loc='lower right', fontsize=10)
    axes[1].grid(alpha=0.3)
    
    # Panel C: TD Error Mean (使用已有的aggregated数据)
    for i, agg in enumerate(sorted(aggs_td_mean, key=lambda a: a.size)):
        ys = _maybe_smooth(agg.mean, smooth)
        sem = agg.std / np.sqrt(agg.count)
        axes[2].plot(agg.episodes, ys, color=colors[i], linewidth=2.5, alpha=0.9)
        axes[2].fill_between(agg.episodes, ys - sem, ys + sem,
                            color=colors[i], alpha=0.2)
    
    axes[2].set_xlabel('Training Episodes', fontsize=12)
    axes[2].set_ylabel('TD Error Mean', fontsize=12)
    axes[2].set_title('(C) Value Estimation Error', fontsize=13, fontweight='bold')
    axes[2].grid(alpha=0.3)
    
    plt.tight_layout()
    out_path = os.path.join(out_dir, 'learning_curves_comprehensive.png')
    plt.savefig(out_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f'✅ Saved: {out_path}')
    return out_path


def plot_sample_efficiency_improved(summaries: List[RunSummary], out_dir: str) -> str:
    """
    Figure 2: Sample Efficiency Analysis (改进版)
    添加金色星号标注最优buffer，添加改进百分比文本框
    """
    os.makedirs(out_dir, exist_ok=True)
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # 收集数据
    by_size_episodes = defaultdict(list)
    by_size_samples = defaultdict(list)
    
    for s in summaries:
        ep_conv = s.metrics.get('episodes_to_convergence', None)
        samp_conv = s.metrics.get('samples_to_convergence', None)
        if isinstance(ep_conv, (int, float)):
            by_size_episodes[s.size].append(float(ep_conv))
        if isinstance(samp_conv, (int, float)):
            by_size_samples[s.size].append(float(samp_conv))
    
    if not by_size_episodes:
        return ''
    
    buffer_sizes = sorted(by_size_episodes.keys())
    
    # 计算均值和标准误
    mean_episodes = [np.mean(by_size_episodes[sz]) for sz in buffer_sizes]
    sem_episodes = [np.std(by_size_episodes[sz], ddof=1) / np.sqrt(len(by_size_episodes[sz])) 
                   if len(by_size_episodes[sz]) > 1 else 0.0
                   for sz in buffer_sizes]
    
    mean_samples = [np.mean(by_size_samples[sz]) if sz in by_size_samples else 0.0 
                   for sz in buffer_sizes]
    sem_samples = [np.std(by_size_samples[sz], ddof=1) / np.sqrt(len(by_size_samples[sz])) 
                  if sz in by_size_samples and len(by_size_samples[sz]) > 1 else 0.0
                  for sz in buffer_sizes]
    
    # Panel A: Episodes to Convergence
    sizes_labels = [f'{sz//1000}K' for sz in buffer_sizes]
    x_pos = np.arange(len(buffer_sizes))
    
    ax1.errorbar(x_pos, mean_episodes, yerr=sem_episodes, 
                fmt='o-', linewidth=2.5, markersize=10, 
                capsize=5, capthick=2, color='#1f77b4')
    
    # 标注最优点
    best_idx = np.argmin(mean_episodes)
    ax1.scatter(best_idx, mean_episodes[best_idx], 
               s=500, marker='*', color='#FFD700', 
               edgecolors=COLORS[3], linewidths=2.5, zorder=10,
               label=f'Optimal: {buffer_sizes[best_idx]//1000}K')
    
    ax1.set_xlabel('Buffer Size', fontsize=12)
    ax1.set_ylabel('Episodes to Convergence', fontsize=12)
    ax1.set_title('(A) Episode Efficiency', fontsize=13, fontweight='bold')
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(sizes_labels)
    ax1.grid(alpha=0.3, axis='y')
    ax1.legend(fontsize=10)
    
    # 添加改进百分比标注
    if len(mean_episodes) > 1:
        worst_val = max(mean_episodes)
        best_val = mean_episodes[best_idx]
        if worst_val > 0:
            improvement = (worst_val - best_val) / worst_val * 100
            ax1.text(0.98, 0.98, f'Optimal buffer is {abs(improvement):.1f}% faster',
                    transform=ax1.transAxes, ha='right', va='top',
                    bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8),
                    fontsize=10)
    
    # Panel B: Samples to Convergence
    if any(mean_samples):
        ax2.errorbar(x_pos, mean_samples, yerr=sem_samples,
                    fmt='s-', linewidth=2.5, markersize=10,
                    capsize=5, capthick=2, color='#ff7f0e')
        
        best_idx_samples = np.argmin([m for m in mean_samples if m > 0] or [0])
        if mean_samples[best_idx_samples] > 0:
            ax2.scatter(best_idx_samples, mean_samples[best_idx_samples],
                       s=500, marker='*', color='#FFD700',
                       edgecolors=COLORS[3], linewidths=2.5, zorder=10,
                       label=f'Optimal: {buffer_sizes[best_idx_samples]//1000}K')
    
    ax2.set_xlabel('Buffer Size', fontsize=12)
    ax2.set_ylabel('Samples to Convergence', fontsize=12)
    ax2.set_title('(B) Sample Efficiency', fontsize=13, fontweight='bold')
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(sizes_labels)
    ax2.grid(alpha=0.3, axis='y')
    if any(mean_samples):
        ax2.legend(fontsize=10)
    
    plt.tight_layout()
    out_path = os.path.join(out_dir, 'sample_efficiency_analysis.png')
    plt.savefig(out_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f'✅ Saved: {out_path}')
    return out_path


def plot_final_performance_comparison(summaries: List[RunSummary], out_dir: str) -> str:
    """
    Figure 3: Final Performance Comparison (2-panel boxplots)
    整合success rate和average return箱线图
    """
    os.makedirs(out_dir, exist_ok=True)
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    buffer_sizes = sorted({s.size for s in summaries})
    
    # 收集数据
    by_size_sr = defaultdict(list)
    by_size_return = defaultdict(list)
    
    for s in summaries:
        sr = s.metrics.get('success_rate', None)
        ret = s.metrics.get('avg_score', None)
        if isinstance(sr, (int, float)):
            by_size_sr[s.size].append(float(sr))
        if isinstance(ret, (int, float)):
            by_size_return[s.size].append(float(ret))
    
    # 准备箱线图数据
    sr_data = [by_size_sr[sz] for sz in buffer_sizes if sz in by_size_sr]
    return_data = [by_size_return[sz] for sz in buffer_sizes if sz in by_size_return]
    
    # Panel A: Success Rate
    if sr_data:
        colors_box = plt.cm.tab10(np.linspace(0, 1, len([sz for sz in buffer_sizes if sz in by_size_sr])))
        bp1 = ax1.boxplot(sr_data, tick_labels=[f'{sz//1000}K' for sz in buffer_sizes if sz in by_size_sr],
                         patch_artist=True, showmeans=True,
                         medianprops=dict(color='#d62728', linewidth=2),
                         meanprops=dict(marker='D', markerfacecolor='#2ca02c', markersize=8))
        
        # 为每个box设置不同颜色
        for patch, color in zip(bp1['boxes'], colors_box):
            patch.set_facecolor(color)
            patch.set_alpha(0.6)
        
        # 为最佳buffer着色
        means_sr = [np.mean(by_size_sr[sz]) for sz in buffer_sizes if sz in by_size_sr]
        if means_sr:
            best_idx = np.argmax(means_sr)
            bp1['boxes'][best_idx].set_facecolor(COLORS[2])
            bp1['boxes'][best_idx].set_alpha(0.7)
        
        # 添加阈值线
        ax1.axhline(y=0.7, linestyle='--', color=COLORS[3], 
                   linewidth=2, alpha=0.6, label='Target (70%)')
        
        ax1.set_xlabel('Buffer Size', fontsize=12)
        ax1.set_ylabel('Final Success Rate', fontsize=12)
        ax1.set_title('(A) Task Completion Performance', fontsize=13, fontweight='bold')
        ax1.set_ylim(0, 1.05)
        ax1.legend(fontsize=10)
        ax1.grid(alpha=0.3, axis='y')
    
    # Panel B: Average Return
    if return_data:
        colors_box2 = plt.cm.tab10(np.linspace(0, 1, len([sz for sz in buffer_sizes if sz in by_size_return])))
        bp2 = ax2.boxplot(return_data, tick_labels=[f'{sz//1000}K' for sz in buffer_sizes if sz in by_size_return],
                         patch_artist=True, showmeans=True,
                         medianprops=dict(color='#d62728', linewidth=2),
                         meanprops=dict(marker='D', markerfacecolor='#2ca02c', markersize=8))
        
        # 为每个box设置不同颜色
        for patch, color in zip(bp2['boxes'], colors_box2):
            patch.set_facecolor(color)
            patch.set_alpha(0.6)
        
        means_return = [np.mean(by_size_return[sz]) for sz in buffer_sizes if sz in by_size_return]
        if means_return:
            best_idx_return = np.argmax(means_return)
            bp2['boxes'][best_idx_return].set_linewidth(3)
            bp2['boxes'][best_idx_return].set_edgecolor('black')
        
        ax2.set_xlabel('Buffer Size', fontsize=12)
        ax2.set_ylabel('Final Average Return', fontsize=12)
        ax2.set_title('(B) Reward Accumulation', fontsize=13, fontweight='bold')
        ax2.grid(alpha=0.3, axis='y')
        
        # 添加统计显著性检验结果
        try:
            from scipy.stats import kruskal
            if len(return_data) > 2:
                stat, p = kruskal(*return_data)
                ax2.text(0.98, 0.02, f'Kruskal-Wallis: H={stat:.2f}, p={p:.4f}',
                        transform=ax2.transAxes, ha='right', va='bottom',
                        bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.6),
                        fontsize=9)
        except:
            pass
    
    plt.tight_layout()
    out_path = os.path.join(out_dir, 'final_performance_comparison.png')
    plt.savefig(out_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f'✅ Saved: {out_path}')
    return out_path


def plot_training_stability_comprehensive(curves: List[RunCurves],
                                         aggs_td_mean: List[AggregatedSeries],
                                         aggs_td_std: List[AggregatedSeries],
                                         out_dir: str, smooth: int = 5) -> str:
    """
    Figure 4: Training Stability - Variance Analysis (2×2 grid)
    Panel A: TD Error Mean Evolution
    Panel B: TD Error Std Evolution
    Panel C: Loss Variance (50-ep window)
    Panel D: Return Variance Evolution
    """
    os.makedirs(out_dir, exist_ok=True)
    
    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    
    buffer_sizes = sorted({c.size for c in curves})
    colors = [COLORS[i % len(COLORS)] for i in range(len(buffer_sizes))]
    
    # Panel A: TD Error Mean Evolution
    for i, agg in enumerate(sorted(aggs_td_mean, key=lambda a: a.size)):
        ys = _maybe_smooth(agg.mean, smooth)
        sem = agg.std / np.sqrt(agg.count)
        axes[0,0].plot(agg.episodes, ys, color=colors[i], 
                      linewidth=2, label=f'{agg.size//1000}K')
        axes[0,0].fill_between(agg.episodes, ys - sem, ys + sem,
                              color=colors[i], alpha=0.15)
    
    axes[0,0].set_xlabel('Episodes', fontsize=11)
    axes[0,0].set_ylabel('TD Error Mean', fontsize=11)
    axes[0,0].set_title('(A) Value Estimation Bias', fontsize=12, fontweight='bold')
    axes[0,0].legend(title='Buffer', loc='upper right', fontsize=9)
    axes[0,0].grid(alpha=0.3)
    
    # Panel B: TD Error Std Evolution
    for i, agg in enumerate(sorted(aggs_td_std, key=lambda a: a.size)):
        ys = _maybe_smooth(agg.mean, smooth)
        sem = agg.std / np.sqrt(agg.count)
        axes[0,1].plot(agg.episodes, ys, color=colors[i], linewidth=2)
        axes[0,1].fill_between(agg.episodes, ys - sem, ys + sem,
                              color=colors[i], alpha=0.15)
    
    axes[0,1].set_xlabel('Episodes', fontsize=11)
    axes[0,1].set_ylabel('TD Error Std', fontsize=11)
    axes[0,1].set_title('(B) Value Estimation Variance', fontsize=12, fontweight='bold')
    axes[0,1].grid(alpha=0.3)
    
    # Panel C: Loss Variance (50-ep window)
    by_size_loss = defaultdict(lambda: defaultdict(list))
    for r in curves:
        loss_data = r.get('loss')
        for ep, val in loss_data:
            by_size_loss[r.size][ep].append(float(val))
    
    for i, bsize in enumerate(buffer_sizes):
        if bsize not in by_size_loss:
            continue
        episodes = sorted(by_size_loss[bsize].keys())
        loss_var = []
        window = 50
        for ep in episodes:
            # 计算窗口内的方差
            ep_range = [e for e in episodes if ep - window <= e <= ep]
            all_vals = []
            for e in ep_range:
                all_vals.extend(by_size_loss[bsize][e])
            if len(all_vals) > 1:
                loss_var.append(np.var(all_vals))
            else:
                loss_var.append(0)
        
        if loss_var:
            axes[1,0].plot(episodes[:len(loss_var)], loss_var, 
                          color=colors[i], linewidth=2)
    
    axes[1,0].set_xlabel('Episodes', fontsize=11)
    axes[1,0].set_ylabel('Loss Variance (50-ep window)', fontsize=11)
    axes[1,0].set_title('(C) Training Loss Stability', fontsize=12, fontweight='bold')
    axes[1,0].set_yscale('log')
    axes[1,0].grid(alpha=0.3)
    
    # Panel D: Return Variance Evolution
    by_size_reward = defaultdict(lambda: defaultdict(list))
    for r in curves:
        reward_data = r.get('reward')
        for ep, val in reward_data:
            by_size_reward[r.size][ep].append(float(val))
    
    for i, bsize in enumerate(buffer_sizes):
        if bsize not in by_size_reward:
            continue
        episodes = sorted(by_size_reward[bsize].keys())
        return_std = []
        window = 50
        for ep in episodes:
            ep_range = [e for e in episodes if ep - window <= e <= ep]
            all_vals = []
            for e in ep_range:
                all_vals.extend(by_size_reward[bsize][e])
            if len(all_vals) > 1:
                return_std.append(np.std(all_vals))
            else:
                return_std.append(0)
        
        if return_std:
            axes[1,1].plot(episodes[:len(return_std)], return_std,
                          color=colors[i], linewidth=2)
    
    axes[1,1].set_xlabel('Episodes', fontsize=11)
    axes[1,1].set_ylabel('Return Std (50-ep window)', fontsize=11)
    axes[1,1].set_title('(D) Performance Variability', fontsize=12, fontweight='bold')
    axes[1,1].grid(alpha=0.3)
    
    plt.tight_layout()
    out_path = os.path.join(out_dir, 'training_stability_comprehensive.png')
    plt.savefig(out_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f'✅ Saved: {out_path}')
    return out_path


def plot_loss_dynamics_final(curves: List[RunCurves], out_dir: str, 
                             max_episode: Optional[int] = None, smooth: int = 5) -> str:
    """
    Figure 5: Loss Dynamics (精简版 - 仅保留mean + multilevel CI)
    """
    os.makedirs(out_dir, exist_ok=True)
    
    fig, ax = plt.subplots(1, 1, figsize=(10, 6))
    
    buffer_sizes = sorted({c.size for c in curves})
    colors = [COLORS[i % len(COLORS)] for i in range(len(buffer_sizes))]
    
    for i, bsize in enumerate(buffer_sizes):
        runs = [c for c in curves if c.size == bsize]
        
        # 收集所有episode的loss值
        episode_vals = defaultdict(list)
        for run in runs:
            for ep, val in run.get('loss'):
                if max_episode and ep > max_episode:
                    continue
                episode_vals[ep].append(val)
        
        episodes = sorted(episode_vals.keys())
        means = [np.mean(episode_vals[ep]) for ep in episodes]
        stds = [np.std(episode_vals[ep], ddof=1) if len(episode_vals[ep]) > 1 else 0 
               for ep in episodes]
        
        # 平滑
        if smooth > 1 and len(means) >= smooth:
            means = _maybe_smooth(np.array(means), smooth)
            stds = _maybe_smooth(np.array(stds), smooth)
            episodes = episodes[:len(means)]
        
        # 绘制
        ax.plot(episodes, means, color=colors[i], linewidth=2.5,
               label=f'{bsize//1000}K')
        # ±1σ (68% CI)
        ax.fill_between(episodes, 
                       np.array(means) - np.array(stds),
                       np.array(means) + np.array(stds),
                       color=colors[i], alpha=0.25)
        # ±2σ (95% CI)
        ax.fill_between(episodes,
                       np.array(means) - 2*np.array(stds),
                       np.array(means) + 2*np.array(stds),
                       color=colors[i], alpha=0.1)
    
    ax.set_xlabel('Training Episodes', fontsize=12)
    ax.set_ylabel('Training Loss (TD Error)', fontsize=12)
    ax.set_title('Training Loss Dynamics with Confidence Intervals', 
                fontsize=13, fontweight='bold')
    ax.legend(title='Buffer Size', fontsize=10)
    ax.grid(alpha=0.3)
    
    # 添加CI说明
    ax.text(0.98, 0.98, 'Dark band: ±1σ (68% CI)\nLight band: ±2σ (95% CI)',
           transform=ax.transAxes, ha='right', va='top',
           bbox=dict(boxstyle='round', facecolor='white', alpha=0.8),
           fontsize=9)
    
    plt.tight_layout()
    out_path = os.path.join(out_dir, 'loss_dynamics.png')
    plt.savefig(out_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f'✅ Saved: {out_path}')
    return out_path


def plot_cov_analysis_improved(summaries: List[RunSummary], out_dir: str) -> str:
    """
    Figure 6: Coefficient of Variation Analysis (改进版)
    添加颜色编码和Levene检验结果
    """
    os.makedirs(out_dir, exist_ok=True)
    
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    buffer_sizes = sorted({s.size for s in summaries})
    
    for idx, metric in enumerate(['success_rate', 'avg_score']):
        ax = axes[idx]
        
        # 收集数据
        by_size = defaultdict(list)
        for s in summaries:
            v = s.metrics.get(metric, None)
            if isinstance(v, (int, float)):
                by_size[s.size].append(float(v))
        
        # 计算CoV
        means = [np.mean(by_size[sz]) for sz in buffer_sizes if sz in by_size]
        stds = [np.std(by_size[sz], ddof=1) if len(by_size[sz]) > 1 else 0.0 
               for sz in buffer_sizes if sz in by_size]
        covs = [std / mean if mean > 1e-9 else 0.0 for mean, std in zip(means, stds)]
        
        sizes_present = [sz for sz in buffer_sizes if sz in by_size]
        
        # 颜色编码
        colors_bar = []
        for cv in covs:
            if cv < 0.1:
                colors_bar.append('green')
            elif cv < 0.3:
                colors_bar.append('orange')
            else:
                colors_bar.append('red')
        
        # 绘制
        x_pos = np.arange(len(sizes_present))
        bars = ax.bar(x_pos, covs, color=colors_bar, alpha=0.7, edgecolor='black')
        
        # 标注数值
        for i, (sz, cv) in enumerate(zip(sizes_present, covs)):
            ax.text(i, cv + 0.01, f'{cv:.3f}', 
                   ha='center', va='bottom', fontsize=10, fontweight='bold')
        
        # 参考线
        ax.axhline(y=0.1, linestyle='--', color=COLORS[2], 
                  linewidth=2, alpha=0.6, label='Low (CV<0.1)')
        ax.axhline(y=0.3, linestyle='--', color=COLORS[3],
                  linewidth=2, alpha=0.6, label='High (CV>0.3)')
        
        # Levene's test
        try:
            from scipy.stats import levene
            if len([by_size[sz] for sz in sizes_present]) > 2:
                stat, p_value = levene(*[by_size[sz] for sz in sizes_present])
                
                ax.text(0.02, 0.98, 
                       f"Levene's test:\nF={stat:.2f}, p={p_value:.4f}\n" +
                       ("Homogeneous" if p_value > 0.05 else "Heterogeneous"),
                       transform=ax.transAxes, ha='left', va='top',
                       bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8),
                       fontsize=9)
        except:
            pass
        
        ax.set_xlabel('Buffer Size', fontsize=12)
        ax.set_ylabel('Coefficient of Variation', fontsize=12)
        ax.set_title(f"({chr(65+idx)}) {metric.replace('_', ' ').title()} - Stability",
                    fontsize=13, fontweight='bold')
        ax.set_xticks(x_pos)
        ax.set_xticklabels([f'{sz//1000}K' for sz in sizes_present], fontsize=10)
        ax.legend(fontsize=10)
        ax.grid(alpha=0.3, axis='y')
    
    plt.tight_layout()
    out_path = os.path.join(out_dir, 'cov_analysis_improved.png')
    plt.savefig(out_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f'✅ Saved: {out_path}')
    return out_path


def plot_performance_stability_tradeoff_comprehensive(summaries: List[RunSummary], out_dir: str) -> str:
    """
    Figure 7: Performance-Stability Trade-off (双轴图，整合版)
    """
    os.makedirs(out_dir, exist_ok=True)
    
    fig, (ax1_left, ax2_left) = plt.subplots(1, 2, figsize=(16, 6))
    
    buffer_sizes = sorted({s.size for s in summaries})
    
    for idx, (metric, ax_left) in enumerate([('success_rate', ax1_left), ('avg_score', ax2_left)]):
        ax_right = ax_left.twinx()
        
        # 收集数据
        by_size = defaultdict(list)
        for s in summaries:
            v = s.metrics.get(metric, None)
            if isinstance(v, (int, float)):
                by_size[s.size].append(float(v))
        
        sizes_present = [sz for sz in buffer_sizes if sz in by_size]
        means = np.array([np.mean(by_size[sz]) for sz in sizes_present])
        stds = np.array([np.std(by_size[sz], ddof=1) if len(by_size[sz]) > 1 else 0 
                        for sz in sizes_present])
        covs = stds / means
        
        # 左轴: Performance
        x_pos = np.arange(len(sizes_present))
        ax_left.errorbar(x_pos, means, yerr=stds, 
                        fmt='o-', color='#1f77b4', linewidth=2.5, 
                        markersize=10, capsize=5, capthick=2,
                        label='Performance (mean±std)')
        
        # 阈值线
        threshold = 0.7 if metric == 'success_rate' else np.percentile(means, 70)
        ax_left.axhline(y=threshold, linestyle='--', color='#1f77b4',
                       linewidth=1.5, alpha=0.5, label=f'Threshold ({threshold:.2f})')
        
        # 右轴: CoV
        ax_right.plot(x_pos, covs, 's--', color='#d62728', 
                     linewidth=2.5, markersize=10, label='CoV (variability)')
        ax_right.axhline(y=0.1, linestyle='--', color='#d62728',
                        linewidth=1.5, alpha=0.5, label='CoV threshold (0.1)')
        
        # 标注最优点
        optimal_mask = (means >= threshold) & (covs <= 0.1)
        for i, (sz, m, cv, opt) in enumerate(zip(sizes_present, means, covs, optimal_mask)):
            if opt:
                ax_left.scatter(i, m, s=800, marker='*', color='gold',
                              edgecolors='black', linewidths=3, zorder=10)
                ax_left.text(i, m, f'\n\n{sz//1000}K\n(Optimal)',
                           ha='center', va='top', fontsize=11, fontweight='bold',
                           bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.8))
        
        # 设置
        ax_left.set_xlabel('Buffer Size', fontsize=12)
        ax_left.set_ylabel(f'{metric.replace("_", " ").title()}', 
                          fontsize=12, color='#1f77b4')
        ax_left.tick_params(axis='y', labelcolor='#1f77b4')
        ax_left.set_xticks(x_pos)
        ax_left.set_xticklabels([f'{sz//1000}K' for sz in sizes_present])
        ax_left.grid(alpha=0.3)
        
        ax_right.set_ylabel('Coefficient of Variation', fontsize=12, color='#d62728')
        ax_right.tick_params(axis='y', labelcolor='#d62728')
        
        ax_left.set_title(f"({chr(65+idx)}) {metric.replace('_', ' ').title()} Trade-off",
                         fontsize=13, fontweight='bold')
        
        # 图例
        lines1, labels1 = ax_left.get_legend_handles_labels()
        lines2, labels2 = ax_right.get_legend_handles_labels()
        ax_left.legend(lines1 + lines2, labels1 + labels2, 
                      loc='upper left', fontsize=9)
    
    plt.tight_layout()
    out_path = os.path.join(out_dir, 'performance_stability_tradeoff.png')
    plt.savefig(out_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f'✅ Saved: {out_path}')
    return out_path


def is_pareto_efficient_mixed(costs, maximize_mask):
    """
    判断Pareto前沿点
    costs: (n_points, n_objectives)
    maximize_mask: boolean array indicating which objectives to maximize
    """
    costs = np.array(costs)
    n_points = costs.shape[0]
    is_efficient = np.ones(n_points, dtype=bool)
    
    for i in range(n_points):
        if not is_efficient[i]:
            continue
        # 检查是否被其他点dominate
        for j in range(n_points):
            if i == j or not is_efficient[j]:
                continue
            # 检查j是否dominate i
            dominates = True
            strictly_better = False
            for k in range(costs.shape[1]):
                if maximize_mask[k]:
                    if costs[j, k] < costs[i, k]:
                        dominates = False
                        break
                    if costs[j, k] > costs[i, k]:
                        strictly_better = True
                else:
                    if costs[j, k] > costs[i, k]:
                        dominates = False
                        break
                    if costs[j, k] < costs[i, k]:
                        strictly_better = True
            
            if dominates and strictly_better:
                is_efficient[i] = False
                break
    
    return is_efficient


def plot_pareto_frontier_analysis(summaries: List[RunSummary], out_dir: str) -> str:
    """
    Figure 8: Pareto Frontier Analysis (真正的Pareto前沿)
    Panel A: Efficiency vs Stability
    Panel B: Performance vs Stability
    """
    os.makedirs(out_dir, exist_ok=True)
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))
    
    buffer_sizes = sorted({s.size for s in summaries})
    
    # Panel A: Efficiency vs Stability (episodes_to_convergence vs CoV)
    by_size_episodes = defaultdict(list)
    by_size_cov_sr = defaultdict(list)
    
    for s in summaries:
        ep_conv = s.metrics.get('episodes_to_convergence', None)
        sr = s.metrics.get('success_rate', None)
        if isinstance(ep_conv, (int, float)) and isinstance(sr, (int, float)):
            by_size_episodes[s.size].append(float(ep_conv))
    
    # 计算CoV
    for sz in buffer_sizes:
        sr_vals = [s.metrics.get('success_rate', 0) for s in summaries if s.size == sz]
        if len(sr_vals) > 1 and np.mean(sr_vals) > 0:
            cov = np.std(sr_vals, ddof=1) / np.mean(sr_vals)
            by_size_cov_sr[sz] = cov
        else:
            by_size_cov_sr[sz] = 0
    
    # 准备数据
    x = np.array([np.mean(by_size_episodes[sz]) for sz in buffer_sizes if sz in by_size_episodes])
    y = np.array([1.0 / by_size_cov_sr[sz] if by_size_cov_sr[sz] > 0 else 100 
                  for sz in buffer_sizes if sz in by_size_episodes])  # stability score
    
    if len(x) > 0:
        # 找Pareto前沿
        costs = np.column_stack([x, y])
        maximize_mask = [False, True]  # minimize episodes, maximize stability
        pareto_mask = is_pareto_efficient_mixed(costs, maximize_mask)
        
        # 绘制
        ax1.scatter(x[~pareto_mask], y[~pareto_mask], 
                   s=300, c='lightgray', alpha=0.5,
                   edgecolors='black', linewidths=1.5,
                   label='Dominated', zorder=1)
        
        ax1.scatter(x[pareto_mask], y[pareto_mask],
                   s=400, c='red', alpha=0.8,
                   edgecolors='black', linewidths=2,
                   marker='D', label='Pareto Optimal', zorder=3)
        
        # 连接Pareto点
        pareto_points = costs[pareto_mask]
        if len(pareto_points) > 1:
            pareto_points_sorted = pareto_points[pareto_points[:, 0].argsort()]
            ax1.plot(pareto_points_sorted[:, 0], pareto_points_sorted[:, 1],
                    'r--', linewidth=2.5, alpha=0.7, label='Pareto Frontier', zorder=2)
        
        # 标注buffer sizes
        for xi, yi, sz, is_p in zip(x, y, [sz for sz in buffer_sizes if sz in by_size_episodes], pareto_mask):
            color = 'red' if is_p else 'gray'
            weight = 'bold' if is_p else 'normal'
            ax1.text(xi, yi, f'  {sz//1000}K', fontsize=10, 
                    fontweight=weight, color=color,
                    bbox=dict(boxstyle='round', facecolor='white', 
                             alpha=0.8, edgecolor=color))
        
        ax1.set_xlabel('Episodes to Convergence (lower is better)', fontsize=12)
        ax1.set_ylabel('Stability Score (higher is better)', fontsize=12)
        ax1.set_title('(A) Efficiency-Stability Pareto Analysis', 
                     fontsize=13, fontweight='bold')
        ax1.legend(fontsize=10, loc='best')
        ax1.grid(alpha=0.3)
    
    # Panel B: Performance vs Stability (success_rate vs CoV)
    by_size_sr = defaultdict(list)
    for s in summaries:
        sr = s.metrics.get('success_rate', None)
        if isinstance(sr, (int, float)):
            by_size_sr[s.size].append(float(sr))
    
    x2 = np.array([np.mean(by_size_sr[sz]) for sz in buffer_sizes if sz in by_size_sr])
    y2 = np.array([1.0 / by_size_cov_sr[sz] if by_size_cov_sr[sz] > 0 else 100 
                   for sz in buffer_sizes if sz in by_size_sr])
    
    if len(x2) > 0:
        # 找Pareto前沿
        costs2 = np.column_stack([x2, y2])
        maximize_mask2 = [True, True]  # maximize both
        pareto_mask2 = is_pareto_efficient_mixed(costs2, maximize_mask2)
        
        # 绘制
        ax2.scatter(x2[~pareto_mask2], y2[~pareto_mask2], 
                   s=300, c='lightgray', alpha=0.5,
                   edgecolors='black', linewidths=1.5,
                   label='Dominated', zorder=1)
        
        ax2.scatter(x2[pareto_mask2], y2[pareto_mask2],
                   s=400, c='red', alpha=0.8,
                   edgecolors='black', linewidths=2,
                   marker='D', label='Pareto Optimal', zorder=3)
        
        # 连接Pareto点
        pareto_points2 = costs2[pareto_mask2]
        if len(pareto_points2) > 1:
            pareto_points2_sorted = pareto_points2[pareto_points2[:, 0].argsort()]
            ax2.plot(pareto_points2_sorted[:, 0], pareto_points2_sorted[:, 1],
                    'r--', linewidth=2.5, alpha=0.7, label='Pareto Frontier', zorder=2)
        
        # 标注
        for xi, yi, sz, is_p in zip(x2, y2, [sz for sz in buffer_sizes if sz in by_size_sr], pareto_mask2):
            color = 'red' if is_p else 'gray'
            weight = 'bold' if is_p else 'normal'
            ax2.text(xi, yi, f'  {sz//1000}K', fontsize=10, 
                    fontweight=weight, color=color,
                    bbox=dict(boxstyle='round', facecolor='white', 
                             alpha=0.8, edgecolor=color))
        
        ax2.set_xlabel('Success Rate (higher is better)', fontsize=12)
        ax2.set_ylabel('Stability Score (higher is better)', fontsize=12)
        ax2.set_title('(B) Performance-Stability Pareto Analysis', 
                     fontsize=13, fontweight='bold')
        ax2.legend(fontsize=10, loc='best')
        ax2.grid(alpha=0.3)
    
    plt.tight_layout()
    out_path = os.path.join(out_dir, 'pareto_frontier_analysis.png')
    plt.savefig(out_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f'✅ Saved: {out_path}')
    return out_path


# ===========================
# 增强版Loss可视化 (100次重复专用)
# ===========================

def plot_loss_enhanced_1_multilevel_ci(curves: List[RunCurves], out_dir: str, 
                                       max_ep: Optional[int] = None, smooth: int = 1) -> str:
    """Loss图1: 均值 + 多层置信区间 (±1σ深色, ±2σ浅色)"""
    os.makedirs(out_dir, exist_ok=True)
    fig, ax = plt.subplots(figsize=(14, 8))
    
    by_size: Dict[int, List[RunCurves]] = defaultdict(list)
    for r in curves:
        by_size[r.size].append(r)
    
    for i, (size, runs) in enumerate(sorted(by_size.items())):
        # 收集所有runs的loss数据
        ep_vals: Dict[int, List[float]] = defaultdict(list)
        run_lengths = []
        for r in runs:
            loss_data = r.get('loss')
            if not loss_data:
                continue
            run_lengths.append(max(ep for ep, _ in loss_data))
            for ep, val in loss_data:
                if max_ep is None or ep <= max_ep:
                    ep_vals[ep].append(val)
        
        # 智能截断：使用中位数长度，避免显示稀疏尾部
        if run_lengths and max_ep is None:
            median_length = int(np.median(run_lengths))
            ep_vals = {ep: vals for ep, vals in ep_vals.items() if ep <= median_length}
            print(f"[plot_loss_ci] size={size}: auto-truncate to median_length={median_length} (run_lengths: min={min(run_lengths)}, max={max(run_lengths)})")
        
        if not ep_vals:
            continue
        
        # 计算统计量
        episodes = sorted(ep_vals.keys())
        means, stds, counts = [], [], []
        for ep in episodes:
            vals = ep_vals[ep]
            means.append(np.mean(vals))
            stds.append(np.std(vals, ddof=1) if len(vals) > 1 else 0.0)
            counts.append(len(vals))
        
        episodes = np.array(episodes)
        means = np.array(means)
        stds = np.array(stds)
        counts = np.array(counts)
        
        # 平滑
        if smooth > 1:
            means = _maybe_smooth(means, smooth)
            stds = _maybe_smooth(stds, smooth)
        
        color = COLORS[i % len(COLORS)]
        
        # 均值线
        ax.plot(episodes, means, color=color, linewidth=3, alpha=0.9,
               label=f'size={size} (n={len(runs)})', zorder=10)
        
        # ±2σ (95% CI) - 浅色
        ax.fill_between(episodes, means - 2*stds, means + 2*stds,
                       color=color, alpha=0.1, linewidth=0, zorder=5)
        
        # ±1σ (68% CI) - 深色
        ax.fill_between(episodes, means - stds, means + stds,
                       color=color, alpha=0.25, linewidth=0, zorder=6)
        
        # 标注终点
        if len(episodes) > 0:
            ax.scatter([episodes[-1]], [means[-1]], color=color, s=120,
                      zorder=15, edgecolors='black', linewidths=2)
            ax.text(episodes[-1] * 1.01, means[-1], f'n={counts[-1]}',
                   fontsize=9, color=color, fontweight='bold',
                   bbox=dict(boxstyle='round,pad=0.3', facecolor='white',
                            edgecolor=color, alpha=0.9))
    
    ax.set_xlabel('Episode', fontsize=13, fontweight='bold')
    ax.set_ylabel('Loss', fontsize=13, fontweight='bold')
    ax.set_title('LOSS: Mean ± Confidence Intervals (100 runs per size)',
                fontsize=15, fontweight='bold', pad=20)
    ax.grid(True, alpha=0.3, linestyle='--')
    
    # 图例
    from matplotlib.patches import Patch
    handles, labels = ax.get_legend_handles_labels()
    handles += [Patch(facecolor='gray', alpha=0.25, label='±1σ (68% CI)'),
               Patch(facecolor='gray', alpha=0.1, label='±2σ (95% CI)')]
    labels += ['±1σ (68% CI)', '±2σ (95% CI)']
    ax.legend(handles=handles, labels=labels, loc='best', fontsize=10, 
             framealpha=0.95, ncol=2)
    
    plt.tight_layout()
    out_path = os.path.join(out_dir, 'loss_1_mean_multilevel_ci.png')
    plt.savefig(out_path, dpi=300, bbox_inches='tight')
    plt.close()
    return out_path


def plot_loss_enhanced_2_quantile_bands(curves: List[RunCurves], out_dir: str,
                                       max_ep: Optional[int] = None, smooth: int = 1) -> str:
    """Loss图2: 分位数带 (中位数 + 25-75% IQR + 10-90%)"""
    os.makedirs(out_dir, exist_ok=True)
    fig, ax = plt.subplots(figsize=(14, 8))
    
    by_size: Dict[int, List[RunCurves]] = defaultdict(list)
    for r in curves:
        by_size[r.size].append(r)
    
    for i, (size, runs) in enumerate(sorted(by_size.items())):
        ep_vals: Dict[int, List[float]] = defaultdict(list)
        run_lengths = []
        for r in runs:
            loss_data = r.get('loss')
            if not loss_data:
                continue
            run_lengths.append(max(ep for ep, _ in loss_data))
            for ep, val in loss_data:
                if max_ep is None or ep <= max_ep:
                    ep_vals[ep].append(val)
        
        # 智能截断：使用中位数长度
        if run_lengths and max_ep is None:
            median_length = int(np.median(run_lengths))
            ep_vals = {ep: vals for ep, vals in ep_vals.items() if ep <= median_length}
            print(f"[plot_loss_quantile] size={size}: auto-truncate to median_length={median_length}")
        
        if not ep_vals:
            continue
        
        episodes = sorted(ep_vals.keys())
        q50s, q25s, q75s, q10s, q90s = [], [], [], [], []
        for ep in episodes:
            vals = np.array(ep_vals[ep])
            q50s.append(np.percentile(vals, 50))
            q25s.append(np.percentile(vals, 25))
            q75s.append(np.percentile(vals, 75))
            q10s.append(np.percentile(vals, 10))
            q90s.append(np.percentile(vals, 90))
        
        episodes = np.array(episodes)
        q50s = np.array(q50s)
        q25s = np.array(q25s)
        q75s = np.array(q75s)
        q10s = np.array(q10s)
        q90s = np.array(q90s)
        
        # 平滑
        if smooth > 1:
            q50s = _maybe_smooth(q50s, smooth)
            q25s = _maybe_smooth(q25s, smooth)
            q75s = _maybe_smooth(q75s, smooth)
            q10s = _maybe_smooth(q10s, smooth)
            q90s = _maybe_smooth(q90s, smooth)
        
        color = COLORS[i % len(COLORS)]
        
        # 中位数
        ax.plot(episodes, q50s, color=color, linewidth=3, alpha=0.9,
               label=f'size={size} (median)', zorder=10)
        
        # 10-90% (浅色)
        ax.fill_between(episodes, q10s, q90s, color=color, alpha=0.15,
                       linewidth=0, zorder=5)
        
        # 25-75% IQR (深色)
        ax.fill_between(episodes, q25s, q75s, color=color, alpha=0.3,
                       linewidth=0, zorder=6)
    
    ax.set_xlabel('Episode', fontsize=13, fontweight='bold')
    ax.set_ylabel('Loss', fontsize=13, fontweight='bold')
    ax.set_title('LOSS: Quantile Evolution (100 runs per size)',
                fontsize=15, fontweight='bold', pad=20)
    ax.grid(True, alpha=0.3, linestyle='--')
    
    # 图例
    from matplotlib.patches import Patch
    handles, labels = ax.get_legend_handles_labels()
    handles += [Patch(facecolor='gray', alpha=0.3, label='IQR (25-75%)'),
               Patch(facecolor='gray', alpha=0.15, label='10-90%')]
    labels += ['IQR (25-75%)', '10-90%']
    ax.legend(handles=handles, labels=labels, loc='best', fontsize=10,
             framealpha=0.95, ncol=2)
    
    plt.tight_layout()
    out_path = os.path.join(out_dir, 'loss_2_quantile_bands.png')
    plt.savefig(out_path, dpi=300, bbox_inches='tight')
    plt.close()
    return out_path


def plot_loss_enhanced_3_cv_evolution(curves: List[RunCurves], out_dir: str,
                                     max_ep: Optional[int] = None, smooth: int = 10) -> str:
    """Loss图3: 变异系数演化 (CV = std/mean) - 完整数据，无截断"""
    os.makedirs(out_dir, exist_ok=True)
    fig, ax = plt.subplots(figsize=(14, 8))
    
    by_size: Dict[int, List[RunCurves]] = defaultdict(list)
    for r in curves:
        by_size[r.size].append(r)
    
    for i, (size, runs) in enumerate(sorted(by_size.items())):
        color = COLORS[i % len(COLORS)]
        
        ep_dict: Dict[int, List[float]] = defaultdict(list)
        for r in runs:
            loss_data = r.series.get('loss', [])
            if max_ep is not None:
                loss_data = [x for x in loss_data if x[0] <= max_ep]
            for ep, val in loss_data:
                ep_dict[ep].append(val)
        
        if not ep_dict:
            continue
        
        episodes = sorted(ep_dict.keys())
        cv_list = []
        for ep in episodes:
            vals = ep_dict[ep]
            if len(vals) >= 2:
                mu = np.mean(vals)
                sigma = np.std(vals, ddof=1)
                cv = (sigma / mu) if mu > 1e-6 else 0.0
                cv_list.append(cv)
            else:
                cv_list.append(0.0)
        
        if not cv_list:
            continue
        
        episodes_arr = np.array(episodes)
        cv_arr = _maybe_smooth(np.array(cv_list), smooth)
        
        ax.plot(episodes_arr, cv_arr, color=color, linewidth=2.5,
                label=f'size={size}', alpha=0.85)
    
    ax.set_xlabel('Episode', fontsize=13, fontweight='bold')
    ax.set_ylabel('Coefficient of Variation (CV = σ/μ)', fontsize=13, fontweight='bold')
    ax.set_title('LOSS: Relative Variability Evolution (100 runs per size)',
                fontsize=15, fontweight='bold', pad=20)
    ax.grid(True, alpha=0.3, linestyle='--')
    
    # 参考线
    ax.axhline(y=0.1, color='green', linestyle='--', alpha=0.5, linewidth=1.5,
              label='CV=0.1 (low variability)')
    ax.axhline(y=0.3, color='orange', linestyle='--', alpha=0.5, linewidth=1.5,
              label='CV=0.3 (moderate)')
    ax.axhline(y=0.5, color='red', linestyle='--', alpha=0.5, linewidth=1.5,
              label='CV=0.5 (high)')
    
    ax.legend(loc='best', fontsize=10, framealpha=0.95)
    
    plt.tight_layout()
    out_path = os.path.join(out_dir, 'loss_3_coefficient_of_variation.png')
    plt.savefig(out_path, dpi=300, bbox_inches='tight')
    plt.close()
    return out_path


# ===========================
# 聚焦版本 (0-2000 episodes)
# ===========================

def plot_loss_enhanced_1_multilevel_ci_zoom(curves: List[RunCurves], out_dir: str, 
                                            max_ep: int = 1000, smooth: int = 1) -> str:
    """Loss图1聚焦版: 均值 + 多层置信区间 (0-1000 episodes)"""
    os.makedirs(out_dir, exist_ok=True)
    fig, ax = plt.subplots(figsize=(14, 8))
    
    by_size: Dict[int, List[RunCurves]] = defaultdict(list)
    for r in curves:
        by_size[r.size].append(r)
    
    for i, (size, runs) in enumerate(sorted(by_size.items())):
        color = COLORS[i % len(COLORS)]
        
        # 收集所有run的loss数据
        ep_dict: Dict[int, List[float]] = defaultdict(list)
        run_lengths = []
        for r in runs:
            loss_data = [x for x in r.series.get('loss', []) if x[0] <= max_ep]
            if loss_data:
                run_lengths.append(max(ep for ep, _ in loss_data))
            for ep, val in loss_data:
                ep_dict[ep].append(val)
        
        if not ep_dict:
            continue
        
        # 计算中位数截断点
        if run_lengths:
            median_length = int(np.median(run_lengths))
            print(f"  size={size}: {len(runs)} runs, median_length={median_length} (zoom)")
        else:
            median_length = max_ep
        
        # 截断到中位数长度
        episodes = sorted([ep for ep in ep_dict.keys() if ep <= median_length])
        
        means = []
        stds = []
        for ep in episodes:
            vals = ep_dict[ep]
            means.append(np.mean(vals))
            stds.append(np.std(vals, ddof=1) if len(vals) > 1 else 0.0)
        
        if not means:
            continue
        
        means_arr = np.array(means)
        stds_arr = np.array(stds)
        episodes_arr = np.array(episodes)
        
        # 平滑
        means_smooth = _maybe_smooth(means_arr, smooth)
        stds_smooth = _maybe_smooth(stds_arr, smooth)
        
        # 绘制均值
        ax.plot(episodes_arr, means_smooth, color=color, linewidth=2.5, 
                label=f'size={size}')
        
        # ±1σ (68% CI) - 深色
        ax.fill_between(episodes_arr, 
                       means_smooth - stds_smooth, 
                       means_smooth + stds_smooth,
                       color=color, alpha=0.25, linewidth=0)
        
        # ±2σ (95% CI) - 浅色
        ax.fill_between(episodes_arr,
                       means_smooth - 2*stds_smooth,
                       means_smooth + 2*stds_smooth,
                       color=color, alpha=0.1, linewidth=0)
    
    ax.set_xlabel('Episode', fontsize=13, fontweight='bold')
    ax.set_ylabel('Loss', fontsize=13, fontweight='bold')
    ax.set_title('LOSS: Mean ± CI (0-2000 episodes, zoomed)',
                fontsize=15, fontweight='bold', pad=20)
    ax.set_xlim(0, max_ep)
    ax.grid(True, alpha=0.3, linestyle='--')
    
    from matplotlib.patches import Patch
    handles, labels = ax.get_legend_handles_labels()
    handles += [Patch(facecolor='gray', alpha=0.25, label='±1σ (68% CI)'),
               Patch(facecolor='gray', alpha=0.1, label='±2σ (95% CI)')]
    labels += ['±1σ (68% CI)', '±2σ (95% CI)']
    ax.legend(handles=handles, labels=labels, loc='best', fontsize=10, 
             framealpha=0.95, ncol=2)
    
    plt.tight_layout()
    out_path = os.path.join(out_dir, 'loss_1_mean_multilevel_ci_zoom.png')
    plt.savefig(out_path, dpi=300, bbox_inches='tight')
    plt.close()
    return out_path


def plot_loss_enhanced_2_quantile_bands_zoom(curves: List[RunCurves], out_dir: str,
                                            max_ep: int = 1000, smooth: int = 1) -> str:
    """Loss图2聚焦版: 分位数带 (0-1000 episodes)"""
    os.makedirs(out_dir, exist_ok=True)
    fig, ax = plt.subplots(figsize=(14, 8))
    
    by_size: Dict[int, List[RunCurves]] = defaultdict(list)
    for r in curves:
        by_size[r.size].append(r)
    
    for i, (size, runs) in enumerate(sorted(by_size.items())):
        color = COLORS[i % len(COLORS)]
        
        ep_dict: Dict[int, List[float]] = defaultdict(list)
        run_lengths = []
        for r in runs:
            loss_data = [x for x in r.series.get('loss', []) if x[0] <= max_ep]
            if loss_data:
                run_lengths.append(max(ep for ep, _ in loss_data))
            for ep, val in loss_data:
                ep_dict[ep].append(val)
        
        if not ep_dict:
            continue
        
        if run_lengths:
            median_length = int(np.median(run_lengths))
        else:
            median_length = max_ep
        
        episodes = sorted([ep for ep in ep_dict.keys() if ep <= median_length])
        
        p10_list, p25_list, p50_list, p75_list, p90_list = [], [], [], [], []
        for ep in episodes:
            vals = ep_dict[ep]
            p10_list.append(np.percentile(vals, 10))
            p25_list.append(np.percentile(vals, 25))
            p50_list.append(np.percentile(vals, 50))
            p75_list.append(np.percentile(vals, 75))
            p90_list.append(np.percentile(vals, 90))
        
        if not p50_list:
            continue
        
        episodes_arr = np.array(episodes)
        p10_arr = _maybe_smooth(np.array(p10_list), smooth)
        p25_arr = _maybe_smooth(np.array(p25_list), smooth)
        p50_arr = _maybe_smooth(np.array(p50_list), smooth)
        p75_arr = _maybe_smooth(np.array(p75_list), smooth)
        p90_arr = _maybe_smooth(np.array(p90_list), smooth)
        
        ax.plot(episodes_arr, p50_arr, color=color, linewidth=2.5,
                label=f'size={size} (median)')
        
        ax.fill_between(episodes_arr, p25_arr, p75_arr,
                       color=color, alpha=0.3, linewidth=0)
        ax.fill_between(episodes_arr, p10_arr, p90_arr,
                       color=color, alpha=0.15, linewidth=0)
    
    ax.set_xlabel('Episode', fontsize=13, fontweight='bold')
    ax.set_ylabel('Loss', fontsize=13, fontweight='bold')
    ax.set_title('LOSS: Quantile Bands (0-2000 episodes, zoomed)',
                fontsize=15, fontweight='bold', pad=20)
    ax.set_xlim(0, max_ep)
    ax.grid(True, alpha=0.3, linestyle='--')
    
    from matplotlib.patches import Patch
    handles, labels = ax.get_legend_handles_labels()
    handles += [Patch(facecolor='gray', alpha=0.3, label='IQR (25-75%)'),
               Patch(facecolor='gray', alpha=0.15, label='10-90%')]
    labels += ['IQR (25-75%)', '10-90%']
    ax.legend(handles=handles, labels=labels, loc='best', fontsize=10,
             framealpha=0.95, ncol=2)
    
    plt.tight_layout()
    out_path = os.path.join(out_dir, 'loss_2_quantile_bands_zoom.png')
    plt.savefig(out_path, dpi=300, bbox_inches='tight')
    plt.close()
    return out_path


def plot_loss_enhanced_3_cv_evolution_zoom(curves: List[RunCurves], out_dir: str,
                                          max_ep: int = 2000, smooth: int = 10) -> str:
    """Loss图3聚焦版: 变异系数演化 (0-2000 episodes)"""
    os.makedirs(out_dir, exist_ok=True)
    fig, ax = plt.subplots(figsize=(14, 8))
    
    by_size: Dict[int, List[RunCurves]] = defaultdict(list)
    for r in curves:
        by_size[r.size].append(r)
    
    for i, (size, runs) in enumerate(sorted(by_size.items())):
        color = COLORS[i % len(COLORS)]
        
        ep_dict: Dict[int, List[float]] = defaultdict(list)
        for r in runs:
            loss_data = [x for x in r.series.get('loss', []) if x[0] <= max_ep]
            for ep, val in loss_data:
                ep_dict[ep].append(val)
        
        if not ep_dict:
            continue
        
        episodes = sorted(ep_dict.keys())
        cv_list = []
        for ep in episodes:
            vals = ep_dict[ep]
            if len(vals) >= 2:
                mu = np.mean(vals)
                sigma = np.std(vals, ddof=1)
                cv = (sigma / mu) if mu > 1e-6 else 0.0
                cv_list.append(cv)
            else:
                cv_list.append(0.0)
        
        if not cv_list:
            continue
        
        episodes_arr = np.array(episodes)
        cv_arr = _maybe_smooth(np.array(cv_list), smooth)
        
        ax.plot(episodes_arr, cv_arr, color=color, linewidth=2.5,
                label=f'size={size}', alpha=0.85)
    
    ax.set_xlabel('Episode', fontsize=13, fontweight='bold')
    ax.set_ylabel('Coefficient of Variation (CV = σ/μ)', fontsize=13, fontweight='bold')
    ax.set_title('LOSS: CV Evolution (0-2000 episodes, zoomed)',
                fontsize=15, fontweight='bold', pad=20)
    ax.set_xlim(0, max_ep)
    ax.grid(True, alpha=0.3, linestyle='--')
    
    ax.axhline(y=0.1, color='green', linestyle='--', alpha=0.5, linewidth=1.5,
              label='CV=0.1 (low variability)')
    ax.axhline(y=0.3, color='orange', linestyle='--', alpha=0.5, linewidth=1.5,
              label='CV=0.3 (moderate)')
    ax.axhline(y=0.5, color='red', linestyle='--', alpha=0.5, linewidth=1.5,
              label='CV=0.5 (high)')
    
    ax.legend(loc='best', fontsize=10, framealpha=0.95)
    
    plt.tight_layout()
    out_path = os.path.join(out_dir, 'loss_3_coefficient_of_variation_zoom.png')
    plt.savefig(out_path, dpi=300, bbox_inches='tight')
    plt.close()
    return out_path


# --------------------------
# Main
# --------------------------


def load_all(base_dir: str, tag: Optional[str]) -> Tuple[str, List[RunCurves], List[RunSummary]]:
    tag_dir, discovered = discover_runs(base_dir, tag)
    curves: List[RunCurves] = []
    sums: List[RunSummary] = []
    for size, rep, run_dir in discovered:
        curve_path = os.path.join(run_dir, 'curve_data.txt')
        summary_path = os.path.join(run_dir, 'summary.txt')
        series = parse_curve_data(curve_path)
        curves.append(RunCurves(size=size, rep=rep, series=series))
        metrics = parse_summary(summary_path)
        sums.append(RunSummary(size=size, rep=rep, metrics=metrics))
        print(f"[load] size={size} rep={rep} curve_data={'OK' if series else 'EMPTY'} summary={'OK' if metrics else 'EMPTY'}")
    # Final summary log
    size_set = sorted({c.size for c in curves})
    print(f"[load] loaded_runs={len(curves)} sizes={size_set}")
    return tag_dir, curves, sums


def main():
    ap = argparse.ArgumentParser(description='Plot replay sweep results (v5_faster) - OPTIMIZED VERSION')
    ap.add_argument('--base_dir', type=str, default='./v5_faster/v5_exp_data/replay_sweep', help='Base sweep directory')
    ap.add_argument('--tag', type=str, default=None, help='Tag subdirectory name (e.g., rb122k)')
    ap.add_argument('--max_ep', type=int, default=None, help='Max episode to plot for curves')
    ap.add_argument('--smooth', type=int, default=5, help='Moving average window for mean curves')
    ap.add_argument('--write_csv', action='store_true', help='Export aggregated CSVs (requires pandas)')
    args = ap.parse_args()

    tag_dir, curves, summaries = load_all(args.base_dir, args.tag)
    out_dir = os.path.join(tag_dir, 'plots')
    os.makedirs(out_dir, exist_ok=True)

    print("\n" + "="*80)
    print("OPTIMIZED PLOT GENERATION - 8 CORE FIGURES (按照chapter3_graph.txt要求)")
    print("="*80)

    # 预聚合需要的数据
    print("\n[Aggregating data for all metrics...]")
    aggs_success = aggregate_metric(curves, 'success_rate', max_episode=args.max_ep, 
                                   align_mode='median', min_rep_threshold=5)
    aggs_td_mean = aggregate_metric(curves, 'td_mean', max_episode=args.max_ep,
                                   align_mode='median', min_rep_threshold=5)
    aggs_td_std = aggregate_metric(curves, 'td_std', max_episode=args.max_ep,
                                  align_mode='median', min_rep_threshold=5)
    
    # ===== MAIN TEXT: 8张核心图 =====
    
    # FIGURE 1: Learning Curves (3-panel) ⭐⭐⭐⭐⭐
    print("\n[FIGURE 1] Learning Curves - Multi-Metric Overview (3-panel)")
    print("  → 回答 SRQ1.1 (样本效率) + SRQ1.3 (最终性能)")
    if aggs_success and aggs_td_mean:
        plot_learning_curves_comprehensive(curves, aggs_success, aggs_td_mean, out_dir, smooth=args.smooth)
    
    # FIGURE 2: Sample Efficiency Analysis ⭐⭐⭐⭐⭐
    print("\n[FIGURE 2] Sample Efficiency Analysis (改进版)")
    print("  → 回答 SRQ1.1 (样本效率)")
    plot_sample_efficiency_improved(summaries, out_dir)
    
    # FIGURE 3: Final Performance Comparison ⭐⭐⭐⭐⭐
    print("\n[FIGURE 3] Final Performance Comparison (2-panel boxplots)")
    print("  → 回答 SRQ1.3 (最终性能)")
    plot_final_performance_comparison(summaries, out_dir)
    
    # FIGURE 4: Training Stability (4-panel) ⭐⭐⭐⭐
    print("\n[FIGURE 4] Training Stability - Variance Analysis (2×2 grid)")
    print("  → 回答 SRQ1.2 (训练稳定性)")
    if aggs_td_mean and aggs_td_std:
        plot_training_stability_comprehensive(curves, aggs_td_mean, aggs_td_std, out_dir, smooth=args.smooth)
    
    # FIGURE 5: Loss Dynamics (精简版) ⭐⭐⭐
    print("\n[FIGURE 5] Loss Dynamics (精简到1张)")
    print("  → 回答 SRQ1.2 (训练稳定性 - 补充)")
    plot_loss_dynamics_final(curves, out_dir, max_episode=args.max_ep, smooth=args.smooth)
    
    # FIGURE 6: CoV Analysis (改进版) ⭐⭐⭐⭐
    print("\n[FIGURE 6] Coefficient of Variation Analysis (改进版)")
    print("  → 回答 SRQ1.2 (训练稳定性)")
    plot_cov_analysis_improved(summaries, out_dir)
    
    # FIGURE 7: Performance-Stability Trade-off ⭐⭐⭐⭐⭐
    print("\n[FIGURE 7] Performance-Stability Trade-off (双轴图)")
    print("  → 回答 SRQ1.4 (最优平衡)")
    plot_performance_stability_tradeoff_comprehensive(summaries, out_dir)
    
    # FIGURE 8: Pareto Frontier Analysis ⭐⭐⭐⭐⭐
    print("\n[FIGURE 8] Pareto Frontier Analysis (真正的Pareto前沿)")
    print("  → 回答 SRQ1.4 (最优平衡)")
    plot_pareto_frontier_analysis(summaries, out_dir)
    
    # ===== APPENDIX: 补充图表 (可选) =====
    print("\n" + "="*80)
    print("APPENDIX FIGURES (补充分析)")
    print("="*80)
    
    # Appendix Figure S1: Loss Quantile Bands (保留原有的分位数视角)
    print("\n[APPENDIX S1] Loss Quantile Bands (分位数视角)")
    p2 = plot_loss_enhanced_2_quantile_bands(curves, out_dir, args.max_ep, args.smooth)
    print(f'  Saved: {p2}')
    
    # Appendix Figure S2: Loss CV Evolution (保留原有的CV演化)
    print("\n[APPENDIX S2] Loss CV Evolution (变异系数演化)")
    p3 = plot_loss_enhanced_3_cv_evolution(curves, out_dir, args.max_ep, smooth=10)
    print(f'  Saved: {p3}')
    
    # Appendix Figure S3: Pareto Classification (保留原有的分类散点图)
    print("\n[APPENDIX S3] Pareto Classification (分类散点图)")
    cov_metrics = ['success_rate', 'avg_score']
    for metric in cov_metrics:
        path_pareto = plot_pareto_classification(summaries, metric, out_dir,
                                                 performance_threshold=0.7, cv_threshold=0.1)
        if path_pareto:
            print(f'  Saved: {path_pareto}')
    
    # 分类汇总CSV
    for metric in cov_metrics:
        path_csv = write_performance_stability_summary_csv(summaries, metric, out_dir,
                                                           performance_threshold=0.7, cv_threshold=0.1)
        if path_csv:
            print(f'  CSV: {path_csv}')
    
    # ===== 数据统计 =====
    print("\n" + "="*80)
    print("DATA STATISTICS")
    print("="*80)
    # ===== 数据统计 =====
    print("\n" + "="*80)
    print("DATA STATISTICS")
    print("="*80)
    
    by_size_episodes = defaultdict(list)
    for r in curves:
        # Get max episode from any available metric
        max_ep_in_run = 0
        for metric_name in ['success_rate', 'loss', 'reward']:
            series = r.get(metric_name)
            if series:
                max_ep_in_run = max(max_ep_in_run, max(ep for ep, _ in series))
        if max_ep_in_run > 0:
            by_size_episodes[r.size].append(max_ep_in_run)
    
    for size in sorted(by_size_episodes.keys()):
        eps_list = sorted(by_size_episodes[size])
        if not eps_list:
            continue
        
        print(f"\nBuffer Size = {size}:")
        print(f"  Total runs: {len(eps_list)}")
        print(f"  Median: {int(np.median(eps_list))}, Range: [{min(eps_list)}, {max(eps_list)}]")
        print(f"  Mean: {np.mean(eps_list):.1f} ± {np.std(eps_list):.1f}")
    
    # 最终总结
    print("\n" + "="*80)
    print("SUMMARY - 图表优化完成!")
    print("="*80)
    print("\n✅ MAIN TEXT: 8张核心图已生成")
    print("  1. learning_curves_comprehensive.png       (3-panel: Return + Success + TD)")
    print("  2. sample_efficiency_analysis.png          (Episodes & Samples to Convergence)")
    print("  3. final_performance_comparison.png        (Boxplots: Success Rate + Return)")
    print("  4. training_stability_comprehensive.png    (4-panel Variance Analysis)")
    print("  5. loss_dynamics.png                       (Loss with CI)")
    print("  6. cov_analysis_improved.png               (CoV with Color Coding)")
    print("  7. performance_stability_tradeoff.png      (Dual-axis Trade-off)")
    print("  8. pareto_frontier_analysis.png            (True Pareto Frontier)")
    
    print("\n✅ APPENDIX: 补充图表已生成")
    print("  S1. loss_2_quantile_bands.png              (Quantile Bands)")
    print("  S2. loss_3_coefficient_of_variation.png    (CV Evolution)")
    print("  S3. *_pareto_classification.png            (Classification Scatter)")
    
    print("\n🗑️  删除的冗余图表 (11张):")
    print("  ❌ loss_1_mean_multilevel_ci_zoom.png")
    print("  ❌ loss_2_quantile_bands_zoom.png")
    print("  ❌ loss_3_coefficient_of_variation_zoom.png")
    print("  ❌ convergence_speed.png")
    print("  ❌ summary_success_rate_by_size.png")
    print("  ❌ td_mean_zoom_by_size.png")
    print("  ❌ td_std_zoom_by_size.png")
    print("  ❌ 其他独立的时序图和条形图")
    
    print("\n📊 RQ覆盖度验证:")
    print("  ✅ SRQ1.1 (样本效率):     Figure 1, 2")
    print("  ✅ SRQ1.2 (训练稳定性):   Figure 4, 5, 6")
    print("  ✅ SRQ1.3 (最终性能):     Figure 1, 3")
    print("  ✅ SRQ1.4 (最优平衡):     Figure 7, 8")
    
    print("\n💡 建议:")
    print("  - 论文主图使用 Figure 1-8 (总共8张)")
    print("  - 附录可包含 Appendix S1-S3")
    print("  - 从21张精简到8张核心图 (精简62%)")
    print("  - 信息密度更高，冗余更少")
    print("="*80)

    # Optional CSV exports
    if args.write_csv and HAS_PD:
        print("\n[Exporting CSVs...]")
        # Curves export: stacked long table
        rows = []
        for r in curves:
            for m, seq in r.series.items():
                for ep, val in seq:
                    rows.append({'size': r.size, 'rep': r.rep, 'metric': m, 'episode': ep, 'value': val})
        if rows:
            df = pd.DataFrame(rows)
            csv_path = os.path.join(out_dir, 'curves_long.csv')
            df.to_csv(csv_path, index=False)
            print(f'  Saved: {csv_path}')
        # Summaries export
        rows = []
        for s in summaries:
            row = {'size': s.size, 'rep': s.rep}
            for k, v in s.metrics.items():
                row[k] = v
            rows.append(row)
        if rows:
            df = pd.DataFrame(rows)
            csv_path = os.path.join(out_dir, 'summaries.csv')
            df.to_csv(csv_path, index=False)
            print(f'  Saved: {csv_path}')
    elif args.write_csv and not HAS_PD:
        print('[warn] pandas not available, skip CSV export')

if __name__ == '__main__':
    main()
