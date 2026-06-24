"""
数据探索脚本 — 理解 NSL-KDD 数据集的结构和分布

运行方式：
    PYTHONIOENCODING=utf-8 python src/preprocessing/explore_data.py

或者写成 .py 而非 .ipynb，这样不需要 Jupyter 环境也能运行。
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('TkAgg')  # Windows 下需要设置后端
import matplotlib.pyplot as plt
import seaborn as sns

# 设置中文字体（Windows 用 SimHei 或 Microsoft YaHei）
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

from preprocessing.dataset_loader import load_full_dataset, ATTACK_CATEGORIES

# ============================================================
# 1. 加载数据
# ============================================================
print("=" * 60)
print("1. 加载 NSL-KDD 数据集")
print("=" * 60)

train, test = load_full_dataset('data/raw')

# ============================================================
# 2. 基本信息
# ============================================================
print("\n" + "=" * 60)
print("2. 数据集基本信息")
print("=" * 60)

for name, df in [("训练集", train), ("测试集", test)]:
    if df is not None:
        print(f"\n--- {name} ---")
        print(f"记录数: {df.shape[0]}")
        print(f"特征数: {df.shape[1] - 3}")  # 减去 attack_type, category, difficulty
        print(f"内存占用: {df.memory_usage(deep=True).sum() / 1024 / 1024:.1f} MB")

# ============================================================
# 3. 类别分布
# ============================================================
print("\n" + "=" * 60)
print("3. 攻击类别分布")
print("=" * 60)

for name, df in [("训练集", train), ("测试集", test)]:
    if df is not None:
        print(f"\n--- {name} 大类分布 ---")
        cat_counts = df['category'].value_counts()
        cat_pct = df['category'].value_counts(normalize=True) * 100
        for cat in cat_counts.index:
            print(f"  {cat:10s}: {cat_counts[cat]:6d} ({cat_pct[cat]:5.1f}%)")

        print(f"\n--- {name} 攻击子类型（Top 15）---")
        attack_counts = df['attack_type'].value_counts().head(15)
        for atk, cnt in attack_counts.items():
            print(f"  {atk:20s}: {cnt:6d}")

# ============================================================
# 4. 数值特征统计
# ============================================================
print("\n" + "=" * 60)
print("4. 关键数值特征统计（训练集）")
print("=" * 60)

if train is not None:
    # 选择数值列
    num_cols = train.select_dtypes(include=[np.number]).columns.tolist()
    # 去掉 is_attack, difficulty
    num_cols = [c for c in num_cols if c not in ['is_attack', 'difficulty']]

    # 分别统计正常流量和攻击流量的特征
    normal = train[train['category'] == 'Normal']
    attack = train[train['category'] != 'Normal']

    print(f"\n{'特征':25s} {'正常均值':>12s} {'攻击均值':>12s} {'差异':>12s}")
    print("-" * 65)
    for col in num_cols[:20]:  # 只看前20个关键特征
        n_mean = normal[col].mean()
        a_mean = attack[col].mean()
        diff = abs(n_mean - a_mean)
        print(f"{col:25s} {n_mean:12.2f} {a_mean:12.2f} {diff:12.2f}")

# ============================================================
# 5. 类别特征分布
# ============================================================
print("\n" + "=" * 60)
print("5. 协议类型和服务分布")
print("=" * 60)

if train is not None:
    print("\n协议类型 (protocol_type) 分布:")
    print(train['protocol_type'].value_counts())

    print("\nTop 10 服务 (service):")
    print(train['service'].value_counts().head(10))

    print("\n连接状态 (flag):")
    print(train['flag'].value_counts())

# ============================================================
# 6. 类别不平衡分析
# ============================================================
print("\n" + "=" * 60)
print("6. 类别不平衡分析")
print("=" * 60)

if train is not None:
    print(f"\n正常流量占比: {train['is_attack'].value_counts(normalize=True)[0]*100:.1f}%")
    print(f"攻击流量占比: {train['is_attack'].value_counts(normalize=True)[1]*100:.1f}%")
    print(f"U2R 攻击仅 {sum(train['category']=='U2R')} 条，占比 {sum(train['category']=='U2R')/len(train)*100:.3f}%")
    print("=> U2R 和 R2L 类别严重不足，需要使用 SMOTE 或类别加权处理")

# ============================================================
# 7. 生成可视化图表（保存到文件）
# ============================================================
print("\n" + "=" * 60)
print("7. 生成可视化图表...")
print("=" * 60)

os.makedirs('data/processed', exist_ok=True)

if train is not None:
    # 图1: 攻击类别饼图
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    cat_counts = train['category'].value_counts()
    colors = ['#2ecc71', '#e74c3c', '#f39c12', '#9b59b6', '#3498db']
    axes[0].pie(cat_counts.values, labels=cat_counts.index, autopct='%1.1f%%',
                colors=colors, startangle=90)
    axes[0].set_title('Training Set - Attack Categories', fontsize=14, fontweight='bold')

    # 图2: 二分类饼图
    axes[1].pie([sum(train['category'] == 'Normal'), sum(train['category'] != 'Normal')],
                labels=['Normal', 'Attack'], autopct='%1.1f%%',
                colors=['#2ecc71', '#e74c3c'], startangle=90, explode=(0, 0.05))
    axes[1].set_title('Training Set - Normal vs Attack', fontsize=14, fontweight='bold')

    plt.tight_layout()
    plt.savefig('data/processed/class_distribution.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("  [OK] data/processed/class_distribution.png")

    # 图3: 关键特征对比（正常 vs 攻击）
    key_features = ['duration', 'src_bytes', 'dst_bytes', 'count', 'srv_count',
                    'serror_rate', 'dst_host_count', 'dst_host_srv_count']
    fig, axes = plt.subplots(2, 4, figsize=(16, 10))
    axes = axes.flatten()

    for i, feat in enumerate(key_features):
        # 用 log scale 处理偏斜分布
        normal_vals = train[train['category'] == 'Normal'][feat].clip(lower=0)
        attack_vals = train[train['category'] != 'Normal'][feat].clip(lower=0)

        axes[i].hist(normal_vals, bins=50, alpha=0.6, label='Normal', color='#2ecc71', density=True)
        axes[i].hist(attack_vals, bins=50, alpha=0.6, label='Attack', color='#e74c3c', density=True)
        axes[i].set_title(feat, fontsize=10)
        axes[i].set_yscale('log')
        axes[i].legend(fontsize=8)

    plt.suptitle('Feature Distribution: Normal vs Attack (Log Scale)', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig('data/processed/feature_comparison.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("  [OK] data/processed/feature_comparison.png")

    # 图4: 特征相关性热图（Top 20 数值特征）
    num_cols_subset = num_cols[:20]
    corr = train[num_cols_subset].corr()
    plt.figure(figsize=(14, 12))
    sns.heatmap(corr, cmap='RdBu_r', center=0, annot=False,
                xticklabels=True, yticklabels=True,
                linewidths=0.5, cbar_kws={'shrink': 0.8})
    plt.title('Feature Correlation Matrix (Top 20 Features)', fontsize=14, fontweight='bold')
    plt.xticks(rotation=45, ha='right', fontsize=8)
    plt.yticks(fontsize=8)
    plt.tight_layout()
    plt.savefig('data/processed/correlation_heatmap.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("  [OK] data/processed/correlation_heatmap.png")

print("\n数据探索完成！图表已保存到 data/processed/ 目录")
