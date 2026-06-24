"""
模型评估工具 — 通用的评估函数，供两个模型共用

提供：
- 分类报告打印
- 混淆矩阵可视化
- 特征重要性可视化
- 异常检测评估
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # 非交互式后端，不需要GUI
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    classification_report, confusion_matrix,
    roc_curve, auc, precision_recall_curve
)
from typing import Optional

# 中文字体设置
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# 配色方案
COLORS = {
    'Normal': '#2ecc71',
    'DoS': '#e74c3c',
    'Probe': '#f39c12',
    'U2R': '#9b59b6',
    'R2L': '#3498db',
    'normal': '#2ecc71',
    'anomaly': '#e74c3c',
}


def print_evaluation(y_true, y_pred, labels: list, title: str = "评估结果"):
    """
    打印详细的分类评估报告。

    Args:
        y_true: 真实标签
        y_pred: 预测标签
        labels: 类别名称列表
        title: 标题
    """
    print(f"\n{'='*60}")
    print(f" {title}")
    print(f"{'='*60}")

    print("\n分类报告:")
    print(classification_report(y_true, y_pred, target_names=labels, digits=4))

    # 各类别准确率
    cm = confusion_matrix(y_true, y_pred, labels=range(len(labels)))
    per_class_acc = cm.diagonal() / cm.sum(axis=1)
    print("\n各类别准确率:")
    for label, acc in zip(labels, per_class_acc):
        bar = '#' * int(acc * 30)
        print(f"  {label:10s}: {acc:.4f} {bar}")


def plot_confusion_matrix(
    cm: np.ndarray,
    labels: list,
    normalize: bool = True,
    save_path: Optional[str] = None,
    figsize: tuple = (10, 8),
):
    """
    绘制混淆矩阵热图。

    Args:
        cm: 混淆矩阵
        labels: 类别标签
        normalize: 是否归一化（显示百分比）
        save_path: 保存路径，None 则显示
    """
    if normalize:
        cm_display = cm.astype('float') / cm.sum(axis=1, keepdims=True)
        fmt = '.2f'
        vmax = 1.0
    else:
        cm_display = cm
        fmt = 'd'
        vmax = None

    plt.figure(figsize=figsize)
    sns.heatmap(
        cm_display,
        annot=True,
        fmt=fmt,
        cmap='Blues',
        xticklabels=labels,
        yticklabels=labels,
        vmin=0,
        vmax=vmax,
        linewidths=0.5,
        cbar_kws={'shrink': 0.8},
    )
    plt.xlabel('Predicted', fontsize=12)
    plt.ylabel('True', fontsize=12)
    plt.title('Confusion Matrix', fontsize=14, fontweight='bold')
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"  混淆矩阵已保存: {save_path}")
    else:
        plt.show()


def plot_feature_importance(
    model,
    feature_names: list,
    top_n: int = 20,
    save_path: Optional[str] = None,
):
    """
    绘制特征重要性排名图（仅适用于树模型）。

    Args:
        model: 训练好的模型（需要有 feature_importances_ 属性）
        feature_names: 特征名列表
        top_n: 显示前 N 个重要特征
        save_path: 保存路径
    """
    if not hasattr(model, 'feature_importances_'):
        print("模型没有 feature_importances_ 属性，跳过")
        return

    importances = model.feature_importances_
    indices = np.argsort(importances)[::-1][:top_n]

    plt.figure(figsize=(10, 8))
    colors = plt.cm.Reds(np.linspace(0.3, 0.9, top_n))

    plt.barh(range(top_n), importances[indices][::-1], color=colors[::-1])
    plt.yticks(range(top_n), [feature_names[i] for i in indices][::-1])
    plt.xlabel('Importance', fontsize=12)
    plt.title(f'Top {top_n} Feature Importance (Random Forest)', fontsize=14, fontweight='bold')
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"  特征重要性已保存: {save_path}")
    else:
        plt.show()

    # 打印文本版
    print(f"\nTop {top_n} 重要特征:")
    for rank, idx in enumerate(indices, 1):
        print(f"  {rank:2d}. {feature_names[idx]:25s}: {importances[idx]:.4f}")


def plot_anomaly_distribution(
    scores: np.ndarray,
    labels: np.ndarray,
    threshold: float = None,
    save_path: Optional[str] = None,
):
    """
    绘制异常分数分布直方图（用于模型二评估）。

    Args:
        scores: 异常分数（越高越异常）
        labels: 真实标签（0=正常, 1=攻击）
        threshold: 异常判定阈值
        save_path: 保存路径
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # 左图：正常 vs 攻击的分数分布
    normal_scores = scores[labels == 0]
    attack_scores = scores[labels == 1]

    axes[0].hist(normal_scores, bins=50, alpha=0.6, label='Normal', color=COLORS['Normal'], density=True)
    axes[0].hist(attack_scores, bins=50, alpha=0.6, label='Attack', color=COLORS['DoS'], density=True)
    if threshold is not None:
        axes[0].axvline(threshold, color='red', linestyle='--', linewidth=2,
                        label=f'Threshold = {threshold:.3f}')
    axes[0].set_xlabel('Anomaly Score')
    axes[0].set_ylabel('Density')
    axes[0].set_title('Anomaly Score Distribution')
    axes[0].legend()

    # 右图：箱线图
    data_to_plot = [normal_scores, attack_scores]
    bp = axes[1].boxplot(data_to_plot, labels=['Normal', 'Attack'], patch_artist=True)
    bp['boxes'][0].set_facecolor(COLORS['Normal'])
    bp['boxes'][1].set_facecolor(COLORS['DoS'])
    axes[1].set_ylabel('Anomaly Score')
    axes[1].set_title('Score Distribution by Class')

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"  异常分布图已保存: {save_path}")
    else:
        plt.show()


def evaluate_anomaly_detection(y_true: np.ndarray, y_pred: np.ndarray, scores: np.ndarray = None):
    """
    评估异常检测模型性能。

    Args:
        y_true: 真实标签 (0=正常, 1=异常/攻击)
        y_pred: 预测标签
        scores: 异常分数（可选，用于ROC）
    """
    from sklearn.metrics import (
        accuracy_score, precision_score, recall_score, f1_score,
        roc_auc_score
    )

    print(f"\n{'='*60}")
    print(f" 异常检测评估")
    print(f"{'='*60}")

    print(f"\n准确率 (Accuracy):  {accuracy_score(y_true, y_pred):.4f}")
    print(f"精确率 (Precision): {precision_score(y_true, y_pred):.4f}")
    print(f"召回率 (Recall):    {recall_score(y_true, y_pred):.4f}")
    print(f"F1 分数:            {f1_score(y_true, y_pred):.4f}")

    if scores is not None:
        print(f"ROC-AUC:            {roc_auc_score(y_true, scores):.4f}")

    cm = confusion_matrix(y_true, y_pred)
    print(f"\n混淆矩阵:")
    print(f"              Predicted")
    print(f"              Normal  Attack")
    print(f"Actual Normal  {cm[0,0]:5d}   {cm[0,1]:5d}")
    print(f"       Attack   {cm[1,0]:5d}   {cm[1,1]:5d}")

    # 误报率和漏报率
    fpr = cm[0, 1] / (cm[0, 0] + cm[0, 1])  # 正常被误判为攻击
    fnr = cm[1, 0] / (cm[1, 0] + cm[1, 1])  # 攻击被漏判为正常
    print(f"\n误报率 (FPR): {fpr:.4f} — 正常流量被错误告警")
    print(f"漏报率 (FNR): {fnr:.4f} — 攻击流量被漏过")

    return {
        'accuracy': accuracy_score(y_true, y_pred),
        'precision': precision_score(y_true, y_pred),
        'recall': recall_score(y_true, y_pred),
        'f1': f1_score(y_true, y_pred),
        'fpr': fpr,
        'fnr': fnr,
    }
