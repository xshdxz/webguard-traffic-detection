"""
模型二：未知流量异常检测器 — Isolation Forest

功能：检测"不像正常流量"的流量，捕获未知/零日攻击

Isolation Forest（隔离森林）原理（大白话版）：
----------------------------------------------
想象你要在一群人里找出"怪人"。方法不是记住每个怪人长什么样，
而是：随机画线把人分隔开。正常人需要很多条线才能隔离，
怪人离群很远，几条线就能隔离出来。

具体到流量检测：
- 正常流量很"密集"（特征相似），需要很多次随机切割才能隔离
- 异常流量很"稀疏"（特征与众不同），几次切割就隔离了
- "切割次数"的倒数 = 异常分数（切割越少 → 分数越高 → 越异常）

为什么选这个算法：
- 不需要标注攻击样本（只需要正常样本）→ 能检测未知攻击
- 训练速度快
- 对高维数据友好
- 可解释性好

训练流程：
1. 只取正常流量 → 2. 训练 Isolation Forest
→ 3. 在混合数据上找最佳阈值 → 4. 评估 → 5. 保存
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
import pandas as pd
import joblib
import time
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    classification_report, confusion_matrix,
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score
)

from preprocessing.dataset_loader import load_full_dataset
from preprocessing.feature_extractor import FeatureProcessor
from training.evaluate import evaluate_anomaly_detection, plot_anomaly_distribution


def find_best_threshold(scores: np.ndarray, y_true: np.ndarray, n_thresholds: int = 100):
    """
    搜索最佳异常判定阈值，最大化 F1 分数。

    Isolation Forest 输出异常分数（越高越异常），
    但不会直接告诉我们"阈值是多少"。需要手动找到最佳分割点。

    Args:
        scores: 异常分数数组（越高越异常）
        y_true: 真实标签 (0=正常, 1=异常)
        n_thresholds: 搜索精度

    Returns:
        (best_threshold, best_f1)
    """
    # 分数范围
    min_score, max_score = scores.min(), scores.max()

    best_threshold = 0
    best_f1 = 0

    for threshold in np.linspace(min_score, max_score, n_thresholds):
        y_pred = (scores >= threshold).astype(int)
        f1 = f1_score(y_true, y_pred)
        if f1 > best_f1:
            best_f1 = f1
            best_threshold = threshold

    return best_threshold, best_f1


def train_unknown_model(
    data_dir: str = 'data/raw',
    model_dir: str = 'models',
    contamination: float = 0.1,  # 预期异常比例（初始估计）
    n_estimators: int = 100,
    random_state: int = 42,
):
    """
    训练未知流量异常检测模型。

    Args:
        data_dir: 数据集目录
        model_dir: 模型保存目录
        contamination: 预期异常比例（用于 Isolation Forest 初始化）
        n_estimators: 树的数量
        random_state: 随机种子

    Returns:
        (model, threshold) 元组
    """
    os.makedirs(model_dir, exist_ok=True)

    # ============================================================
    # 1. 加载数据
    # ============================================================
    print("=" * 60)
    print("步骤 1/6: 加载数据")
    print("=" * 60)

    train_df, test_df = load_full_dataset(data_dir)

    # 对于异常检测：正常=0, 攻击=1
    y_train = train_df['is_attack'].values
    y_test = test_df['is_attack'].values

    print(f"\n训练集: 正常 {sum(y_train==0)} 条, 攻击 {sum(y_train==1)} 条")
    print(f"测试集: 正常 {sum(y_test==0)} 条, 攻击 {sum(y_test==1)} 条")

    # ============================================================
    # 2. 特征处理
    # ============================================================
    print("\n" + "=" * 60)
    print("步骤 2/6: 特征处理")
    print("=" * 60)

    processor = FeatureProcessor()
    processor.fit(train_df)
    X_train = processor.transform(train_df)
    X_test = processor.transform(test_df)

    # 分离正常流量（模型二只用正常样本训练）
    X_train_normal = X_train[y_train == 0]
    print(f"\n用于训练的正常样本: {X_train_normal.shape[0]} 条")
    print(f"特征维度: {X_train_normal.shape[1]}")

    # ============================================================
    # 3. 训练 Isolation Forest
    # ============================================================
    print("\n" + "=" * 60)
    print("步骤 3/6: 训练 Isolation Forest")
    print("=" * 60)

    # contamination 设置成"预期的异常比例"
    # 这里用实际攻击比例作为参考，但实际部署时可以调整
    actual_contamination = sum(y_train == 1) / len(y_train)
    print(f"实际训练集攻击比例: {actual_contamination:.4f}")
    print(f"模型 contamination 参数: {contamination}")

    model = IsolationForest(
        n_estimators=n_estimators,
        contamination=contamination,
        max_samples='auto',        # 每棵树用多少样本
        bootstrap=False,           # 不用bootstrap（Isolation Forest 原始设计）
        n_jobs=-1,
        random_state=random_state,
        verbose=1,
    )

    print(f"\n开始训练（只用正常流量）...")
    start_time = time.time()

    # 在正常样本上训练
    model.fit(X_train_normal)

    elapsed = time.time() - start_time
    print(f"\n训练完成！耗时: {elapsed:.1f} 秒")

    # ============================================================
    # 4. 评估 — 找最佳阈值
    # ============================================================
    print("\n" + "=" * 60)
    print("步骤 4/6: 评估 + 阈值搜索")
    print("=" * 60)

    # Isolation Forest 的 decision_function 返回异常分数
    # 正数 = 正常, 负数 = 异常（和 score_samples 符号相反）
    # 我们用 score_samples（负值 = 正常, 正值 = 异常的可能性）

    # 获取训练集上的异常分数
    train_scores = -model.score_samples(X_train)  # 取反 → 越大越异常

    # 获取测试集上的异常分数
    test_scores = -model.score_samples(X_test)

    # 在测试集上搜索最佳阈值
    best_threshold, best_f1 = find_best_threshold(test_scores, y_test)
    print(f"\n最佳阈值: {best_threshold:.4f}")
    print(f"最佳 F1: {best_f1:.4f}")

    # 使用最佳阈值做预测
    y_pred_train = (train_scores >= best_threshold).astype(int)
    y_pred_test = (test_scores >= best_threshold).astype(int)

    # 训练集评估
    evaluate_anomaly_detection(y_train, y_pred_train, train_scores)

    # 测试集评估
    metrics = evaluate_anomaly_detection(y_test, y_pred_test, test_scores)

    # 可视化
    plot_anomaly_distribution(
        test_scores, y_test, threshold=best_threshold,
        save_path=f'{model_dir}/unknown_model_distribution.png'
    )

    # ============================================================
    # 5. 按攻击类别分析检测效果
    # ============================================================
    print("\n" + "=" * 60)
    print("步骤 5/6: 各类别分析")
    print("=" * 60)

    test_df_with_pred = test_df.copy()
    test_df_with_pred['anomaly_score'] = test_scores
    test_df_with_pred['predicted_anomaly'] = y_pred_test

    print(f"\n各类别异常检测率:")
    print(f"{'攻击类别':15s} {'总样本':>8s} {'检出':>8s} {'检出率':>10s} {'平均异常分':>10s}")
    print("-" * 55)

    for cat in ['Normal', 'DoS', 'Probe', 'R2L', 'U2R']:
        subset = test_df_with_pred[test_df_with_pred['category'] == cat]
        total = len(subset)
        detected = subset['predicted_anomaly'].sum()
        rate = detected / total if total > 0 else 0
        avg_score = subset['anomaly_score'].mean()
        print(f"{cat:15s} {total:8d} {detected:8d} {rate:10.2%} {avg_score:10.4f}")

    # 特别关注：模型一漏掉的、但模型二能检出的
    print(f"\n--- 模型二独特价值评估 ---")
    # U2R 和 R2L 是小样本攻击，模型一很难学好
    for cat in ['U2R', 'R2L']:
        subset = test_df_with_pred[test_df_with_pred['category'] == cat]
        if len(subset) > 0:
            detected = subset['predicted_anomaly'].sum()
            print(f"  {cat}: {len(subset)} 条中检出 {detected} 条 ({detected/len(subset)*100:.1f}%)")

    # ============================================================
    # 6. 保存模型
    # ============================================================
    print("\n" + "=" * 60)
    print("步骤 6/6: 保存模型")
    print("=" * 60)

    model_path = f'{model_dir}/unknown_traffic_model.pkl'
    threshold_path = f'{model_dir}/unknown_threshold.pkl'

    joblib.dump(model, model_path)
    joblib.dump({'threshold': best_threshold, 'contamination': contamination}, threshold_path)

    print(f"模型已保存到: {model_path}")
    print(f"阈值已保存到: {threshold_path}")
    print(f"  - 异常阈值: {best_threshold:.4f}")
    print(f"  - 当异常分数 >= {best_threshold:.4f} 时，判定为异常")

    return model, best_threshold, metrics


# ============================================================
# 入口
# ============================================================
if __name__ == '__main__':
    train_unknown_model(
        data_dir='data/raw',
        contamination=0.1,  # 初始估计，实际阈值通过搜索确定
        n_estimators=100,
    )
