"""
模型一：已知流量分类器 — Random Forest

功能：识别已知攻击类型（Normal, DoS, Probe, U2R, R2L）

Random Forest（随机森林）原理（大白话版）：
----------------------------------------------
想象一群专家（决策树）在投票判断一条流量是什么类型。
每个专家只看一部分特征（随机选择），给出自己的判断，
最后少数服从多数。这样做的好处：
- 不会"过拟合"（死记硬背训练数据）
- 对噪声不敏感
- 能告诉我们哪些特征最重要

训练流程：
1. 加载数据 → 2. 特征处理 → 3. 处理类别不平衡
→ 4. 训练模型 → 5. 评估 → 6. 保存模型
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
import pandas as pd
import joblib
import time
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.metrics import (
    classification_report, confusion_matrix,
    accuracy_score, precision_score, recall_score, f1_score
)
from imblearn.over_sampling import SMOTE
from imblearn.combine import SMOTEENN

from preprocessing.dataset_loader import load_full_dataset, ATTACK_CATEGORIES
from preprocessing.feature_extractor import FeatureProcessor
from training.evaluate import print_evaluation, plot_confusion_matrix, plot_feature_importance


def train_known_model(
    data_dir: str = 'data/raw',
    model_dir: str = 'models',
    use_smote: bool = True,
    n_estimators: int = 100,
    max_depth: int = None,
    random_state: int = 42,
):
    """
    训练已知流量分类模型。

    Args:
        data_dir: 数据集目录
        model_dir: 模型保存目录
        use_smote: 是否使用 SMOTE 处理类别不平衡
        n_estimators: 随机森林的树数量（越多越准但越慢）
        max_depth: 树的最大深度（None=不限制）
        random_state: 随机种子

    Returns:
        (model, processor, label_encoder) 元组
    """
    os.makedirs(model_dir, exist_ok=True)

    # ============================================================
    # 1. 加载数据
    # ============================================================
    print("=" * 60)
    print("步骤 1/6: 加载数据")
    print("=" * 60)

    train_df, test_df = load_full_dataset(data_dir)

    # 准备标签
    y_train = train_df['category'].values
    y_test = test_df['category'].values

    print(f"\n训练集: {train_df.shape[0]} 条, 测试集: {test_df.shape[0]} 条")
    print(f"\n训练集类别分布:")
    for label, count in pd.Series(y_train).value_counts().items():
        print(f"  {label:8s}: {count:6d}")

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

    # 编码标签（文字 → 数字）
    label_encoder = LabelEncoder()
    y_train_enc = label_encoder.fit_transform(y_train)
    y_test_enc = label_encoder.transform(y_test)

    print(f"\n标签类别: {label_encoder.classes_.tolist()}")
    print(f"特征维度: {X_train.shape[1]}")

    # ============================================================
    # 3. 处理类别不平衡（SMOTE）
    # ============================================================
    print("\n" + "=" * 60)
    print("步骤 3/6: 处理类别不平衡")
    print("=" * 60)

    if use_smote:
        print("使用 SMOTE 合成少数类样本...")
        print(f"  处理前: {dict(zip(*np.unique(y_train_enc, return_counts=True)))}")

        # SMOTE 在最少数类（U2R=52条）和最大数类（Normal=67343条）之间差距太大
        # 使用 SMOTEENN 会先合成再清理噪声
        # 但为了避免过拟合，设置合理的采样策略
        sampling_strategy = {
            label_encoder.transform(['U2R'])[0]: 1000,  # U2R 合成到1000条
            label_encoder.transform(['R2L'])[0]: 3000,  # R2L 合成到3000条
            label_encoder.transform(['Probe'])[0]: 15000,  # Probe 合成到15000条
        }

        try:
            smote = SMOTE(
                sampling_strategy=sampling_strategy,
                random_state=random_state,
                k_neighbors=3,  # U2R 只有52条，neighbors不能太大
            )
            X_train, y_train_enc = smote.fit_resample(X_train, y_train_enc)
            print(f"  处理后: {dict(zip(*np.unique(y_train_enc, return_counts=True)))}")
            print(f"  合成后训练集大小: {X_train.shape[0]} 条")
        except ValueError as e:
            print(f"  SMOTE 失败（可能样本太少）: {e}")
            print("  使用 class_weight='balanced' 替代")
            use_smote = False

    if not use_smote:
        print("使用 class_weight='balanced' 处理不平衡")
        # class_weight 会在训练时给少数类更高的权重

    # ============================================================
    # 4. 训练 Random Forest
    # ============================================================
    print("\n" + "=" * 60)
    print("步骤 4/6: 训练 Random Forest 分类器")
    print("=" * 60)

    # 构建模型
    if use_smote:
        class_weight = None  # SMOTE 后各类已平衡
    else:
        class_weight = 'balanced'

    model = RandomForestClassifier(
        n_estimators=n_estimators,      # 100棵树
        max_depth=max_depth,            # 不限制深度
        min_samples_split=5,            # 至少5个样本才分裂（防过拟合）
        min_samples_leaf=2,             # 叶子最少2个样本
        class_weight=class_weight,
        n_jobs=-1,                      # 使用所有CPU核心
        random_state=random_state,
        verbose=1,
    )

    print(f"模型配置:")
    print(f"  树的数量: {n_estimators}")
    print(f"  最大深度: {max_depth or '不限制'}")
    print(f"  类别权重: {class_weight}")
    print(f"\n开始训练...")
    start_time = time.time()

    model.fit(X_train, y_train_enc)

    elapsed = time.time() - start_time
    print(f"\n训练完成！耗时: {elapsed:.1f} 秒")

    # ============================================================
    # 5. 评估模型
    # ============================================================
    print("\n" + "=" * 60)
    print("步骤 5/6: 模型评估")
    print("=" * 60)

    # 交叉验证
    print("\n执行 5 折交叉验证...")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
    cv_scores = cross_val_score(model, X_train, y_train_enc, cv=cv, scoring='f1_weighted', n_jobs=-1)
    print(f"交叉验证 F1: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")

    # 测试集评估
    y_pred = model.predict(X_test)
    y_pred_labels = label_encoder.inverse_transform(y_pred)

    print(f"\n--- 测试集结果 ---")
    print(f"准确率 (Accuracy):  {accuracy_score(y_test_enc, y_pred):.4f}")
    print(f"精确率 (Precision): {precision_score(y_test_enc, y_pred, average='weighted'):.4f}")
    print(f"召回率 (Recall):    {recall_score(y_test_enc, y_pred, average='weighted'):.4f}")
    print(f"F1 分数:            {f1_score(y_test_enc, y_pred, average='weighted'):.4f}")

    print(f"\n详细分类报告:")
    print(classification_report(
        y_test_enc, y_pred,
        target_names=label_encoder.classes_,
        digits=4,
    ))

    # 混淆矩阵
    cm = confusion_matrix(y_test_enc, y_pred)
    plot_confusion_matrix(cm, label_encoder.classes_, save_path=f'{model_dir}/known_model_cm.png')

    # 特征重要性
    plot_feature_importance(
        model, processor.feature_names,
        top_n=20,
        save_path=f'{model_dir}/known_model_importance.png'
    )

    # ============================================================
    # 6. 保存模型
    # ============================================================
    print("\n" + "=" * 60)
    print("步骤 6/6: 保存模型")
    print("=" * 60)

    model_path = f'{model_dir}/known_traffic_model.pkl'
    encoder_path = f'{model_dir}/known_label_encoder.pkl'

    joblib.dump(model, model_path)
    joblib.dump(label_encoder, encoder_path)

    print(f"模型已保存到: {model_path}")
    print(f"标签编码器已保存到: {encoder_path}")
    print(f"特征处理器已保存到: {model_dir}/feature_processor.pkl")

    return model, processor, label_encoder


# ============================================================
# 入口
# ============================================================
if __name__ == '__main__':
    train_known_model(
        data_dir='data/raw',
        use_smote=True,
        n_estimators=100,
    )
