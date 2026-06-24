"""
双模型联合推理引擎 — 系统的核心大脑

工作流程：
---------
输入流量特征
    │
    ▼
模型一（Random Forest 分类器）
    │  输出：攻击类别 + 每类概率
    │
    ├─ 最大概率 >= 置信阈值（0.7）
    │   └─→ 直接输出分类结果："这是 DoS 攻击"
    │
    └─ 最大概率 < 置信阈值（模型不确定）
        │
        ▼
    模型二（Isolation Forest 异常检测）
        │  输出：异常分数
        │
        ├─ 异常分数 >= 异常阈值
        │   └─→ 🚨 告警："未知可疑流量！"
        │
        └─ 异常分数 < 异常阈值
            └─→ "正常，但类型不确定"

为什么这样设计：
- 模型一擅长已知攻击 → 快速分类
- 模型二擅长发现"不对劲"的流量 → 捕获零日攻击
- 两级联动 = 减少误报 + 不漏过未知威胁
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
import pandas as pd
import joblib
from typing import Dict, Optional, Tuple
from dataclasses import dataclass, field
from enum import Enum

from preprocessing.feature_extractor import FeatureProcessor


class DetectionResult(Enum):
    """检测结果类型"""
    KNOWN_ATTACK = "known_attack"       # 模型一识别出的已知攻击
    KNOWN_NORMAL = "known_normal"       # 模型一识别出的正常流量
    UNKNOWN_SUSPICIOUS = "unknown_suspicious"  # 模型二标记的异常流量
    UNKNOWN_NORMAL = "unknown_normal"   # 两个模型都认为正常
    ERROR = "error"                     # 推理出错


@dataclass
class TrafficAlert:
    """流量检测告警"""
    result_type: DetectionResult
    # 模型一输出
    known_label: Optional[str] = None       # "DoS", "Normal", "Probe" 等
    known_confidence: float = 0.0           # 模型一的置信度 [0, 1]
    known_probabilities: Dict[str, float] = field(default_factory=dict)
    # 模型二输出
    anomaly_score: float = 0.0              # 异常分数（越高越异常）
    is_anomalous: bool = False              # 是否判定为异常
    # 综合判断
    severity: str = "info"                  # info / warning / critical
    message: str = ""                       # 人类可读的告警信息
    # 原始数据
    raw_features: Optional[np.ndarray] = None
    timestamp: Optional[str] = None


class DualModelDetector:
    """
    双模型联合检测器

    使用方法:
        detector = DualModelDetector()
        detector.load_models('models/')
        alert = detector.detect(features)
        print(alert.message)
    """

    def __init__(self, confidence_threshold: float = 0.7):
        """
        Args:
            confidence_threshold: 模型一置信度阈值。
                最大概率 >= 此值 → 直接采用模型一结果
                最大概率 < 此值 → 调用模型二做二次判断
        """
        self.confidence_threshold = confidence_threshold
        self.known_model = None          # Random Forest
        self.unknown_model = None        # Isolation Forest
        self.feature_processor = None    # 特征标准化
        self.label_encoder = None        # 标签解码
        self.anomaly_threshold = 0.0     # 异常判定阈值
        self._loaded = False

    def load_models(self, model_dir: str = 'models'):
        """
        加载所有预训练模型。

        Args:
            model_dir: 模型文件目录
        """
        print("加载模型...")

        # 加载模型一
        known_path = f'{model_dir}/known_traffic_model.pkl'
        self.known_model = joblib.load(known_path)
        print(f"  [OK] 已知流量分类器: {known_path}")

        # 加载模型二
        unknown_path = f'{model_dir}/unknown_traffic_model.pkl'
        self.unknown_model = joblib.load(unknown_path)
        print(f"  [OK] 未知流量检测器: {unknown_path}")

        # 加载特征处理器
        processor_path = f'{model_dir}/feature_processor.pkl'
        self.feature_processor = FeatureProcessor.load(processor_path)

        # 加载标签编码器
        encoder_path = f'{model_dir}/known_label_encoder.pkl'
        self.label_encoder = joblib.load(encoder_path)
        print(f"  [OK] 标签编码器: {encoder_path}")

        # 加载异常阈值
        threshold_path = f'{model_dir}/unknown_threshold.pkl'
        threshold_data = joblib.load(threshold_path)
        self.anomaly_threshold = threshold_data['threshold']
        print(f"  [OK] 异常阈值: {self.anomaly_threshold:.4f}")

        self._loaded = True
        print("所有模型加载完成！\n")

    def detect(self, features: np.ndarray) -> TrafficAlert:
        """
        对单条流量执行双模型联合检测。

        Args:
            features: 特征向量，形状 (41,) 或 (1, 41)

        Returns:
            TrafficAlert 对象，包含检测结果
        """
        if not self._loaded:
            return TrafficAlert(
                result_type=DetectionResult.ERROR,
                message="模型未加载，请先调用 load_models()"
            )

        # 确保是2D数组
        if features.ndim == 1:
            features = features.reshape(1, -1)

        try:
            # ============================================================
            # 第一步：模型一 — 已知分类
            # ============================================================
            probas = self.known_model.predict_proba(features)[0]  # 各类概率
            pred_class_idx = np.argmax(probas)
            max_proba = probas[pred_class_idx]
            pred_label = self.label_encoder.inverse_transform([pred_class_idx])[0]

            # 构建概率字典
            proba_dict = {
                label: float(proba)
                for label, proba in zip(self.label_encoder.classes_, probas)
            }

            # ============================================================
            # 第二步：判断置信度
            # ============================================================
            if max_proba >= self.confidence_threshold:
                # 模型一很有把握 → 直接采用
                if pred_label == 'Normal':
                    return TrafficAlert(
                        result_type=DetectionResult.KNOWN_NORMAL,
                        known_label='Normal',
                        known_confidence=float(max_proba),
                        known_probabilities=proba_dict,
                        anomaly_score=0.0,
                        is_anomalous=False,
                        severity='info',
                        message=f"[正常] 置信度 {max_proba:.1%} — 正常流量",
                        raw_features=features,
                    )
                else:
                    # 确定是攻击
                    severity = 'critical' if pred_label in ['U2R', 'R2L'] else 'warning'
                    return TrafficAlert(
                        result_type=DetectionResult.KNOWN_ATTACK,
                        known_label=pred_label,
                        known_confidence=float(max_proba),
                        known_probabilities=proba_dict,
                        anomaly_score=0.0,
                        is_anomalous=True,
                        severity=severity,
                        message=f"[攻击] {pred_label} — 置信度 {max_proba:.1%}",
                        raw_features=features,
                    )

            # ============================================================
            # 第三步：模型一不确定 → 模型二判断
            # ============================================================
            # 获取异常分数
            anomaly_score = -self.unknown_model.score_samples(features)[0]
            is_anomalous = anomaly_score >= self.anomaly_threshold

            if is_anomalous:
                # 模型一不确定 + 模型二说异常 → 告警
                severity = 'critical'  # 未知攻击，重点关注
                return TrafficAlert(
                    result_type=DetectionResult.UNKNOWN_SUSPICIOUS,
                    known_label=None,
                    known_confidence=float(max_proba),
                    known_probabilities=proba_dict,
                    anomaly_score=float(anomaly_score),
                    is_anomalous=True,
                    severity=severity,
                    message=(
                        f"[可疑] 未知异常流量！模型一不确定({max_proba:.1%})，"
                        f"模型二异常分 {anomaly_score:.4f} >= 阈值 {self.anomaly_threshold:.4f}"
                    ),
                    raw_features=features,
                )
            else:
                # 两个模型都没问题 → 大概率正常
                return TrafficAlert(
                    result_type=DetectionResult.UNKNOWN_NORMAL,
                    known_label=None,
                    known_confidence=float(max_proba),
                    known_probabilities=proba_dict,
                    anomaly_score=float(anomaly_score),
                    is_anomalous=False,
                    severity='info',
                    message=f"[正常] 模型一不确定但模型二未检测到异常",
                    raw_features=features,
                )

        except Exception as e:
            return TrafficAlert(
                result_type=DetectionResult.ERROR,
                message=f"推理错误: {str(e)}"
            )

    def detect_batch(self, features_batch: np.ndarray) -> list:
        """
        批量检测多条流量（向量化，高效）。

        Args:
            features_batch: 特征矩阵，形状 (n_samples, 41)

        Returns:
            TrafficAlert 列表
        """
        if not self._loaded:
            return [TrafficAlert(result_type=DetectionResult.ERROR,
                    message="模型未加载")] * len(features_batch)

        n = len(features_batch)
        alerts = []

        # 批量预测（一次调用，比逐条快很多）
        all_probas = self.known_model.predict_proba(features_batch)  # (n, n_classes)
        all_anomaly_scores = -self.unknown_model.score_samples(features_batch)  # (n,)

        for i in range(n):
            probas = all_probas[i]
            pred_class_idx = np.argmax(probas)
            max_proba = probas[pred_class_idx]
            pred_label = self.label_encoder.inverse_transform([pred_class_idx])[0]

            proba_dict = {
                label: float(proba)
                for label, proba in zip(self.label_encoder.classes_, probas)
            }

            anomaly_score = float(all_anomaly_scores[i])
            is_anomalous = anomaly_score >= self.anomaly_threshold

            if max_proba >= self.confidence_threshold:
                if pred_label == 'Normal':
                    alerts.append(TrafficAlert(
                        result_type=DetectionResult.KNOWN_NORMAL,
                        known_label='Normal', known_confidence=float(max_proba),
                        known_probabilities=proba_dict,
                        anomaly_score=0.0, is_anomalous=False,
                        severity='info',
                        message=f"[正常] 置信度 {max_proba:.1%}",
                    ))
                else:
                    severity = 'critical' if pred_label in ['U2R', 'R2L'] else 'warning'
                    alerts.append(TrafficAlert(
                        result_type=DetectionResult.KNOWN_ATTACK,
                        known_label=pred_label, known_confidence=float(max_proba),
                        known_probabilities=proba_dict,
                        anomaly_score=0.0, is_anomalous=True,
                        severity=severity,
                        message=f"[攻击] {pred_label} — 置信度 {max_proba:.1%}",
                    ))
            elif is_anomalous:
                alerts.append(TrafficAlert(
                    result_type=DetectionResult.UNKNOWN_SUSPICIOUS,
                    known_label=None, known_confidence=float(max_proba),
                    known_probabilities=proba_dict,
                    anomaly_score=anomaly_score, is_anomalous=True,
                    severity='critical',
                    message=f"[可疑] 未知异常流量！异常分 {anomaly_score:.4f}",
                ))
            else:
                alerts.append(TrafficAlert(
                    result_type=DetectionResult.UNKNOWN_NORMAL,
                    known_label=None, known_confidence=float(max_proba),
                    known_probabilities=proba_dict,
                    anomaly_score=anomaly_score, is_anomalous=False,
                    severity='info',
                    message=f"[正常] 模型一不确定但模型二未检测到异常",
                ))

        return alerts

    def get_statistics(self, alerts: list) -> dict:
        """
        统计一批检测结果。

        Args:
            alerts: TrafficAlert 列表

        Returns:
            统计字典
        """
        stats = {
            'total': len(alerts),
            'known_attack': 0,
            'known_normal': 0,
            'unknown_suspicious': 0,
            'unknown_normal': 0,
            'error': 0,
            'by_attack_type': {},
            'critical_count': 0,
            'warning_count': 0,
            'info_count': 0,
        }

        for alert in alerts:
            stats[alert.result_type.value] = stats.get(alert.result_type.value, 0) + 1

            if alert.severity == 'critical':
                stats['critical_count'] += 1
            elif alert.severity == 'warning':
                stats['warning_count'] += 1
            else:
                stats['info_count'] += 1

            if alert.known_label:
                stats['by_attack_type'][alert.known_label] = \
                    stats['by_attack_type'].get(alert.known_label, 0) + 1

        return stats


# ============================================================
# 测试入口
# ============================================================
if __name__ == '__main__':
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

    from preprocessing.dataset_loader import load_full_dataset

    print("=" * 60)
    print("双模型联合推理测试")
    print("=" * 60)

    # 加载模型
    detector = DualModelDetector(confidence_threshold=0.7)
    detector.load_models('models')

    # 加载测试数据
    _, test_df = load_full_dataset('data/raw')
    processor = detector.feature_processor
    X_test = processor.transform(test_df)
    y_test = test_df['category'].values

    # 随机选取一些样本测试
    np.random.seed(42)
    sample_indices = np.random.choice(len(X_test), size=20, replace=False)

    print(f"\n{'='*60}")
    print(f"随机测试 20 条样本")
    print(f"{'='*60}")

    results = []
    for idx in sample_indices:
        features = X_test[idx:idx+1]
        true_label = y_test[idx]
        alert = detector.detect(features)

        status = "✓" if (
            (alert.result_type == DetectionResult.KNOWN_NORMAL and true_label == 'Normal') or
            (alert.result_type == DetectionResult.KNOWN_ATTACK and true_label != 'Normal') or
            (alert.result_type == DetectionResult.UNKNOWN_SUSPICIOUS and true_label != 'Normal')
        ) else "✗"

        print(f"\n[{status}] 真实: {true_label}")
        print(f"    {alert.message}")
        print(f"    模型一概率: {alert.known_probabilities}")
        print(f"    异常分数: {alert.anomaly_score:.4f}")
        print(f"    严重程度: {alert.severity}")
        results.append(alert)

    # 批量测试统计
    print(f"\n{'='*60}")
    print(f"全量测试集统计")
    print(f"{'='*60}")

    all_alerts = detector.detect_batch(X_test)
    stats = detector.get_statistics(all_alerts)

    print(f"\n总样本: {stats['total']}")
    print(f"已知攻击: {stats['known_attack']}")
    print(f"已知正常: {stats['known_normal']}")
    print(f"未知可疑: {stats['unknown_suspicious']}")
    print(f"未知正常: {stats['unknown_normal']}")
    print(f"\n按类别统计:")
    for atype, count in sorted(stats['by_attack_type'].items()):
        print(f"  {atype}: {count}")
    print(f"\n严重程度分布:")
    print(f"  CRITICAL: {stats['critical_count']}")
    print(f"  WARNING:  {stats['warning_count']}")
    print(f"  INFO:     {stats['info_count']}")
