"""
特征提取器 — 从原始网络流量（pcap包/流记录）提取 ML 模型可用的特征

两种使用场景：
1. 公开数据集（NSL-KDD）：特征已提取好 → 只需做编码和归一化
2. 实时抓包（scapy）：原始包 → 需要聚合提取特征

本模块提供统一的特征处理接口，确保实时抓包提取的特征
和训练时使用的特征格式一致。
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder, OneHotEncoder
from typing import Optional, Tuple
import joblib
import os


class FeatureProcessor:
    """
    特征处理器：统一处理数据集特征和实时流量特征

    处理流程：
    1. 类别特征编码（protocol_type, service, flag → 数字）
    2. 数值特征标准化（均值0，标准差1）
    3. 保存处理参数供推理时复用
    """

    def __init__(self):
        self.scaler: Optional[StandardScaler] = None
        self.label_encoders: dict = {}     # 每个类别特征一个 LabelEncoder
        self.feature_names: list = []       # 训练时的特征名列表
        self.num_features: list = []        # 数值特征名
        self.cat_features: list = []        # 类别特征名
        self._fitted = False

    def fit(self, df: pd.DataFrame, exclude_cols: list = None) -> 'FeatureProcessor':
        """
        在训练数据上拟合处理器。

        Args:
            df: 包含特征的 DataFrame
            exclude_cols: 需要排除的非特征列（如标签列）

        Returns:
            self
        """
        if exclude_cols is None:
            exclude_cols = ['attack_type', 'category', 'is_attack', 'difficulty']

        # 识别特征列
        feature_df = df.drop(columns=[c for c in exclude_cols if c in df.columns], errors='ignore')

        # 区分数值特征和类别特征
        self.num_features = feature_df.select_dtypes(include=[np.number]).columns.tolist()
        self.cat_features = feature_df.select_dtypes(include=['object', 'category']).columns.tolist()

        print(f"数值特征: {len(self.num_features)} 个")
        print(f"类别特征: {len(self.cat_features)} 个: {self.cat_features}")

        # 1. 处理类别特征 → Label Encoding
        processed_parts = []

        for cat_col in self.cat_features:
            le = LabelEncoder()
            le.fit(feature_df[cat_col].astype(str))
            self.label_encoders[cat_col] = le
            encoded = le.transform(feature_df[cat_col].astype(str))
            processed_parts.append(pd.Series(encoded, name=cat_col))
            print(f"  {cat_col}: {len(le.classes_)} 个类别")

        # 2. 处理数值特征 → StandardScaler
        if self.num_features:
            self.scaler = StandardScaler()
            scaled = self.scaler.fit_transform(feature_df[self.num_features])
            num_df = pd.DataFrame(scaled, columns=self.num_features, index=feature_df.index)
            processed_parts.append(num_df)

        # 合并所有特征
        processed = pd.concat(processed_parts, axis=1)
        self.feature_names = processed.columns.tolist()

        self._fitted = True
        print(f"特征处理器已拟合，总特征维度: {len(self.feature_names)}")
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        """
        将原始数据转换为模型可用的特征矩阵。

        Args:
            df: 包含原始特征的 DataFrame

        Returns:
            numpy array，形状 (n_samples, n_features)
        """
        if not self._fitted:
            raise RuntimeError("请先调用 fit() 拟合处理器")

        processed_parts = []

        # 处理类别特征
        for cat_col in self.cat_features:
            if cat_col not in df.columns:
                raise ValueError(f"缺少类别特征列: {cat_col}")
            le = self.label_encoders[cat_col]
            # 处理未见过的类别
            encoded = []
            for val in df[cat_col].astype(str):
                if val in le.classes_:
                    encoded.append(le.transform([val])[0])
                else:
                    encoded.append(-1)  # 未知类别用 -1
            processed_parts.append(pd.Series(encoded, name=cat_col))

        # 处理数值特征
        if self.num_features:
            missing_num = [c for c in self.num_features if c not in df.columns]
            if missing_num:
                raise ValueError(f"缺少数值特征列: {missing_num}")
            scaled = self.scaler.transform(df[self.num_features])
            num_df = pd.DataFrame(scaled, columns=self.num_features, index=df.index)
            processed_parts.append(num_df)

        result = pd.concat(processed_parts, axis=1)
        # 确保列顺序和训练时一致
        result = result[self.feature_names]
        return result.values

    def save(self, path: str):
        """保存处理器到文件"""
        os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
        joblib.dump({
            'scaler': self.scaler,
            'label_encoders': self.label_encoders,
            'feature_names': self.feature_names,
            'num_features': self.num_features,
            'cat_features': self.cat_features,
        }, path)
        print(f"特征处理器已保存到: {path}")

    @staticmethod
    def load(path: str) -> 'FeatureProcessor':
        """从文件加载处理器"""
        data = joblib.load(path)
        fp = FeatureProcessor()
        fp.scaler = data['scaler']
        fp.label_encoders = data['label_encoders']
        fp.feature_names = data['feature_names']
        fp.num_features = data['num_features']
        fp.cat_features = data['cat_features']
        fp._fitted = True
        print(f"特征处理器已从 {path} 加载，特征维度: {len(fp.feature_names)}")
        return fp


def extract_features_from_flow(flow: dict) -> pd.DataFrame:
    """
    从单个网络流记录提取特征（用于实时抓包场景）。

    NSL-KDD 的 41 个特征可以分成四组，实时抓包时只提取能计算的特征。

    Args:
        flow: 流统计信息字典，至少包含:
            - duration: 连接持续时间(秒)
            - protocol_type: tcp/udp/icmp
            - service: 目标服务(http/https/ftp/ssh/...)
            - flag: 连接状态(SF=正常结束, S0=无响应, REJ=拒绝, ...)
            - src_bytes: 源→目的字节数
            - dst_bytes: 目的→源字节数
            - ... 更多字段

    Returns:
        单行 DataFrame，列名与训练数据一致
    """
    # 构建所有 41 个特征的默认值
    features = {}

    # === 基础特征（从流中直接获取）===
    features['duration'] = flow.get('duration', 0)
    features['protocol_type'] = flow.get('protocol_type', 'tcp')
    features['service'] = flow.get('service', 'http')
    features['flag'] = flow.get('flag', 'SF')
    features['src_bytes'] = flow.get('src_bytes', 0)
    features['dst_bytes'] = flow.get('dst_bytes', 0)
    features['land'] = 1 if flow.get('src_ip') == flow.get('dst_ip') else 0
    features['wrong_fragment'] = flow.get('wrong_fragment', 0)
    features['urgent'] = flow.get('urgent', 0)

    # === 内容特征（从包内容分析得出，无信息时填0）===
    features['hot'] = flow.get('hot', 0)
    features['num_failed_logins'] = flow.get('num_failed_logins', 0)
    features['logged_in'] = flow.get('logged_in', 0)
    features['num_compromised'] = flow.get('num_compromised', 0)
    features['root_shell'] = flow.get('root_shell', 0)
    features['su_attempted'] = flow.get('su_attempted', 0)
    features['num_root'] = flow.get('num_root', 0)
    features['num_file_creations'] = flow.get('num_file_creations', 0)
    features['num_shells'] = flow.get('num_shells', 0)
    features['num_access_files'] = flow.get('num_access_files', 0)
    features['num_outbound_cmds'] = flow.get('num_outbound_cmds', 0)
    features['is_host_login'] = flow.get('is_host_login', 0)
    features['is_guest_login'] = flow.get('is_guest_login', 0)

    # === 时间特征（需要流量窗口统计，单流时填0）===
    features['count'] = flow.get('count', 0)
    features['srv_count'] = flow.get('srv_count', 0)
    features['serror_rate'] = flow.get('serror_rate', 0.0)
    features['srv_serror_rate'] = flow.get('srv_serror_rate', 0.0)
    features['rerror_rate'] = flow.get('rerror_rate', 0.0)
    features['srv_rerror_rate'] = flow.get('srv_rerror_rate', 0.0)
    features['same_srv_rate'] = flow.get('same_srv_rate', 0.0)
    features['diff_srv_rate'] = flow.get('diff_srv_rate', 0.0)
    features['srv_diff_host_rate'] = flow.get('srv_diff_host_rate', 0.0)

    # === 主机特征 ===
    features['dst_host_count'] = flow.get('dst_host_count', 0)
    features['dst_host_srv_count'] = flow.get('dst_host_srv_count', 0)
    features['dst_host_same_srv_rate'] = flow.get('dst_host_same_srv_rate', 0.0)
    features['dst_host_diff_srv_rate'] = flow.get('dst_host_diff_srv_rate', 0.0)
    features['dst_host_same_src_port_rate'] = flow.get('dst_host_same_src_port_rate', 0.0)
    features['dst_host_srv_diff_host_rate'] = flow.get('dst_host_srv_diff_host_rate', 0.0)
    features['dst_host_serror_rate'] = flow.get('dst_host_serror_rate', 0.0)
    features['dst_host_srv_serror_rate'] = flow.get('dst_host_srv_serror_rate', 0.0)
    features['dst_host_rerror_rate'] = flow.get('dst_host_rerror_rate', 0.0)
    features['dst_host_srv_rerror_rate'] = flow.get('dst_host_srv_rerror_rate', 0.0)

    return pd.DataFrame([features])


# ============================================================
# 测试入口
# ============================================================
if __name__ == '__main__':
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

    from src.preprocessing.dataset_loader import load_full_dataset

    print("=" * 60)
    print("特征处理器测试")
    print("=" * 60)

    train, test = load_full_dataset('data/raw')
    if train is not None:
        # 拟合处理器
        processor = FeatureProcessor()
        processor.fit(train)

        # 转换训练集
        X_train = processor.transform(train)
        print(f"\n训练集特征矩阵: {X_train.shape}")

        # 转换测试集
        X_test = processor.transform(test)
        print(f"测试集特征矩阵: {X_test.shape}")

        # 保存处理器
        processor.save('models/feature_processor.pkl')

        # 测试实时流量特征提取
        print("\n--- 测试实时流量特征提取 ---")
        sample_flow = {
            'duration': 2.5,
            'protocol_type': 'tcp',
            'service': 'http',
            'flag': 'SF',
            'src_bytes': 1500,
            'dst_bytes': 8000,
        }
        df = extract_features_from_flow(sample_flow)
        print(f"单流特征: {df.shape}")
        X_single = processor.transform(df)
        print(f"转换后特征向量: {X_single.shape}")
        print(f"前10个特征值: {X_single[0][:10]}")
