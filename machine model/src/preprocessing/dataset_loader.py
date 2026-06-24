"""
数据集加载器 — 下载和加载 NSL-KDD 数据集

NSL-KDD 是网络安全领域最常用的基准数据集，包含：
- 正常流量（normal）
- 四大类攻击：DoS, Probe, U2R, R2L
- 每条记录有 41 个特征

特征包括：连接持续时间、协议类型、服务类型、
源/目的字节数、登录状态、文件创建次数等。
"""

import os
import urllib.request
import pandas as pd
import numpy as np

# ============================================================
# 数据集配置
# ============================================================

# NSL-KDD 数据集的列名（41个特征 + 1个标签 + 1个难度等级）
COLUMN_NAMES = [
    # 基础 TCP 连接特征 (1-9)
    'duration',          # 连接持续时间（秒）
    'protocol_type',     # 协议类型: tcp, udp, icmp
    'service',           # 目标网络服务: http, ftp, smtp, etc.
    'flag',              # 连接状态: SF, S0, REJ, etc.
    'src_bytes',         # 源→目的的字节数
    'dst_bytes',         # 目的→源的字节数
    'land',              # 源和目标 IP/端口是否相同 (1=相同)
    'wrong_fragment',    # 错误分片数量
    'urgent',            # 紧急包数量

    # TCP 连接内容特征 (10-22)
    'hot',               # "hot"指示器数量（访问敏感目录等）
    'num_failed_logins', # 登录失败次数
    'logged_in',         # 是否成功登录 (1=成功)
    'num_compromised',   # compromised 条件数量
    'root_shell',        # 是否获得 root shell (1=是)
    'su_attempted',      # 是否尝试 su 命令 (1=是)
    'num_root',          # root 访问次数
    'num_file_creations',# 文件创建操作次数
    'num_shells',        # shell 提示符数量
    'num_access_files',  # 访问控制文件操作次数
    'num_outbound_cmds', # 出站命令次数（通常为0）
    'is_host_login',     # 登录是否属于"host"列表
    'is_guest_login',    # 是否以 guest 身份登录

    # 基于时间的流量特征 (23-31) — 2秒时间窗口
    'count',             # 过去2秒内与当前连接同目标主机的连接数
    'srv_count',         # 过去2秒内与当前连接同服务的连接数
    'serror_rate',       # SYN错误率（同目标主机）
    'srv_serror_rate',   # SYN错误率（同服务）
    'rerror_rate',       # REJ错误率（同目标主机）
    'srv_rerror_rate',   # REJ错误率（同服务）
    'same_srv_rate',     # 同服务连接占比（同目标主机）
    'diff_srv_rate',     # 不同服务连接占比（同目标主机）
    'srv_diff_host_rate',# 不同目标主机占比（同服务）

    # 基于主机的流量特征 (32-41) — 100个连接的窗口
    'dst_host_count',         # 同目标主机的连接数
    'dst_host_srv_count',    # 同目标主机+同服务的连接数
    'dst_host_same_srv_rate', # 同服务占比
    'dst_host_diff_srv_rate', # 不同服务占比
    'dst_host_same_src_port_rate', # 同源端口占比
    'dst_host_srv_diff_host_rate', # 不同目标主机占比（同服务）
    'dst_host_serror_rate',   # SYN错误率
    'dst_host_srv_serror_rate',
    'dst_host_rerror_rate',   # REJ错误率
    'dst_host_srv_rerror_rate',
]

# NSL-KDD 的攻击类别映射
# 攻击分为四大类，每类包含多种具体攻击
ATTACK_CATEGORIES = {
    'normal': 'Normal',
    # DoS — 拒绝服务攻击（让服务器无法响应正常请求）
    'back': 'DoS', 'land': 'DoS', 'neptune': 'DoS', 'pod': 'DoS',
    'smurf': 'DoS', 'teardrop': 'DoS', 'mailbomb': 'DoS',
    'processtable': 'DoS', 'udpstorm': 'DoS', 'apache2': 'DoS',
    'worm': 'DoS',
    # Probe — 探测攻击（扫描端口、漏洞）
    'satan': 'Probe', 'ipsweep': 'Probe', 'nmap': 'Probe',
    'portsweep': 'Probe', 'mscan': 'Probe', 'saint': 'Probe',
    # U2R — User to Root（普通用户提权到root）
    'buffer_overflow': 'U2R', 'loadmodule': 'U2R', 'perl': 'U2R',
    'rootkit': 'U2R', 'ps': 'U2R', 'xterm': 'U2R', 'sqlattack': 'U2R',
    # R2L — Remote to Local（远程未授权访问）
    'ftp_write': 'R2L', 'guess_passwd': 'R2L', 'imap': 'R2L',
    'multihop': 'R2L', 'phf': 'R2L', 'spy': 'R2L', 'warezclient': 'R2L',
    'warezmaster': 'R2L', 'sendmail': 'R2L', 'named': 'R2L',
    'snmpgetattack': 'R2L', 'snmpguess': 'R2L', 'xlock': 'R2L',
    'xsnoop': 'R2L', 'httptunnel': 'R2L',
}

# 数据集下载 URL（多个备用源）
DOWNLOAD_URLS = {
    'KDDTrain+.txt': [
        'https://raw.githubusercontent.com/defcom17/NSL_KDD/master/KDDTrain+.txt',
        'https://raw.githubusercontent.com/lilabz/NSL-KDD-Dataset/master/KDDTrain+.txt',
    ],
    'KDDTest+.txt': [
        'https://raw.githubusercontent.com/defcom17/NSL_KDD/master/KDDTest+.txt',
        'https://raw.githubusercontent.com/lilabz/NSL-KDD-Dataset/master/KDDTest+.txt',
    ],
}


def download_dataset(data_dir: str = 'data/raw') -> dict:
    """
    下载 NSL-KDD 数据集到本地目录。
    尝试多个下载源，直到成功。

    Args:
        data_dir: 数据集存放目录

    Returns:
        dict: {'train': 训练集路径, 'test': 测试集路径}
    """
    os.makedirs(data_dir, exist_ok=True)
    paths = {}

    for filename, urls in DOWNLOAD_URLS.items():
        filepath = os.path.join(data_dir, filename)

        if os.path.exists(filepath):
            print(f"[OK] {filename} 已存在，跳过下载")
            paths[filename.split('+')[0].lower().replace('train', 'train').replace('test', 'test')] = filepath
            # 统一 key 名
            if 'Train' in filename:
                paths['train'] = filepath
            else:
                paths['test'] = filepath
            continue

        downloaded = False
        for url in urls:
            try:
                print(f"正在从 {url} 下载 {filename}...")
                urllib.request.urlretrieve(url, filepath)
                print(f"[OK] 下载成功: {filepath}")
                downloaded = True
                break
            except Exception as e:
                print(f"  [FAIL] 下载失败: {e}")
                continue

        if not downloaded:
            print(f"\n[WARN] 自动下载失败，请手动下载 {filename} 放到 {data_dir}/")
            print(f"  可以从以下地址下载：")
            for url in urls:
                print(f"  - {url}")

        if 'Train' in filename:
            paths['train'] = filepath
        else:
            paths['test'] = filepath

    return paths


def load_nsl_kdd(filepath: str) -> pd.DataFrame:
    """
    加载单个 NSL-KDD 数据文件。

    Args:
        filepath: 数据文件路径

    Returns:
        DataFrame，包含特征列和标签列
    """
    # NSL-KDD 是 CSV 格式，但没有表头
    df = pd.read_csv(filepath, header=None, names=COLUMN_NAMES + ['attack_type', 'difficulty'])

    # 添加大类标签（Normal, DoS, Probe, U2R, R2L）
    df['category'] = df['attack_type'].map(ATTACK_CATEGORIES).fillna('Unknown')

    # 添加二分类标签：是否攻击（用于模型二）
    df['is_attack'] = (df['category'] != 'Normal').astype(int)

    return df


def load_full_dataset(data_dir: str = 'data/raw') -> tuple:
    """
    加载完整的 NSL-KDD 数据集（训练集+测试集）。

    Args:
        data_dir: 数据集目录

    Returns:
        (train_df, test_df) — 训练集和测试集的 DataFrame
    """
    # 先确保数据集已下载
    paths = download_dataset(data_dir)

    train_df = None
    test_df = None

    if 'train' in paths and os.path.exists(paths['train']):
        print(f"\n加载训练集: {paths['train']}")
        train_df = load_nsl_kdd(paths['train'])
        print(f"  训练集大小: {train_df.shape[0]} 条记录")

    if 'test' in paths and os.path.exists(paths['test']):
        print(f"加载测试集: {paths['test']}")
        test_df = load_nsl_kdd(paths['test'])
        print(f"  测试集大小: {test_df.shape[0]} 条记录")

    return train_df, test_df


# ============================================================
# 测试入口
# ============================================================
if __name__ == '__main__':
    train, test = load_full_dataset()

    if train is not None:
        print(f"\n===== 训练集概览 =====")
        print(f"形状: {train.shape}")
        print(f"\n类别分布:")
        print(train['category'].value_counts())
        print(f"\n攻击类型分布（前10）:")
        print(train['attack_type'].value_counts().head(10))
        print(f"\n前5行数据:")
        print(train.head())
