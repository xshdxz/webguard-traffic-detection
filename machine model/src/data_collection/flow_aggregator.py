"""
数据采集模块 — 实时网络包抓取 + 流聚合

使用 scapy 抓取网络包，按五元组聚合为"流"，
定时提取特征供模型检测。

注意：抓包需要管理员权限，Windows 需要安装 npcap。
     如果无法抓包，可以使用"模拟模式"生成测试数据。
"""

import sys
import os
import time
import threading
import queue
import numpy as np
import pandas as pd
from collections import defaultdict
from datetime import datetime
from typing import Optional, Callable

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))


class FlowRecord:
    """单条网络流记录"""

    def __init__(self, src_ip: str, dst_ip: str, src_port: int,
                 dst_port: int, protocol: str):
        self.src_ip = src_ip
        self.dst_ip = dst_ip
        self.src_port = src_port
        self.dst_port = dst_port
        self.protocol = protocol

        # 统计信息
        self.start_time = time.time()
        self.last_time = self.start_time
        self.packet_count = 0
        self.src_bytes = 0
        self.dst_bytes = 0
        self.tcp_flags = set()

        # 应用层信息
        self.service = 'unknown'

    @property
    def key(self) -> tuple:
        """五元组作为流标识"""
        return (self.src_ip, self.dst_ip, self.src_port, self.dst_port, self.protocol)

    @property
    def duration(self) -> float:
        """流持续时间（秒）"""
        return self.last_time - self.start_time

    def update(self, packet_size: int, direction: str, tcp_flag: str = None):
        """更新流统计"""
        self.packet_count += 1
        self.last_time = time.time()

        if direction == 'src_to_dst':
            self.src_bytes += packet_size
        else:
            self.dst_bytes += packet_size

        if tcp_flag:
            self.tcp_flags.add(tcp_flag)

    def to_features(self) -> dict:
        """将流统计转换为模型特征字典"""
        # 推断 flag
        if not self.tcp_flags:
            flag = 'OTH'
        elif {'S', 'A'} <= self.tcp_flags:
            flag = 'SF'  # 正常TCP连接
        elif 'S' in self.tcp_flags and 'A' not in self.tcp_flags:
            flag = 'S0'  # 只有SYN
        elif 'R' in self.tcp_flags:
            flag = 'REJ'  # 连接被拒绝
        else:
            flag = 'OTH'

        return {
            'duration': self.duration,
            'protocol_type': self.protocol,
            'service': self.service,
            'flag': flag,
            'src_bytes': self.src_bytes,
            'dst_bytes': self.dst_bytes,
            'land': 1 if self.src_ip == self.dst_ip else 0,
            'wrong_fragment': 0,
            'urgent': 0,
            'hot': 0,
            'num_failed_logins': 0,
            'logged_in': 0,
            'num_compromised': 0,
            'root_shell': 0,
            'su_attempted': 0,
            'num_root': 0,
            'num_file_creations': 0,
            'num_shells': 0,
            'num_access_files': 0,
            'num_outbound_cmds': 0,
            'is_host_login': 0,
            'is_guest_login': 0,
            'count': 0,
            'srv_count': 0,
            'serror_rate': 0.0,
            'srv_serror_rate': 0.0,
            'rerror_rate': 0.0,
            'srv_rerror_rate': 0.0,
            'same_srv_rate': 0.0,
            'diff_srv_rate': 0.0,
            'srv_diff_host_rate': 0.0,
            'dst_host_count': 0,
            'dst_host_srv_count': 0,
            'dst_host_same_srv_rate': 0.0,
            'dst_host_diff_srv_rate': 0.0,
            'dst_host_same_src_port_rate': 0.0,
            'dst_host_srv_diff_host_rate': 0.0,
            'dst_host_serror_rate': 0.0,
            'dst_host_srv_serror_rate': 0.0,
            'dst_host_rerror_rate': 0.0,
            'dst_host_srv_rerror_rate': 0.0,
        }


class FlowAggregator:
    """
    流聚合器：管理活跃流，定期输出特征。

    工作方式：
    1. 收到数据包 → 找到对应流（或创建新流）→ 更新统计
    2. 每隔 interval 秒 → 收集所有到期流的特征 → 放入结果队列
    3. 超过 timeout 秒无活动的流 → 自动移除
    """

    def __init__(self, timeout: float = 120.0, interval: float = 5.0):
        """
        Args:
            timeout: 流超时时间（秒），超时的流会被输出并移除
            interval: 特征提取间隔（秒）
        """
        self.timeout = timeout
        self.interval = interval
        self.flows: dict = {}  # key → FlowRecord
        self.result_queue = queue.Queue()
        self._running = False
        self._timer_thread = None

        # 统计
        self.total_packets = 0
        self.total_flows = 0
        self.active_flows = 0

    def process_packet(self, packet_info: dict):
        """
        处理单个数据包。

        Args:
            packet_info: {
                'src_ip', 'dst_ip', 'src_port', 'dst_port',
                'protocol', 'size', 'direction', 'tcp_flag'
            }
        """
        self.total_packets += 1

        # 构建五元组 key
        src_ip = packet_info.get('src_ip', '0.0.0.0')
        dst_ip = packet_info.get('dst_ip', '0.0.0.0')
        src_port = packet_info.get('src_port', 0)
        dst_port = packet_info.get('dst_port', 0)
        protocol = packet_info.get('protocol', 'tcp')
        direction = packet_info.get('direction', 'src_to_dst')
        size = packet_info.get('size', 0)
        tcp_flag = packet_info.get('tcp_flag')

        # 简化 key（对称处理，双向流量归为同一流）
        if direction == 'dst_to_src':
            key = (dst_ip, src_ip, dst_port, src_port, protocol)
        else:
            key = (src_ip, dst_ip, src_port, dst_port, protocol)

        # 查找或创建流
        if key not in self.flows:
            flow = FlowRecord(src_ip, dst_ip, src_port, dst_port, protocol)
            # 根据端口推断服务
            flow.service = self._guess_service(dst_port)
            self.flows[key] = flow
            self.total_flows += 1

        # 更新流
        self.flows[key].update(size, direction, tcp_flag)
        self.active_flows = len(self.flows)

    def _guess_service(self, port: int) -> str:
        """根据端口号推断服务类型"""
        service_map = {
            80: 'http', 443: 'https', 8080: 'http',
            22: 'ssh', 21: 'ftp', 23: 'telnet',
            25: 'smtp', 53: 'domain', 110: 'pop3',
            143: 'imap', 3306: 'mysql', 5432: 'postgresql',
            6379: 'redis', 27017: 'mongodb',
        }
        return service_map.get(port, 'private')

    def _collect_expired_flows(self):
        """收集过期流并输出特征"""
        now = time.time()
        expired_keys = []

        for key, flow in self.flows.items():
            if now - flow.last_time > self.timeout:
                expired_keys.append(key)

        for key in expired_keys:
            flow = self.flows.pop(key)
            features = flow.to_features()
            self.result_queue.put({
                'features': features,
                'src_ip': flow.src_ip,
                'dst_ip': flow.dst_ip,
                'src_port': flow.src_port,
                'dst_port': flow.dst_port,
                'protocol': flow.protocol,
                'duration': flow.duration,
            })

        return len(expired_keys)

    def start(self):
        """启动定时器线程"""
        self._running = True
        self._timer_thread = threading.Thread(target=self._timer_loop, daemon=True)
        self._timer_thread.start()

    def stop(self):
        """停止定时器"""
        self._running = False
        if self._timer_thread:
            self._timer_thread.join(timeout=2)

    def _timer_loop(self):
        """定时提取特征的循环"""
        while self._running:
            time.sleep(self.interval)
            count = self._collect_expired_flows()
            if count > 0:
                print(f"[Aggregator] 输出 {count} 条到期流, 活跃流: {len(self.flows)}")

    def get_results(self) -> list:
        """获取所有待处理的结果"""
        results = []
        while not self.result_queue.empty():
            try:
                results.append(self.result_queue.get_nowait())
            except queue.Empty:
                break
        return results


class SimulatedTrafficGenerator:
    """
    模拟流量生成器 — 当无法实际抓包时使用。
    生成仿真的正常和异常流量用于演示。
    """

    def __init__(self):
        self.rng = np.random.RandomState(42)
        self.ips = [f"192.168.1.{i}" for i in range(1, 50)]
        self.attack_ips = [f"10.0.0.{i}" for i in range(1, 10)]

    def generate_packet(self, malicious: bool = False) -> dict:
        """生成单个模拟数据包"""
        if malicious:
            src_ip = self.rng.choice(self.attack_ips)
        else:
            src_ip = self.rng.choice(self.ips)

        dst_ip = self.rng.choice(self.ips)
        protocol = self.rng.choice(['tcp', 'tcp', 'tcp', 'udp', 'icmp'])
        src_port = int(self.rng.randint(1024, 65535))
        dst_port = int(self.rng.choice([80, 443, 22, 8080, 3306, 53]))
        size = int(abs(self.rng.normal(1000, 500)))

        if malicious:
            size = int(size * self.rng.uniform(0.1, 0.5))
            dst_port = int(self.rng.choice([22, 23, 3306, 8080]))

        return {
            'src_ip': src_ip,
            'dst_ip': dst_ip,
            'src_port': src_port,
            'dst_port': dst_port,
            'protocol': protocol,
            'size': size,
            'direction': 'src_to_dst',
            'tcp_flag': self.rng.choice(['S', 'A', 'SA', 'R']),
        }


# ============================================================
# 测试入口
# ============================================================
if __name__ == '__main__':
    print("=" * 60)
    print("流聚合器测试（模拟模式）")
    print("=" * 60)

    # 创建聚合器
    aggregator = FlowAggregator(timeout=5.0, interval=2.0)
    aggregator.start()

    # 创建流量生成器
    generator = SimulatedTrafficGenerator()

    print("生成模拟流量...")
    for i in range(100):
        # 90% 正常流量 + 10% 恶意流量
        malicious = np.random.random() < 0.1
        packet = generator.generate_packet(malicious)
        aggregator.process_packet(packet)
        time.sleep(0.02)  # 模拟包间隔

    # 等待过期流输出
    print("等待流到期...")
    time.sleep(7)

    # 获取结果
    results = aggregator.get_results()
    print(f"\n共收集到 {len(results)} 条流")
    for i, r in enumerate(results[:5]):
        print(f"\n流 {i+1}:")
        print(f"  {r['src_ip']}:{r['src_port']} → {r['dst_ip']}:{r['dst_port']} ({r['protocol']})")
        print(f"  持续 {r['duration']:.2f} 秒")

    aggregator.stop()
    print("\n测试完成！")
