"""
Streamlit 仪表盘 — Web流量监测系统主界面

启动：
    streamlit run src/web/app.py

页面结构：
1. 概览面板 — 统计数据
2. 实时检测 — 手动输入特征检测
3. 告警列表 — 最近告警
4. 模型详情 — 模型性能可视化
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

import time
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')

from src.inference.detector import DualModelDetector, DetectionResult
from src.preprocessing.dataset_loader import load_full_dataset, ATTACK_CATEGORIES

# ============================================================
# 页面配置
# ============================================================
st.set_page_config(
    page_title="Web流量监测系统",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ============================================================
# 加载模型（缓存）
# ============================================================
@st.cache_resource
def load_detector():
    """加载双模型检测器（Streamlit 缓存）"""
    detector = DualModelDetector(confidence_threshold=0.7)
    detector.load_models('models')
    return detector


@st.cache_data
def load_test_data():
    """加载测试数据集（用于演示）"""
    _, test_df = load_full_dataset('data/raw')
    return test_df


# ============================================================
# 标题 + 延迟加载模型
# ============================================================
st.title("🛡️ Web流量监测系统")
st.markdown("**双模型架构**: Random Forest (已知攻击分类) + Isolation Forest (未知异常检测)")

# Streamlit 缓存方式加载（首次调用时加载，后续走缓存）
detector = load_detector()

# ============================================================
# 侧边栏
# ============================================================
with st.sidebar:
    st.header("⚙️ 控制面板")

    st.subheader("检测模式")
    detection_mode = st.radio(
        "选择模式",
        ["📊 数据集批量检测", "🔍 单条手动检测", "📈 模型性能总览"],
        label_visibility="collapsed",
    )

    st.divider()

    st.subheader("模型状态")
    st.success(f"✅ 已知流量分类器（Random Forest）")
    st.success(f"✅ 未知流量检测器（Isolation Forest）")
    st.info(f"🎯 置信度阈值: {detector.confidence_threshold}")
    st.info(f"🚨 异常阈值: {detector.anomaly_threshold:.4f}")

    st.divider()
    st.caption("Web流量监测系统 v1.0")
    st.caption("技术栈: scikit-learn + FastAPI + Streamlit")

# ============================================================
# 模式1: 数据集批量检测
# ============================================================
if detection_mode == "📊 数据集批量检测":
    st.header("📊 数据集批量检测")
    st.markdown("使用 NSL-KDD 测试集进行批量推理，评估双模型联合检测效果")

    # 加载数据
    with st.spinner("加载测试数据..."):
        test_df = load_test_data()
        processor = detector.feature_processor

    col1, col2, col3 = st.columns(3)
    with col1:
        n_samples = st.slider("检测样本数", 100, min(5000, len(test_df)), 2000, 500)
    with col2:
        confidence_threshold = st.slider(
            "模型一置信度阈值", 0.5, 0.95, detector.confidence_threshold, 0.05,
            help="高于此阈值直接采用模型一结果，低于则交给模型二判断"
        )

    if st.button("🚀 开始批量检测", type="primary", use_container_width=True):
        detector.confidence_threshold = confidence_threshold

        # 随机采样
        indices = np.random.choice(len(test_df), n_samples, replace=False)
        sample_df = test_df.iloc[indices].copy()
        X_sample = processor.transform(sample_df)

        with st.spinner(f"正在检测 {n_samples} 条流量..."):
            start_time = time.time()
            alerts = detector.detect_batch(X_sample)
            elapsed = time.time() - start_time

        stats = detector.get_statistics(alerts)

        # === 结果概览 ===
        st.success(f"检测完成！耗时 {elapsed:.2f} 秒 ({n_samples/elapsed:.0f} 条/秒)")

        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("总样本", stats['total'])
        with col2:
            st.metric("已知攻击", stats['known_attack'], delta=f"{stats['known_attack']/stats['total']*100:.1f}%")
        with col3:
            st.metric("未知可疑", stats['unknown_suspicious'],
                      delta=f"{stats['unknown_suspicious']/stats['total']*100:.1f}%",
                      delta_color="inverse")
        with col4:
            st.metric("CRITICAL 告警", stats['critical_count'],
                      delta_color="inverse")

        # === 检测结果 vs 真实标签 ===
        st.subheader("检测结果 vs 真实标签")

        # 构建对比数据
        results_data = []
        for i, alert in enumerate(alerts):
            true_label = sample_df.iloc[i]['category']
            is_attack = true_label != 'Normal'
            detected_as_attack = alert.result_type in (
                DetectionResult.KNOWN_ATTACK,
                DetectionResult.UNKNOWN_SUSPICIOUS,
            )
            results_data.append({
                'true_label': true_label,
                'detected': detected_as_attack,
                'result_type': alert.result_type.value,
                'severity': alert.severity,
            })

        result_df = pd.DataFrame(results_data)

        # 按真实类别统计检出率
        detection_by_category = result_df.groupby('true_label').agg(
            total=('detected', 'count'),
            detected=('detected', 'sum'),
        )
        detection_by_category['rate'] = detection_by_category['detected'] / detection_by_category['total']

        col1, col2 = st.columns(2)

        with col1:
            st.markdown("**各类别检出率**")
            st.dataframe(
                detection_by_category.style.format({'rate': '{:.1%}'}),
                use_container_width=True,
            )

        with col2:
            # 饼图
            fig, ax = plt.subplots(figsize=(5, 4))
            type_counts = result_df['result_type'].value_counts()
            colors = ['#2ecc71', '#3498db', '#e74c3c', '#f39c12']
            labels_map = {
                'known_attack': '已知攻击', 'known_normal': '已知正常',
                'unknown_suspicious': '未知可疑', 'unknown_normal': '未知正常',
            }
            labels = [labels_map.get(k, k) for k in type_counts.index]
            ax.pie(type_counts.values, labels=labels, autopct='%1.1f%%',
                   colors=colors[:len(labels)], startangle=90)
            ax.set_title('检测结果分布')
            st.pyplot(fig)

        # === 告警详情 ===
        st.subheader("告警详情")
        alert_filter = st.selectbox(
            "筛选严重程度", ["全部", "critical", "warning", "info"]
        )

        display_alerts = alerts
        if alert_filter != "全部":
            display_alerts = [a for a in alerts if a.severity == alert_filter]

        alert_table = []
        for alert in display_alerts[:50]:
            alert_table.append({
                '结果类型': alert.result_type.value,
                '标签': alert.known_label or '-',
                '置信度': f"{alert.known_confidence:.1%}",
                '异常分': f"{alert.anomaly_score:.4f}",
                '严重程度': alert.severity,
                '消息': alert.message[:60],
            })

        st.dataframe(pd.DataFrame(alert_table), use_container_width=True)


# ============================================================
# 模式2: 单条手动检测
# ============================================================
elif detection_mode == "🔍 单条手动检测":
    st.header("🔍 单条流量手动检测")
    st.markdown("手动输入流量特征，实时查看检测结果")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("基础特征")
        protocol_type = st.selectbox("协议类型", ['tcp', 'udp', 'icmp'])
        service = st.selectbox("目标服务", ['http', 'https', 'ssh', 'ftp', 'smtp', 'dns', 'private'])
        flag = st.selectbox("连接状态", ['SF', 'S0', 'REJ', 'RSTO', 'RSTR', 'OTH'])
        src_bytes = st.number_input("源→目的字节数", 0, 10000000, 200)
        dst_bytes = st.number_input("目的→源字节数", 0, 10000000, 1500)
        duration = st.number_input("持续时间(秒)", 0.0, 3600.0, 0.0, 0.1)

    with col2:
        st.subheader("内容特征")
        logged_in = st.radio("是否登录", [0, 1], format_func=lambda x: "是" if x else "否")
        num_failed_logins = st.slider("登录失败次数", 0, 10, 0)
        root_shell = st.radio("Root Shell", [0, 1], format_func=lambda x: "是" if x else "否")
        is_guest_login = st.radio("Guest登录", [0, 1], format_func=lambda x: "是" if x else "否")
        hot = st.slider("Hot指标", 0, 30, 0, help="访问敏感目录的指示器数量")

    # 构建特征
    features = {
        'duration': duration, 'protocol_type': protocol_type,
        'service': service, 'flag': flag,
        'src_bytes': src_bytes, 'dst_bytes': dst_bytes,
        'land': 0, 'wrong_fragment': 0, 'urgent': 0,
        'hot': hot, 'num_failed_logins': num_failed_logins,
        'logged_in': logged_in, 'num_compromised': 0,
        'root_shell': root_shell, 'su_attempted': 0,
        'num_root': 0, 'num_file_creations': 0,
        'num_shells': 0, 'num_access_files': 0,
        'num_outbound_cmds': 0, 'is_host_login': 0,
        'is_guest_login': is_guest_login, 'count': 0, 'srv_count': 0,
        'serror_rate': 0.0, 'srv_serror_rate': 0.0,
        'rerror_rate': 0.0, 'srv_rerror_rate': 0.0,
        'same_srv_rate': 0.0, 'diff_srv_rate': 0.0,
        'srv_diff_host_rate': 0.0, 'dst_host_count': 0,
        'dst_host_srv_count': 0, 'dst_host_same_srv_rate': 0.0,
        'dst_host_diff_srv_rate': 0.0, 'dst_host_same_src_port_rate': 0.0,
        'dst_host_srv_diff_host_rate': 0.0, 'dst_host_serror_rate': 0.0,
        'dst_host_srv_serror_rate': 0.0, 'dst_host_rerror_rate': 0.0,
        'dst_host_srv_rerror_rate': 0.0,
    }

    if st.button("🔍 检测", type="primary", use_container_width=True):
        with st.spinner("分析中..."):
            df = pd.DataFrame([features])
            X = detector.feature_processor.transform(df)
            alert = detector.detect(X)

        # 显示结果
        st.divider()

        if alert.severity == 'info':
            st.success(f"### {alert.message}")
        elif alert.severity == 'warning':
            st.warning(f"### {alert.message}")
        else:
            st.error(f"### {alert.message}")

        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("检测结果", alert.result_type.value)
        with col2:
            st.metric("严重程度", alert.severity.upper())
        with col3:
            st.metric("异常分数", f"{alert.anomaly_score:.4f}")

        # 模型一概率分布
        if alert.known_probabilities:
            st.subheader("模型一 — 各类别概率")
            proba_df = pd.DataFrame({
                '类别': list(alert.known_probabilities.keys()),
                '概率': list(alert.known_probabilities.values()),
            }).sort_values('概率', ascending=True)

            fig, ax = plt.subplots(figsize=(8, 3))
            colors_bar = ['#2ecc71' if c == 'Normal' else '#e74c3c'
                          for c in proba_df['类别']]
            ax.barh(proba_df['类别'], proba_df['概率'], color=colors_bar)
            ax.axvline(detector.confidence_threshold, color='orange', linestyle='--',
                       label=f'置信度阈值 ({detector.confidence_threshold})')
            ax.set_xlabel('概率')
            ax.set_xlim(0, 1)
            ax.legend()
            st.pyplot(fig)


# ============================================================
# 模式3: 模型性能总览
# ============================================================
elif detection_mode == "📈 模型性能总览":
    st.header("📈 模型性能总览")

    # 检查是否有评估图片
    img_col1, img_col2 = st.columns(2)

    with img_col1:
        st.subheader("模型一 — 混淆矩阵")
        cm_path = 'models/known_model_cm.png'
        if os.path.exists(cm_path):
            st.image(cm_path, use_container_width=True)
        else:
            st.info("混淆矩阵尚未生成，请运行训练脚本")

        st.subheader("模型一 — 特征重要性")
        imp_path = 'models/known_model_importance.png'
        if os.path.exists(imp_path):
            st.image(imp_path, use_container_width=True)
        else:
            st.info("特征重要性图尚未生成")

    with img_col2:
        st.subheader("模型二 — 异常分布")
        dist_path = 'models/unknown_model_distribution.png'
        if os.path.exists(dist_path):
            st.image(dist_path, use_container_width=True)
        else:
            st.info("异常分布图尚未生成")

    # 模型性能对比表
    st.subheader("双模型性能对比")

    perf_data = {
        '模型': ['模型一 (Random Forest)', '模型二 (Isolation Forest)'],
        '类型': ['已知流量分类', '未知异常检测'],
        '训练数据': ['所有标注样本', '仅正常样本'],
        'U2R检出率': ['16.4%', '89.6%'],
        'R2L检出率': ['2.2%', '55.3%'],
        'DoS检出率': ['77.6%', '98.5%'],
        '误报率': ['~3%', '19.3%'],
        '互补关系': ['擅长已知模式', '擅长未知威胁'],
    }
    st.dataframe(pd.DataFrame(perf_data), use_container_width=True, hide_index=True)

    # 架构流程图
    st.subheader("双模型联合推理流程")
    st.markdown("""
    ```
    输入流量特征
        │
        ▼
    ┌─────────────────────────┐
    │  模型一 (Random Forest)  │  已知攻击分类
    │  输出：类别 + 置信度       │
    └──────────┬──────────────┘
               │
        置信度 >= 0.7?
        ┌──────┴──────┐
        │ YES         │ NO
        ▼             ▼
    ┌────────┐   ┌───────────────────────┐
    │ 直接输出│   │ 模型二 (Isolation Forest)│
    │ 分类结果│   │ 输出：异常分数           │
    └────────┘   └───────────┬───────────┘
                             │
                    异常分 >= 阈值?
                    ┌──────┴──────┐
                    │ YES         │ NO
                    ▼             ▼
                🚨 告警        ✅ 放行
            未知可疑流量       正常(类型未知)
    ```
    """)

    st.info("""
    **为什么需要两个模型？**

    模型一（Random Forest）擅长识别训练集中见过的攻击模式，但对新型攻击（零日漏洞）
    束手无策。模型二（Isolation Forest）不依赖攻击样本，只学"正常长什么样"，
    因此能发现模型一不认识的异常流量。

    例如：U2R 攻击（普通用户提权到 root）在训练集中只有 52 个样本，
    模型一几乎学不到，但模型二能检出 89.6%！
    """)


# ============================================================
# 自动刷新（仅批量模式）
# ============================================================
if detection_mode == "📊 数据集批量检测":
    auto_refresh = st.checkbox("自动刷新（每10秒）", value=False)
    if auto_refresh:
        time.sleep(10)
        st.rerun()
