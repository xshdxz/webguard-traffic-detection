# 🛡️ Web流量监测系统 — 双模型架构

基于机器学习的Web流量异常检测系统，使用两个模型联合工作：
- **模型一（Random Forest）**：已知攻击分类器，识别 DoS、Probe、U2R、R2L
- **模型二（Isolation Forest）**：未知异常检测器，发现零日攻击和新型威胁

---

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 训练模型

```bash
# 训练模型一（已知流量分类器）
PYTHONIOENCODING=utf-8 python src/training/train_known_model.py

# 训练模型二（未知流量检测器）
PYTHONIOENCODING=utf-8 python src/training/train_unknown_model.py
```

### 3. 启动 Web 仪表盘

```bash
streamlit run src/web/app.py
```

浏览器打开 `http://localhost:8501`

### 4. （可选）启动 API 服务

```bash
uvicorn src.web.api:app --reload --host 0.0.0.0 --port 8000
```

API 文档：`http://localhost:8000/docs`

---

## 项目结构

```
machine model/
├── data/
│   ├── raw/                    # NSL-KDD 原始数据集
│   └── processed/              # 数据探索图表
├── models/                     # 训练好的模型
│   ├── known_traffic_model.pkl  # 模型一: Random Forest
│   ├── unknown_traffic_model.pkl # 模型二: Isolation Forest
│   ├── feature_processor.pkl    # 特征处理器
│   ├── known_label_encoder.pkl  # 标签编码器
│   └── unknown_threshold.pkl    # 异常阈值
├── src/
│   ├── preprocessing/          # 数据预处理
│   │   ├── dataset_loader.py   #   NSL-KDD 加载器
│   │   ├── feature_extractor.py #   特征提取+标准化
│   │   └── explore_data.py     #   数据探索脚本
│   ├── training/               # 模型训练
│   │   ├── train_known_model.py   # 模型一训练
│   │   ├── train_unknown_model.py # 模型二训练
│   │   └── evaluate.py           # 评估工具
│   ├── inference/              # 推理引擎
│   │   └── detector.py         #   双模型联合检测器
│   ├── data_collection/        # 数据采集
│   │   └── flow_aggregator.py  #   流聚合+模拟流量
│   └── web/                    # Web 服务
│       ├── app.py              #   Streamlit 仪表盘
│       └── api.py              #   FastAPI 推理接口
├── requirements.txt
└── README.md
```

---

## 双模型工作原理

### 模型一：已知流量分类器（Random Forest）

**打个比方**：像警察局的"通缉令"系统。见过小偷A、B、C的作案手法，以后看到类似手法就能直接喊出名字。

- 训练数据：标注好的流量样本（正常、DoS、Probe、U2R、R2L）
- 算法：Random Forest（100棵决策树投票）
- 输出：攻击类别 + 置信度
- 特点：对已知攻击准确率高，但认不出新攻击

### 模型二：未知流量检测器（Isolation Forest）

**打个比方**：像小区保安。虽然没见过每个坏人，但知道"正常居民"的行为模式。有人凌晨翻墙 → 虽然不认识是谁，但 "这不正常" → 拉警报。

- 训练数据：**只用正常流量**（不依赖攻击样本）
- 算法：Isolation Forest（隔离森林）
- 输出：异常分数（越高越可疑）
- 特点：能发现零日攻击、新型威胁

### 联合推理流程

```
流量特征 → 模型一 (Random Forest)
                │
         置信度 >= 70%?
         ┌──────┴──────┐
         YES            NO
          │              │
     直接输出         模型二 (Isolation Forest)
     分类结果              │
                   异常分数 >= 阈值?
                   ┌──────┴──────┐
                   YES            NO
                    │              │
                🚨 告警          ✅ 放行
             未知可疑流量      正常(类型未知)
```

---

## 模型性能

### 测试集结果（NSL-KDD Test Set）

| 攻击类型 | 模型一 (RF) | 模型二 (IF) | 说明 |
|----------|:-----------:|:-----------:|------|
| Normal | 97.3% | — | 正常流量识别 |
| DoS | 77.6% | 98.5% | 拒绝服务攻击 |
| Probe | 68.0% | 100% | 端口扫描 |
| **U2R** | 16.4% | **89.6%** | 用户提权攻击 |
| **R2L** | 2.2% | **55.3%** | 远程未授权访问 |

**关键发现**：
- 模型一样本极少的攻击（U2R仅52条）几乎学不到 → 模型二补上
- 模型二误报率约19%，在实际安全监控中可接受
- 双模型联合：已知攻击快速分类 + 未知威胁不漏过

---

## API 接口

### POST /predict — 单条检测

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "protocol_type": "tcp",
    "service": "http",
    "flag": "SF",
    "src_bytes": 200,
    "dst_bytes": 1500
  }'
```

### POST /predict/batch — 批量检测

```bash
curl -X POST http://localhost:8000/predict/batch \
  -H "Content-Type: application/json" \
  -d '{"samples": [...]}'
```

### GET /stats — 统计信息

```bash
curl http://localhost:8000/stats
```

---

## 数据集说明

本项目使用 **NSL-KDD** 数据集（学术界标准网络安全基准），包含：
- 训练集：125,973 条记录
- 测试集：22,544 条记录
- 5 大类：Normal, DoS, Probe, U2R, R2L
- 41 个特征（TCP连接特征 + 内容特征 + 时间特征 + 主机特征）

数据集会自动下载到 `data/raw/` 目录。

---

## 技术栈

| 层面 | 技术 |
|------|------|
| 机器学习 | scikit-learn (RandomForest, IsolationForest) |
| 数据处理 | pandas, numpy |
| 不平衡处理 | SMOTE (imbalanced-learn) |
| 后端 API | FastAPI + Uvicorn |
| 前端面板 | Streamlit |
| 网络抓包 | scapy |
| 可视化 | matplotlib, seaborn |

---

## 常见问题

**Q: Windows 下运行报编码错误？**
A: 在命令前加 `PYTHONIOENCODING=utf-8`，例如：
```bash
PYTHONIOENCODING=utf-8 python src/training/train_known_model.py
```

**Q: 实时抓包需要什么权限？**
A: 需要管理员权限 + 安装 [npcap](https://npcap.com/)。如果不方便，可以使用模拟流量模式。

**Q: 如何用自己的数据训练？**
A: 将数据整理成 NSL-KDD 格式（41个特征列），放到 `data/raw/`，修改 `dataset_loader.py` 即可。

**Q: 如何调整检测灵敏度？**
A: 
- 调整 `confidence_threshold`（默认0.7）：越低 → 越多交给模型二判断
- 调整 `anomaly_threshold`：越低 → 越多告警（误报增加），越高 → 越少告警（漏报增加）
