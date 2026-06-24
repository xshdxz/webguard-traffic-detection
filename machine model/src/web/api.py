"""
FastAPI 推理服务 — 提供模型推理的 HTTP API

启动：
    uvicorn src.web.api:app --reload --host 0.0.0.0 --port 8000

接口：
    POST /predict           — 单条流量检测
    POST /predict/batch     — 批量流量检测
    GET  /health            — 健康检查
    GET  /stats             — 服务统计
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

import time
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Optional, Dict

from src.inference.detector import DualModelDetector, DetectionResult, TrafficAlert
from src.preprocessing.feature_extractor import FeatureProcessor

# ============================================================
# 初始化 FastAPI
# ============================================================
app = FastAPI(
    title="Web流量监测系统 API",
    description="双模型（Random Forest + Isolation Forest）联合检测引擎",
    version="1.0.0",
)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 加载模型（全局单例）
detector = DualModelDetector(confidence_threshold=0.7)
feature_processor: Optional[FeatureProcessor] = None

# 统计
request_count = 0
alert_history: List[dict] = []  # 最近告警


@app.on_event("startup")
async def startup():
    global feature_processor
    print("[API] 正在启动...")
    detector.load_models('models')
    feature_processor = detector.feature_processor
    print("[API] 启动完成！")


# ============================================================
# 数据模型
# ============================================================
class TrafficFeatures(BaseModel):
    """流量特征输入（41维 NSL-KDD 格式）"""
    duration: float = 0.0
    protocol_type: str = 'tcp'
    service: str = 'http'
    flag: str = 'SF'
    src_bytes: int = 0
    dst_bytes: int = 0
    land: int = 0
    wrong_fragment: int = 0
    urgent: int = 0
    hot: int = 0
    num_failed_logins: int = 0
    logged_in: int = 0
    num_compromised: int = 0
    root_shell: int = 0
    su_attempted: int = 0
    num_root: int = 0
    num_file_creations: int = 0
    num_shells: int = 0
    num_access_files: int = 0
    num_outbound_cmds: int = 0
    is_host_login: int = 0
    is_guest_login: int = 0
    count: int = 0
    srv_count: int = 0
    serror_rate: float = 0.0
    srv_serror_rate: float = 0.0
    rerror_rate: float = 0.0
    srv_rerror_rate: float = 0.0
    same_srv_rate: float = 0.0
    diff_srv_rate: float = 0.0
    srv_diff_host_rate: float = 0.0
    dst_host_count: int = 0
    dst_host_srv_count: int = 0
    dst_host_same_srv_rate: float = 0.0
    dst_host_diff_srv_rate: float = 0.0
    dst_host_same_src_port_rate: float = 0.0
    dst_host_srv_diff_host_rate: float = 0.0
    dst_host_serror_rate: float = 0.0
    dst_host_srv_serror_rate: float = 0.0
    dst_host_rerror_rate: float = 0.0
    dst_host_srv_rerror_rate: float = 0.0

    class Config:
        json_schema_extra = {
            "example": {
                "duration": 0.0,
                "protocol_type": "tcp",
                "service": "http",
                "flag": "SF",
                "src_bytes": 200,
                "dst_bytes": 1500,
            }
        }


class PredictionResponse(BaseModel):
    """检测结果"""
    success: bool = True
    result_type: str           # known_attack / known_normal / unknown_suspicious / unknown_normal
    message: str
    known_label: Optional[str] = None
    known_confidence: float = 0.0
    known_probabilities: Dict[str, float] = {}
    anomaly_score: float = 0.0
    is_anomalous: bool = False
    severity: str = "info"     # info / warning / critical
    processing_time_ms: float = 0.0


class BatchRequest(BaseModel):
    """批量检测请求"""
    samples: List[TrafficFeatures]


class BatchResponse(BaseModel):
    """批量检测结果"""
    success: bool = True
    total: int = 0
    results: List[PredictionResponse] = []
    summary: Dict = {}


# ============================================================
# API 接口
# ============================================================
@app.get("/")
async def root():
    return {
        "name": "Web流量监测系统",
        "version": "1.0.0",
        "models": {
            "known": "Random Forest (已知流量分类)",
            "unknown": "Isolation Forest (未知异常检测)",
        },
    }


@app.get("/health")
async def health():
    """健康检查"""
    return {
        "status": "healthy",
        "models_loaded": detector._loaded,
        "uptime_seconds": time.time() - startup_time if 'startup_time' in dir() else 0,
    }


@app.post("/predict", response_model=PredictionResponse)
async def predict(features: TrafficFeatures):
    """
    单条流量检测。

    输入完整的41维NSL-KDD特征，返回检测结果。
    """
    global request_count, alert_history

    t_start = time.time()

    try:
        # 构建 DataFrame
        df = pd.DataFrame([features.model_dump()])

        # 特征处理
        if feature_processor is None:
            raise HTTPException(status_code=500, detail="特征处理器未加载")

        X = feature_processor.transform(df)

        # 推理
        alert = detector.detect(X)
        request_count += 1

        # 记录告警
        if alert.severity in ('warning', 'critical'):
            alert_history.append({
                'time': time.strftime('%Y-%m-%d %H:%M:%S'),
                'type': alert.result_type.value,
                'label': alert.known_label,
                'severity': alert.severity,
                'message': alert.message,
            })
            # 只保留最近 1000 条
            if len(alert_history) > 1000:
                alert_history = alert_history[-1000:]

        t_elapsed = (time.time() - t_start) * 1000

        return PredictionResponse(
            success=True,
            result_type=alert.result_type.value,
            message=alert.message,
            known_label=alert.known_label,
            known_confidence=alert.known_confidence,
            known_probabilities=alert.known_probabilities,
            anomaly_score=alert.anomaly_score,
            is_anomalous=alert.is_anomalous,
            severity=alert.severity,
            processing_time_ms=t_elapsed,
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/predict/batch", response_model=BatchResponse)
async def predict_batch(request: BatchRequest):
    """批量流量检测"""
    t_start = time.time()

    try:
        dfs = [pd.DataFrame([s.model_dump()]) for s in request.samples]
        df = pd.concat(dfs, ignore_index=True)
        X = feature_processor.transform(df)

        alerts = detector.detect_batch(X)

        results = []
        for alert in alerts:
            results.append(PredictionResponse(
                success=True,
                result_type=alert.result_type.value,
                message=alert.message,
                known_label=alert.known_label,
                known_confidence=alert.known_confidence,
                known_probabilities=alert.known_probabilities,
                anomaly_score=alert.anomaly_score,
                is_anomalous=alert.is_anomalous,
                severity=alert.severity,
            ))

        stats = detector.get_statistics(alerts)
        t_elapsed = (time.time() - t_start) * 1000

        return BatchResponse(
            success=True,
            total=len(results),
            results=results,
            summary={
                **stats,
                'processing_time_ms': t_elapsed,
            },
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/stats")
async def stats():
    """服务统计信息"""
    return {
        "total_requests": request_count,
        "alert_count": len(alert_history),
        "recent_alerts": alert_history[-10:],  # 最近10条告警
    }


# ============================================================
# 启动入口
# ============================================================
if __name__ == '__main__':
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
