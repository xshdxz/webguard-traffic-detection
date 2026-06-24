from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from feature_extractor import FEATURE_NAMES, extract_features


BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "phishing_dataset.csv"
MODEL_PATH = BASE_DIR / "phishing_rf_model.joblib"
META_PATH = BASE_DIR / "phishing_rf_meta.joblib"


class URLPhishingPredictor:
    def __init__(self):
        self.model = None
        self.default_feature_values = None
        self.feature_importance = None
        self._load_or_train()

    def _train(self):
        df = pd.read_csv(DATASET_PATH, header=None)
        x = df.iloc[:, :-1]
        y = df.iloc[:, -1].map({-1: 0, 1: 1})

        model = RandomForestClassifier(
            n_estimators=250,
            random_state=42,
            n_jobs=1,
        )
        model.fit(x, y)

        defaults = x.mode().iloc[0].astype(int).tolist()
        importance = model.feature_importances_.tolist()

        joblib.dump(model, MODEL_PATH)
        joblib.dump(
            {"default_feature_values": defaults, "feature_importance": importance},
            META_PATH,
        )

        self.model = model
        self.default_feature_values = defaults
        self.feature_importance = importance

    def _load_or_train(self):
        if MODEL_PATH.exists() and META_PATH.exists():
            self.model = joblib.load(MODEL_PATH)
            meta = joblib.load(META_PATH)
            self.default_feature_values = meta["default_feature_values"]
            self.feature_importance = meta["feature_importance"]
            return

        self._train()

    def _risk_level(self, phishing_probability: float) -> str:
        if phishing_probability >= 0.75:
            return "高"
        if phishing_probability >= 0.45:
            return "中"
        return "低"

    def predict_url(self, url: str):
        features, reasons, calculated_features = extract_features(url, self.default_feature_values)
        feature_vector = np.array(features, dtype=int).reshape(1, -1)

        phishing_probability = float(self.model.predict_proba(feature_vector)[0][1])
        predicted_label = int(self.model.predict(feature_vector)[0])
        is_phishing = predicted_label == 1

        suspicious_features = []
        for item in calculated_features:
            if item["value"] == 1:
                feature_idx = int(item["index"])
                suspicious_features.append(
                    {
                        "name": item["name"],
                        "value": item["value"],
                        "importance": float(self.feature_importance[feature_idx]),
                    }
                )

        suspicious_features.sort(key=lambda x: x["importance"], reverse=True)

        return {
            "url": url,
            "prediction": "钓鱼" if is_phishing else "正常",
            "is_phishing": is_phishing,
            "phishing_probability": round(phishing_probability, 4),
            "confidence": round(max(phishing_probability, 1 - phishing_probability), 4),
            "risk_level": self._risk_level(phishing_probability),
            "reasons": reasons,
            "suspicious_features": suspicious_features[:6],
            "calculated_features": calculated_features,
            "disclaimer": (
                "这是快速 URL 级检测结果。"
                "需要整页爬取、WHOIS、DNS 的特征已使用数据驱动默认值近似。"
            ),
        }


predictor = URLPhishingPredictor()
