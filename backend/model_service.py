"""Quản lý mô hình dự báo churn cho API.

- Nếu có `models/churn_model.joblib` (sẽ tạo ở Giai đoạn 5–8): nạp và dùng mô hình đó.
  Quy ước: đối tượng phải có `predict_proba(DataFrame[FEATURES])`, ví dụ sklearn Pipeline.
- Nếu CHƯA có: huấn luyện một Logistic Regression TẠM THỜI trên toàn bộ features.csv
  để dashboard có điểm rủi ro mà hiển thị. Mô hình tạm này KHÔNG theo quy trình chia tập
  theo thời gian, không dùng số liệu của nó trong báo cáo.
"""
from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

FEATURES = [
    "Recency", "ProductDiversity", "CancelRate", "AOV",
    "MonthlySpendStd", "Frequency_log", "Monetary_log",
]

FEATURE_LABELS = {
    "Recency": "Số ngày từ lần mua cuối",
    "ProductDiversity": "Số mã sản phẩm khác nhau",
    "CancelRate": "Tỷ lệ hóa đơn hủy",
    "AOV": "Giá trị đơn trung bình",
    "MonthlySpendStd": "Độ lệch chi tiêu theo tháng",
    "Frequency_log": "Số hóa đơn (log)",
    "Monetary_log": "Tổng chi tiêu (log)",
}


def build_feature_row(recency: float, frequency: float, monetary: float,
                      product_diversity: float, cancelled_invoices: float,
                      monthly_spend_std: float) -> pd.DataFrame:
    """Tính đặc trưng từ thông số thô, đúng công thức notebook 03_features."""
    frequency = max(frequency, 0)
    aov = monetary / frequency if frequency > 0 else 0.0
    total = frequency + cancelled_invoices
    cancel_rate = cancelled_invoices / total if total > 0 else 0.0
    return pd.DataFrame([{
        "Recency": recency,
        "ProductDiversity": product_diversity,
        "CancelRate": cancel_rate,
        "AOV": aov,
        "MonthlySpendStd": monthly_spend_std,
        "Frequency_log": np.log1p(frequency),
        "Monetary_log": np.log1p(max(monetary, 0)),
    }])


class ModelService:
    def __init__(self, model_path: Path) -> None:
        self.model_path = model_path
        self.model = None
        self.source = None

    def refresh(self, features: pd.DataFrame) -> None:
        if self.model_path.exists():
            self.model = joblib.load(self.model_path)
            self.source = "file"
        else:
            self.model = Pipeline([
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=1000)),
            ]).fit(features[FEATURES], features["churn"])
            self.source = "provisional"

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return self.model.predict_proba(X[FEATURES])[:, 1]

    def explain(self, X: pd.DataFrame) -> list[dict] | None:
        """Đóng góp của từng đặc trưng vào log-odds (chỉ cho Pipeline scaler + hồi quy logistic).

        Với mô hình tuyến tính, đóng góp = hệ số × giá trị đã chuẩn hóa. Mô hình cây
        (RF/XGBoost) sẽ cần SHAP ở Giai đoạn 7 — khi đó hàm này trả về None.
        """
        m = self.model
        if not (isinstance(m, Pipeline) and "scaler" in m.named_steps
                and isinstance(m.named_steps.get("clf"), LogisticRegression)):
            return None
        z = m.named_steps["scaler"].transform(X[FEATURES])[0]
        coef = m.named_steps["clf"].coef_[0]
        contrib = coef * z
        rows = [
            {"feature": f, "label": FEATURE_LABELS[f], "value": float(X[f].iloc[0]),
             "contribution": float(c)}
            for f, c in zip(FEATURES, contrib)
        ]
        return sorted(rows, key=lambda r: abs(r["contribution"]), reverse=True)

    def info(self) -> dict:
        name = type(self.model).__name__
        if isinstance(self.model, Pipeline):
            name = " → ".join(type(s).__name__ for _, s in self.model.steps)
        return {
            "source": self.source,
            "name": name,
            "features": FEATURES,
            "note": (
                "Mô hình TẠM THỜI: Logistic Regression huấn luyện trên toàn bộ features.csv "
                "(chưa chia tập theo thời gian). Chỉ để minh họa dashboard."
                if self.source == "provisional"
                else f"Đang dùng mô hình từ {self.model_path.name}."
            ),
        }
