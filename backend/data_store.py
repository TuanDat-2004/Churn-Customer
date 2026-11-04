"""Nạp dữ liệu đã xử lý cho API và tự nạp lại khi file thay đổi.

Cơ chế "realtime": mỗi request gọi `store.ensure_fresh()`. Hàm này so sánh thời điểm
sửa đổi (mtime) của các file đầu vào; nếu notebook vừa ghi lại features.csv, model...
thì toàn bộ dữ liệu + mô hình được nạp lại và `version` tăng lên. Frontend hỏi
/api/status định kỳ, thấy version đổi thì vẽ lại dashboard.
"""
from __future__ import annotations

import threading
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from .model_service import ModelService

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
TABLES = ROOT / "reports" / "tables"
MODELS = ROOT / "models"

FEATURES_CSV = PROCESSED / "features.csv"
LABELS_CSV = PROCESSED / "customer_labels.csv"
TRANS_CSV = PROCESSED / "transactions_before_snapshot.csv"
CANCEL_CSV = PROCESSED / "cancelled_invoices.csv"
SNAPSHOT_TABLE = TABLES / "g2_churn_by_snapshot.csv"
CLEANING_TABLE = TABLES / "g2_cleaning_report.csv"
MODEL_FILE = MODELS / "churn_model.joblib"

WATCHED = [FEATURES_CSV, LABELS_CSV, TRANS_CSV, CANCEL_CSV, SNAPSHOT_TABLE, CLEANING_TABLE, MODEL_FILE]


def _mtime(p: Path) -> float | None:
    return p.stat().st_mtime if p.exists() else None


def risk_level(p: float) -> str:
    if p >= 0.7:
        return "high"
    if p >= 0.4:
        return "medium"
    return "low"


class DataStore:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._mtimes: dict[str, float | None] = {}
        self.version = 0
        self.loaded_at: str | None = None
        self.load_seconds = 0.0
        self.model = ModelService(MODEL_FILE)

    # ------------------------------------------------------------------ nạp dữ liệu
    def _current_mtimes(self) -> dict[str, float | None]:
        return {p.name: _mtime(p) for p in WATCHED}

    def ensure_fresh(self) -> None:
        mt = self._current_mtimes()
        if mt == self._mtimes:
            return
        with self._lock:
            mt = self._current_mtimes()
            if mt != self._mtimes:
                self._load()
                self._mtimes = mt

    def _load(self) -> None:
        t0 = time.perf_counter()

        feats = pd.read_csv(FEATURES_CSV)
        feats["CustomerID"] = feats["CustomerID"].astype(int)
        labels = pd.read_csv(LABELS_CSV)
        self.snapshot_date = str(labels["snapshot_date"].iloc[0])

        trans = pd.read_csv(TRANS_CSV, parse_dates=["InvoiceDate"])
        trans = trans.rename(columns={"Customer ID": "CustomerID"})
        trans["CustomerID"] = trans["CustomerID"].astype(int)
        trans["Revenue"] = trans["Quantity"] * trans["Price"]
        trans["YearMonth"] = trans["InvoiceDate"].dt.to_period("M").astype(str)

        cancelled = pd.read_csv(CANCEL_CSV, usecols=["Invoice"])

        # Mô hình: dùng models/churn_model.joblib nếu có, nếu không thì mô hình tạm
        self.model.refresh(feats)
        feats["churn_proba"] = self.model.predict_proba(feats)
        feats["risk"] = feats["churn_proba"].map(risk_level)

        # Quốc gia chính của mỗi khách (quốc gia xuất hiện nhiều nhất)
        country = (trans.groupby(["CustomerID", "Country"]).size().reset_index(name="n")
                   .sort_values("n", ascending=False).drop_duplicates("CustomerID")
                   .set_index("CustomerID")["Country"])
        feats["Country"] = feats["CustomerID"].map(country).fillna("Unknown")

        self.features = feats
        self.trans = trans
        self.n_cancelled_invoices = int(cancelled["Invoice"].nunique())
        self._precompute()

        self.version += 1
        self.loaded_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        self.load_seconds = round(time.perf_counter() - t0, 2)

    def _precompute(self) -> None:
        t, f = self.trans, self.features

        monthly = (t.groupby("YearMonth")
                   .agg(invoices=("Invoice", "nunique"), revenue=("Revenue", "sum"),
                        customers=("CustomerID", "nunique"))
                   .reset_index())
        self.monthly = monthly

        by_country = (f.groupby("Country")
                      .agg(customers=("CustomerID", "count"), churn_rate=("churn", "mean"))
                      .reset_index())
        rev_country = t.groupby("Country")["Revenue"].sum().rename("revenue")
        by_country = by_country.merge(rev_country, left_on="Country", right_index=True, how="left")
        self.countries = by_country.sort_values("customers", ascending=False)

        prod = (t.groupby(["StockCode"])
                .agg(description=("Description", "first"), revenue=("Revenue", "sum"),
                     quantity=("Quantity", "sum"), customers=("CustomerID", "nunique"))
                .reset_index().sort_values("revenue", ascending=False))
        self.products = prod

        # Tỷ lệ churn theo nhóm Recency (kiểm tra nhãn hợp lý)
        bins = [-1, 30, 60, 90, 180, 365, np.inf]
        names = ["0–30", "31–60", "61–90", "91–180", "181–365", ">365"]
        grp = pd.cut(f["Recency"], bins=bins, labels=names)
        self.recency_buckets = (f.groupby(grp, observed=False)
                                .agg(customers=("CustomerID", "count"), churn_rate=("churn", "mean"))
                                .reset_index().rename(columns={"Recency": "bucket"}))

        self.snapshot_table = pd.read_csv(SNAPSHOT_TABLE) if SNAPSHOT_TABLE.exists() else None
        self.cleaning_table = pd.read_csv(CLEANING_TABLE) if CLEANING_TABLE.exists() else None

    # ------------------------------------------------------------------ truy vấn
    def status(self) -> dict:
        return {
            "version": self.version,
            "loaded_at": self.loaded_at,
            "load_seconds": self.load_seconds,
            "files": {
                name: (datetime.fromtimestamp(m).strftime("%Y-%m-%d %H:%M:%S") if m else None)
                for name, m in self._mtimes.items()
            },
            "model": self.model.info(),
        }

    def customer_history(self, cid: int) -> pd.DataFrame:
        t = self.trans[self.trans["CustomerID"] == cid]
        return (t.groupby("YearMonth")
                .agg(invoices=("Invoice", "nunique"), revenue=("Revenue", "sum"))
                .reset_index())


store = DataStore()
