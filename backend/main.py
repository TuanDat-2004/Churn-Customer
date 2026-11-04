"""FastAPI backend cho dashboard dự báo churn.

Chạy từ thư mục gốc dự án:
    .\\venv\\Scripts\\python -m uvicorn backend.main:app --reload
Mở trình duyệt: http://127.0.0.1:8000
"""
from __future__ import annotations

from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .data_store import risk_level, store
from .model_service import build_feature_row

FRONTEND = Path(__file__).resolve().parents[1] / "frontend"

app = FastAPI(title="Customer Churn Prediction API", version="0.1.0")


def _records(df):
    return df.to_dict(orient="records")


# ---------------------------------------------------------------------- trạng thái
@app.get("/api/status")
def status():
    store.ensure_fresh()
    return store.status()


# ---------------------------------------------------------------------- analytics
@app.get("/api/overview")
def overview():
    store.ensure_fresh()
    f, t = store.features, store.trans
    return {
        "snapshot_date": store.snapshot_date,
        "customers": int(len(f)),
        "churned": int(f["churn"].sum()),
        "churn_rate": float(f["churn"].mean()),
        "transactions": int(len(t)),
        "invoices": int(t["Invoice"].nunique()),
        "cancelled_invoices": store.n_cancelled_invoices,
        "revenue": float(t["Revenue"].sum()),
        "products": int(t["StockCode"].nunique()),
        "countries": int(t["Country"].nunique()),
        "date_from": t["InvoiceDate"].min().strftime("%Y-%m-%d"),
        "date_to": t["InvoiceDate"].max().strftime("%Y-%m-%d"),
        "high_risk": int((f["risk"] == "high").sum()),
        "medium_risk": int((f["risk"] == "medium").sum()),
        "low_risk": int((f["risk"] == "low").sum()),
    }


@app.get("/api/analytics")
def analytics(top: int = Query(10, ge=3, le=30)):
    store.ensure_fresh()
    return {
        "monthly": _records(store.monthly),
        "countries": _records(store.countries.head(top)),
        "products": _records(store.products.head(top)),
        "recency_buckets": _records(store.recency_buckets),
        "churn_by_snapshot": _records(store.snapshot_table) if store.snapshot_table is not None else [],
        "cleaning": _records(store.cleaning_table) if store.cleaning_table is not None else [],
        "probability_hist": _proba_hist(),
    }


def _proba_hist(bins: int = 20):
    import numpy as np
    f = store.features
    edges = np.linspace(0, 1, bins + 1)
    out = []
    for label in (0, 1):
        counts, _ = np.histogram(f.loc[f["churn"] == label, "churn_proba"], bins=edges)
        out.append(counts.tolist())
    return {"edges": edges.round(2).tolist(), "active": out[0], "churned": out[1]}


# ---------------------------------------------------------------------- khách hàng
SortField = Literal["churn_proba", "Recency", "Frequency", "Monetary", "CustomerID"]


@app.get("/api/customers")
def customers(
    page: int = Query(1, ge=1),
    size: int = Query(20, ge=5, le=100),
    search: str = "",
    risk: Literal["all", "high", "medium", "low"] = "all",
    sort: SortField = "churn_proba",
    order: Literal["asc", "desc"] = "desc",
):
    store.ensure_fresh()
    f = store.features
    if search.strip():
        f = f[f["CustomerID"].astype(str).str.contains(search.strip())]
    if risk != "all":
        f = f[f["risk"] == risk]
    f = f.sort_values(sort, ascending=(order == "asc"))
    total = len(f)
    page_df = f.iloc[(page - 1) * size: page * size]
    cols = ["CustomerID", "Country", "Recency", "Frequency", "Monetary", "AOV",
            "ProductDiversity", "CancelRate", "churn", "churn_proba", "risk"]
    return {"total": total, "page": page, "size": size, "items": _records(page_df[cols])}


@app.get("/api/customers/{cid}")
def customer_detail(cid: int):
    store.ensure_fresh()
    f = store.features
    row = f[f["CustomerID"] == cid]
    if row.empty:
        raise HTTPException(404, f"Không tìm thấy khách hàng {cid}")
    r = row.iloc[0]
    return {
        "customer": {k: (v.item() if hasattr(v, "item") else v) for k, v in r.items()},
        "history": _records(store.customer_history(cid)),
        "explanation": store.model.explain(row),
    }


# ---------------------------------------------------------------------- dự báo thử
class PredictIn(BaseModel):
    recency: float = Field(..., ge=0, description="Số ngày từ lần mua cuối đến ngày chốt")
    frequency: float = Field(..., ge=0, description="Số hóa đơn mua hợp lệ")
    monetary: float = Field(..., ge=0, description="Tổng chi tiêu (£)")
    product_diversity: float = Field(..., ge=0, description="Số mã sản phẩm khác nhau")
    cancelled_invoices: float = Field(0, ge=0, description="Số hóa đơn hủy")
    monthly_spend_std: float = Field(0, ge=0, description="Độ lệch chuẩn chi tiêu theo tháng (£)")


@app.post("/api/predict")
def predict(body: PredictIn):
    store.ensure_fresh()
    X = build_feature_row(**body.model_dump())
    p = float(store.model.predict_proba(X)[0])
    return {
        "churn_proba": p,
        "risk": risk_level(p),
        "features": _records(X)[0],
        "explanation": store.model.explain(X),
        "model": store.model.info(),
    }


# ---------------------------------------------------------------------- frontend
app.mount("/static", StaticFiles(directory=FRONTEND), name="static")


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(FRONTEND / "index.html")
