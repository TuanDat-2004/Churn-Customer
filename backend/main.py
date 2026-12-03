"""FastAPI backend cho ML Playground – So sánh 5 mô hình học máy.

Chạy từ thư mục gốc dự án:
    .\\venv\\Scripts\\python -m uvicorn backend.main:app --reload
Mở trình duyệt: http://127.0.0.1:8000
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Literal, Optional

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, confusion_matrix, f1_score,
    precision_score, recall_score, roc_auc_score, roc_curve,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[1]
FRONTEND = ROOT / "frontend"
TABLES = ROOT / "reports" / "tables"
FIGURES = ROOT / "reports" / "figures"
MODELS = ROOT / "models"

app = FastAPI(title="ML Playground – Churn Prediction", version="1.0.0")

# ─── Tên và màu sắc 5 mô hình ───────────────────────────────────────────────
MODEL_NAMES = [
    "Logistic Regression",
    "Decision Tree",
    "Random Forest",
    "XGBoost",
    "KNN",
]
MODEL_COLORS = {
    "Luật RFM":           "#6b7280",
    "Logistic Regression": "#1d4ed8",
    "Decision Tree":       "#d97706",
    "Random Forest":       "#16a34a",
    "XGBoost":             "#dc2626",
    "KNN":                 "#7c3aed",
}


# ─── Helpers ─────────────────────────────────────────────────────────────────
def _load_model(name: str):
    fname = MODELS / f"best_{name.lower().replace(' ', '_')}.joblib"
    if not fname.exists():
        raise HTTPException(404, f"Chưa có file mô hình: {fname.name}. Hãy chạy src.modeling_v3 trước.")
    return joblib.load(fname)


def _load_features() -> list[str]:
    p = MODELS / "best_features.json"
    if not p.exists():
        raise HTTPException(404, "Chưa có best_features.json")
    return json.loads(p.read_text(encoding="utf-8"))


def _load_test_split():
    """Nạp tập test H&M (snapshot 2020-06-22) lần đầu và cache."""
    if not hasattr(_load_test_split, "_cache"):
        try:
            from src import data_prep
            from src.features import FEATURE_COLUMNS
            from src.splits import load_split
            df = load_split("test")
            _load_test_split._cache = (df[FEATURE_COLUMNS].to_numpy(), df["churn"].to_numpy(),
                                       FEATURE_COLUMNS)
        except Exception as e:
            raise HTTPException(500, f"Lỗi nạp dữ liệu test: {e}")
    return _load_test_split._cache


def _rfm_score(Xte: np.ndarray, feat: list[str]) -> np.ndarray:
    df = pd.DataFrame(Xte, columns=feat)
    r = df["Recency"].rank(pct=True)
    f = 1 - df["Frequency"].rank(pct=True)
    m = 1 - df["Monetary"].rank(pct=True)
    return ((r + f + m) / 3).to_numpy()


# ─── 1. Trạng thái hệ thống ──────────────────────────────────────────────────
@app.get("/api/status")
def api_status():
    available = []
    for name in MODEL_NAMES:
        fname = MODELS / f"best_{name.lower().replace(' ', '_')}.joblib"
        if fname.exists():
            available.append(name)
    metrics_ready = (TABLES / "comparison_metrics.csv").exists()
    return {
        "models_available": available,
        "metrics_ready": metrics_ready,
        "dataset": "H&M Personalized Fashion Recommendations 2018–2020",
        "n_test": 1_286_752,
        "churn_window_days": 90,
    }


# ─── 2. Bảng so sánh tổng hợp ────────────────────────────────────────────────
@app.get("/api/comparison")
def api_comparison():
    p = TABLES / "comparison_metrics.csv"
    if not p.exists():
        raise HTTPException(404, "Chưa có comparison_metrics.csv. Hãy chạy src.modeling_v3 trước.")
    df = pd.read_csv(p)
    df = df[["Model", "Accuracy", "Precision", "Recall", "F1", "ROC_AUC",
             "TP", "TN", "FP", "FN", "n_test", "base_rate"]]
    # Thêm màu
    df["color"] = df["Model"].map(MODEL_COLORS).fillna("#374151")
    return {"rows": df.to_dict(orient="records")}


# ─── 3. Chi tiết 1 mô hình ───────────────────────────────────────────────────
@app.get("/api/model/{name}")
def api_model_detail(name: str):
    if name not in MODEL_NAMES:
        raise HTTPException(400, f"Tên mô hình không hợp lệ. Chọn: {MODEL_NAMES}")
    p = TABLES / "comparison_metrics.csv"
    if not p.exists():
        raise HTTPException(404, "Chưa có kết quả. Hãy chạy src.modeling_v3 trước.")
    df = pd.read_csv(p)
    row = df[df["Model"] == name]
    if row.empty:
        raise HTTPException(404, f"Không tìm thấy kết quả của {name}.")
    r = row.iloc[0].to_dict()

    # Tham số tốt nhất
    bp_path = TABLES / "comparison_best_params.json"
    best_params = {}
    if bp_path.exists():
        all_params = json.loads(bp_path.read_text(encoding="utf-8"))
        best_params = all_params.get(name, {})

    # Tầm quan trọng đặc trưng (nếu có)
    feature_importance = []
    try:
        model = _load_model(name)
        features = _load_features()
        clf = model["clf"] if hasattr(model, "__getitem__") else model
        # Lấy clf từ Pipeline nếu cần
        if hasattr(model, "named_steps"):
            clf = model.named_steps.get("clf", model)
        if hasattr(clf, "feature_importances_"):
            imp = clf.feature_importances_
            fi = sorted(zip(features, imp.tolist()), key=lambda x: x[1], reverse=True)[:15]
            feature_importance = [{"feature": f, "importance": round(v, 5)} for f, v in fi]
        elif hasattr(clf, "coef_"):
            coef = np.abs(clf.coef_[0])
            fi = sorted(zip(features, coef.tolist()), key=lambda x: x[1], reverse=True)[:15]
            feature_importance = [{"feature": f, "importance": round(v, 5)} for f, v in fi]
    except Exception:
        pass

    return {
        "name": name,
        "color": MODEL_COLORS.get(name, "#374151"),
        "metrics": {k: r[k] for k in ["Accuracy", "Precision", "Recall", "F1", "ROC_AUC"]},
        "confusion": {"TP": int(r["TP"]), "TN": int(r["TN"]), "FP": int(r["FP"]), "FN": int(r["FN"])},
        "best_params": best_params,
        "feature_importance": feature_importance,
        "n_test": int(r["n_test"]),
        "base_rate": float(r["base_rate"]),
    }


# ─── 4. Dữ liệu ROC curve cho tất cả mô hình ─────────────────────────────────
@app.get("/api/roc")
def api_roc():
    """Trả về tọa độ ROC từ cache JSON (nhanh <10ms), fallback tính trực tiếp nếu chưa có."""
    cache_path = TABLES / "comparison_roc.json"
    if cache_path.exists():
        return json.loads(cache_path.read_text(encoding="utf-8"))

    try:
        Xte, yte, feat = _load_test_split()
    except Exception as e:
        raise HTTPException(500, str(e))

    rng = np.random.default_rng(42)
    idx = rng.choice(len(Xte), size=min(50_000, len(Xte)), replace=False)
    Xs, ys = Xte[idx], yte[idx]

    curves = []
    rfm = _rfm_score(Xs, feat)
    fpr, tpr, _ = roc_curve(ys, rfm)
    auc = roc_auc_score(ys, rfm)
    curves.append({
        "name": "Luật RFM", "color": MODEL_COLORS["Luật RFM"], "auc": round(float(auc), 4),
        "fpr": fpr[::10].tolist(), "tpr": tpr[::10].tolist(),
    })

    for name in MODEL_NAMES:
        try:
            m = _load_model(name)
            prob = m.predict_proba(Xs)[:, 1]
            fpr, tpr, _ = roc_curve(ys, prob)
            auc = roc_auc_score(ys, prob)
            curves.append({
                "name": name, "color": MODEL_COLORS.get(name, "#374151"),
                "auc": round(float(auc), 4),
                "fpr": fpr[::10].tolist(), "tpr": tpr[::10].tolist(),
            })
        except Exception:
            pass
    return {"curves": curves}


# ─── 4b. Huấn luyện trực tiếp mô hình trên web (Interactive Training) ──────────
def _load_web_sample():
    if not hasattr(_load_web_sample, "_cache"):
        p = TABLES / "web_sample_data.npz"
        if not p.exists():
            raise HTTPException(404, "Chưa có web_sample_data.npz.")
        d = np.load(p)
        _load_web_sample._cache = (d["X_tr"], d["y_tr"], d["X_te"], d["y_te"])
    return _load_web_sample._cache


class TrainRequest(BaseModel):
    model_name: str
    threshold: float = Field(0.5, ge=0.1, le=0.9)
    C: float = Field(0.1, gt=0, le=100)
    class_weight: Optional[str] = None
    max_depth: Optional[int] = Field(5, ge=1, le=30)
    min_samples_leaf: int = Field(30, ge=1, le=500)
    n_estimators: int = Field(100, ge=10, le=300)
    learning_rate: float = Field(0.1, gt=0, le=1.0)
    n_neighbors: int = Field(15, ge=1, le=101)
    weights: Literal["uniform", "distance"] = "uniform"


@app.post("/api/train")
def api_train(req: TrainRequest):
    if req.model_name not in MODEL_NAMES:
        raise HTTPException(400, f"Tên mô hình không hợp lệ. Chọn: {MODEL_NAMES}")

    X_tr, y_tr, X_te, y_te = _load_web_sample()
    features = _load_features()

    cw = "balanced" if req.class_weight == "balanced" else None
    if req.model_name == "Logistic Regression":
        mdl = Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=500, random_state=42, C=req.C, class_weight=cw)),
        ])
        used_params = {"C": req.C, "class_weight": cw}
    elif req.model_name == "Decision Tree":
        mdl = DecisionTreeClassifier(random_state=42, max_depth=req.max_depth, min_samples_leaf=req.min_samples_leaf)
        used_params = {"max_depth": req.max_depth, "min_samples_leaf": req.min_samples_leaf}
    elif req.model_name == "Random Forest":
        mdl = RandomForestClassifier(
            n_estimators=req.n_estimators, max_depth=req.max_depth,
            min_samples_leaf=req.min_samples_leaf, random_state=42, n_jobs=-1,
        )
        used_params = {"n_estimators": req.n_estimators, "max_depth": req.max_depth, "min_samples_leaf": req.min_samples_leaf}
    elif req.model_name == "XGBoost":
        mdl = XGBClassifier(
            n_estimators=req.n_estimators, max_depth=req.max_depth or 3,
            learning_rate=req.learning_rate, eval_metric="logloss",
            random_state=42, n_jobs=-1, verbosity=0,
        )
        used_params = {"n_estimators": req.n_estimators, "max_depth": req.max_depth or 3, "learning_rate": req.learning_rate}
    else:  # KNN
        mdl = Pipeline([
            ("scaler", StandardScaler()),
            ("clf", KNeighborsClassifier(n_neighbors=req.n_neighbors, weights=req.weights, n_jobs=-1)),
        ])
        used_params = {"n_neighbors": req.n_neighbors, "weights": req.weights}

    t0 = time.perf_counter()
    mdl.fit(X_tr, y_tr)
    train_sec = round(time.perf_counter() - t0, 3)

    y_prob = mdl.predict_proba(X_te)[:, 1]
    y_pred = (y_prob >= req.threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_te, y_pred).ravel()

    fi_list = []
    clf = mdl.named_steps.get("clf", mdl) if hasattr(mdl, "named_steps") else mdl
    if hasattr(clf, "feature_importances_"):
        fi = sorted(zip(features, clf.feature_importances_.tolist()), key=lambda x: x[1], reverse=True)[:15]
        fi_list = [{"feature": f, "importance": round(v, 5)} for f, v in fi]
    elif hasattr(clf, "coef_"):
        fi = sorted(zip(features, np.abs(clf.coef_[0]).tolist()), key=lambda x: x[1], reverse=True)[:15]
        fi_list = [{"feature": f, "importance": round(v, 5)} for f, v in fi]

    return {
        "name": req.model_name,
        "train_time_sec": train_sec,
        "n_train": int(len(X_tr)),
        "n_test": int(len(X_te)),
        "threshold": req.threshold,
        "used_params": used_params,
        "metrics": {
            "Accuracy": round(float(accuracy_score(y_te, y_pred)), 4),
            "Precision": round(float(precision_score(y_te, y_pred, zero_division=0)), 4),
            "Recall": round(float(recall_score(y_te, y_pred, zero_division=0)), 4),
            "F1": round(float(f1_score(y_te, y_pred, zero_division=0)), 4),
            "ROC_AUC": round(float(roc_auc_score(y_te, y_prob)), 4),
        },
        "confusion": {"TP": int(tp), "TN": int(tn), "FP": int(fp), "FN": int(fn)},
        "feature_importance": fi_list,
    }


# ─── 5. Dự báo thử nghiệm (Sandbox) ─────────────────────────────────────────
class SandboxInput(BaseModel):
    model_name: str = Field("XGBoost", description="Tên mô hình")
    recency: float = Field(..., ge=0, description="Số ngày từ lần mua cuối đến ngày chốt")
    frequency: float = Field(..., ge=1, description="Số đơn hàng mua hàng")
    monetary: float = Field(..., ge=0, description="Tổng chi tiêu")
    tenure: float = Field(..., ge=0, description="Số ngày từ lần mua đầu tiên")
    product_diversity: float = Field(1, ge=0, description="Số loại sản phẩm khác nhau đã mua")
    online_ratio: float = Field(0.5, ge=0, le=1, description="Tỷ lệ đơn mua online")
    age: float = Field(32, ge=16, le=99, description="Tuổi khách hàng")
    club_status: int = Field(2, ge=0, le=2, description="Trạng thái hội viên (0=None, 1=Pre-create, 2=Active)")
    is_one_time_buyer: int = Field(0, ge=0, le=1, description="Khách mua 1 lần duy nhất (0/1)")


@app.post("/api/predict")
def api_predict(body: SandboxInput):
    if body.model_name not in MODEL_NAMES:
        raise HTTPException(400, f"Tên mô hình không hợp lệ. Chọn: {MODEL_NAMES}")
    try:
        model = _load_model(body.model_name)
        features = _load_features()
    except Exception as e:
        raise HTTPException(500, str(e))

    # Xây dựng vector đặc trưng mẫu từ các giá trị sandbox
    # Điền các đặc trưng không nhập bằng giá trị ước tính từ recency/frequency/monetary
    r, f, m, ten = body.recency, body.frequency, body.monetary, body.tenure
    aov = m / max(f, 1)
    basket = max(f * 1.2, 1)
    freq_90 = min(f, f * min(90 / max(ten, 1), 1))
    mon_90  = m * min(90 / max(ten, 1), 1)
    freq_30 = freq_90 * 0.35
    mon_30  = mon_90 * 0.35
    avg_gap = (ten / max(f - 1, 1)) if f > 1 else ten
    rtr     = r / max(avg_gap, 1)
    ratio_f = freq_90 / max(f, 1)
    ratio_m = mon_90 / max(m, 1)
    std_sp  = m * 0.15

    vals = {
        "Recency": r, "Frequency": f, "Monetary": m,
        "ProductDiversity": body.product_diversity,
        "OnlineRatio": body.online_ratio,
        "AOV": aov, "AvgBasketSize": basket,
        "MonthlySpendStd": std_sp,
        "Frequency_30d": freq_30, "Frequency_90d": freq_90,
        "Monetary_30d": mon_30, "Monetary_90d": mon_90,
        "Ratio_Freq_90d": ratio_f, "Ratio_Monetary_90d": ratio_m,
        "Tenure": ten,
        "IsOneTimeBuyer": body.is_one_time_buyer,
        "AvgInterPurchaseDays": avg_gap,
        "RecencyToIntervalRatio": rtr,
        "Freq_Trend": freq_30 - freq_30 * 0.9,
        "Monetary_Trend": mon_30 - mon_30 * 0.9,
        "Age": body.age, "ClubStatus": body.club_status,
        "Frequency_log": float(np.log1p(f)),
        "Monetary_log": float(np.log1p(max(m, 0))),
        "Tenure_log": float(np.log1p(ten)),
        "AvgInterPurchase_log": float(np.log1p(avg_gap)),
    }

    X = np.array([[vals.get(feat, 0.0) for feat in features]], dtype=np.float32)
    prob = float(model.predict_proba(X)[0, 1])
    pred = int(prob >= 0.5)

    # Tầm quan trọng (approximate) dùng feature_importances_ hay coef_
    top_feats = []
    try:
        clf = model.named_steps.get("clf", model) if hasattr(model, "named_steps") else model
        if hasattr(clf, "feature_importances_"):
            imp = clf.feature_importances_
            fi = sorted(zip(features, imp, [vals.get(ft, 0) for ft in features]),
                        key=lambda x: x[1], reverse=True)[:8]
            top_feats = [{"feature": fn, "importance": round(iv, 5), "value": round(fv, 3)}
                         for fn, iv, fv in fi]
        elif hasattr(clf, "coef_"):
            coef = clf.coef_[0]
            # Lấy scaler nếu có
            scaler = model.named_steps.get("scaler", None) if hasattr(model, "named_steps") else None
            if scaler is not None:
                Xs = scaler.transform(X)[0]
            else:
                Xs = X[0]
            contrib = coef * Xs
            fi = sorted(zip(features, contrib.tolist(), [vals.get(ft, 0) for ft in features]),
                        key=lambda x: abs(x[1]), reverse=True)[:8]
            top_feats = [{"feature": fn, "contribution": round(cv, 5), "value": round(fv, 3)}
                         for fn, cv, fv in fi]
    except Exception:
        pass

    risk = "high" if prob >= 0.7 else ("medium" if prob >= 0.4 else "low")
    return {
        "model_name": body.model_name,
        "churn_proba": round(prob, 4),
        "prediction": pred,
        "risk": risk,
        "top_features": top_feats,
        "input_summary": {"Recency": r, "Frequency": f, "Monetary": round(m, 2),
                          "Tenure": ten, "Age": body.age},
    }


# ─── 6. So sánh tất cả mô hình trên cùng 1 input (Sandbox so sánh) ───────────
@app.post("/api/predict_all")
def api_predict_all(body: SandboxInput):
    """Dự báo với tất cả 5 mô hình trên cùng một đầu vào để so sánh."""
    results = []
    for name in MODEL_NAMES:
        try:
            body_copy = body.model_copy(update={"model_name": name})
            r = api_predict(body_copy)
            results.append(r)
        except Exception as e:
            results.append({"model_name": name, "error": str(e)})
    return {"predictions": results}


# ─── 7. Dữ liệu Tổng quan, Tiền xử lý, Ngưỡng Churn, 26 Đặc trưng ────────────
def _load_web_overview() -> dict:
    p = TABLES / "web_data_overview.json"
    if not p.exists():
        raise HTTPException(404, "Chưa có web_data_overview.json.")
    return json.loads(p.read_text(encoding="utf-8"))


@app.get("/api/data-overview")
def api_data_overview():
    return _load_web_overview()


@app.get("/api/benchmark-extra")
def api_benchmark_extra():
    d = _load_web_overview()
    return {
        "calibration": d.get("calibration", {}),
        "error_analysis": d.get("error_analysis", []),
    }


@app.get("/api/shap")
def api_shap():
    imp_path = TABLES / "g6_shap_importance.csv"
    corr_path = TABLES / "g6_feature_corr.csv"
    if not imp_path.exists():
        raise HTTPException(404, "Chưa có g6_shap_importance.csv.")
    imp = pd.read_csv(imp_path).to_dict(orient="records")
    corr = pd.read_csv(corr_path).to_dict(orient="records") if corr_path.exists() else []
    dt_rules = ""
    try:
        dt_rules = _load_web_overview().get("dt_rules", "")
    except Exception:
        pass
    return {"importance": imp, "correlation": corr, "dt_rules": dt_rules}


# ─── Static files & Frontend ─────────────────────────────────────────────────
app.mount("/static", StaticFiles(directory=str(FRONTEND)), name="static")
app.mount("/figures", StaticFiles(directory=str(ROOT / "reports" / "figures")), name="figures")


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(str(FRONTEND / "index.html"))
