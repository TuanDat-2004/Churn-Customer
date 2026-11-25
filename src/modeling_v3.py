"""So sánh 5 mô hình học máy (Giai đoạn 5 - Báo cáo tốt nghiệp).

Thuật toán so sánh:
  1. Logistic Regression  (hồi quy logistic - tuyến tính)
  2. Decision Tree        (cây quyết định đơn lẻ)
  3. Random Forest        (rừng ngẫu nhiên - trí tuệ tập thể)
  4. XGBoost              (gradient boosting - học tăng cường)
  5. KNN                  (k láng giềng gần nhất - khoảng cách)

Thước đo đánh giá:
  Accuracy, Precision, Recall, F1-score, ROC-AUC, Confusion Matrix

Chạy:  python -m src.modeling_v3
Đầu ra:
  reports/tables/comparison_metrics.csv       -- bảng tổng hợp 5 mô hình
  reports/tables/comparison_confusion.csv     -- confusion matrix từng mô hình
  reports/tables/comparison_best_params.json  -- siêu tham số tốt nhất
  reports/figures/comparison_roc.png          -- ROC curves gộp 5 mô hình
  reports/figures/comparison_confusion_*.png  -- confusion matrix từng mô hình
  reports/figures/comparison_metrics_bar.png  -- biểu đồ cột so sánh chỉ số
  models/best_*.joblib                        -- từng mô hình tốt nhất đã lưu
  models/best_model.joblib                    -- mô hình tốt nhất tổng thể (theo F1)
  models/best_features.json                   -- danh sách đặc trưng mô hình dùng
"""
from __future__ import annotations

import json
import warnings

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from src import data_prep
from src.features import FEATURE_COLUMNS
from src.splits import load_split

ROOT = data_prep.PROCESSED_DIR.parents[1]
TABLES = ROOT / "reports" / "tables"
FIGURES = ROOT / "reports" / "figures"
MODELS = ROOT / "models"
SEED = 42

# ── Cỡ mẫu huấn luyện / val (phù hợp RAM 8GB)
N_TRAIN = 100_000
N_VAL = 50_000
# KNN tốn bộ nhớ nhất → dùng mẫu nhỏ hơn
N_TRAIN_KNN = 50_000

# Ngưỡng quyết định mặc định 0.5; lưu xác suất để vẽ ROC
THRESHOLD = 0.5


# ═══════════════════════════════════════════════ HELPERS ════════════════════

def _safe_round(v, d=4):
    return round(float(v), d)


def evaluate_full(name: str, y_true: np.ndarray, y_prob: np.ndarray) -> dict:
    """Tính đầy đủ 6 chỉ số từ nhãn thật và xác suất dự báo."""
    y_pred = (y_prob >= THRESHOLD).astype(int)
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()
    return {
        "Model": name,
        "Accuracy":  _safe_round(accuracy_score(y_true, y_pred)),
        "Precision": _safe_round(precision_score(y_true, y_pred, zero_division=0)),
        "Recall":    _safe_round(recall_score(y_true, y_pred, zero_division=0)),
        "F1":        _safe_round(f1_score(y_true, y_pred, zero_division=0)),
        "ROC_AUC":   _safe_round(roc_auc_score(y_true, y_prob)),
        "TP": int(tp), "TN": int(tn), "FP": int(fp), "FN": int(fn),
        "n_test": len(y_true),
        "base_rate": _safe_round(y_true.mean()),
    }


def rfm_rule_score(df: pd.DataFrame) -> np.ndarray:
    """Điểm churn theo luật RFM: Recency cao, Frequency/Monetary thấp → rủi ro cao."""
    r = df["Recency"].rank(pct=True)
    f = 1 - df["Frequency"].rank(pct=True)
    m = 1 - df["Monetary"].rank(pct=True)
    return ((r + f + m) / 3).to_numpy()


# ═══════════════════════════════════════════════ MÔ HÌNH ════════════════════

def define_models() -> dict:
    """Trả về {tên: (factory, grid)} cho từng mô hình."""
    return {
        "Logistic Regression": (
            lambda C=1, class_weight=None: Pipeline([
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=1000, random_state=SEED,
                                           C=C, class_weight=class_weight)),
            ]),
            {"C": [0.01, 0.1, 1, 10], "class_weight": [None, "balanced"]},
        ),
        "Decision Tree": (
            lambda max_depth=5, min_samples_leaf=20: DecisionTreeClassifier(
                random_state=SEED, max_depth=max_depth, min_samples_leaf=min_samples_leaf
            ),
            {"max_depth": [3, 5, 10, None], "min_samples_leaf": [10, 50, 100]},
        ),
        "Random Forest": (
            lambda max_depth=None, min_samples_leaf=10: RandomForestClassifier(
                n_estimators=200, random_state=SEED, n_jobs=-1,
                max_depth=max_depth, min_samples_leaf=min_samples_leaf
            ),
            {"max_depth": [4, 8, None], "min_samples_leaf": [10, 30]},
        ),
        "XGBoost": (
            lambda max_depth=3, learning_rate=0.1, subsample=1.0: XGBClassifier(
                n_estimators=200, eval_metric="logloss",
                random_state=SEED, n_jobs=-1, verbosity=0,
                max_depth=max_depth, learning_rate=learning_rate, subsample=subsample
            ),
            {"max_depth": [3, 5], "learning_rate": [0.05, 0.1], "subsample": [0.8, 1.0]},
        ),
        "KNN": (
            lambda n_neighbors=15, weights="uniform": Pipeline([
                ("scaler", StandardScaler()),
                ("clf", KNeighborsClassifier(n_jobs=-1,
                                              n_neighbors=n_neighbors, weights=weights)),
            ]),
            {"n_neighbors": [5, 15, 31], "weights": ["uniform", "distance"]},
        ),
    }


def grid_search_val(factory, grid: dict, Xtr, ytr, Xva, yva) -> tuple[dict, float]:
    """Lưới tìm kiếm đơn giản trên val; trả về (best_params, best_f1_val)."""
    import itertools
    keys = list(grid)
    best_params, best_f1 = {}, -1.0
    for vals in itertools.product(*grid.values()):
        p = dict(zip(keys, vals))
        try:
            m = factory(**p).fit(Xtr, ytr)
            yp = m.predict(Xva)
            f1 = f1_score(yva, yp, zero_division=0)
            if f1 > best_f1:
                best_f1 = f1
                best_params = p
        except Exception:
            pass
    return best_params, best_f1


# ═══════════════════════════════════════════════ BIỂU ĐỒ ═══════════════════

COLORS = {
    "Luật RFM": "#888888",
    "Logistic Regression": "#1f77b4",
    "Decision Tree": "#ff7f0e",
    "Random Forest": "#2ca02c",
    "XGBoost": "#d62728",
    "KNN": "#9467bd",
}


def plot_roc_curves(roc_data: dict, y_true: np.ndarray) -> None:
    """Vẽ ROC Curve gộp cho tất cả mô hình."""
    fig, ax = plt.subplots(figsize=(8, 6))
    for name, y_prob in roc_data.items():
        fpr, tpr, _ = roc_curve(y_true, y_prob)
        auc = roc_auc_score(y_true, y_prob)
        ax.plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})", color=COLORS.get(name, None), linewidth=1.8)
    ax.plot([0, 1], [0, 1], "k--", linewidth=1, label="Random (AUC=0.5)")
    ax.set(xlabel="False Positive Rate", ylabel="True Positive Rate",
           title="So sánh đường cong ROC – 5 mô hình học máy")
    ax.legend(fontsize=9, loc="lower right")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGURES / "comparison_roc.png", dpi=150)
    plt.close(fig)
    print("  → Đã lưu: comparison_roc.png")


def plot_confusion_matrix(name: str, y_true: np.ndarray, y_prob: np.ndarray) -> None:
    """Vẽ confusion matrix dạng heatmap cho một mô hình."""
    y_pred = (y_prob >= THRESHOLD).astype(int)
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
    ax.set_xticklabels(["Dự báo: Active (0)", "Dự báo: Churn (1)"], fontsize=9)
    ax.set_yticklabels(["Thực tế: Active (0)", "Thực tế: Churn (1)"], fontsize=9)
    ax.set_xlabel("Nhãn Dự báo"); ax.set_ylabel("Nhãn Thực tế")
    ax.set_title(f"Ma trận nhầm lẫn – {name}", fontsize=11)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center",
                    fontsize=14, color="white" if cm[i, j] > cm.max() * 0.5 else "black")
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fname = f"comparison_confusion_{name.lower().replace(' ', '_')}.png"
    fig.savefig(FIGURES / fname, dpi=150)
    plt.close(fig)
    print(f"  → Đã lưu: {fname}")


def plot_metrics_bar(df: pd.DataFrame) -> None:
    """Biểu đồ cột so sánh 5 chỉ số chính (Accuracy, Precision, Recall, F1, ROC-AUC)."""
    metrics = ["Accuracy", "Precision", "Recall", "F1", "ROC_AUC"]
    models  = df["Model"].tolist()
    x = np.arange(len(metrics))
    width = 0.13
    fig, ax = plt.subplots(figsize=(12, 6))
    for i, model in enumerate(models):
        vals = [df.loc[df["Model"] == model, m].values[0] for m in metrics]
        bars = ax.bar(x + i * width, vals, width, label=model,
                      color=COLORS.get(model, None), alpha=0.85)
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.004,
                    f"{val:.3f}", ha="center", va="bottom", fontsize=6.5)
    ax.set_xticks(x + width * (len(models) - 1) / 2)
    ax.set_xticklabels(["Accuracy", "Precision", "Recall", "F1-score", "ROC-AUC"], fontsize=11)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Giá trị chỉ số")
    ax.set_title("So sánh các chỉ số đánh giá giữa 5 mô hình học máy")
    ax.legend(fontsize=9, loc="lower right")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGURES / "comparison_metrics_bar.png", dpi=150)
    plt.close(fig)
    print("  → Đã lưu: comparison_metrics_bar.png")


# ═══════════════════════════════════════════════ MAIN ══════════════════════

def main() -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    MODELS.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("SO SÁNH 5 MÔ HÌNH HỌC MÁY – BÁO CÁO TỐT NGHIỆP")
    print("=" * 60)

    # ─── Nạp dữ liệu ───────────────────────────────────────────────────────
    print("\n[1/4] Nạp dữ liệu train / val / test …")
    tr_full = load_split("train", n=N_TRAIN, seed=SEED)
    va_full = load_split("val",   n=N_VAL,   seed=SEED)
    te      = load_split("test")          # toàn bộ 1.286.752 khách

    Xtr, ytr = tr_full[FEATURE_COLUMNS].to_numpy(), tr_full["churn"].to_numpy()
    Xva, yva = va_full[FEATURE_COLUMNS].to_numpy(), va_full["churn"].to_numpy()
    Xte, yte = te[FEATURE_COLUMNS].to_numpy(),      te["churn"].to_numpy()

    # Mẫu nhỏ hơn cho KNN
    rng = np.random.default_rng(SEED)
    idx_knn = rng.choice(len(Xtr), size=min(N_TRAIN_KNN, len(Xtr)), replace=False)
    idx_knn_v = rng.choice(len(Xva), size=min(N_TRAIN_KNN // 2, len(Xva)), replace=False)

    print(f"  Train: {len(Xtr):,} | Val: {len(Xva):,} | Test: {len(Xte):,} | Churn rate test: {yte.mean():.1%}")

    # ─── Baseline RFM ──────────────────────────────────────────────────────
    print("\n[2/4] Tính điểm baseline Luật RFM …")
    rfm_prob = rfm_rule_score(te)
    roc_data: dict[str, np.ndarray] = {"Luật RFM": rfm_prob}
    rows: list[dict] = [evaluate_full("Luật RFM", yte, rfm_prob)]
    plot_confusion_matrix("Luật RFM", yte, rfm_prob)

    # ─── 5 mô hình ─────────────────────────────────────────────────────────
    print("\n[3/4] Huấn luyện & tối ưu tham số từng mô hình …")
    models_def = define_models()
    best_params_all: dict = {}
    trained_models: dict = {}

    for name, (factory, grid) in models_def.items():
        print(f"\n  ── {name} ──")
        is_knn = (name == "KNN")
        Xtr_m = Xtr[idx_knn] if is_knn else Xtr
        ytr_m = ytr[idx_knn] if is_knn else ytr
        Xva_m = Xva[idx_knn_v] if is_knn else Xva
        yva_m = yva[idx_knn_v] if is_knn else yva

        best_p, best_f1_val = grid_search_val(factory, grid, Xtr_m, ytr_m, Xva_m, yva_m)
        best_params_all[name] = {
            k: (v if isinstance(v, (int, float, str, type(None))) else str(v))
            for k, v in best_p.items()
        }
        print(f"    Tham số tốt nhất: {best_p}  (val F1={best_f1_val:.4f})")

        # Refit trên toàn bộ mẫu train
        model = factory(**best_p).fit(Xtr_m, ytr_m)
        trained_models[name] = model

        y_prob = model.predict_proba(Xte)[:, 1]
        roc_data[name] = y_prob
        rows.append(evaluate_full(name, yte, y_prob))

        fname_model = f"best_{name.lower().replace(' ', '_')}.joblib"
        joblib.dump(model, MODELS / fname_model)
        print(f"    → Đã lưu: models/{fname_model}")

        plot_confusion_matrix(name, yte, y_prob)

    # ─── Tổng hợp kết quả ──────────────────────────────────────────────────
    print("\n[4/4] Tổng hợp kết quả & vẽ biểu đồ …")
    df = pd.DataFrame(rows)
    df_metrics = df[["Model", "Accuracy", "Precision", "Recall", "F1", "ROC_AUC",
                      "TP", "TN", "FP", "FN", "n_test", "base_rate"]]
    df_metrics.to_csv(TABLES / "comparison_metrics.csv", index=False, encoding="utf-8-sig")

    df_cm = df[["Model", "TP", "TN", "FP", "FN"]].copy()
    df_cm.to_csv(TABLES / "comparison_confusion.csv", index=False, encoding="utf-8-sig")

    (TABLES / "comparison_best_params.json").write_text(
        json.dumps(best_params_all, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (MODELS / "best_features.json").write_text(
        json.dumps(FEATURE_COLUMNS, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # Chọn mô hình tốt nhất theo F1 (bỏ qua Luật RFM)
    df_ml = df_metrics[df_metrics["Model"] != "Luật RFM"].copy()
    best_name = df_ml.loc[df_ml["F1"].idxmax(), "Model"]
    joblib.dump(trained_models[best_name], MODELS / "best_model.joblib")
    print(f"\n  Mô hình tốt nhất (F1): {best_name}")
    print(f"  → Đã lưu: models/best_model.joblib")

    # Vẽ biểu đồ
    plot_roc_curves(roc_data, yte)
    plot_metrics_bar(df_ml)

    # In bảng tổng hợp
    print("\n" + "=" * 60)
    print("BẢNG TỔNG HỢP KẾT QUẢ TRÊN TẬP TEST")
    print("=" * 60)
    display_cols = ["Model", "Accuracy", "Precision", "Recall", "F1", "ROC_AUC"]
    print(df_metrics[display_cols].to_string(index=False))
    print("=" * 60)
    print(f"\n✅ Hoàn tất! Các file đã lưu tại:")
    print(f"   reports/tables/comparison_metrics.csv")
    print(f"   reports/tables/comparison_confusion.csv")
    print(f"   reports/figures/comparison_roc.png")
    print(f"   reports/figures/comparison_metrics_bar.png")
    print(f"   reports/figures/comparison_confusion_*.png")


if __name__ == "__main__":
    main()
