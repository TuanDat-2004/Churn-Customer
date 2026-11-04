"""Thí nghiệm kích thước mẫu huấn luyện (Giai đoạn 5d).

Trả lời câu hỏi: dùng toàn bộ khách để huấn luyện có tốt hơn lấy mẫu không?
Huấn luyện trên snapshot train (2019-06-22) với số khách tăng dần, siêu tham số CỐ ĐỊNH từ g5_best_params.json,
đánh giá PR-AUC trên TOÀN BỘ khách của tập test (2020-06-22). Random Forest chỉ chạy tới 300.000 khách (RAM).

Chạy:  python -m src.sample_size
Đầu ra: reports/tables/g5d_sample_size.csv, reports/figures/g5d_sample_size.png
"""
from __future__ import annotations

import json
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import average_precision_score

from src import modeling
from src.features import FEATURE_COLUMNS
from src.splits import load_split

SIZES = (10_000, 30_000, 100_000, 300_000, None)   # None = toàn bộ khách snapshot train
RF_MAX = 300_000


def main() -> None:
    params = json.loads((modeling.TABLES / "g5_best_params.json").read_text(encoding="utf-8"))
    cands = modeling.candidates()
    te = load_split("test")
    yte = te["churn"].to_numpy()
    full = load_split("train")
    rows = []
    for size in SIZES:
        tr = full if size is None else full.sample(size, random_state=0)
        for name, (make, _) in cands.items():
            if name == "Random Forest" and (size is None or size > RF_MAX):
                continue
            t0 = time.time()
            model = make(**params[name]).fit(tr[FEATURE_COLUMNS], tr["churn"])
            ap = average_precision_score(yte, model.predict_proba(te[FEATURE_COLUMNS])[:, 1])
            rows.append({"n_train": len(tr), "Model": name, "PR_AUC": round(ap, 4),
                         "seconds": round(time.time() - t0)})
            print(rows[-1], flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(modeling.TABLES / "g5d_sample_size.csv", index=False)
    pv = df.pivot(index="n_train", columns="Model", values="PR_AUC")
    print(pv.to_string())
    ax = pv.plot(marker="o", figsize=(7, 4.5), logx=True)
    ax.set(xlabel="Số khách dùng để huấn luyện (thang log)", ylabel="PR-AUC trên tập test",
           title="Kích thước mẫu huấn luyện và PR-AUC")
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(modeling.FIGURES / "g5d_sample_size.png", dpi=150)


if __name__ == "__main__":
    main()

