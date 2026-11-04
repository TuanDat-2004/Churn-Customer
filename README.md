# Customer Churn Prediction

Nghiên cứu và so sánh hiệu quả các thuật toán học máy trong việc dự báo hành vi rời bỏ của khách hàng thương mại điện tử (dataset Online Retail II, 2009–2011).

- **Định nghĩa churn**: khách hàng không có giao dịch mua nào trong **90 ngày** sau ngày chốt (snapshot date).
- **Mô hình so sánh**: Logistic Regression, Random Forest, XGBoost (baseline: Dummy Classifier, luật RFM).
- **Đánh giá**: chia tập theo thời gian; PR-AUC, Recall@Top-K, Lift@K; giải thích bằng SHAP.

## Tiến độ (Chi tiết tại [TIEN_TRINH_DU_AN.md](TIEN_TRINH_DU_AN.md))

| Giai đoạn | Nội dung | Trạng thái |
|---|---|---|
| 0 | Môi trường (`venv`, `requirements.txt`, Git) | ✅ Hoàn thành |
| 1 | EDA (`notebooks/01_eda.ipynb`, `src/viz.py`) | ✅ Hoàn thành |
| 2 | Làm sạch & gán nhãn (`notebooks/02_labeling.ipynb`, `src/data_prep.py`) | ✅ Hoàn thành (ghép cặp mua–hủy; 5.245 khách) |
| 3 | Đặc trưng (`notebooks/03_features.ipynb`, `src/features.py`) | ✅ Hoàn thành (21 đặc trưng gốc, kiểm tra chống rò rỉ) |
| 4 | Chia tập theo thời gian (`notebooks/04_split.ipynb`, `src/splits.py`): train `2010-09-09`, val `2011-03-09`, test `2011-09-09` | ✅ Hoàn thành |
| 5 | Huấn luyện & so sánh mô hình (`notebooks/05_modeling.ipynb`, `src/modeling.py`, `src/modeling_v2.py`) | ✅ Hoàn thành |
| 6 | Kiểm định độ vững (`src/robustness.py`) & chọn mô hình cuối (`src/final_model.py`, 18 đặc trưng) | 🟡 Hoàn thành 90% *(còn bổ sung Calibration & Error Analysis)* |
| 7 | Giải thích bằng SHAP (`notebooks/06_shap.ipynb`, `src/explain.py`, chạy trên mô hình cuối) | ✅ Hoàn thành |
| 8 | Backend (`FastAPI` + `PostgreSQL`, phân quyền 2 vai trò Admin & Manager/Sales, chấm điểm theo lô) | 🔄 Đang nâng cấp từ bản đọc CSV tạm thời |
| 9 | Frontend (`React` + `Tailwind CSS` + `Recharts`, giao diện 2 vai trò, Top-K & SHAP) | ⬜ Chuẩn bị nâng cấp |
| 10 | Đóng gói `Docker` & Triển khai (`Render`/`Vercel`) | ⬜ Chưa bắt đầu |
| 11–12 | Viết báo cáo tốt nghiệp & Chuẩn bị bảo vệ | ⬜ Chưa bắt đầu |

## Cấu trúc dự án

```
churn-prediction/
├── data/
│   ├── raw/          # online_retail_II.xlsx (không đưa lên Git)
│   └── processed/    # customer_labels.csv, transactions_before_snapshot.csv, cancelled_invoices.csv, features.csv
├── notebooks/        # 01_eda, 02_labeling, 03_features, ...
├── src/
│   └── data_prep.py  # làm sạch dữ liệu + gán nhãn churn theo snapshot (dùng chung cho mọi notebook)
├── models/           # Các mô hình đã huấn luyện
├── backend/          # API backend (FastAPI)
├── frontend/         # Giao diện người dùng
├── reports/
│   ├── figures/      # Biểu đồ (tên file ASCII, không dấu)
│   └── tables/       # Bảng thống kê (g2_cleaning_report.csv, g2_labeling_summary.csv, ...)
├── requirements.txt
├── README.md
└── .gitignore
```

## Hướng dẫn cài đặt

```bash
# Tạo môi trường ảo
python -m venv venv

# Kích hoạt môi trường ảo (Windows)
.\venv\Scripts\activate

# Cài đặt các thư viện phụ thuộc
pip install -r requirements.txt
```

## Tái lập kết quả Giai đoạn 1–2

1. Đặt `online_retail_II.xlsx` vào `data/raw/`.
2. Chạy lần lượt `notebooks/01_eda.ipynb` và `notebooks/02_labeling.ipynb` (lần đầu đọc Excel mất vài phút, sau đó dùng cache `data/raw/_raw_cache.pkl`).

## Dashboard (FastAPI + web)

```bash
.\venv\Scripts\python -m uvicorn backend.main:app --reload
```

Mở http://127.0.0.1:8000. Gồm 3 trang: **Analytics Dashboard**, **Customer Risk Monitor**, **Prediction Sandbox**.

- **Tự cập nhật:** backend theo dõi các file trong `data/processed/`, `reports/tables/` và `models/churn_model.joblib`. Khi notebook ghi lại file, dashboard tự nạp lại trong khoảng 3 giây (không cần F5).
- **Mô hình:** khi chưa có `models/churn_model.joblib`, dashboard dùng một Logistic Regression **tạm thời** (huấn luyện trên toàn bộ `features.csv`, chưa chia tập theo thời gian). Không dùng số liệu của mô hình tạm này trong báo cáo. Sau Giai đoạn 5, lưu pipeline sklearn (có `predict_proba` trên các cột đặc trưng) vào `models/churn_model.joblib` để dashboard tự chuyển sang.
- Biểu đồ dùng Chart.js qua CDN nên máy cần có Internet.
