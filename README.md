# Customer Churn Prediction (H&M Personalized Fashion Recommendations 2018–2020)

Nghiên cứu và so sánh hiệu quả 5 thuật toán học máy trong bài toán dự báo hành vi rời bỏ của khách hàng thương mại điện tử trên bộ dữ liệu **H&M (2018–2020)** với **31.788.324 giao dịch** và **1.362.281 khách hàng có giao dịch**.

- **Định nghĩa churn**: Khách hàng không có giao dịch mua nào trong **90 ngày** sau ngày chốt (`snapshot date`). Ngưỡng 90 ngày bao phủ **84,8%** khoảng cách giữa các lần mua lặp lại (trung vị chu kỳ mua = 22 ngày).
- **5 mô hình so sánh**: `Logistic Regression`, `Decision Tree`, `Random Forest`, `XGBoost`, `KNN` (kèm baseline nghiệp vụ `Luật RFM`).
- **Bộ thước đo đánh giá**: **Accuracy, Precision, Recall, F1-score, ROC-AUC, Ma trận nhầm lẫn (Confusion Matrix)** trên toàn bộ tập Test (**1.286.752 khách hàng**), kèm Calibration Curve & Error Analysis.
- **Giải thích mô hình (XAI)**: **SHAP** (`LinearExplainer` & `TreeExplainer` cho Logistic Regression, Decision Tree, Random Forest, XGBoost).
- **Website ML Playground**: Giao diện tối giản (FastAPI + HTML/Chart.js) cho phép so sánh 5 mô hình, huấn luyện trực tiếp với tham số tùy chỉnh và thử nghiệm dự báo.

## Cấu trúc dự án

```
churn-prediction/
├── data/
│   ├── raw/                  # transactions_train.csv, customers.csv, articles.csv (H&M)
│   └── processed/            # hm_transactions.parquet, hm_orders.parquet, features_YYYYMMDD.parquet
├── notebooks/                # 6 notebooks hoàn chỉnh, có sẵn kết quả & biểu đồ
│   ├── 01_eda.ipynb          # Khám phá dữ liệu & chứng minh ngưỡng churn 90 ngày
│   ├── 02_labeling.ipynb     # Gán nhãn theo ngày chốt & phân tích độ nhạy
│   ├── 03_features.ipynb     # Kỹ thuật 26 đặc trưng hành vi & nhân khẩu học
│   ├── 04_split.ipynb        # Chia tập theo thời gian (Train / Val / Test) & KS-test
│   ├── 05_modeling.ipynb     # Huấn luyện, so sánh 5 mô hình, Calibration & Error Analysis
│   └── 06_shap.ipynb         # Giải thích mô hình bằng SHAP & luật cây Decision Tree
├── src/                      # Mã nguồn xử lý dữ liệu & huấn luyện mô hình
│   ├── hm_convert.py         # Chuyển CSV H&M sang Parquet
│   ├── build_snapshots.py    # Tạo 16 snapshot đặc trưng + nhãn theo tháng
│   ├── data_prep.py          # Đọc dữ liệu và gán nhãn churn
│   ├── features.py           # Tính 26 đặc trưng chống rò rỉ dữ liệu
│   ├── splits.py             # Chia tập theo thời gian
│   ├── viz.py                # Hàm vẽ biểu đồ & hiển thị bảng chuẩn
│   ├── modeling_v3.py        # Huấn luyện & đánh giá 5 mô hình (6 thước đo)
│   ├── explain.py            # Tính giá trị SHAP cho các mô hình
│   └── build_notebooks.py    # Tự động sinh và thực thi 6 Jupyter Notebooks
├── models/                   # 5 mô hình đã huấn luyện (best_*.joblib) + best_features.json
├── reports/
│   ├── figures/              # Biểu đồ EDA, ROC, Confusion Matrix, Calibration, SHAP (.png)
│   └── tables/               # Bảng số liệu thực nghiệm (.csv, .json) & cache cho web
├── backend/
│   └── main.py               # FastAPI server (API so sánh, huấn luyện trực tiếp, dự báo)
├── frontend/
│   └── index.html            # Giao diện ML Playground (Linear-inspired dark UI)
├── requirements.txt
└── README.md
```

## Hướng dẫn chạy lại toàn bộ dự án

```bash
# 1. Chuyển dữ liệu gốc CSV sang Parquet & tạo các snapshot
.\venv\Scripts\python.exe -m src.hm_convert
.\venv\Scripts\python.exe -m src.build_snapshots

# 2. Huấn luyện & đánh giá 5 mô hình + giải thích SHAP
.\venv\Scripts\python.exe -m src.modeling_v3
.\venv\Scripts\python.exe -m src.explain

# 3. Tạo và thực thi toàn bộ 6 Jupyter Notebooks (01 -> 06)
.\venv\Scripts\python.exe -m src.build_notebooks

# 4. Khởi chạy Website ML Playground (http://127.0.0.1:8000)
.\venv\Scripts\python.exe -m uvicorn backend.main:app --reload
```
