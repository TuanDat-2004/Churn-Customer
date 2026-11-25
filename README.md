# Customer Churn Prediction (H&M Personalized Fashion Recommendations 2018–2020)

Nghiên cứu và so sánh hiệu quả các thuật toán học máy trong việc dự báo hành vi rời bỏ của khách hàng thương mại điện tử trên bộ dữ liệu **H&M Personalized Fashion Recommendations (2018–2020)** với **31.788.324 giao dịch** và **1.362.281 khách hàng có giao dịch**.

> **Lưu ý về phiên bản cũ (Online Retail II 2009–2011)**: Toàn bộ mã nguồn, kết quả và tài liệu đóng gói của bộ dữ liệu cũ vẫn được bảo toàn nguyên vẹn tại git tag `online-retail-final`, thư mục `data/archive_online_retail/`, và file báo cáo đóng gói `DONG_GOI_PROJECT_ONLINE_RETAIL.docx`.

- **Định nghĩa churn**: Khách hàng không có giao dịch mua nào trong **90 ngày** sau ngày chốt (`snapshot date`). Ngưỡng 90 ngày bao phủ **84,8%** khoảng cách giữa các lần mua lặp lại (trung vị chu kỳ mua = 22 ngày).
- **Mô hình so sánh**: **5 thuật toán học máy** (`Logistic Regression`, `Decision Tree`, `Random Forest`, `XGBoost`, `KNN`) + Soft-Voting Ensemble (baseline: Dummy Classifier, luật RFM).
- **Đánh giá**: Chia tập theo thời gian tách biệt 6 tháng (> cửa sổ nhãn 90 ngày); đánh giá trên toàn bộ tập Test (**1.286.752 khách hàng**) bằng **Accuracy, Precision, Recall, F1-score, ROC-AUC, Ma trận nhầm lẫn**, cùng PR-AUC, kiểm định độ vững Rolling-Origin và giải thích mô hình bằng **SHAP**.
- **Website ML Playground**: Giao diện trực quan hóa so sánh 5 mô hình, xem ma trận nhầm lẫn, đường cong ROC và thử nghiệm dự báo trực tiếp (`backend/main.py`, `frontend/index.html`).

## Tiến độ các giai đoạn khoa học dữ liệu (Giai đoạn 0–7)

| Giai đoạn | Nội dung | Kết quả chính (H&M 2018–2020) | Trạng thái |
|---|---|---|---|
| 0 | Môi trường (`venv`, `requirements.txt`, Git) | Chuyển đổi CSV (3,5 GB) sang Parquet tối ưu RAM (`src/hm_convert.py`) | ✅ Hoàn thành |
| 1 | Khám phá dữ liệu (`notebooks/01_eda.ipynb`, `src/viz.py`) | 31,79M dòng -> 9,08M đơn hàng theo ngày của 1,36M khách; 84,8% khoảng cách mua lại <= 90 ngày | ✅ Hoàn thành |
| 2 | Làm sạch & gán nhãn (`notebooks/02_labeling.ipynb`, `src/data_prep.py`) | Tạo 16 snapshot hàng tháng (`src/build_snapshots.py`); tại `2020-06-22` có 1.286.752 khách (64,7% churn) | ✅ Hoàn thành |
| 3 | Kỹ thuật đặc trưng (`notebooks/03_features.ipynb`, `src/features.py`) | 26 đặc trưng hành vi RFM, xu hướng ngắn hạn, đa dạng sản phẩm, kênh mua (`OnlineRatio`) và nhân khẩu học (`Age`, `ClubStatus`) | ✅ Hoàn thành |
| 4 | Chia tập theo thời gian (`notebooks/04_split.ipynb`, `src/splits.py`) | Train `2019-06-22` (897.645 KH), Val `2019-12-22` (1.109.074 KH), Test `2020-06-22` (1.286.752 KH); KS-test xác nhận drift tự nhiên | ✅ Hoàn thành |
| 5 | Huấn luyện & so sánh mô hình (`notebooks/05_modeling.ipynb`, `src/modeling.py`, `src/modeling_v2.py`) | Gộp 13 mốc lịch sử giúp XGBoost & Ensemble đạt **PR-AUC = 0.8958** (`CI95: [0.8955, 0.8966]`), vượt trội có ý nghĩa thống kê so với luật RFM (`0.8869`) | ✅ Hoàn thành |
| 6 | Kiểm định độ vững (`src/robustness.py`) & chọn mô hình cuối (`src/final_model.py`) | Cả 3 mô hình ML & Ensemble thắng luật RFM trên **4/4** mốc kiểm định trượt; chọn bộ đặc trưng tối ưu **F22** (22 đặc trưng, giữ `Age` & `ClubStatus` tăng +0.5% PR-AUC) | ✅ Hoàn thành |
| 7 | Giải thích bằng SHAP (`notebooks/06_shap.ipynb`, `src/explain.py`) | Top đặc trưng quan trọng nhất: `Frequency` (0.383), `Recency` (0.352), `Tenure` (0.239), `IsOneTimeBuyer` (0.129), `ProductDiversity` (0.125), `Frequency_90d` (0.120) | ✅ Hoàn thành |

## Cấu trúc dự án

```
churn-prediction/
├── data/
│   ├── raw/                     # transactions_train.csv, customers.csv, articles.csv (H&M)
│   ├── processed/               # hm_transactions.parquet, hm_orders.parquet, features_YYYYMMDD.parquet
│   └── archive_online_retail/   # Lưu trữ dữ liệu đã xử lý của bộ Online Retail II cũ
├── notebooks/                   # 01_eda, 02_labeling, 03_features, 04_split, 05_modeling, 06_shap (.ipynb)
├── src/
│   ├── hm_convert.py            # Chuyển đổi CSV H&M sang Parquet tối ưu tốc độ & bộ nhớ
│   ├── build_snapshots.py       # Tiền tính toán 16 snapshot đặc trưng + nhãn toàn bộ khách hàng
│   ├── data_prep.py             # Đọc giao dịch H&M và gán nhãn churn theo ngày chốt
│   ├── features.py              # Xây dựng 26 đặc trưng hành vi & nhân khẩu học chống rò rỉ
│   ├── splits.py                # Chia tập theo thời gian & kiểm định KS-test
│   ├── modeling.py              # Giai đoạn 5 (huấn luyện 1 mốc snapshot)
│   ├── modeling_v2.py           # Giai đoạn 5b (gộp 13 mốc snapshot + Ensemble + Bootstrap CI)
│   ├── robustness.py            # Giai đoạn 5c (Ablation V0..V3 + Rolling-Origin Evaluation)
│   ├── sample_size.py           # Giai đoạn 5d (Đường cong học theo cỡ mẫu 10k -> 897k)
│   ├── final_model.py           # Giai đoạn 6b (Lựa chọn tập đặc trưng F26/F24/F22/F20 & lưu final model)
│   ├── explain.py               # Giai đoạn 7 (Giải thích mô hình bằng SHAP trên toàn bộ 3 họ ML)
│   └── build_notebooks.py       # Tự động sinh và thực thi toàn bộ 6 Jupyter Notebooks
├── models/                      # Lưu trữ các mô hình đã huấn luyện (.joblib) và danh sách đặc trưng
├── reports/
│   ├── figures/                 # Toàn bộ biểu đồ EDA, PR Curves, Ablation, Rolling-Origin, SHAP (.png)
│   └── tables/                  # Các bảng số liệu thực nghiệm (.csv, .json)
├── DONG_GOI_PROJECT_ONLINE_RETAIL.docx # Tài liệu đóng gói đầy đủ phiên bản Online Retail II cũ
└── README.md
```

## Hướng dẫn tái lập kết quả (Reproducibility)

```bash
# 1. Chuyển đổi dữ liệu gốc H&M từ CSV sang Parquet (chỉ cần chạy 1 lần)
.\venv\Scripts\python.exe -m src.hm_convert

# 2. Tạo 16 snapshot đặc trưng + nhãn theo tháng (2019-03-22 đến 2020-06-22)
.\venv\Scripts\python.exe -m src.build_snapshots

# 3. Chạy pipeline huấn luyện, kiểm định độ vững và giải thích SHAP
.\venv\Scripts\python.exe -m src.modeling
.\venv\Scripts\python.exe -m src.modeling_v2
.\venv\Scripts\python.exe -m src.modeling_v3
.\venv\Scripts\python.exe -m src.sample_size
.\venv\Scripts\python.exe -m src.robustness
.\venv\Scripts\python.exe -m src.final_model
.\venv\Scripts\python.exe -m src.explain

# 4. Tạo lại và thực thi toàn bộ 6 Jupyter Notebooks (01 -> 06)
.\venv\Scripts\python.exe -m src.build_notebooks

# 5. Khởi chạy Website ML Playground (http://127.0.0.1:8000)
.\venv\Scripts\python.exe -m uvicorn backend.main:app --reload
```
