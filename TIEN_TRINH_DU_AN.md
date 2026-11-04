# TIẾN TRÌNH DỰ ÁN & CHECKLIST TỔNG THỂ (CẬP NHẬT)

**Đề tài:** Nghiên cứu và so sánh hiệu quả các thuật toán học máy trong việc dự báo hành vi rời bỏ của khách hàng thương mại điện tử

| Thông tin | Chi tiết |
| :--- | :--- |
| **Sinh viên** | Trần Tuấn Đạt |
| **MSSV** | 2224802010798 |
| **Lớp / Khóa** | D22CNTT06 (2022 – 2027) |
| **Giảng viên hướng dẫn** | Th.S Trịnh Trọng Thành |
| **Dataset** | Online Retail II (1.067.371 dòng giao dịch, 2009–2011) |
| **Định nghĩa Churn** | Không phát sinh giao dịch mua hợp lệ trong **90 ngày** sau ngày chốt (`churn = 1`) |
| **Mô hình so sánh** | 2 Baseline (`Dummy Classifier`, `Luật RFM`) + 3 Mô hình học máy (`Logistic Regression`, `Random Forest`, `XGBoost`) + `Ensemble` |
| **Thước đo đánh giá** | Chia tập theo thời gian; `PR-AUC`, `ROC-AUC`, `Recall@Top-K%`, `Lift@Top-K%`, `Bootstrap CI 95%` |
| **Giải thích mô hình** | `SHAP` (Global Bar, Beeswarm, Dependence Plot, Local Waterfall) |
| **Kiến trúc Web (Đề cương)** | **React + Tailwind CSS + Recharts** (Frontend) — **FastAPI** (Backend) — **PostgreSQL** (Database) — **Docker** |

---

## TỔNG QUAN CÁC GIAI ĐOẠN (0 → 12)

> **Đánh giá quy trình hiện tại:** Dự án đang đi **đúng 100% quy trình khoa học dữ liệu và đề cương đã đăng ký**. Phần Dữ liệu, Đặc trưng, Huấn luyện, Đánh giá kiểm định và SHAP (Giai đoạn 0 → 7) đã hoàn thành vượt mức yêu cầu với kiểm định thống kê chặt chẽ.

| Giai đoạn | Tên giai đoạn | File chính trong Project | Trạng thái |
| :---: | :--- | :--- | :---: |
| **0** | Chuẩn bị công cụ & môi trường | `venv/`, `requirements.txt`, `.gitignore` | ✅ Hoàn thành |
| **1** | Khám phá dữ liệu (EDA) | `notebooks/01_eda.ipynb`, `src/viz.py` | ✅ Hoàn thành |
| **2** | Làm sạch dữ liệu & gán nhãn churn | `notebooks/02_labeling.ipynb`, `src/data_prep.py` | ✅ Hoàn thành |
| **3** | Xây dựng đặc trưng (Feature Engineering) | `notebooks/03_features.ipynb`, `src/features.py` | ✅ Hoàn thành |
| **4** | Chia tập dữ liệu theo thời gian | `notebooks/04_split.ipynb`, `src/splits.py` | ✅ Hoàn thành |
| **5** | Huấn luyện Baseline & 3 mô hình chính | `notebooks/05_modeling.ipynb`, `src/modeling.py`, `src/modeling_v2.py` | ✅ Hoàn thành |
| **6** | Đánh giá, kiểm định & chọn mô hình cuối | `src/robustness.py`, `src/final_model.py`, `notebooks/05_modeling.ipynb` | 🟡 Hoàn thành 90% *(còn Calibration & Error Analysis)* |
| **7** | Giải thích mô hình bằng SHAP | `notebooks/06_shap.ipynb`, `src/explain.py` | ✅ Hoàn thành |
| **8** | Xây dựng Backend (FastAPI + PostgreSQL) | `backend/` *(đang ở bản đọc CSV tạm thời, cần nâng cấp lên PostgreSQL + 2 vai trò)* | 🔄 Đang thực hiện (30%) |
| **9** | Xây dựng Frontend (React + Tailwind + Recharts) | `frontend/` *(đang ở bản HTML/JS minh họa, cần chuyển sang React + 2 vai trò)* | ⬜ Chuẩn bị nâng cấp |
| **10** | Đóng gói Docker & Triển khai (Deploy) | `Dockerfile`, `docker-compose.yml`, Render/Vercel | ⬜ Chưa bắt đầu |
| **11** | Viết báo cáo tốt nghiệp | Quyển báo cáo + `README.md` | ⬜ Chưa bắt đầu |
| **12** | Chuẩn bị slide & Bảo vệ | Slide thuyết trình + Kịch bản + Video demo | ⬜ Chưa bắt đầu |

---

## CHI TIẾT TỪNG GIAI ĐOẠN, SỐ LIỆU ĐÃ ĐẠT & CHECKLIST

### Giai đoạn 0 — Chuẩn bị công cụ & môi trường ✅ Hoàn thành
- [x] Cài đặt Python, VS Code, extension Python + Jupyter.
- [x] Tạo cấu trúc thư mục chuẩn `churn-prediction/`.
- [x] Khởi tạo `venv` và cài đặt đầy đủ thư viện trong `requirements.txt` (`pandas`, `numpy`, `scikit-learn`, `xgboost`, `shap`, `fastapi`, `uvicorn`, `sqlalchemy`, `psycopg2-binary`...).
- [x] Khởi tạo Git và cấu hình `.gitignore`.

---

### Giai đoạn 1 — Khám phá dữ liệu (EDA) ✅ Hoàn thành
- **File:** `notebooks/01_eda.ipynb`, `src/viz.py`
- **Checklist:**
  - [x] Nạp và gộp 2 sheet (`Year 2009-2010`, `Year 2010-2011`) từ `online_retail_II.xlsx` (có cơ chế cache `_raw_cache.pkl` tăng tốc đọc).
  - [x] Thống kê quy trình lọc dữ liệu và tách hóa đơn hủy (`Invoice` bắt đầu bằng `C`).
  - [x] Phân tích phân phối số lần mua và khoảng cách ngày giữa 2 lần mua liên tiếp.
  - [x] Phân tích tính mùa vụ doanh thu/giao dịch theo tháng, phân phối RFM, top quốc gia và sản phẩm.
  - [x] Phân tích độ nhạy theo ngưỡng churn (30 / 60 / 90 / 120 / 150 / 180 ngày) tính đúng theo phương pháp ngày chốt (snapshot).
  - [x] Xuất đầy đủ biểu đồ vào `reports/figures/`.
- **Số liệu chuẩn đưa vào báo cáo:**
  - Tổng dòng gốc: **1.067.371 dòng** → Bỏ thiếu `Customer ID` còn **824.364** → Bỏ trùng lặp hoàn toàn còn **797.885** → Tách **18.390** dòng hủy + bỏ **70** dòng `Quantity/Price <= 0` + bỏ **2.846** dòng mã phí (`POST`, `M`, `BANK CHARGES`...) → Còn **776.579 dòng mua hợp lệ** của **5.852 khách hàng**.
  - Khoảng cách giữa 2 lần mua liên tiếp: Trung vị **32 ngày**, Trung bình **59,3 ngày**, P75 = **70 ngày**, P90 = **148 ngày**; **80,6% khoảng cách mua lại <= 90 ngày** → Căn cứ thực nghiệm vững chắc để chọn ngưỡng **90 ngày**.

---

### Giai đoạn 2 — Làm sạch dữ liệu & gán nhãn churn ✅ Hoàn thành
- **File:** `notebooks/02_labeling.ipynb`, `src/data_prep.py`
- **Điểm cải tiến so với kế hoạch ban đầu:** Đã bổ sung thuật toán **ghép cặp đơn mua – đơn hủy (`_ drop_cancelled_purchases`)** trước ngày chốt để những đơn mua đã bị trả/hủy toàn bộ không làm sai lệch chỉ số Recency/Frequency của khách hàng.
- **Checklist:**
  - [x] Chọn ngày chốt kiểm thử chính thức: **`2011-09-09`** (cửa sổ nhãn 90 ngày `[2011-09-09, 2011-12-08)`).
  - [x] Gán nhãn `churn = 1` nếu không có giao dịch mua hợp lệ trong 90 ngày sau ngày chốt.
  - [x] Chỉ giữ giao dịch có `InvoiceDate < snapshot` để tính đặc trưng (có `assert` kiểm tra chống rò rỉ dữ liệu).
  - [x] Xuất `customer_labels.csv`, `transactions_before_snapshot.csv`, `cancelled_invoices.csv`, `reports/tables/g2_cleaning_report.csv`, `g2_labeling_summary.csv`.
- **Số liệu chuẩn đưa vào báo cáo (Snapshot `2011-09-09`):**
  - Tổng số khách hàng hợp lệ tại ngày chốt: **5.245 khách hàng**.
  - Rời bỏ (`churn = 1`): **2.970 khách (56,6%)** | Tiếp tục mua (`churn = 0`): **2.275 khách (43,4%)**.
  - Giao dịch quá khứ hợp lệ: **612.030 dòng** | Giao dịch hủy quá khứ: **14.519 dòng**.

---

### Giai đoạn 3 — Xây dựng đặc trưng (Feature Engineering) ✅ Hoàn thành
- **File:** `notebooks/03_features.ipynb`, `src/features.py`
- **Điểm cải tiến:** Mở rộng từ 7 đặc trưng cơ bản lên **21 đặc trưng hành vi chuyên sâu** (và khảo sát tới 26 đặc trưng ở Giai đoạn 5b, sau đó chọn lọc tối ưu còn **18 đặc trưng** ở Giai đoạn 6b).
- **Checklist:**
  - [x] Nhóm RFM & Quy mô: `Recency`, `Frequency`, `Monetary`, `AOV`, `TotalQuantity`, `AvgBasketSize`.
  - [x] Nhóm Gắn kết & Nhịp mua: `Tenure`, `OrdersPerMonth`, `AvgInterPurchaseDays`, `StdInterPurchaseDays`, `RecencyToIntervalRatio`, `IsOneTimeBuyer`.
  - [x] Nhóm Hoạt động gần đây (cửa sổ trượt): `Frequency_30d`, `Monetary_30d`, `Frequency_90d`, `Monetary_90d`, `Ratio_Freq_90d`, `Ratio_Monetary_90d`, `ActiveDays_90d`.
  - [x] Nhóm Đa dạng, Ổn định & Hủy đơn: `ProductDiversity`, `MonthlySpendStd`, `CancelRate`.
  - [x] Biến đổi `log1p` cho các biến lệch phải mạnh (`Frequency_log`, `Monetary_log`, `Tenure_log`, `AvgInterPurchase_log`).
  - [x] Kiểm tra tương quan và phân phối theo nhãn churn (`reports/tables/g3_feature_means_by_churn.csv`).

---

### Giai đoạn 4 — Chia tập dữ liệu theo thời gian ✅ Hoàn thành
- **File:** `notebooks/04_split.ipynb`, `src/splits.py`
- **Checklist:**
  - [x] Thiết lập 3 mốc snapshot cách nhau đúng 6 tháng để cửa sổ nhãn 90 ngày không chồng lấn:
    - **Train (`2010-09-09`):** 3.331 khách hàng (tỷ lệ churn **42,1%**).
    - **Validation (`2011-03-09`):** 4.549 khách hàng (tỷ lệ churn **65,2%**).
    - **Test (`2011-09-09`):** 5.245 khách hàng (tỷ lệ churn **56,6%**).
  - [x] Kiểm tra nghiêm ngặt điều kiện chống rò rỉ thời gian (`snapshot_A + 90d <= snapshot_B`).
  - [x] Lưu `features_train.csv`, `features_val.csv`, `features_test.csv` và biểu đồ `g4_split_overview.png`.

---

### Giai đoạn 5 & 6 — Huấn luyện, Cải tiến, Kiểm định & Chọn mô hình cuối 🟡 Hoàn thành 90%
- **File:** `src/modeling.py`, `src/modeling_v2.py`, `src/robustness.py`, `src/final_model.py`, `notebooks/05_modeling.ipynb`
- *(Lưu ý điều chỉnh cấu trúc: Nội dung Giai đoạn 5 và Giai đoạn 6 trong kế hoạch ban đầu đã được tích hợp liền mạch vào `notebooks/05_modeling.ipynb` cùng các module `modeling_v2.py`, `robustness.py`, `final_model.py` để mạch phân tích học thuật chặt chẽ hơn).*
- **Checklist đã hoàn thành:**
  - [x] Huấn luyện 2 Baseline (`Dummy Classifier`, `Luật RFM`) và 3 mô hình (`Logistic Regression`, `Random Forest`, `XGBoost`), tinh chỉnh siêu tham số độc quyền trên tập Validation theo `PR-AUC`.
  - [x] **Cải tiến Giai đoạn 5b (`src/modeling_v2.py`):** Mở rộng huấn luyện đa ngày chốt (Multi-snapshot: 22.417 mẫu), Refit trên dữ liệu gần test, trung bình qua nhiều seed và kết hợp **Ensemble (LR + RF + XGB)**.
  - [x] **Kiểm định độ vững Giai đoạn 5c (`src/robustness.py`):** Phân tích phân rã (Ablation study V0→V3) và đánh giá Rolling-origin trên 4 mốc thời gian kiểm thử độc lập (`2011-06` đến `2011-09`) kèm khoảng tin cậy ghép cặp **Bootstrap 95%**.
  - [x] **Chọn bộ đặc trưng cuối Giai đoạn 6b (`src/final_model.py`):** Chọn lọc trên tập Validation được bộ **18 đặc trưng tối ưu (`F18`)**, lưu mô hình cuối vào `models/final_*.joblib` và `models/final_features.json`.
- **Số liệu chuẩn đưa vào báo cáo:**
  - Trên snapshot test `2011-09-09` (sau cải tiến): `Luật RFM` đạt PR-AUC **0.8101**, `Random Forest` **0.8119**, `Logistic Regression` **0.8171**, `XGBoost` **0.8173**, và `Ensemble` đạt cao nhất **0.8230** (ROC-AUC **0.8013**, Lift@10% **1.624**, Lift@20% **1.551**).
  - Trung bình qua 4 kỳ kiểm thử Rolling-origin (`06/2011` – `09/2011`): Các mô hình học máy và Ensemble vượt Luật RFM trên cả **4/4 kỳ** (PR-AUC trung bình của Ensemble đạt **0.8646** so với **0.8551** của Luật RFM).
- **Checklist còn lại cần bổ sung để khớp 100% mục 5 Đề cương (Giai đoạn 6c):**
  - [ ] Thực hiện **Hiệu chỉnh xác suất (Probability Calibration - Brier Score & Reliability Curve)** và kiểm tra mức độ khớp xác suất thực tế.
  - [ ] Thực hiện **Phân tích lỗi (Error Analysis)**: Confusion Matrix tại ngưỡng Top-K% và khảo sát đặc điểm các ca dự đoán sai (False Positives / False Negatives).
  - [ ] Xuất file `models/model_metadata.json` tổng hợp toàn bộ thông tin phiên bản, ngưỡng phân loại, chỉ số đánh giá để nạp vào PostgreSQL.

---

### Giai đoạn 7 — Giải thích mô hình bằng SHAP ✅ Hoàn thành
- **File:** `notebooks/06_shap.ipynb`, `src/explain.py` *(tương ứng với Giai đoạn 7 trong kế hoạch gốc)*
- **Checklist:**
  - [x] Tính SHAP values trên tập kiểm thử cho cả 3 mô hình (`LinearExplainer` cho LR, `TreeExplainer` cho RF và XGBoost).
  - [x] Xuất bảng xếp hạng tầm quan trọng toàn cục `reports/tables/g6_shap_importance.csv` và biểu đồ so sánh `g6_shap_bar.png`.
  - [x] Vẽ biểu đồ phân phối chiều hướng tác động Beeswarm (`g6_shap_summary_xgb.png`).
  - [x] Phân tích đường phụ thuộc phi tuyến `Recency` (`g6_dep_recency.png`) và tương quan Spearman (`g6_feature_corr.csv`).
  - [x] Giải thích cục bộ từng khách hàng điển hình bằng Waterfall Plot (`g6_waterfall_high_risk.png`, `g6_waterfall_low_risk.png`).
  - [x] Đúc kết hàm ý quản trị kinh doanh (ngưỡng can thiệp sớm **45–60 ngày** trước khi chạm mốc 90 ngày).

---

### Giai đoạn 8 — Xây dựng Backend (FastAPI + PostgreSQL) 🔄 Đang thực hiện
- **File:** `backend/`
- **Hiện trạng:** Đã có FastAPI khung cơ bản (`main.py`, `data_store.py`, `model_service.py`), nhưng đang đọc trực tiếp CSV và dùng mô hình tạm 7 đặc trưng.
- **Checklist điều chỉnh để khớp 100% Đề cương:**
  - [ ] Thiết kế schema **PostgreSQL** với `SQLAlchemy` (gồm các bảng: `users`, `customers_features`, `model_versions`, `predictions`, `shap_explanations`). Supports fallback SQLite nếu chạy máy không bật dịch vụ Postgres.
  - [ ] Viết script nạp dữ liệu ngoại tuyến (`seed_db.py`) từ bộ dữ liệu chuẩn Giai đoạn 3–6 vào Database.
  - [ ] Cài đặt xác thực đăng nhập (JWT Token) cho **2 vai trò cố định** đúng theo đề cương:
    1. **Admin / Chuyên viên dữ liệu (`admin`):** Quản lý tài khoản người dùng + Kích hoạt chạy **Dự báo theo lô (Batch Scoring)** bằng mô hình đã huấn luyện (`models/final_*.joblib`) và lưu kết quả + SHAP vào DB.
    2. **Nhân viên kinh doanh / Nhà quản lý (`manager`):** Xem Dashboard tổng quan, lọc danh sách **Top-K khách hàng nguy cơ cao**, xem chi tiết khách hàng và giải thích **SHAP**.
  - [ ] Hoàn thiện các RESTful Endpoints:
    - `POST /api/auth/login` — Đăng nhập nhận JWT & vai trò.
    - `GET /api/users` & `POST /api/users` (Role: Admin) — Quản lý tài khoản.
    - `POST /api/predict/batch` (Role: Admin) — Chấm điểm theo lô từ đặc trưng trong DB bằng mô hình chính thức + tính SHAP, lưu lịch sử chạy.
    - `GET /api/overview` & `GET /api/analytics` (Role: Manager/Admin) — KPI & dữ liệu biểu đồ.
    - `GET /api/models/metrics` — Bảng so sánh 5 mô hình + Ensemble + Calibration từ thực nghiệm.
    - `GET /api/customers/at-risk` — Danh sách khách hàng sắp xếp theo xác suất churn, hỗ trợ lọc theo **Top-K** (Top 10%, 20%, 30% hoặc Top 50, 100, 200 khách).
    - `GET /api/customers/{cid}` — Hồ sơ chi tiết khách hàng, lịch sử mua theo tháng và đóng góp **SHAP** thực tế từ mô hình cuối.
  - [ ] Viết kiểm thử tự động xác nhận điểm dự báo trên API khớp 100% với điểm dự báo trong Notebook.

---

### Giai đoạn 9 — Xây dựng Frontend (React + Tailwind CSS + Recharts) ⬜ Chuẩn bị nâng cấp
- **File:** `frontend/`
- **Checklist chuẩn Đề cương:**
  - [ ] Khởi tạo ứng dụng **React (Vite) + Tailwind CSS + Recharts**.
  - [ ] **Màn hình Đăng nhập (Login):** Chọn/nhập tài khoản Admin hoặc Nhân viên kinh doanh, phân luồng giao diện theo vai trò.
  - [ ] **Giao diện Nhân viên kinh doanh / Nhà quản lý:**
    - **Dashboard Tổng quan:** KPI cards, biểu đồ doanh thu theo tháng, tỷ lệ churn theo ngày chốt & Recency, phân phối xác suất rủi ro.
    - **Danh sách Top-K Khách hàng Rủi ro (Top-K At-Risk):** Bộ lọc nhanh theo Top-K (Top 10%, 20%, 30% hoặc Top 100 khách), tìm kiếm mã khách hàng, phân loại mức độ ưu tiên chăm sóc.
    - **Chi tiết Khách hàng & Giải thích SHAP:** Hiển thị lịch sử giao dịch và biểu đồ thanh ngang **SHAP Waterfall/Bar** giải thích rõ nguyên nhân tăng/giảm rủi ro của khách hàng đó.
    - **Trang So sánh Mô hình & SHAP Toàn cục:** Hiển thị bảng so sánh Dummy, Luật RFM, LR, RF, XGBoost, Ensemble (`PR-AUC`, `Recall@K`, `Lift@K`) và biểu đồ SHAP toàn cục.
  - [ ] **Giao diện Admin / Chuyên viên dữ liệu:**
    - **Quản lý Chấm điểm theo lô (Batch Scoring):** Xem thông tin phiên bản mô hình hiện tại, bấm nút **"Chạy dự báo theo lô"**, xem nhật ký (log) thời gian chạy và số lượng khách hàng đã chấm điểm.
    - **Quản lý Tài khoản:** Xem danh sách tài khoản, thêm/khóa tài khoản người dùng nội bộ.

---

### Giai đoạn 10 — Đóng gói Docker & Triển khai (Deploy) ⬜ Chưa bắt đầu
- **Checklist:**
  - [ ] Viết `Dockerfile` cho Backend FastAPI và Frontend React.
  - [ ] Viết `docker-compose.yml` khởi chạy đồng bộ: `postgres` + `backend` + `frontend`.
  - [ ] Cấu hình biến môi trường `.env.example` (`DATABASE_URL`, `JWT_SECRET`, `CORS_ORIGINS`).
  - [ ] Kiểm thử toàn bộ luồng hệ thống trên môi trường Docker / triển khai cloud (Render/Vercel).
  - [ ] Quay video demo dự phòng toàn bộ thao tác của 2 vai trò.

---

### Giai đoạn 11 — Viết báo cáo tốt nghiệp ⬜ Chưa bắt đầu
- **Checklist:**
  - [ ] **Chương 1 — Tổng quan đề tài:** Đặt vấn đề, mục tiêu, phạm vi và giới hạn nghiên cứu.
  - [ ] **Chương 2 — Cơ sở lý thuyết:** Bài toán Customer Churn, mô hình RFM, Logistic Regression, Random Forest, XGBoost, các thước đo mất cân bằng (`PR-AUC`, `Recall@K`, `Lift@K`), Calibration và lý thuyết giá trị Shapley (`SHAP`).
  - [ ] **Chương 3 — Phương pháp nghiên cứu & Thiết kế hệ thống:** Quy trình làm sạch (ghép cặp mua–hủy), thiết kế cửa sổ trượt & chia tập theo thời gian chống rò rỉ dữ liệu, kỹ thuật đặc trưng, thiết kế kiến trúc hệ thống Web (Use Case 2 vai trò, ERD PostgreSQL).
  - [ ] **Chương 4 — Thực nghiệm, Giải thích SHAP & Triển khai nguyên mẫu:** Trình bày toàn bộ bảng biểu Giai đoạn 1–7, phân tích Ablation & Rolling-origin, giải thích SHAP, minh họa hệ thống React – FastAPI – PostgreSQL.
  - [ ] **Chương 5 — Kết luận & Hướng phát triển:** Tổng kết đóng góp, thảo luận các giới hạn (dữ liệu 1 nhà bán lẻ UK 2009–2011, không phản ánh quan hệ nhân quả) và hướng mở rộng.

---

### Giai đoạn 12 — Chuẩn bị bảo vệ ⬜ Chưa bắt đầu
- **Checklist:**
  - [ ] Soạn slide thuyết trình cô đọng (15–20 slides, tập trung vào phương pháp chống rò rỉ thời gian, bảng kết quả thực nghiệm, biểu đồ SHAP và demo thực tế).
  - [ ] Chuẩn bị bộ câu hỏi & trả lời phản biện (vì sao chọn ngưỡng 90 ngày, cách chống data leakage, tại sao dùng PR-AUC & Lift@K thay vì Accuracy, vì sao Luật RFM có baseline cao và Ensemble vượt RFM như thế nào).
  - [ ] Kiểm tra lần cuối script khởi chạy demo trước ngày bảo vệ.

