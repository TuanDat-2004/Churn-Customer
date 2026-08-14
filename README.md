# Customer Churn Prediction

Dự án dự đoán tỉ lệ rời bỏ dịch vụ của khách hàng (Customer Churn Prediction).

## Cấu trúc dự án

```
churn-prediction/
├── data/
│   ├── raw/          # Dữ liệu thô ban đầu
│   └── processed/    # Dữ liệu đã qua xử lý / làm sạch
├── notebooks/        # Jupyter Notebooks cho EDA và thực nghiệm
├── src/              # Mã nguồn xử lý dữ liệu, trích xuất đặc trưng
├── models/           # Các mô hình đã huấn luyện (.pkl, .onnx, ...)
├── backend/          # API backend (FastAPI / Flask)
├── frontend/         # Giao diện người dùng
├── reports/          # Báo cáo và biểu đồ kết quả
│   ├── figures/      # Hình ảnh, đồ thị
│   └── tables/       # Bảng biểu, kết quả đánh giá
├── requirements.txt  # Các thư viện phụ thuộc
├── README.md         # Tài liệu hướng dẫn dự án
└── .gitignore        # Các file/thư mục bỏ qua khi dùng Git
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
