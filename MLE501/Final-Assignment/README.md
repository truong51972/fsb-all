# Dự báo hỏng máy CNC trong ca kế tiếp

**Bản nộp tổng hợp** gồm [notebook đã chạy](final/bai_tap_cuoi_khoa_NHOM.ipynb) và [báo cáo 5 trang về kết quả và phương pháp](final/Bao_cao_tom_tat.pdf). Xem [đối chiếu các bài nhóm](reports/Review_nhom.md) để giải thích lựa chọn. HGB vật lý dùng ngưỡng OOF có trọng số 0,65 học trên A với đầu vào B không nhãn, đạt F1 0,7826 trên B. Gói [ZIP](MLE501_Final_NHOM.zip) kèm dữ liệu và phiên bản thư viện. Thay NHOM bằng mã nhóm khi nộp.

Để chạy lại, mở notebook từ thư mục `final/` với kernel Python 3.12 của dự án hoặc cài `pip install -r requirements.txt` trong thư mục đó. Chọn Restart Kernel and Run All.

## Lịch sử nghiên cứu

**Giữ HGB làm Model A.** Symbolic giảm một cảnh báo nhầm trên B. Cả hai mô hình bỏ sót 117 ca và lợi ích đổi dấu qua ba lần chia A.

Đọc [so sánh trên A](notebooks/compare.ipynb) trước, rồi xem [benchmark B](notebooks/assessment.ipynb) và [báo cáo](reports/Bao_cao_HGB_Symbolic.md). [Bản RF ban đầu](bai_tap_cuoi_khoa_NHOM.ipynb) trình bày EDA và quy trình Random Forest riêng.

## Thí nghiệm

| Nhánh | Bằng chứng | Quyết định |
|---|---|---|
| v1 | [Đặc trưng vật lý](experiments/v1a_features.ipynb) · [Ngưỡng](experiments/v1b_thresholds.ipynb) | Giữ chênh nhiệt, công suất và mòn × mômen. |
| v2 | [HGB và quy tắc](experiments/v2_hybrid.ipynb) | Dùng HGB làm đối chứng cho các nhánh sau. |
| v3 | [Ensemble](experiments/v3_specialists.ipynb) | Stacking chưa vượt A. |
| v4 | [SHAP](experiments/v4a_shap.ipynb) · [Phân tích lỗi](experiments/v4b_error_analysis.ipynb) · [Cascade](experiments/v4c_cascade.ipynb) | Tầng sửa lỗi được chọn giữ nguyên quyết định của A. |
| v5 | [Nhiễu nhãn](experiments/v5a_noise.ipynb) · [Tương tác](experiments/v5b_interactions.ipynb) | Giữ nhãn gốc. Log loss giảm chưa đủ để kết luận F1 tăng. |
| v6 | [Đặc trưng ký hiệu](experiments/v6_symbolic.ipynb) | Chưa ổn định qua ba seed. |
| v7 | [Chuyển phân phối](experiments/v7_transfer.ipynb) | Phân tích sau benchmark. Cần dữ liệu mới để xác nhận. |

## Chạy lại với MLflow và Papermill

Từ thư mục bài tập, dùng Python 3.12 và chạy các lệnh sau.

```sh
uv sync --locked --all-extras
uv run --no-sync python src/run.py all
uv run --no-sync python -m pytest -q
```

Lệnh `all` chạy 11 notebook nghiên cứu, fit pipeline HGB trên A và đánh giá trên B trong 13 run. Papermill truyền `rebuild=True` vào bản sao notebook. Mỗi run dùng thư mục riêng. Sau khi thành công, bảng mới thay thế bản dùng để đọc trong `runs/`. MLflow giữ lịch sử riêng của từng lần chạy. Bản RF ban đầu là quy trình độc lập và có thể chạy bằng Run All từ thư mục bài tập.

Để xem lịch sử, mở giao diện local rồi chọn experiment **MLE501**.

```sh
uv run --no-sync mlflow server --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5000
```

- Lọc theo tag `protocol` trước khi so sánh F1. v1 đo trên validation A, v5b và v6 báo trung bình nhiều seed. Dùng [bảng đối chiếu](runs/registry.csv) để xem các cặp cùng phương pháp đánh giá.
- Run `final_hgb` lưu pipeline nhận bảy cột gốc, học ngưỡng vật lý riêng trong từng fold và chọn ngưỡng phân loại qua ba fold trên A. Tag `model_uri` trỏ tới mô hình. Chỉ tải model pickle từ nguồn tin cậy.
- Trong trình chạy nghiên cứu, chỉ `assessment` nhận nhãn B. v1b, v2 và v7 chỉ dùng đầu vào B. Run đánh giá kiểm tra mô hình tải lại với toàn bộ điểm số và quyết định trên 6.000 dòng. B đã được xem ở các vòng trước. Đây là kiểm tra tái lập.
- Để chạy riêng, dùng tên tệp bỏ đuôi, ví dụ `uv run --no-sync python src/run.py v2_hybrid v6_symbolic`. v1b cần v1a. v3, v4, v5a, v6 và v7 cần v2. v4c cần v4b. Sau khi thay đổi từng nhánh, chạy `uv run --no-sync python src/tracking.py` để tạo lại bảng đối chiếu và xem lại [kết luận](configs/experiments.csv).
- Notebook trong experiments và notebooks mặc định đọc bảng mới nhất. Run All để làm mới phần hiển thị. Các script huấn luyện trong src có thể ghi đè CSV khi gọi trực tiếp. Giữ `mlflow.db` và `mlruns/` cùng nhau trên máy này. Artifact có thể chứa dự báo và dữ liệu từng dòng.
