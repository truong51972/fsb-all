# Thí nghiệm quy tắc và mô hình kết hợp

Xem [Hybrid](../experiments/v2_hybrid.ipynb) và [hướng dẫn chạy riêng](../README.md).

## Cách đọc kết quả

- `metrics.csv` chứa điểm từ dự báo ngoài fold trên A. Lọc split = pooled để xem 14.000 dòng. selected là kết quả chọn trong ba fold bên trong. Các dòng 0–4 là từng fold ngoài. hot, fast, low_delta là ba phép kiểm tra ngoại suy riêng, không cộng chung với pooled.
- `limits.csv` chứa ngưỡng cơ học và lựa chọn từng fold ngoài. L/M/H là ngưỡng của ordered với hệ số 0,4. `selection.csv` chứa ngưỡng quyết định và điểm lựa chọn nội bộ. Điểm warm có trọng số nhiệt độ nên không so trực tiếp với điểm không trọng số.
- `oof.csv` chứa quyết định ngoài fold của từng dòng A theo thứ tự gốc. `ranking.csv` chứa AP và ROC-AUC trên điểm mô hình trước khi cắt ngưỡng. `paired.csv` dùng hiệu F1 của ordered trừ từng phương án đối chứng.
- `repeats.csv` và `residual.csv` kiểm tra độ ổn định qua 5 seed ở ngưỡng 0,5. hit = 1 là vùng cảnh báo theo quy tắc ordered.
- `full_limits.csv` chứa ngưỡng học trên toàn bộ A. Trường load là ngưỡng chung để tham khảo. Ba trường L/M/H dùng cho quyết định cuối.
- `line_B_rules.csv` giữ nguyên 6.000 dòng B, đánh số từ 0. low và high là hai đuôi công suất. cooling chỉ chênh nhiệt và tốc độ cùng thấp. wear là độ mòn cao. load là mòn × mômen vượt ngưỡng của hạng sản phẩm. alert bằng 1 khi ít nhất một cờ bật. Tệp phục vụ phân tích, không chứa nhãn thật hay xác suất.
- `sensitivity.csv` đếm thay đổi quyết định khi mô phỏng sai lệch cảm biến ở B.

Các bước khám phá trước đã xem nhãn A và bài chính đã đánh giá trên B. Phụ lục này không dùng nhãn B và không đưa ra ước lượng mới về F1 của B.
