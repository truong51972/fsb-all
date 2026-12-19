# Tìm kiếm tổ hợp đặc trưng COD

Mở [notebook](../Exhaustive_Feature_Search.ipynb) để đọc kiểm tra dữ liệu, EDA, từng giả thuyết, mô hình, giải thích theo đơn và kết quả. Chạy từ thư mục MLE501 có bảy CSV trong data/. Giữ nguyên vị trí gói exhaustive_search cạnh notebook.

```sh
uv sync
uv run jupyter notebook
```

Chọn Restart Kernel and Run All. Nếu chỉ cần huấn luyện và xuất các bảng từ mục 7, dùng dòng lệnh sau.

```sh
uv run python -m exhaustive_search.runner --mode six --jobs 8
uv run python -m unittest exhaustive_search.test_search
```

## Phạm vi

- Mỗi mã M biểu diễn một bộ đặc trưng. Xem hàm describe và decode trong features.py. Các phép biến đổi thay thế nhau trên cùng một biến được loại trừ lẫn nhau. Không trộn xác suất giữa các mô hình.
- Mặc định dùng six. Sau khi thử 81.920 bộ với Ridge C = 0,1, giữ bộ gốc và chọn năm mã khác nhau lần lượt theo AUC cao nhất, chi phí OOF thấp nhất, độ lệch chuẩn AUC nhỏ nhất, ít cột nhất và khoảng cách đến điểm lý tưởng trên biên Pareto. Hai tiêu chí ổn định và ít cột chỉ xét vùng AUC cách đỉnh tối đa 0,002. Trên biên Pareto, chuẩn hóa từng trục theo min và max rồi tính khoảng cách Euclid đến góc AUC cao nhất, chi phí thấp nhất.
- Chọn lại riêng cho mỗi vòng trong. Nếu trùng, lấy mã đủ điều kiện tiếp theo. Khi hòa ưu tiên AUC cao, chi phí thấp, ít cột rồi mã tăng dần. Vòng trong đầu tiên có một kỳ nên các độ lệch chuẩn đều bằng 0. Mỗi vòng thử 6 × 35 = 210 cấu hình, kể cả baseline. Chọn theo AUC CV và lấy ngưỡng tối thiểu hóa chi phí OOF của cấu hình đó.
- Chế độ staged thử toàn bộ 81.920 bộ với Ridge C = 0,1. Mỗi lần chọn ứng viên, hàm shortlist trong rank.py giữ mô hình gốc cùng các bộ tốt về AUC, chi phí, số cột, độ ổn định và biên Pareto. Sau đó thử 35 cặp C và tỷ trọng L1 trên mỗi bộ được giữ. Ngưỡng tối thiểu hóa chi phí tính từ xác suất ngoài mẫu của từng cấu hình.
- Chế độ full bỏ bước rút gọn ứng viên. Đổi MODE trong notebook hoặc chạy `uv run python -m exhaustive_search.runner --mode full --jobs 8`. Riêng vòng cuối có 2.867.200 cấu hình trước khi nhân số fold. Bốn vòng trong cũng chạy lại lưới đầy đủ. Chế độ này rất tốn thời gian và dung lượng. Bảng grid của full chỉ giữ cấu hình AUC tốt nhất mỗi bộ, nên so sánh chi phí và Pareto ở chế độ đó giới hạn trên các cấu hình này. Checkpoint JSON giữ các điểm còn lại.
- Tập phát triển và bốn cửa sổ kiểm định có khoảng đệm 14 ngày. Mỗi vòng trong chỉ dùng dự đoán của các kỳ trước thuộc phần học của kỳ ngoài tương ứng. Các lần thử trước đã xem tháng 8–9. Không dùng lại kết quả tháng 8–9 để chọn biến hoặc ngưỡng.

## Đọc kết quả

Bảng hypotheses.csv trong results/ dùng cùng ngưỡng 7% để cô lập tác động của từng thay đổi. Các tệp khác nằm trong results/six/, results/staged/ hoặc results/full/.

| Tệp | Nội dung |
|---|---|
| representatives_dev.csv, representatives_inner*.csv | Sáu vai trò trước tinh chỉnh tại mỗi vòng của six |
| representatives_holdout.csv | Sáu bộ trên tháng 8–9 với tham số đã chốt theo AUC CV của từng bộ |
| screen_dev.csv | Toàn bộ bộ đặc trưng ở bước Ridge |
| grid.csv, leaderboard.csv | Lưới tinh chỉnh và điểm cao nhất theo AUC của từng bộ |
| nested.csv | So sánh quy trình tìm kiếm với bộ gốc được tinh chỉnh lại qua bốn kỳ ngoài |
| pareto_frontier.csv, top_*.csv | Đánh đổi giữa AUC và chi phí, các phương án theo mục tiêu phụ |
| best_configs.json | Bốn lựa chọn được chốt trước khi tính điểm tháng 8–9 |
| holdout.csv | Kết quả tháng 8–9 và số cờ dự kiến quý IV |
| coefficients.csv, predictions.csv | Hệ số sau khi học lại trên toàn bộ train và xác suất cho từng đơn test |

auc_cv là trung bình ROC-AUC các kỳ, auc là ROC-AUC trên toàn bộ dự đoán ghép lại hoặc trên tập đánh giá tương ứng. cost là đồng/đơn tại ngưỡng riêng, cost_even và cost_7 lần lượt dùng 1/15 và 7%.

Lần đầu cần khoảng 5 GB cho bộ nhớ đệm six hoặc staged. Có thể chạy lại cùng lệnh để tiếp tục sau gián đoạn. Nếu sửa cách tính chỉ số hoặc chia kỳ, chuyển results/cache sang tên khác trước khi chạy lại để tránh dùng bảng thống kê cũ. Thư mục này không cần đưa vào bài nộp.
