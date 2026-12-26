# MLE501 · Dự đoán hỏng máy CNC trong ca tiếp theo

Random Forest được chọn trên validation A với ngưỡng 0,6595. Trên 6.000 quan sát B có 477 ca hỏng (7,95%). Mô hình phát 437 cảnh báo, phát hiện 354 ca hỏng, báo nhầm 83 lần và bỏ sót 123 ca. F1 đạt **0,7746**, precision 81,01%, recall 74,21%, ROC-AUC 0,8829 và AUC-PR 0,6905.

## Dữ liệu và dịch chuyển

A có 1.031 ca hỏng trên 14.000 quan sát (7,36%). Tách 20% A theo tỷ lệ lớp để chọn mô hình và ngưỡng. Chỉ sử dụng nhãn B trong đánh giá cuối.

Dây chuyền B nóng hơn A trung bình 2,51 K ở môi trường và 1,91 K ở quy trình. Tốc độ quay tăng khoảng 70 rpm trong khi mômen giảm 3,37 Nm. Hai thay đổi ngược chiều giúp giải thích vì sao công suất chỉ có PSI 0,023. Chênh nhiệt vẫn dịch mạnh (PSI 0,319).

Bộ phân biệt nguồn đạt ROC-AUC 0,8235. Hoán vị nhiệt độ môi trường làm AUC giảm 0,254, lớn nhất trong bảy biến. Kết quả phù hợp với PSI 1,080 của biến này. Đây là dấu hiệu phân biệt dây chuyền, chưa chứng minh nhiệt độ gây hỏng máy.

## Mô hình và quyết định

Với HistGradientBoosting ở ngưỡng 0,5, thêm ba biến cơ học nâng F1 ngoài fold trên A từ 0,6532 lên 0,7385. Số báo nhầm giảm từ 342 xuống 200 và số bỏ sót giảm từ 259 xuống 225. Thử nghiệm này đo tác dụng chung của ba biến.

Logistic Regression, Random Forest và HistGradientBoosting đều dùng trọng số lớp cân bằng. RandomizedSearchCV xét 6 cấu hình mỗi mô hình theo AP với 4 fold phân tầng. Để chọn ngưỡng, tối ưu F1 trên validation A với trọng số ước lượng từ bộ phân biệt nguồn. Cỡ mẫu hiệu dụng còn 862 trên 2.800 quan sát.

F1 tăng so với ngưỡng mặc định (0,7673) nhưng thấp hơn ngưỡng 0,5959 học trên A (0,7771). Trọng số giúp giảm 5 báo nhầm với cái giá là bỏ sót thêm 5 ca. Chưa có bằng chứng rằng trọng số cải thiện F1 so với hiệu chỉnh thông thường. Giữ nguyên lựa chọn trước khi xem nhãn B để tránh chọn theo kết quả kiểm thử.

## Khuyến nghị

Dữ liệu thiếu mã máy và thời gian nên chưa kiểm chứng được khả năng dự báo trên máy mới hoặc theo thời gian. Dùng cảnh báo để ưu tiên kiểm tra dao, tải và tản nhiệt trước ca. Cần biết năng lực kiểm tra mỗi ca và chi phí bỏ sót để quyết định ngưỡng vận hành. Theo dõi phân phối cảm biến và đối chiếu với nhãn sau từng ca. Thu thập thêm mã máy, thời gian và dữ liệu hiệu chuẩn để kiểm định trên giai đoạn mới của B.
