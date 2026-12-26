# Đối chiếu phương pháp trước khi nộp MLE501

**Chọn HGB Physical + Weighted OOF Threshold 0,65 cho bản Final.** Mô hình đã được chọn trên A, có thể giải thích từng điều kiện rủi ro và tái lập từ hai CSV. Phần đáng lấy từ hai bài nhóm là thiết kế thí nghiệm và cách trình bày độ bất định.

## Những con số dễ bị nhầm khi bảo vệ

| Nguồn | Quyết định | F1 B | Báo nhầm | Bỏ sót |
|---|---|---:|---:|---:|
| [Nguyễn Duy Hoàng](../teamate/bai_tap_cuoi_khoa_NHOM.ipynb), ô 25–33 | RF gốc, validation 0,6082 | 0,7699 | 95 | 119 |
| [Gói nhóm](../teamate/FINAL_SUBMISSION_PREDICTIVE_MAINTENANCE/04_MODEL_ARTIFACTS/model_comparison.csv) | RF gốc, mặc định 0,5 | 0,7801 | 86 | 117 |
| Cùng gói | RF gốc, OOF 0,555 | 0,7783 | 85 | 119 |
| Cùng gói | RF huấn luyện có trọng số, 0,555 | 0,7735 | 78 | 127 |
| [Notebook gốc của bạn](../bai_tap_cuoi_khoa_NHOM.ipynb), ô 19–22 | RF gốc, ngưỡng có trọng số 0,6595 | 0,7746 | 83 | 123 |
| [Nghiên cứu của bạn](Bao_cao_HGB_Symbolic.md) | HGB vật lý, OOF 0,60 | 0,7818 | 84 | 117 |
| [Bản Final](../final/bai_tap_cuoi_khoa_NHOM.ipynb) | HGB vật lý, OOF có trọng số 0,65 | **0,7826** | **83** | **117** |
| Cùng nghiên cứu | HGB thêm công thức ký hiệu | 0,7826 | 83 | 117 |

Các ô đánh số từ 0. Hai CSV của gói nhóm trùng từng byte với dữ liệu dự án. Số của đồng đội lấy từ output và bảng lưu sẵn, không chạy lại hai môi trường của họ. Các hàng khác nhau cả cách chia A, số dòng fit, tham số và quy tắc chọn ngưỡng. Chênh hai cảnh báo nhầm so với RF 0,5 chỉ là chênh tổng số, chưa chứng minh HGB tốt hơn trên dữ liệu mới.

## Phát hiện và cách xử lý

1. **Gói nhóm có ba quyết định RF khác nhau.** [Notebook](../teamate/FINAL_SUBMISSION_PREDICTIVE_MAINTENANCE/01_NOTEBOOK/bai_tap_cuoi_khoa_Nhom.ipynb) ô 25 học 0,555 từ RF gốc bằng F1 OOF có trọng số. Ô 31 áp dụng điểm cắt này cho Logistic, HGB và RF huấn luyện lại có trọng số. So sánh ở một điểm cắt chung hợp lệ nếu ghi rõ, nhưng chỉ RF gốc được tối ưu ngưỡng riêng. Ô 34 ghi mô hình có trọng số với 0,555, trong khi phần nhận xét nhấn mạnh RF gốc 0,5. Không gán F1 0,7801 cho mô hình mà ô 34 xuất. Tệp joblib đóng gói có thêm bước tạo biến đầu vào so với lệnh lưu trong notebook. Không nạp tệp này để suy diễn kết quả.
2. **Bài Hoàng phân biệt rõ tác động tại 0,5 và sau hiệu chỉnh.** RF tăng từ 0,7529 lên 0,7566 tại 0,5. Sau hiệu chỉnh, F1 giảm từ 0,7699 xuống 0,7500. Cặp sau đổi cả trọng số huấn luyện và mục tiêu chọn ngưỡng. Giữ ý tưởng ma trận nhầm lẫn và bootstrap, dùng cùng mẫu lấy lại cho các quyết định.
3. **Bản RF của bạn cô lập tác dụng của ngưỡng tốt hơn.** Giữ nguyên điểm dự báo, ngưỡng có trọng số giảm 5 báo nhầm và tăng 5 bỏ sót so với ngưỡng thường 0,5959. ESS chỉ 862/2.800. Việc chọn cả mô hình lẫn ngưỡng trên một validation làm điểm chọn dễ dao động. Bản cuối dùng dự báo ngoài fold trên toàn A và tách riêng từng mô hình.
4. **HGB vật lý cần học lại giới hạn trong từng fold.** Nếu tính giới hạn một lần bằng nhãn toàn A trước CV thì nhãn của fold đánh giá tham gia tạo đặc trưng. Bản cuối đưa bước này vào pipeline. Symbolic chỉ thắng một trong ba cách chia A và giảm đúng một báo nhầm trên B. Không dùng lợi thế nhỏ này để thay phương án chính.
5. **B đã được xem nhiều lần.** So sánh sau khi xem B là mô tả hồi cứu. Cần một giai đoạn B mới có mã máy và thời gian để đánh giá độc lập. Mức tăng do ba biến cơ học được đo riêng trên A, giữ nguyên HGB và các fold.

## Đối chiếu đề

Bảng chấm yêu cầu ít nhất ba mô hình dù phần mô tả ghi hai. [Notebook cuối](../final/bai_tap_cuoi_khoa_NHOM.ipynb) có ba họ được tìm tham số và một biến thể HGB cố định. Mục 1–2 trình bày EDA và tiền xử lý, mục 3 đo PSI, KS, AUC phân biệt nguồn và trọng số, mục 4 kiểm chứng đặc trưng và chọn ngưỡng, mục 5 đánh giá PR, F1, sai số và độ bất định. Không dùng điểm B để chọn lại mô hình trong notebook.

## Kiểm tra lại trong cùng notebook

Khi cùng fit 14.000 dòng, cùng 3 fold và cùng quy tắc chọn ngưỡng OOF thường, RF đạt F1 0,7558 trên A và 0,7822 trên B. HGB vật lý đạt 0,7773 trên A và 0,7818 trên B. RF phát hiện thêm một ca và báo nhầm thêm một lần trên B. RF cũng có PR-AUC cao hơn (0,6915 so với 0,6589). Đây là ứng viên đáng kiểm tra nếu năng lực bảo trì giới hạn theo số máy.

**Bản Final chọn ngưỡng 0,65.** Trên A, F1 OOF có trọng số tăng từ 0,7975 lên 0,7993 so với ngưỡng 0,60. Trên B, số báo nhầm giảm từ 84 xuống 83 và số bỏ sót giữ nguyên ở 117. F1 đạt 0,7826, trùng với Symbolic nhưng chỉ cần 24 đầu vào. Ngưỡng học trên A với trọng số ước lượng từ đầu vào hai miền. Nhóm quyết định dùng phương án này sau khi đã xem B.

Bootstrap ghép cặp 2.000 lần trên B cho khoảng 95% của F1 chính từ 0,7554 đến 0,8097. Chênh lệch F1 của RF ở ngưỡng OOF thường 0,60 trừ HGB vật lý ở ngưỡng có trọng số 0,65 có khoảng 95% từ −0,0035 đến 0,0032. Cần đánh giá trên giai đoạn B mới để kiểm định độc lập.
