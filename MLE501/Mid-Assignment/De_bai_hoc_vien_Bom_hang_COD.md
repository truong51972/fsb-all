MLE501 · HỌC MÁY · Fall 2026 · Lớp Class40

# DỰ ĐOÁN XÁC SUẤT BOM HÀNG ĐƠN COD

*Bài tập cá nhân (50%) · Phạm vi kiến thức: Bài 1 – Bài 5*

**Ngày giao:** ............................ **Hạn nộp:** ............................

## 1. Bối cảnh

NhanhShip (công ty giả định) là sàn thương mại điện tử có khoảng 600 shop bán thời trang, mỹ phẩm, điện tử, gia dụng, mẹ và bé, thực phẩm. Phần lớn đơn hàng được thanh toán khi nhận hàng (COD). Khoảng 15% đơn COD bị khách từ chối nhận hoặc không liên lạc được ("bom hàng"); mỗi đơn như vậy làm công ty mất phí vận chuyển hai chiều, chi phí lưu kho và tồn hàng của shop.

Ban giám đốc muốn có một mô hình ước lượng **xác suất bom hàng** của mỗi đơn trước khi bàn giao cho đơn vị vận chuyển. Đơn có rủi ro cao sẽ được gọi xác nhận lại hoặc yêu cầu chuyển khoản trước. Mô hình phải giải thích được cho bộ phận vận hành, vì vậy công ty chọn **hồi quy logistic**.

## 2. Bài toán

| Thành phần | Định nghĩa |
| --- | --- |
| Đơn vị quan sát | Một đơn COD (`order_id`) |
| Biến mục tiêu | `is_bom = 1` nếu khách từ chối nhận hoặc không liên lạc được sau các lần giao, ngược lại = 0 |
| Thời điểm dự đoán | Ngay trước `handover_time` của đơn |
| Nguyên tắc thời gian | Chỉ dùng thông tin đã có trước thời điểm dự đoán |
| Mô hình | Hồi quy logistic (được dùng thư viện, ví dụ scikit-learn) |
| Chi phí nghiệp vụ | Gắn cờ một đơn (gọi lại hoặc yêu cầu chuyển khoản) tốn 3.000đ và coi như ngăn được bom hàng; bỏ sót một đơn bom hàng tốn 45.000đ |

## 3. Dữ liệu

Dữ liệu gồm 7 file CSV (UTF-8), mô phỏng 5 hệ thống nguồn. Dữ liệu đã sạch: không có giá trị thiếu và không có ngoại lai cần xử lý. Tiền tính bằng đồng. Tập train là các đơn đặt từ 01/01 đến 30/09/2025, tập test là các đơn đặt từ 01/10 đến 31/12/2025 (gồm các đợt sale 10.10, 11.11, 12.12).

| File | Hệ thống nguồn | Mỗi dòng là | Số dòng | Khóa nối |
| --- | --- | --- | ---: | --- |
| `orders_train.csv` | Hệ thống đơn hàng | 1 đơn COD (có nhãn), 01–09/2025 | 15.978 | `order_id`, `customer_id`, `shop_id` |
| `orders_test.csv` | Hệ thống đơn hàng | 1 đơn COD (không nhãn), 10–12/2025 | 9.793 | như trên |
| `order_items.csv` | Hệ thống đơn hàng | 1 dòng sản phẩm trong đơn | 52.682 | `order_id` |
| `customers.csv` | CRM | 1 khách hàng | 12.000 | `customer_id` |
| `sellers.csv` | Quản lý nhà bán | 1 shop | 600 | `shop_id` |
| `order_history_2024.csv` | Kho dữ liệu cũ | 1 đơn cũ của khách (07/2023–12/2024) | 28.549 | `customer_id` |
| `call_confirmations.csv` | Tổng đài CSKH | 1 cuộc gọi xác nhận đơn | 18.787 | `order_id` |

### Mô tả các cột

| File | Các cột |
| --- | --- |
| `orders_train` / `orders_test` | `order_id`, `customer_id`, `shop_id`; `order_time` (lúc khách đặt); `handover_time` (lúc giao cho đơn vị vận chuyển); `order_channel` (app, web, livestream); `device`; `voucher_code` ("khong" nếu không dùng); `discount_amount`; `delivery_province`; `distance_km` (shop → nơi giao); `shipping_fee`; `expected_delivery_days`; `note_length` (số ký tự ghi chú của khách); `product_views`; `used_coins` (0/1); `is_bom` (nhãn, chỉ có ở train) |
| `order_items` | `order_id`, `product_id`, `category`, `quantity`, `unit_price`. Bảng orders không có tổng tiền: giá trị hàng = Σ quantity × unit_price; giá trị khách phải trả = giá trị hàng − discount_amount. |
| `customers` | `customer_id`, `register_date`, `birth_year`, `gender`, `province`, `phone_verified` (0/1), `register_channel`, `saved_addresses`, `push_opt_in`, `password_changes` |
| `sellers` | `shop_id`, `category`, `shop_province`, `open_year`, `is_mall`, `rating`, `followers`, `review_count`, `active_products`, `chat_response_rate`, `chat_response_minutes` |
| `order_history_2024` | `old_order_id`, `customer_id`, `order_date`, `order_value`, `payment_method` (cod, chuyen_khoan), `outcome` (giao_thanh_cong, bom_hang, huy_truoc_giao), `delivery_province`. Khách không có dòng nào là khách chưa mua trước 2025. |
| `call_confirmations` | `order_id`, `call_no`, `call_time`, `result` (xac_nhan, khong_nghe_may, hen_goi_lai, thue_bao_khong_lien_lac), `duration_sec`. Tổng đài gọi trước khi bàn giao, tối đa 3 lần, dừng khi khách xác nhận. Đơn không có dòng nào là đơn không được gọi. |

### Quan hệ giữa các nguồn

- `orders` → `order_items`: một–nhiều theo `order_id`, cần gộp về 1 dòng/đơn.
- `orders` → `customers`, `sellers`: nhiều–một theo `customer_id`, `shop_id`.
- `orders` → `order_history_2024`: một–nhiều theo `customer_id`, cần gộp về 1 dòng/khách.
- `orders` → `call_confirmations`: một–nhiều theo `order_id`, cần gộp về 1 dòng/đơn.

Kết quả tích hợp là bảng phân tích 1 dòng = 1 đơn; số dòng phải đúng bằng số đơn ban đầu.

Ngoài các file trên, có thể khai thác chính thứ tự thời gian của các đơn 2025 (ví dụ: khách đã đặt bao nhiêu đơn trước đơn này) với điều kiện tuân thủ nguyên tắc thời gian.

## 4. Yêu cầu

1. **Hiểu nghiệp vụ và khám phá dữ liệu.** Trình bày đơn vị quan sát, nhãn, thời điểm dự đoán. Với mỗi file: mỗi dòng đại diện cho gì, khóa nối, quan hệ với bảng đơn hàng, tỷ lệ đơn có dữ liệu ở nguồn đó. Khám phá phân phối, tỷ lệ bom hàng theo các nhóm, tương quan giữa các biến; so sánh tập train và tập test.
2. **Tích hợp và chuẩn bị dữ liệu.** Gộp các bảng về đúng cấp và nối về bảng đơn hàng; tạo các biến từ nhiều nguồn (giá trị đơn, lịch sử mua và bom hàng của khách, kết quả gọi xác nhận, ...). Chuẩn hóa biến số, mã hóa biến phân loại.
3. **Mô hình hồi quy logistic.** So sánh ít nhất: (a) một mô hình nền; (b) hồi quy logistic với các biến đã tích hợp; (c) hồi quy logistic có thêm đặc trưng tương tác hoặc đa thức do anh/chị đề xuất, kèm lý do đề xuất.
4. **Đánh giá mô hình phân loại.** Báo cáo ma trận nhầm lẫn, Precision, Recall, F1, ROC-AUC và PR-AUC; bình luận về mất cân bằng lớp. Dùng bảng chi phí ở Mục 2 để chọn ngưỡng quyết định, vẽ chi phí trung bình mỗi đơn theo ngưỡng và giải thích ngưỡng đã chọn.
5. **Chống overfitting và lựa chọn mô hình.** Thử Ridge (L2), Lasso (L1) và Elastic Net, vẽ đường hệ số theo λ (hoặc C). Chọn đặc trưng bằng ít nhất một phương pháp filter và một phương pháp wrapper hoặc embedded; so sánh số biến giữ lại với hiệu năng. Kiểm định chéo theo thời gian (ví dụ TimeSeriesSplit) và tinh chỉnh siêu tham số bằng Grid Search hoặc Random Search; vẽ learning curve và validation curve. Toàn bộ tiền xử lý và mô hình đặt trong một Pipeline.
6. **Dự đoán và kết luận.** Huấn luyện mô hình cuối trên toàn bộ train, dự đoán cho `orders_test.csv`. Nêu các yếu tố rủi ro chính (dựa trên hệ số) và đề xuất cho bộ phận vận hành.

## 5. Gợi ý

Các gợi ý dưới đây không bắt buộc làm theo; anh/chị có thể chọn cách khác nếu giải thích được.

### Hiểu nghiệp vụ và khám phá dữ liệu

- Với mỗi file, tính tỷ lệ đơn train và đơn test có dữ liệu ở file đó. Nếu một nguồn phủ hai tập rất khác nhau, hãy hỏi vì sao.
- Vẽ tỷ lệ bom hàng theo giờ đặt, theo kênh, theo thập phân vị giá trị đơn, theo khách mới/khách cũ. Quan hệ không tuyến tính hoặc khác nhau giữa các nhóm là gợi ý cho đặc trưng đa thức và tương tác.
- So sánh phân phối các biến chính giữa train (tháng 1–9) và test (tháng 10–12, mùa sale).

### Tích hợp dữ liệu

- Gộp `order_items` theo `order_id`: giá trị hàng = Σ quantity × unit_price, số mặt hàng; sau đó tính giá trị khách trả và tỷ lệ giảm giá. Giá trị đơn lệch phải mạnh, nên thử lấy log.
- Từ `order_history_2024`: số đơn, số đơn COD, số đơn bom hàng của mỗi khách; tỷ lệ bom trước đó (nên làm trơn khi khách có ít đơn, ví dụ (số bom + 0,15·k) / (số đơn COD + k)).
- Ghép train và test, sắp theo `order_time`, dùng `groupby("customer_id").cumcount()` để đếm số đơn khách đã đặt trước đơn hiện tại. Từ đó suy ra "khách mới". Đếm số đơn không dùng nhãn nên vẫn đúng nguyên tắc thời gian.
- Muốn dùng nhãn của các đơn 2025 trước đó, chỉ lấy những đơn chắc chắn đã có kết quả giao trước thời điểm dự đoán của đơn hiện tại (ví dụ đặt trước ít nhất 2 tuần).
- Từ `call_confirmations`, tạo các cờ: có được gọi không, có lần nào xác nhận không, có lần nào báo thuê bao không, gọi mà không lần nào nghe máy. Đơn không có cuộc gọi thì điền 0 và có cờ "không được gọi".
- Sau mỗi lần nối, kiểm tra số dòng không đổi (`assert len(df) == len(orders)`).

### Mô hình, đánh giá và ngưỡng

- Đặt toàn bộ tiền xử lý trong Pipeline với ColumnTransformer (StandardScaler cho biến số, `OneHotEncoder(handle_unknown="ignore")` cho biến phân loại) để tránh rò rỉ khi kiểm định chéo.
- TimeSeriesSplit yêu cầu dữ liệu đã được sắp theo `order_time` trước khi chia.
- Mô hình nền có thể đơn giản: dự đoán cùng một xác suất cho mọi đơn, hoặc một luật nghiệp vụ như "khách mới thì rủi ro cao".
- Gợi ý đặc trưng tương tác/đa thức: bình phương log giá trị đơn, khách mới × đặt khuya, khách mới × giá trị đơn, bình phương độ lệch tuổi.
- Ngưỡng theo chi phí: với mỗi ngưỡng t, chi phí = 3.000 × số đơn bị gắn cờ + 45.000 × số đơn bom không bị gắn cờ. Nếu xác suất được hiệu chỉnh tốt, gắn cờ khi p > 3.000/45.000 là hợp lý; hãy kiểm tra lại bằng dữ liệu kiểm định. Không chọn ngưỡng trên tập test.
- Đường hệ số: dùng `LogisticRegression(penalty="l1" hoặc "l2", solver="liblinear")` với một dãy C = 1/λ (ví dụ `np.logspace(-3, 1, 15)`) và vẽ hệ số theo C.
- Chọn đặc trưng: filter có thể dùng `mutual_info_classif` hoặc tương quan; wrapper dùng `SequentialFeatureSelector` hoặc `RFECV`; embedded dùng L1. Truyền `cv=TimeSeriesSplit(...)` vào các hàm có tham số cv.
- Nếu regularization không làm AUC tăng, đó vẫn là một kết quả: hãy dùng learning curve để giải thích mô hình đang thiên về bias hay variance.

## 6. Sản phẩm nộp

- Notebook (.ipynb) chạy được từ đầu đến cuối với dữ liệu gốc.
- File `du_doan.csv` gồm 2 cột `order_id`, `bom_probability` cho toàn bộ đơn trong `orders_test.csv`. Giảng viên chấm AUC trên nhãn ẩn.
- Báo cáo ngắn (tối đa 8 trang): quy trình tích hợp, các biến đã tạo và đã loại, kết quả các mô hình, ngưỡng đã chọn và kết luận.

Học viên phải giải thích được mọi đoạn mã và kết quả đã nộp, kể cả mã sinh bằng công cụ AI.

## 7. Thang điểm

| Hạng mục | Điểm |
| --- | ---: |
| Hiểu nghiệp vụ và khám phá dữ liệu (yêu cầu 1) | 1,5 |
| Tích hợp và chuẩn bị dữ liệu (yêu cầu 2) | 2,0 |
| Mô hình logistic và đặc trưng (yêu cầu 3) | 1,5 |
| Đánh giá và chọn ngưỡng theo chi phí (yêu cầu 4) | 1,5 |
| Regularization, chọn đặc trưng, kiểm định chéo, Pipeline (yêu cầu 5) | 2,0 |
| AUC trên tập test ẩn | 1,0 |
| Báo cáo và kết luận (yêu cầu 6) | 0,5 |
| **Tổng** | **10** |
