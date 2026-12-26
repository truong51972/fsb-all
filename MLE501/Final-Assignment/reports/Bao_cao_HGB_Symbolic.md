# Dự báo hỏng máy CNC trong ca kế tiếp

**MLE501 · Nghiên cứu đặc trưng vật lý và công thức tự động**

Đội bảo trì cần quyết định máy nào nên được kiểm tra trước ca tiếp theo. Báo cáo này đánh giá liệu việc bổ sung các công thức học từ dữ liệu có giúp mô hình phát hiện thêm ca hỏng hoặc giảm số lần kiểm tra không cần thiết khi chuyển từ dây chuyền A sang B.

> **Kết quả chính**  
> HGB với đặc trưng ký hiệu đạt F1 **0,78261** trên dây chuyền B. Mô hình phát hiện 360 trong 477 ca hỏng, phát 83 cảnh báo nhầm và bỏ sót 117 ca. So với HGB gốc, toàn bộ phần cải thiện đến từ một cảnh báo nhầm được loại bỏ.

## Từ dữ liệu đến quyết định bảo trì

| Bước | Cách xử lý | Lý do |
|---|---|---|
| 1 | Kiểm tra dữ liệu của hai dây chuyền | Xác định cảm biến thay đổi khi triển khai. |
| 2 | Tạo ba đại lượng cơ học và năm điều kiện rủi ro | Mô tả các tình huống mà từng cảm biến riêng lẻ khó thể hiện. |
| 3 | Tìm sáu công thức từ 616 ứng viên | Kiểm tra xem còn tín hiệu nào sau khi đã biết máy có vượt ngưỡng hay không. |
| 4 | Huấn luyện hai phiên bản HGB trên cùng cách chia | Đo riêng tác dụng của bảy cột bổ sung. |
| 5 | Chốt ngưỡng trên A rồi đánh giá trên B | Tránh dùng nhãn B để điều chỉnh quyết định. |

## Khuyến nghị

Giữ **HGB gốc với 24 đầu vào** làm mô hình chính. Đây là phương án đã chọn trước lần so sánh cuối. Bản 31 đầu vào là thí nghiệm mở rộng có giá trị giải thích cách tìm đặc trưng. Trên A, nó chỉ thắng một trong ba cách chia dữ liệu. Trên B, hai phiên bản đưa ra cùng quyết định ở 5.999 trong 6.000 dòng.

**Cách đọc** · Trang 2 phân tích dữ liệu. Trang 3 trình bày ngưỡng cơ học. Trang 4 giải thích cách tìm công thức. Trang 5 mô tả huấn luyện và kiểm chứng. Trang 6 phân tích kết quả trên B.

---

# 01 · Dữ liệu và sự khác biệt giữa hai dây chuyền

Mỗi dòng là một quan sát của máy trước ca cần dự báo. Nhãn 1 nghĩa là máy hỏng trong ca kế tiếp. Phân tích giả định cả bảy đầu vào đều đã có lúc lập danh sách kiểm tra. Tệp không có mã máy hay thời điểm đo để xác nhận tính độc lập giữa các dòng.

| Dữ liệu | Số dòng | Ca hỏng | Tỷ lệ hỏng | Mục đích |
|---|---:|---:|---:|---|
| Dây chuyền A | 14.000 | 1.031 | 7,36% | Học và chọn mô hình |
| Dây chuyền B | 6.000 | 477 | 7,95% | Đánh giá chuyển dây chuyền |

Cả hai tập đều không thiếu đầu vào và không có dòng trùng hoàn toàn trên bảy biến. Giữ nguyên tỷ lệ hỏng thực khi đánh giá. Trên A, dự báo mọi máy đều bình thường vẫn đạt 92,64% độ chính xác nhưng bỏ sót toàn bộ ca hỏng. Vì vậy, dùng **F1 của lớp hỏng** làm tiêu chí chính theo rubric và báo cáo riêng hai loại lỗi.

## Những biến nào thay đổi nhiều nhất?

PSI so sánh tỷ lệ quan sát trong các khoảng chia theo phân vị A. Quy ước PSI dưới 0,10 là nhỏ, từ 0,10 đến dưới 0,25 là nhẹ và từ 0,25 là mạnh. KS D đo khoảng cách lớn nhất giữa hai phân phối tích lũy. Các mức PSI là quy ước phân tích.

| Đại lượng | Trung bình A | Trung bình B | PSI | KS D |
|---|---:|---:|---:|---:|
| Nhiệt độ môi trường (K) | 299,99 | 302,51 | 1,080 | 0,428 |
| Nhiệt độ quy trình (K) | 309,98 | 311,89 | 0,550 | 0,307 |
| Chênh nhiệt (K) | 9,99 | 9,38 | 0,319 | 0,227 |
| Tốc độ quay (rpm) | 1.540,26 | 1.610,22 | 0,155 | 0,168 |
| Mômen (Nm) | 39,94 | 36,57 | 0,119 | 0,139 |
| Độ mòn (phút) | 126,95 | 126,58 | 0,001 | 0,009 |
| Công suất (W) | 6.442,47 | 6.167,75 | 0,023 | 0,061 |
| Mòn × mômen (phút·Nm) | 5.071,92 | 4.644,53 | 0,019 | 0,057 |

Bộ phân biệt nguồn đạt ROC-AUC 0,8235. Nhiệt độ môi trường đóng góp nhiều nhất. Chênh nhiệt loại được phần tăng chung của hai cảm biến nhưng vẫn dịch mạnh. Tốc độ tăng trong khi mômen giảm, giúp giải thích vì sao phân phối công suất ổn định hơn.

**Quyết định** · Thử hiệu chỉnh ngưỡng bằng cách tăng trọng số mẫu A giống B trong thí nghiệm ban đầu. Với Random Forest, F1 trên B đạt 0,7746 so với 0,7771 khi chỉ hiệu chỉnh trên A. Bản HGB cuối dùng ngưỡng học trên A. Không giả định rằng mọi biến có PSI cao đều phải bỏ.

---

# 02 · Từ bảy biến gốc đến 24 đầu vào

## Mã hóa và tạo đại lượng cơ học

Giữ năm số đo liên tục. Tách hạng sản phẩm L/M/H và ca Sáng/Chiều/Đêm thành sáu cột nhị phân theo danh mục trong đề. Cách mã hóa này tránh áp đặt thứ tự số học lên ca làm việc. Với cây quyết định, giữ các số đo ở đơn vị gốc để dễ đọc ngưỡng.

| Biến mới | Công thức | Lý do sử dụng |
|---|---|---|
| Chênh nhiệt ΔT | Nhiệt quy trình − nhiệt môi trường | Xét khả năng tản nhiệt trong điều kiện môi trường hiện tại. |
| Công suất P | Mômen × rpm × 2π/60 | Chuyển rpm thành rad/s và nhận diện cả hai cực công suất. |
| Tải trên dao L | Độ mòn × mômen | Biểu diễn trường hợp dao đã mòn còn phải chịu mômen lớn. |

Trong phép so sánh riêng trên 11.200 dòng A, cùng HGB, bốn fold và ngưỡng 0,5, thêm ba biến trên nâng F1 từ 0,5962 lên 0,7215. Đây là kết quả của giai đoạn sàng lọc, dùng phân hoạch khác với đánh giá cuối.

## Học các ngưỡng từ dữ liệu A

Tìm điểm chia làm giảm độ hỗn tạp Gini theo hướng tập trung ca hỏng ở phần đuôi. Học lần lượt độ mòn, công suất và tản nhiệt. Tạm loại các dòng đã kích hoạt cơ chế trước khi ước lượng cơ chế tiếp theo để giảm chồng lấn. HGB cuối vẫn học trên toàn bộ phần huấn luyện.

| Điều kiện | Ngưỡng khi học đủ 14.000 dòng | Biên tương đối |
|---|---|---|
| Công suất thấp | P < 2.601,06 W | 1 − P/2.601,06 |
| Công suất cao | P > 11.499,30 W | P/11.499,30 − 1 |
| Tản nhiệt | ΔT < 8,60 K và rpm < 1.379,7 | min(1 − ΔT/8,6 ; 1 − rpm/1.379,7) |
| Mòn dao | Mòn > 243,95 phút | Mòn/243,95 − 1 |
| Quá tải | L vượt ngưỡng theo hạng sản phẩm | L/ngưỡng hạng − 1 |

Ngưỡng tải lần lượt là **12.800, 13.900 và 14.700 phút·Nm** cho L, M và H. Tìm trên lưới bước 100, ràng buộc ngưỡng tăng không giảm theo hạng. Tối đa hóa số ca hỏng phát hiện thêm trừ 0,4 lần số cảnh báo thêm. Hệ số 0,4 là lựa chọn thử nghiệm.

Mỗi cơ chế tạo một biên và một cờ bằng 1 khi biên dương. Tổng cộng có **5 + 6 + 3 + 5 + 5 = 24 cột**. Các ngưỡng này là ước lượng thống kê, chưa được xác nhận là giới hạn vận hành an toàn.

---

# 03 · Tìm bảy đặc trưng bổ sung

**Giả thuyết** · Hai máy cùng vượt ngưỡng mòn vẫn có thể chịu tải rất khác nhau. Ta tìm các công thức giải thích khác biệt còn lại bên trong từng vùng rủi ro.

## Xác định phần cần giải thích

Trên toàn bộ A, nhóm không vượt ngưỡng có 256 ca hỏng trong 13.043 dòng (1,96%). Nhóm vượt ít nhất một ngưỡng có 775 ca hỏng trong 957 dòng (80,98%). Lấy tỷ lệ của nhóm làm mức nền, sau đó tính phần dư bằng **nhãn thật trừ mức nền**.

Một máy hỏng dù không vượt ngưỡng có phần dư khoảng +0,9804. Một máy vượt ngưỡng nhưng vẫn hoạt động có phần dư khoảng −0,8098. Hai trường hợp này tạo tín hiệu để tìm công thức mới. Phần dư chỉ dùng khi học. Khi dự báo, mô hình chỉ cần đầu vào của máy.

## Sinh và chọn công thức

1. Chuẩn hóa năm số đo và ba biến cơ học bằng trung bình và độ lệch chuẩn của phần học. Nhờ vậy rpm không lấn át nhiệt độ chỉ vì khác thang đo.
2. Với 28 cặp u, v, tạo tích, trị tuyệt đối của hiệu, min và max. Với mỗi biến thứ ba w khác hai biến trước, thêm (u + v)/(1 + |w|), (u − v) × w và uv + w. Tổng số ứng viên là 28 × (4 + 6 × 3) = **616**.
3. Chuẩn hóa từng biểu thức. Chọn biểu thức có tích vô hướng với phần dư lớn nhất về trị tuyệt đối. Ước lượng lại các hệ số bằng hồi quy Ridge với mức phạt 10, cập nhật phần dư rồi lặp đến sáu biểu thức. Đây là tìm kiếm tham lam trong thư viện hữu hạn.

| Thứ tự | Biểu thức được chọn khi học đủ A | Hệ số Ridge |
|---|---|---:|
| 1 | max(process, load) | +0,001341 |
| 2 | (wear − load) × delta | +0,003824 |
| 3 | (power − load) × torque | −0,006623 |
| 4 | rpm × torque + power | +0,004397 |
| 5 | process × rpm + delta | +0,003044 |
| 6 | (wear − load) × torque | −0,003619 |

process là nhiệt quy trình, wear là độ mòn, torque là mômen, delta là ΔT, power là P và load là tải trên dao. Mọi toán hạng đều đã chuẩn hóa. Các công thức mô tả tương tác thống kê, không phải phương trình vật lý.

**Cột thứ 31** là tổng sáu biểu thức sau chuẩn hóa lần hai, mỗi biểu thức nhân hệ số tương ứng. HGB nhận 24 cột gốc, sáu biểu thức và tổng này. Các hệ số trong bảng thuộc bước Ridge, không đo mức quan trọng của biến trong HGB.

---

# 04 · Huấn luyện và kiểm chứng

## Vì sao chọn HGB?

HistGradientBoosting (HGB) kết hợp nhiều cây nhỏ, cây sau học cách giảm sai số của các cây trước. Cách này phù hợp với những điều kiện như chênh nhiệt thấp đồng thời tốc độ quay thấp. Dùng cùng cấu hình HGB cho cả hai phiên bản giúp tách tác dụng của các công thức khỏi thay đổi thuật toán.

| Thiết lập | Giá trị | Lý do |
|---|---|---|
| Số vòng và tốc độ học | 60 vòng, 0,1 | Giữ ngân sách học cố định khi so sánh. |
| Số lá tối đa | 15 mỗi cây | Giới hạn độ phức tạp khi ca hỏng ít. |
| Trọng số lớp | balanced | Tăng ảnh hưởng của lớp hỏng trong hàm mất mát. |
| Dừng sớm | Tắt | Giữ cùng số vòng cho các thí nghiệm. |
| Ngưỡng cảnh báo cuối | 0,60 cho cả hai bản | Tối ưu F1 bằng dự báo ngoài mẫu trên A. |

Điểm HGB đã dùng trọng số lớp. Điểm 0,60 không có nghĩa xác suất hỏng thực tế bằng 60%. Muốn dự toán chi phí dựa trên xác suất, cần kiểm tra hiệu chuẩn riêng.

## Giữ nhãn đánh giá ngoài quá trình học

Chia A thành năm fold phân tầng. Mỗi lượt giữ riêng một fold để đánh giá. Trong bốn fold còn lại, dùng ba fold trong để chọn ngưỡng. Mỗi lần fit đều học lại ngưỡng cơ học, thống kê chuẩn hóa, mức nền và sáu công thức. Cách làm này ngăn việc dùng nhãn của dòng đánh giá để tạo công thức cho chính dòng đó.

Quét ngưỡng 0,05 đến 0,95 theo bước 0,05. Nếu có nhiều ngưỡng trong khoảng 0,001 F1 so với đỉnh, ưu tiên ngưỡng gần 0,5 nhất. Sau khi chọn phương án, lặp lại quy trình ba fold trên toàn bộ A để chốt ngưỡng rồi huấn luyện lại trên 14.000 dòng.

| Seed chia A | HGB 24 cột | HGB 31 cột | Chênh lệch F1 |
|---|---:|---:|---:|
| 2026 · lần chính | 0,777051 | 0,776660 | −0,000391 |
| 501 | 0,776435 | 0,776826 | +0,000391 |
| 730 | 0,775428 | 0,775038 | −0,000390 |

**Đánh giá độ ổn định** · Ba lần chia dùng lại cùng dữ liệu. Công thức xuất hiện nhiều nhất là (wear − load) × delta, được chọn ở 7/15 lần fit ngoài. Sự thay đổi này cho thấy không nên xem sáu công thức cuối là một bộ quy luật cố định. Các thí nghiệm trước đã khám phá nhiều lần trên A nên kết quả vẫn có tính thăm dò.

---

# 05 · Kết quả trên dây chuyền B

Sau khi chốt ngưỡng, lưu dự báo theo thứ tự 6.000 dòng B rồi đối chiếu nhãn. B có 477 ca hỏng. Nhãn B từng được xem trong thí nghiệm ban đầu, nên kết quả này là so sánh hồi cứu. Cần một giai đoạn mới để đánh giá độc lập.

| Chỉ số | HGB 24 cột | HGB + Symbolic 31 cột |
|---|---:|---:|
| F1 lớp hỏng | 0,78176 | **0,78261** |
| Precision · tỷ lệ cảnh báo đúng | 81,08% | 81,26% |
| Recall · tỷ lệ ca hỏng phát hiện được | 75,47% | 75,47% |
| ROC-AUC | 0,87373 | 0,86913 |
| AUC-PR · tích phân hình thang | 0,65892 | 0,66762 |
| Số cảnh báo | 444 | 443 |
| Phát hiện đúng / bỏ sót | 360 / 117 | 360 / 117 |
| Báo nhầm / xác định đúng bình thường | 84 / 5.439 | 83 / 5.440 |

F1 là trung bình điều hòa của precision và recall. Với bản 31 cột, F1 = 2 × 360 / (2 × 360 + 83 + 117) = 0,78261. AUC-PR tăng trong khi ROC-AUC giảm. Hai thước đo tóm tắt khả năng xếp hạng trên nhiều ngưỡng, nên có thể thay đổi theo hướng khác với F1 tại ngưỡng đã chọn.

## Một dòng duy nhất làm thay đổi F1

> **Dòng có chỉ số 4.904 trong tệp dự báo, đếm từ 0**  
> Máy chạy ca sáng, sản phẩm hạng H. Nhiệt độ môi trường 301,94 K, nhiệt quy trình 311,87 K, tốc độ 1.584,9 rpm, mômen 19,35 Nm và độ mòn 167,7 phút. Không có điều kiện vật lý nào bị vượt.  
> HGB gốc cho điểm **0,6296**, vượt 0,60 nên phát cảnh báo. Bản Symbolic cho **0,4630** nên không cảnh báo. Nhãn thực tế là 0. So sánh này chưa xác định được công thức nào gây ra thay đổi.

## Ý nghĩa đối với bảo trì

Bản mở rộng giảm một lần kiểm tra nhầm nhưng vẫn bỏ sót 117 trong 477 ca. Quy tắc vật lý đơn thuần cũng cho cùng 6.000 quyết định với bản Symbolic. Giữ HGB gốc làm phương án chính, dùng quy tắc để đối chiếu và theo dõi các cảnh báo gần ngưỡng. Trước khi thay đổi lịch bảo trì, cần xác nhận năng lực kiểm tra theo ca và chi phí bỏ sót.

**Đối chiếu** · Phiên MLflow assessment kiểm tra lại 6.000 quyết định từ pipeline đã lưu. Dữ liệu B từng được đánh giá trước đây nên lần chạy này chỉ xác nhận khả năng tái lập.
