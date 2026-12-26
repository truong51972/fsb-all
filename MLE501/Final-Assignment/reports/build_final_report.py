import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
plt.rcParams.update({'pdf.fonttype':42,'font.family':'DejaVu Sans'})
f=plt.figure(figsize=(8.27,11.69))
navy='#102D43'
teal='#006D64'
def label(y,s,size=10,b=False,x=.066,col=navy):
 f.text(x,1-y,s,fontsize=size,color=col,weight='bold' if b else 'normal',va='top',linespacing=1.48)
def box(x,y,w,h,color):
 f.add_artist(Rectangle((x,1-y-h),w,h,transform=f.transFigure,color=color,zorder=-1))
label(.045,'MLE501     /     MACHINE LEARNING                                  BÁO CÁO CUỐI KHÓA',9,True,col=teal)
label(.083,'Dự báo hỏng máy CNC trong ca kế tiếp',21,True)
label(.131,'Dây chuyền B có 477 ca hỏng trong 6.000 quan sát (7,95%). Ở ngưỡng 0,65,\nHGB vật lý dùng OOF có trọng số, phát 443 cảnh báo và phát hiện 360 ca hỏng.',11)
box(.065,.19,.87,.093,'#E6F4F1')
for i,(s,l) in enumerate([('0,7826','F1 trên B'),('81,26%','Precision'),('75,47%','Recall'),('117','Ca bỏ sót')]):
 x=.085+.215*i
 label(.205,s,17,True,x,teal)
 label(.243,l,9,False,x)
label(.31,'01    Điều gì thay đổi khi chuyển dây chuyền?',13,True)
label(.345,'A có 1.031 ca hỏng trên 14.000 dòng (7,36%). Ở B, nhiệt độ môi trường tăng trung bình\n2,51 K (PSI 1,080), chênh nhiệt giảm 0,60 K (PSI 0,319). Tốc độ tăng và mômen giảm,\ncông suất ít dịch chuyển (PSI 0,023). Mô hình phân biệt nguồn đạt ROC-AUC 0,8146.\nHoán vị nhiệt độ môi trường làm AUC giảm nhiều nhất, khoảng 0,2525.')
label(.434,'02    Từ tín hiệu cơ học đến quyết định kiểm tra',13,True)
label(.47,'Trên A, thêm chênh nhiệt, công suất và mòn × mômen nâng F1 ngoài fold của HGB từ\n0,6150 lên 0,7348 tại ngưỡng 0,50. Học thêm giới hạn mòn, công suất, tản nhiệt và tải\ntheo hạng sản phẩm trong từng fold nâng F1 lên 0,7699. Mỗi mô hình có ngưỡng riêng\ntừ ba fold phân tầng. Ba mô hình đối chứng dùng RandomizedSearchCV theo AP.')
rows=[['Kết quả trên B','Ngưỡng','ROC-AUC','PR-AUC','F1','Nhầm','Bỏ sót'],
['Logistic','0,70','0,7413','0,2397','0,3086','548','290'],
['Random Forest','0,60','0,8904','0,6915','0,7822','85','116'],
['HGB tinh chỉnh','0,70','0,8654','0,6579','0,7655','89','126'],
['HGB vật lý','0,65','0,8737','0,6589','0,7826','83','117']]
for i,row in enumerate(rows):
 y=.559+.028*i
 box(.065,y,.87,.028,[navy,'#F1F5F8','#FFFFFF','#F1F5F8','#DDF2EB'][i])
 for x,v in zip([.076,.319,.436,.563,.682,.765,.856],row):
  label(y+.007,v,8.6,i in [0,4],x,'white' if not i else navy)
label(.713,'03    Trọng số có giúp phát hiện thêm ca hỏng?',13,True)
label(.747,'Ba đối chứng dùng ngưỡng OOF thường. HGB vật lý dùng tỷ số mật độ B/A để chọn\nngưỡng trên A. Từ 0,60 lên 0,65, F1 OOF có trọng số tăng từ 0,7975 lên 0,7993. Trên B,\ncác ngưỡng 0,50, 0,60 và 0,65 lần lượt báo nhầm 87, 84 và 83 lần, cùng bỏ sót 117 ca.\nNhóm chọn 0,65 sau khi xem B. Lợi ích một cảnh báo cần được xác nhận trên dữ liệu mới.')
label(.839,'Thử nghiệm tại xưởng',11,True,col=teal)
label(.867,'Ưu tiên kiểm tra dao, tải và làm mát trước ca. B đã được xem ở các vòng trước. Khoảng\nbootstrap 95% của F1 là 0,7554–0,8097, giả định các dòng độc lập. Cần ghi mã máy, thời\ngian và chi phí bỏ sót để kiểm định trên giai đoạn B mới trước khi tự động hóa quyết định.',9.7)
label(.955,'Nguồn   •   train.csv và test.csv của đề MLE501     /     PR-AUC tính theo quy tắc hình thang',8,col=teal)
from matplotlib.backends.backend_pdf import PdfPages
from pathlib import Path

pdf = PdfPages(Path(__file__).resolve().parents[1]/'final/Bao_cao_tom_tat.pdf',
               metadata={'Title':'Dự báo hỏng máy CNC • Kết quả và phương pháp', 'Author':'MLE501'})
def save(i):
    label(.955,f'{i} / 5',8,True,.887,teal)
    f.canvas.draw()
    for t in f.texts:
        b=t.get_window_extent().transformed(f.transFigure.inverted())
        if b.x1>.948:
            print(i,round(b.x1,3),t.get_text()[:45])
    pdf.savefig(f)
    plt.close(f)

def start(section,title,source):
    global f
    f=plt.figure(figsize=(8.27,11.69))
    label(.045,'MLE501     /     PHƯƠNG PHÁP                                        '+section,9,True,col=teal)
    label(.083,title,20,True)
    label(.955,'Đọc cùng notebook    /    '+source,8,col=teal)

def topic(y,title,body):
    label(y,title,12.5,True)
    label(y+.034,body,10.1)

def note(y,title,body):
    box(.065,y,.87,.123,'#E6F4F1')
    label(y+.016,title,10.5,True,.083,teal)
    label(y+.047,body,9.5,False,.083)

def table(y,cols,rows):
    for i,row in enumerate(rows):
        top=y+.033*i
        box(.065,top,.87,.033,navy if not i else ['#F1F5F8','white'][i%2])
        for x,v in zip(cols,row):
            label(top+.009,v,9.2,i==0,x,'white' if not i else navy)

save(1)
start('DỮ LIỆU','Vì sao cần so sánh hai dây chuyền?','Mục 1 và 3.1–3.2   •   Khám phá dữ liệu, PSI, KS và mô hình phân biệt nguồn')
topic(.149,'Mỗi dòng dữ liệu trả lời câu hỏi nào?',
'''Trước ca sản xuất, đội bảo trì biết hai nhiệt độ, tốc độ quay, mômen, độ mòn dao, hạng
sản phẩm và ca làm việc. Nhóm dùng bảy thông tin này để dự báo máy có hỏng trong
ca kế tiếp hay không. Trên A, nếu luôn dự đoán máy bình thường, độ chính xác vẫn đạt
92,64% nhưng bỏ sót cả 1.031 ca hỏng. Vì vậy nhóm theo dõi cả hai loại sai lầm.''')
topic(.292,'Dữ liệu nào được dùng ở từng bước?',
'''Nhóm kiểm tra giá trị thiếu, dòng trùng, phân phối và tương quan. Mô hình học từ
14.000 dòng có nhãn trên A. Bảy đầu vào của 6.000 dòng B giúp đo dịch chuyển và
ước lượng trọng số. Notebook chỉ đọc nhãn hỏng của B khi đánh giá ở mục 5.''')
topic(.413,'Hai chỉ số đo sự dịch chuyển',
'''PSI so sánh tỷ lệ mẫu trong 10 khoảng chia theo A. Nhóm quy ước dưới 0,10 là nhỏ,
từ 0,10 đến dưới 0,25 là nhẹ và từ 0,25 là mạnh. KS D đo khoảng cách lớn nhất giữa
hai đường phân phối tích lũy. Với mẫu lớn, cần xem cả độ lớn của chênh lệch.''')
table(.537,[.08,.417,.551,.68,.808],[
['Biến','TB A','TB B','PSI','KS D'],
['Nhiệt độ môi trường (K)','299,99','302,51','1,080','0,428'],
['Nhiệt độ quy trình (K)','309,98','311,89','0,550','0,307'],
['Tốc độ quay (rpm)','1.540','1.610','0,155','0,168'],
['Mômen xoắn (Nm)','39,94','36,57','0,119','0,139'],
['Độ mòn dao (phút)','126,95','126,58','0,001','0,009']])
note(.777,'Có thể nhận ra dây chuyền chỉ từ cảm biến không?',
'''Random Forest đoán nguồn A hay B đạt ROC-AUC 0,8146 trên 25% dữ liệu giữ lại.
Xáo trộn nhiệt độ môi trường làm AUC giảm 0,2525, nhiều nhất trong bảy biến.
Biến này giúp nhận ra nguồn dữ liệu. Chưa thể kết luận nó gây hỏng máy.''')
save(2)

start('ĐẶC TRƯNG','HGB vật lý học gì từ cảm biến?','Mục 2, 4 và 4.1   •   Tạo biến, kiểm chứng và học giới hạn vận hành')
topic(.145,'Ba phép tính giúp mô hình nhìn thấy tương tác',
'''Hai máy có cùng mômen nhưng quay ở tốc độ khác nhau sẽ có công suất khác nhau.
Nhóm tính sẵn các đại lượng cơ học để cây quyết định có thể tách các vùng rủi ro
trực tiếp, thay vì phải ghép nhiều điều kiện trên từng cảm biến.''')
table(.268,[.079,.297,.647],[
['Biến mới','Cách tính','Điều cần kiểm tra'],
['Chênh nhiệt','Nhiệt quy trình − môi trường','Điều kiện làm mát'],
['Công suất (W)','Mômen × rpm × 2π / 60','Công suất quá thấp hoặc cao'],
['Tải mòn','Số phút mòn × mômen','Dao đã mòn chịu tải lớn']])
topic(.433,'Từ bảy cột ban đầu đến 24 đầu vào',
'''Nhóm giữ 5 biến số và mã hóa hạng sản phẩm, ca làm việc thành 6 cột 0/1. Cộng
3 đại lượng trên được 14 cột. Với mỗi điều kiện rủi ro, nhóm thêm khoảng cách tương
đối tới giới hạn và một cờ 0/1 cho biết đã vượt giới hạn hay chưa. Năm điều kiện gồm
công suất thấp, công suất cao, làm mát kém, dao mòn và tải mòn cao theo hạng.''')
topic(.582,'Giới hạn được học như thế nào?',
'''Nhóm tìm điểm chia giúp tách vùng có tỷ lệ hỏng cao theo độ lợi Gini. Khi học trên
toàn A, các mốc là 243,95 phút mòn, công suất ngoài khoảng 2.601–11.499 W, hoặc
chênh nhiệt dưới 8,60 K cùng tốc độ dưới 1.379,7 rpm. Với tải mòn, nhóm giả định
dung sai tăng theo hạng L, M, H và học được các mốc 12.800, 13.900, 14.700 phút·Nm.
Mỗi vòng kiểm định học lại các mốc từ phần huấn luyện để tránh lộ nhãn.''')
note(.77,'Thêm biến có ích đến đâu?',
'''Giữ cùng HGB, cùng ba phần chia A và ngưỡng 0,50. F1 ngoài fold tăng từ 0,6150
lên 0,7348 khi thêm ba biến cơ học, rồi lên 0,7699 khi thêm khoảng cách và cờ.
Các mốc trên là dấu hiệu thống kê. Xưởng cần xác minh trước khi dùng cho an toàn.''')
save(3)
start('HUẤN LUYỆN','Vì sao chọn ngưỡng 0,65?','Mục 3.3 và 4.2–4.3   •   Trọng số, kiểm định chéo và lựa chọn ngưỡng')
topic(.143,'Ba cách học để kiểm tra ba giả thuyết',
'''Logistic Regression kiểm tra xem tổng có trọng số của các đầu vào có đủ
để xếp hạng rủi ro. Random Forest lấy trung bình nhiều cây để nhận diện tương tác.
HistGradientBoosting (HGB) chia giá trị thành các khoảng rồi thêm cây nối tiếp để
giảm sai số của tập cây trước. HGB vật lý dùng 60 vòng, mỗi cây tối đa 15 lá.''')
topic(.286,'So sánh mô hình và tạo dự báo ngoài fold (OOF)',
'''Nhóm chia A thành ba phần có tỷ lệ hỏng gần nhau. Mỗi lượt học trên hai phần, dự báo
phần còn lại. Sau ba lượt, mỗi dòng có một điểm từ mô hình chưa học dòng đó. Bộ
chuẩn hóa của các đối chứng cũng chỉ học trên phần huấn luyện. HGB vật lý dùng
thang đo gốc và giữ cấu hình nghiên cứu.''')
label(.423,'''RandomizedSearchCV thử 6 cấu hình cho mỗi mô hình đối chứng. Nhóm chọn theo
Average Precision (AP) để đánh giá xếp hạng trước khi đặt ngưỡng. Vì dùng lại các
fold khi tinh chỉnh, điểm OOF của đối chứng chỉ dùng cho quá trình phát triển.''',10.1)
topic(.531,'Hai loại trọng số giải quyết hai vấn đề khác nhau',
'''Khi học dự báo hỏng, trọng số lớp cân bằng giúp mô hình chú ý hơn đến nhóm hỏng
ít gặp. Khi chọn ngưỡng, nhóm tăng trọng số những dòng A có điều kiện giống B.
Gọi s là xác suất một dòng thuộc B do mô hình phân biệt nguồn dự báo ngoài fold.''')
box(.065,.65,.87,.052,'#F1F5F8')
label(.665,'Trọng số chuyển miền   w = min(10,  s / (1 − s) × 14.000 / 6.000)',10.6,True,.093,teal)
label(.716,'''Ví dụ, s = 0,60 cho w = 3,5. Dòng này đóng góp gấp 3,5 lần dòng có w = 1 khi tính F1
có trọng số. Mức trần 10 hạn chế ảnh hưởng của vài dòng. Cỡ mẫu hiệu dụng còn 4.290.''',9.8)
note(.793,'Từ điểm rủi ro đến cảnh báo',
'''Nhóm thử các ngưỡng 0,05 đến 0,95, bước 0,05. Trong nhóm cách F1 tốt nhất
tối đa 0,001, chọn ngưỡng gần 0,50 nhất. Ngưỡng thường là 0,60, có trọng số là 0,65.
Điểm từ 0,65 trở lên tạo cảnh báo. Điểm 0,65 chưa có nghĩa là xác suất hỏng 65%.''')
save(4)

start('ĐÁNH GIÁ','Đọc kết quả để quyết định bảo trì','Mục 5 và 6   •   Ma trận nhầm lẫn, bootstrap và đề xuất kiểm định')
topic(.145,'Nếu áp dụng ngưỡng 0,65 cho toàn bộ dây chuyền B',
'''Trong 6.000 quan sát, nhóm sẽ chuyển 443 cảnh báo cho tổ bảo trì. Có 360 cảnh báo
đúng và 83 báo nhầm. Trong số 5.557 dòng còn lại, có 117 ca hỏng bị bỏ sót.''')
table(.24,[.08,.357,.588,.824],[
['Thực tế','Có cảnh báo','Không cảnh báo','Tổng'],
['Hỏng','360  (TP)','117  (FN)','477'],
['Bình thường','83  (FP)','5.440  (TN)','5.523'],
['Tổng','443','5.557','6.000']])
topic(.409,'Đội bảo trì cần đọc chỉ số nào?',
'''Precision trả lời “Trong các cảnh báo, bao nhiêu là đúng?” với 360/443 = 81,26%.
Recall trả lời “Trong các ca hỏng, phát hiện được bao nhiêu?” với 360/477 = 75,47%.
F1 là trung bình điều hòa của hai tỷ lệ, bằng 2 × 360 / (2 × 360 + 83 + 117) = 0,7826.
F1 chưa phản ánh chi phí thực tế của một lần dừng máy so với một lần kiểm tra.''')
topic(.556,'Vì sao Random Forest xếp hạng tốt hơn nhưng F1 thấp hơn?',
'''ROC-AUC và PR-AUC tổng hợp hiệu năng qua nhiều ngưỡng. F1 đo tại một ngưỡng
cụ thể. Random Forest có PR-AUC 0,6915 so với 0,6589 của HGB vật lý. Ở ngưỡng
OOF thường 0,60, RF bắt thêm một ca nhưng báo nhầm thêm hai lần. Nếu xưởng
chỉ kiểm tra được một số máy mỗi ca, cần so sánh hai danh sách dài bằng nhau.''')
topic(.701,'Một báo nhầm ít hơn có đủ thuyết phục?',
'''Nhóm lấy mẫu lại 2.000 lần, giữ tỷ lệ lớp và dùng cùng các dòng cho hai ngưỡng.
Khoảng bootstrap 95% của chênh lệch F1 giữa 0,65 và 0,60 là [0,0000, 0,0026].
Khoảng này chứa 0. Việc lấy mẫu lại chưa tính sai khác giữa máy hoặc lần huấn luyện.''')
box(.065,.821,.87,.089,'#E6F4F1')
label(.835,'Bước kiểm chứng tại xưởng',10.5,True,.083,teal)
label(.862,'''Giữ ngưỡng 0,65, chạy thử song song trên giai đoạn B mới. Ghi mã máy, thời gian,
kết quả kiểm tra và chi phí. Dùng cảnh báo để ưu tiên kiểm tra, tránh tự động dừng máy.''',9.4,False,.083)
save(5)
pdf.close()
