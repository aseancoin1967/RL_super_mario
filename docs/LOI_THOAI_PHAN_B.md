# Lời thoại 2 slide phần B (khoảng 3 phút)

Đọc to, không cần thuộc từng chữ. Chữ **đậm** là chỗ nên nhấn giọng. [Trong ngoặc vuông] là động tác hoặc ghi chú, không đọc.

---

## Slide 1: Thử 15 kiến trúc và 2 tổ hợp, cái gì thật sự quan trọng? (khoảng 1 phút 45)

Em là B, phụ trách mạng và huấn luyện.

Câu hỏi của phần em là: vì sao nhóm dùng mạng Nature-CNN, mà không dùng mạng khác? Thay vì trả lời "vì người ta hay dùng", em thử **15 biến thể**. Mỗi lần **chỉ đổi đúng một thứ** so với mạng gốc, và **ghi dự đoán vào bảng trước khi chạy**. Tất cả học trên màn 1-1, 3 triệu bước. Thước đo là số bước để tỉ lệ chạm cờ đạt 90%. Càng ít bước thì học càng nhanh.

[Chỉ vào biểu đồ] Mỗi chấm là một lần chạy. Hàng trên cùng là mạng gốc, chạy 3 seed. Thầy để ý là chính mạng gốc đã lệch nhau tới **gần nửa triệu bước** giữa các seed: từ 0,93 đến 1,41 triệu. Nên một biến thể chạy 1 lần mà nhanh hơn một chút thì chưa nói được gì.

Kết quả có 3 ý:

**Một**, bỏ tích chập thì hỏng hẳn. Mạng chỉ có lớp kết nối đầy đủ, dù nhiều tham số gấp 8 lần, vẫn **không qua được màn nào, 0 trên 20**.

**Hai**, phần lớn các thay đổi khác không tạo khác biệt: số nút lớp ẩn 128, 256 hay 1024, LayerNorm, tách 2 mạng riêng, CoordConv, Attention đều nằm trong dao động của mạng gốc. Nghĩa là 512 nút không phải con số đặc biệt, chỉ là đủ dùng.

**Ba**, chỉ có **IMPALA**, một mạng sâu hơn có khối dư, là **nhanh hơn cả 3 seed của mạng gốc**. Trung bình nó cần khoảng **62% số bước**. Với 3 seed mỗi bên, xác suất để chuyện này xảy ra do may là **1 trên 20, tức p bằng 0,05**.

Sau đó em **ghép** lên IMPALA 3 thứ có xu hướng tốt khi thử riêng: SiLU, đưa thêm hiệu giữa các khung hình, và bỏ thưởng entropy. Bản ghép này, K3, **nhanh hơn cả 3 seed của IMPALA**, cũng p bằng 0,05. Nó chỉ cần khoảng **41% số bước** của mạng mẫu. Nhưng vì đổi 3 thứ cùng lúc nên em **không tách được** thứ nào góp bao nhiêu.

Em đem B16 và K3 sang màn khó, mỗi bản 1 seed. Ở 6-1 chúng vẫn nhanh hơn mạng mẫu. Nhưng ở 4-2, mạng mẫu thắng **16 trên 20**, còn B16 và K3 **0 trên 20**. K3 bỏ thưởng khám phá nên kẹt ở một chỗ. B16 thì học được một đường chạy trên trần, đi quá lối ra rồi đứng chờ hết giờ, vì càng sang phải càng được thưởng. Nên lợi thế ở màn dễ **không tự mang sang màn khó**.

Ngoài ra em có 5 dự đoán bị sai, trong đó có K3: em dự đoán ghép sẽ không nhanh thêm. Nhóm **giữ nguyên trong bảng**, không sửa lại cho khớp kết quả.

---

## Slide 2: Vì sao SiLU nhanh hơn? Một giả thuyết bị chính dữ liệu bác (khoảng 1 phút 30)

Ở seed 1, hàm kích hoạt SiLU và GELU nhanh hơn ReLU khá rõ. Em muốn biết **vì sao**, nên không chỉ nhìn đường cong học mà **đo bên trong mạng**.

Ảnh đầu vào toàn số không âm. Nên một bộ lọc ở lớp đầu có tổng trọng số âm thì ra số âm với **mọi** ảnh. Với ReLU, bộ lọc đó ra 0, đạo hàm bằng 0, nên **chết vĩnh viễn**. Em đo được ReLU có **31 đến 44%** bộ lọc như vậy, còn SiLU và GELU là **0%**.

Nghe rất hợp lý. Nhưng em **kiểm tra bằng thí nghiệm**: LeakyReLU giữ nguyên hình dạng ReLU, chỉ khác là bộ lọc không chết. Nếu "bộ lọc chết" là nguyên nhân thì LeakyReLU phải nhanh như SiLU. Em ghi dự đoán trước: khoảng 0,8 triệu bước. Kết quả: **1,5 triệu**, còn chậm hơn cả ReLU. Vậy **giả thuyết bị bác**. Bộ lọc chết chỉ là **tương quan**, chưa phải nguyên nhân.

Bài học quan trọng nhất của phần em là về **số seed**. Với 2 seed mỗi bên, dù kết quả đẹp đến đâu cũng **không bao giờ** chứng minh được ở mức 0,05. Lúc có 2 seed, SiLU trông như nhanh hơn rõ. Em chạy thêm seed 3 thì thấy **chính mạng gốc seed 3 cũng nhanh**, và SiLU chỉ còn là **xu hướng, p bằng 0,1**. Chỉ IMPALA vẫn đứng vững.

Em ghi trước là chạy 3 seed, nên em **không chạy thêm để ép p cho đẹp**.

Phần em xong ạ.

---

## Nếu bị hỏi ngay sau khi nói (trả lời ngắn)

- **"Vậy sao bản nộp không dùng IMPALA?"** Bản nộp được huấn luyện trước thí nghiệm này và đã đạt 100% ở cả 3 màn. IMPALA nhanh hơn về số bước học, không phải về điểm, vì điểm đã tối đa. Ở 4-2 các bản có IMPALA của em không hơn mạng mẫu: B16 và K3 0/20, K3e 15/20, mạng mẫu 16/20.
- **"Cái nào trong 3 thứ làm K3 nhanh?"** Em không tách được. So với bản chỉ ghép SiLU (B16) thì K3 nhanh hơn ở 2 trên 3 seed, p bằng 0,1, tức hai thứ thêm vào có xu hướng giúp. Muốn biết chắc phải chạy riêng từng thứ, mỗi thứ 3 seed.
- **"p = 0,05 tính thế nào?"** Nếu mạng không có tác dụng thì 6 lần chạy hoán đổi được cho nhau. Có 20 cách chọn 3 lần làm IMPALA, chỉ 1 cách cho ra "3 lần IMPALA nhanh nhất". Nên p = 1/20.
- **"Sao không chạy 10 seed?"** Mỗi lần chạy 3 triệu bước mất khoảng 2,5 đến 3,5 giờ trên máy thuê (226 đến 337 bước/giây khi chạy song song). 3 seed là mức tối thiểu để phép thử đạt được 0,05.
