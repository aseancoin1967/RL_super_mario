# Nội dung 2 slide phần B: kiến trúc mạng (gửi C ghép slide)

Nguồn số liệu: `docs/THU_NGHIEM_MANG.md` (bảng B và mục "Chẩn đoán cơ chế"). Mọi số dưới đây lấy từ đó.
Thước đo: số bước huấn luyện để flag_rate khi học đạt 0,9 ("mốc 0,9"); chấm 20 lượt bằng `evaluate.py`.
Bản gốc (Nature-CNN, ReLU, lớp ẩn 512, 1 thân chung): E01 (seed 1) 1,249M, E02 (seed 2) 1,409M.
"Khác rõ" theo luật 5 của nhóm: mốc 0,9 < 0,95M hoặc > 1,71M, hoặc chấm < 18/20.

---

## Slide 1: Thử 15 kiến trúc, cái gì thật sự quan trọng?

**Tiêu đề:** Mắt của agent: thử 15 biến thể, mỗi lần đổi 1 thứ, ghi dự đoán trước khi chạy

**Hình:** `docs/hinh/bieu-do-cham-phan-B.png` (biểu đồ chấm mốc 0,9; dải xám 0,95–1,71M là "không khác rõ"; 2 vạch đứt là E01, E02; xanh là seed 1, cam là seed 2). Vẽ lại: `python scripts/ve_bieu_do_cham.py docs/hinh/bieu-do-cham-phan-B.png`.

![Mốc 0,9 phần B](hinh/bieu-do-cham-phan-B.png)

| Nhóm | Mã | Mốc 0,9 | Đọc là |
|---|---|---|---|
| Bỏ tích chập | B6: MLP (14,5 triệu tham số, gấp 8,6 lần) | không đạt trong 3M, **0/20** | Tích chập là bắt buộc. Nhiều tham số hơn mà không có tích chập thì vẫn thua |
| Sâu hơn, có khối dư | B5: IMPALA-CNN | s1 0,836M / s2 0,692M, 20/20 | **Mã duy nhất khác rõ ở cả 2 seed**: chỉ cần khoảng một nửa số bước |
| | B11 (rộng gấp 2), B12 (gain khối dư 0,2) | 0,696M / 0,795M (1 seed) | Không hơn B5 rõ: bản hẹp 16-32-32 đã đủ |
| Hàm kích hoạt | B8 GELU, B14 SiLU | s1 0,815 / 0,766M; s2 1,196 / 1,024M | Cả 4 lần đều sớm hơn bản gốc, nhưng chỉ seed 1 khác rõ: **có xu hướng**, chưa kết luận được |
| | B15 LeakyReLU | 1,503M (1 seed) | Dự đoán "nhanh như SiLU" **sai** (xem slide 2) |
| Lớp ẩn | B1 128, B2 256, B3 1024 | 1,458 / 1,569 / 0,954M | Không khác rõ: **512 không phải con số đặc biệt**, chỉ là đủ dùng (giữ theo Nature-DQN) |
| 1 mạng hay 2 | B4: 2 thân riêng | s1 0,905M / s2 1,094M | Dự đoán "chậm hơn" **sai**: không chậm hơn |
| Khác | B7 LayerNorm, B9 gain policy 1,0, B10 CoordConv, B13 Attention | đều trong dải xám | B10 seed 1 chậm rõ (1,892M), seed 2 bình thường (1,159M): **1 seed có thể đánh lừa**. B9 đạt mốc nhưng flag_rate tụt còn 0,29 quanh 2,1M |

**3 ý để nói:**
1. Thứ quyết định là **cấu trúc** (tích chập, khối dư), không phải **kích cỡ** (số nút, số tham số).
2. Bản nộp vẫn giữ Nature-CNN gốc. Lý do: R07 đã đạt 1,00. IMPALA tiết kiệm khoảng 2 lần số bước, nhưng trên CPU máy B mỗi bước chậm hơn khoảng 4 lần, và mới có 2 seed.
3. Có 3 dự đoán ghi trước bị sai (B4, B9, B15). Nhóm giữ nguyên các dự đoán đó trong bảng, không sửa lại cho khớp kết quả.

---

## Slide 2: Vì sao SiLU nhanh hơn? Một giả thuyết bị chính dữ liệu bác

**Tiêu đề:** Chẩn đoán: đo bên trong mạng, không chỉ nhìn đường cong học

**Phát hiện (đo được ở 2 cặp cùng trọng số khởi tạo):**
- Ảnh đầu vào toàn số không âm. Một bộ lọc conv1 có tổng trọng số âm thì ra số âm với **mọi** ảnh. Với ReLU, bộ lọc đó ra 0, đạo hàm bằng 0, nên **chết vĩnh viễn**.
- Bộ lọc conv1 ngủ (Sokar 2023, τ = 0,025): ReLU 41–44% (E01), 31% (E02). SiLU/GELU 0% ở cả 2 seed.

**Phép thử ghi dự đoán trước (B15, LeakyReLU):** LeakyReLU giữ nguyên dạng gấp khúc của ReLU, chỉ cho vùng âm độ dốc 0,01, nên bộ lọc không chết. Nếu "bộ lọc chết" là nguyên nhân thì B15 phải đạt mốc 0,9 trong khoảng 0,77–0,9M.
- Kết quả **1,503M**, muộn hơn cả ReLU. **Giả thuyết bị bác.**
- Lý do có thể: ở LeakyReLU bộ lọc còn đạo hàm nhưng tín hiệu ra chỉ cỡ 1%, nên 34–44% vẫn yếu ở τ = 0,1 (ngang ReLU). SiLU/GELU thì 0–6%.
- Giả thuyết sửa lại (chưa kiểm tra): vùng âm phải **còn đóng góp tín hiệu**, chỉ còn đạo hàm là chưa đủ.

**Phản chứng phải nói:** E02 có ít bộ lọc chết hơn E01 khoảng một nửa nhưng lại chậm hơn. B4 có thân actor ngủ 62–66% nhưng lại nhanh hơn. Vì vậy đây là **tương quan**, chưa phải nguyên nhân.

**Phụ:** trên thân chung, gradient của critic lớn gấp 3 lần gradient của actor ở 0,5M và 5–7,5 lần ở 1M (đo trên 3 lô). Hai gradient gần vuông góc, không kéo ngược nhau, nên không giải thích được vì sao SiLU nhanh hơn.

**Bài học thống kê (câu chốt):** 2 seed mỗi bên thì p nhỏ nhất của phép thử hoán vị chỉ là **1/6 ≈ 0,17**, nghĩa là **không bao giờ chứng minh được ở mức 0,05**, dù kết quả đẹp đến đâu. Cần ít nhất 3 seed mỗi bên (0,05), tốt hơn là 4 (0,014). Gộp B4, B8, B14 (6/6 lần đều sớm hơn bản gốc) thì p = 1/28 ≈ 0,036, nhưng các mã này được chọn sau khi đã thấy kết quả, nên con số này đánh giá thấp xác suất tình cờ.

---

## Ghi chú cho người trình bày (không đưa lên slide)

- **Vì sao 512?** Theo Nature-DQN. Thử 128/256/1024 không khác rõ. FC chỉ nhận 3136 đặc trưng từ tích chập nên thêm nút không thêm thông tin. B1 (128 nút) chết 28–37% nút FC, B3 (1024) khoảng 6%: mạng to hơn thì "dư" nút.
- **Vì sao ReLU?** Là mặc định chuẩn, rẻ. SiLU có xu hướng nhanh hơn nhưng chưa đủ seed. Đổi hàm kích hoạt sẽ làm thay đổi bản nộp đã đạt 1,00.
- **Vì sao 1 mạng chung?** Rẻ hơn gấp đôi. B4 (2 thân) không chậm hơn, nhưng cũng chỉ nhanh hơn rõ ở 1 seed.
- **Vì sao gain đầu policy 0,01?** Để chính sách ban đầu gần đều trên 7 nút. Gain 1,0 (B9) vẫn đạt mốc nhưng kém ổn định về sau.
- **Vì sao không chạy thêm seed?** Mỗi lần chạy 3M bước mất khoảng 4–10 giờ, mà hạn thuyết trình là 23/12. Nhóm nói rõ giới hạn này thay vì kết luận quá mức.
- Mọi so sánh SiLU/GELU/LeakyReLU với E01 là **có cặp**: `train.py` gọi `torch.manual_seed(seed)` trước khi tạo mạng, nên cùng seed thì cùng trọng số khởi tạo (đã kiểm tra bằng `torch.equal`).
