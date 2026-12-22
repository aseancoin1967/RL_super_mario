# Nội dung 2 slide phần B: kiến trúc mạng (gửi C ghép slide)

Nguồn số liệu: `docs/THU_NGHIEM_MANG.md` (bảng B và mục "Chẩn đoán cơ chế"). Mọi số dưới đây lấy từ đó.
Thước đo: số bước huấn luyện để flag_rate khi học đạt 0,9 ("mốc 0,9"); chấm 20 lượt bằng `evaluate.py`.
Bản gốc (Nature-CNN, ReLU, lớp ẩn 512, 1 thân chung): E01 (seed 1) 1,249M, E02 (seed 2) 1,409M, E05 (seed 3, chạy 2026-12-21) 0,934M.
"Khác rõ" theo luật 5 của nhóm: mốc 0,9 < 0,95M hoặc > 1,71M, hoặc chấm < 18/20. Ngưỡng này đặt theo E01, E02; E05 cho thấy nó quá chặt (chính bản gốc seed 3 cũng "khác rõ"), nên kết luận chính dưới đây dùng phép thử hoán vị trên 3 seed.

---

## Slide 1: Thử 15 kiến trúc và 2 tổ hợp, cái gì thật sự quan trọng?

**Tiêu đề:** Mắt của agent: thử 15 biến thể (mỗi lần đổi 1 thứ) rồi ghép cái tốt nhất, ghi dự đoán trước khi chạy

**Hình:** `docs/hinh/bieu-do-cham-phan-B.png` (biểu đồ chấm mốc 0,9; dải xám 0,95–1,71M là "không khác rõ"; 3 vạch đứt là E01, E02, E05; xanh dương là seed 1, cam là seed 2, xanh lục là seed 3). Vẽ lại: `python scripts/ve_bieu_do_cham.py docs/hinh/bieu-do-cham-phan-B.png`.

![Mốc 0,9 phần B](hinh/bieu-do-cham-phan-B.png)

| Nhóm | Mã | Mốc 0,9 | Đọc là |
|---|---|---|---|
| Bỏ tích chập | B6: MLP (14,5 triệu tham số, gấp 8,6 lần) | không đạt trong 3M, **0/20** | Tích chập là bắt buộc. Nhiều tham số hơn mà không có tích chập thì vẫn thua |
| Sâu hơn, có khối dư | B5: IMPALA-CNN | s1 0,836M / s2 0,692M / s3 0,688M, cả 3 đều 20/20 | **Nhanh hơn cả 3 seed bản gốc, p = 0,05** (phép thử hoán vị, 3 so với 3): trung bình cần khoảng **62% số bước** |
| Ghép lên IMPALA | B16: IMPALA + SiLU | 0,750 / 0,520 / 0,586M, cả 3 đều 20/20 | Sớm hơn B5 ở cả 3 seed theo cặp nhưng s1 chậm hơn B5 s2, s3: **p = 0,20**, chỉ là xu hướng |
| | K3: IMPALA + SiLU + frame_diff + bỏ entropy | 0,430 / 0,578 / 0,471M; 19/20, 20/20, 20/20 | **Nhanh hơn cả 3 seed B5, p = 0,05**: trung bình 0,493M, bằng **67% số bước của B5** và **41% của bản gốc**. Tổ hợp nên không tách được thứ nào góp bao nhiêu |
| | B11 (rộng gấp 2), B12 (gain khối dư 0,2) | B11 s1 0,696M / s2 0,823M; B12 0,795M (1 seed) | Không hơn B5: B11 sớm hơn ở seed 1, muộn hơn ở seed 2. Bản hẹp 16-32-32 đã đủ cho 1-1 |
| Hàm kích hoạt | B8 GELU, B14 SiLU | GELU 0,815 / 1,196 / 0,840M; SiLU 0,766 / 1,024 / 0,844M | Seed 3 cả hai sớm hơn E05 (đúng dự đoán) nhưng chỉ 0,09M. Mỗi mã p = 0,10: **có xu hướng**, chưa chứng minh được |
| | B15 LeakyReLU | 1,503M (1 seed) | Dự đoán "nhanh như SiLU" **sai** (xem slide 2) |
| Lớp ẩn | B1 128, B2 256, B3 1024 | 1,458 / 1,569 / 0,954M | Không khác rõ: **512 không phải con số đặc biệt**, chỉ là đủ dùng (giữ theo Nature-DQN) |
| 1 mạng hay 2 | B4: 2 thân riêng | s1 0,905M / s2 1,094M | Dự đoán "chậm hơn" **sai**: không chậm hơn |
| Khác | B7 LayerNorm, B9 gain policy 1,0, B10 CoordConv, B13 Attention | đều trong dải xám | B10 seed 1 chậm rõ (1,892M), seed 2 bình thường (1,159M): **1 seed có thể đánh lừa**. B9 đạt mốc nhưng flag_rate tụt còn 0,29 quanh 2,1M |

**3 ý để nói:**
1. Thứ quyết định là **cấu trúc** (tích chập, khối dư), không phải **kích cỡ** (số nút, số tham số).
2. **Chọn IMPALA, rồi ghép thêm**: IMPALA là thay đổi lẻ duy nhất thắng cả 3 seed bản gốc ở 1-1. Ghép thêm 3 thứ có xu hướng tốt (SiLU, frame_diff, bỏ entropy) thành K3 thì nhanh hơn IMPALA thêm nữa, p = 0,05, chỉ cần 41% số bước của mạng mẫu. Đem sang màn khó (1 seed mỗi bản, cùng đường với Nature: học 6-1 từ đầu 3M bước rồi học tiếp 4-2): ở 6-1 cả B16, K3, K3e đều đạt mốc 0,9 sớm hơn Nature (0,516 / 0,516 / 0,705M so với 0,745M); nhưng ở 4-2, tại 4,5M, Nature thắng **16/20**, K3e 15/20, còn **B16 và K3 đều 0/20**. Nói đúng mức: "IMPALA chắc chắn nhanh hơn ở 1-1; lợi thế đó **không tự mang sang 4-2**, mới 1 seed". Bản nộp R01/R05/R07 (Nature-CNN) đạt 1,00 ở cả 3 màn và không đổi.
3. Có 5 dự đoán ghi trước bị sai ở 1-1 (B4, B9, B15, E05, K3), thêm B16 sai sát ở 1 seed; ở màn khó thêm B16 sai rõ và K3e sai sát ở 4-2. Dự đoán cho K3 là "ghép không cộng dồn" vì M1, B11 từng như vậy; kết quả ngược lại. Nhóm giữ nguyên các dự đoán đó trong bảng, không sửa lại cho khớp kết quả. E05 sai là bài học lớn nhất: bản gốc seed 3 nhanh hơn hẳn 2 seed đầu, nên mọi kết luận "nhanh hơn" chỉ dựa vào 2 seed bản gốc đều phải hạ xuống. Chỉ IMPALA vẫn đứng vững.

**Bảng nhỏ màn khó (đặt dưới bảng chính, hoặc thay bảng chính nếu thiếu chỗ):**

| Bản (1 seed) | 6-1: mốc 0,9 | 4-2: thắng ở 4,5M | Dự đoán ghi trước |
|---|---|---|---|
| Nature (M4/M5 của C, mốc so sánh) | 0,745M | **16/20** | |
| B16: IMPALA + SiLU | 0,516M | **0/20** | 6-1 đúng, 4-2 **sai** (đoán ≥ 16/20) |
| K3: B16 + frame_diff + bỏ entropy | 0,516M | **0/20** | đúng cả hai (đoán < 16/20) |
| K3e: K3 nhưng giữ entropy 0,01 | 0,705M | 15/20 | 6-1 đúng, 4-2 sai sát (thiếu 1 lượt) |

**Hình (nếu còn chỗ):** `docs/hinh/B16-4-2-tren-tran.png`: B16 ở 4,5M nhảy lên trần, chạy qua ống lối ra, vào khu warp zone rồi đứng đó tới hết giờ. Thưởng theo x vẫn tăng khi đi trên trần nên mạng mắc ở cực trị cục bộ. K3 thì kẹt ở x = 1234 như R06 (bỏ entropy làm chính sách cứng lại).

![B16 trên 4-2](hinh/B16-4-2-tren-tran.png)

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

**Bài học thống kê (câu chốt):** 2 seed mỗi bên thì p nhỏ nhất của phép thử hoán vị chỉ là **1/6 ≈ 0,17**, nghĩa là **không bao giờ chứng minh được ở mức 0,05**. Vì vậy nhóm chạy thêm seed 3 (ghi dự đoán trước khi chạy) và kết quả đổi hẳn bức tranh:
- Bản gốc seed 3 đạt 0,934M, nhanh hơn E01, E02 tới 0,3–0,5M. Hai seed đầu là 2 seed chậm.
- IMPALA vẫn thắng cả 3 seed: **p = 0,05**.
- SiLU, GELU: seed 2 chậm hơn E05, mỗi mã **p = 0,10**. Trước seed 3, gộp lại trông như p = 0,036; sau seed 3 thì chỉ còn là "xu hướng".

---

## Ghi chú cho người trình bày (không đưa lên slide)

- **Vì sao 512?** Theo Nature-DQN. Thử 128/256/1024 không khác rõ. FC chỉ nhận 3136 đặc trưng từ tích chập nên thêm nút không thêm thông tin. B1 (128 nút) chết 28–37% nút FC, B3 (1024) khoảng 6%: mạng to hơn thì "dư" nút.
- **Vì sao ReLU?** Là mặc định chuẩn, rẻ. SiLU/GELU có xu hướng nhanh hơn nhưng sau 3 seed vẫn chỉ p = 0,10. Không có bằng chứng đủ để đổi.
- **K3 nhanh vì cái gì?** Không biết chắc. So với B16 (chỉ khác frame_diff và bỏ entropy), K3 sớm hơn ở 2/3 seed, p = 0,10. Muốn tách phải chạy riêng từng thứ trên IMPALA, mỗi thứ 3 seed; nhóm không đủ thời gian.
- **Vì sao không đổi bản nộp sang K3/B16?** Ở 1-1 và 6-1 chúng học nhanh hơn nhưng điểm của bản nộp đã tối đa. Ở 4-2 B16 và K3 đều 0/20, K3e 15/20, đều không hơn Nature (16/20). Mỗi bản ở màn khó chỉ có 1 seed nên không tính p.
- **K3 so với K3e nói gì?** 0/20 so với 15/20, chỉ khác hệ số entropy: bỏ thưởng khám phá thì nhanh ở màn dễ nhưng dễ kẹt khi sang màn mới. Hai bản đã khác entropy từ 6-1 nên không tách được ảnh hưởng ở 6-1 với ở 4-2.
- **K3e hơn B16 có phải nhờ frame_diff?** Không kết luận được: B16 hỏng vì chọn đường trên trần, và hai bản bắt đầu 4-2 từ hai checkpoint 6-1 khác nhau.
- **Vì sao IMPALA mà không IMPALA-Large (B11)?** B11 gấp đôi số kênh, chạy chậm hơn (226 so với 263 bước/giây trên cùng máy), mà mốc 0,9 không sớm hơn B5 (seed 1 sớm hơn, seed 2 muộn hơn). Lưu ý: M2 của C dùng IMPALA-Large cùng ảnh 96×96 và LayerNorm, là tổ hợp khác, nên không mâu thuẫn.
- **p = 0,05 nghĩa là gì?** Nếu IMPALA không có tác dụng gì thì 6 lần chạy hoán đổi cho nhau được, và chỉ có 1 trong 20 cách xếp mà cả 3 lần IMPALA đều nhanh hơn cả 3 lần bản gốc. Đó là mức nhỏ nhất có thể có với 3 seed mỗi bên.
- **Vì sao 1 mạng chung?** Rẻ hơn gấp đôi. B4 (2 thân) không chậm hơn, nhưng cũng chỉ nhanh hơn rõ ở 1 seed.
- **Vì sao gain đầu policy 0,01?** Để chính sách ban đầu gần đều trên 7 nút. Gain 1,0 (B9) vẫn đạt mốc nhưng kém ổn định về sau.
- **Vì sao chỉ 3 seed?** Seed 3 của 5 mã (E05, B5, B8, B14 và B11 seed 2) chạy song song trên 1 máy vast.ai (88 vCPU, RTX 3060) trong khoảng 3 giờ. 3 seed mỗi bên là mức tối thiểu để phép thử đạt được 0,05; nhóm báo đúng p tính được, không gộp lại cho đẹp.
- Mọi so sánh SiLU/GELU/LeakyReLU với E01 là **có cặp**: `train.py` gọi `torch.manual_seed(seed)` trước khi tạo mạng, nên cùng seed thì cùng trọng số khởi tạo (đã kiểm tra bằng `torch.equal`).
