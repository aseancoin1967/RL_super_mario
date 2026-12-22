# Nội dung 2 slide phần A: đầu vào và hành động (gửi C ghép slide)

Nguồn số liệu: `docs/THU_NGHIEM_MANG.md` (bảng A). Mọi số dưới đây lấy trực tiếp từ 16 lần chạy seed 1 và 6 lần chạy lặp seed 2 (`A9, A11, A12, A13, A14, A16`).
Thước đo: số bước huấn luyện để `flag_rate` khi học đạt 0,9 ("mốc 0,9"); chấm 20 lượt ở checkpoint 3M bằng `evaluate.py` (có `0..30` bước NOOP ngẫu nhiên).
Bản gốc (`84×84`, chồng 4 khung, 7 nút `simple`, `frame_skip=4`, `noop_max=30`, trọng số `[1,1,2,0,05,0,05]`): E01 (seed 1) 1,249M, E02 (seed 2) 1,409M; đều đạt 20/20.
"Khác rõ" theo luật 5 của nhóm: mốc 0,9 `< 0,95M` hoặc `> 1,71M`, hoặc chấm `< 18/20`.

---

## Slide 1: Thử 16 cấu hình đầu vào & hành động — giữ gì, bỏ gì?

**Tiêu đề:** Mắt & tay cầm của Mario: thử 16 biến thể đầu vào và hành động

| Nhóm | Mã | Mốc 0,9 (s1 / s2) | 20 lượt | Đọc là |
|---|---|---|---|---|
| Cỡ ảnh | A1 `64×64`, A2 `96×96`, A3 `128×128` | 1,618M / 1,126M / 1,212M | 19/20, 20/20, 20/20 | Chưa phân biệt được; `128×128` phình lên 4,80M tham số, chạy chậm hơn ~1,7 lần mà không vượt 84×84 ở 1-1 |
| Chồng khung | A4 `1` khung, A5 `2` khung, A6 `8` khung | 1,126M / 1,106M / 1,380M | 18/20, 20/20, 19/20 | Trên 1-1 ngắn, 2 khung đã đủ thấy vận tốc; 8 khung dư thông tin cũ nên chậm và nặng hơn; `1` khung vẫn qua 18/20 nhưng kém ổn định hơn |
| Tập nút | A7 `right_only` (5), A8 `complex` (12), A9 `simple_down` (8) | 1,077M / 1,208M / **0,942M & 0,815M** | đều **20/20** | A7, A8 chưa khác rõ; riêng **A9 khác rõ ở cả 2 seed** (< 0,95M), ngược dự đoán "chậm hơn" |
| Tiền xử lý ảnh | A10 `crop_hud=12` (cắt thanh điểm), A11 `frame_diff=true` | 1,233M / **0,741M & 0,983M** | 19/20 / **20/20** | Cắt HUD giảm 27% tham số nhưng tốc độ học ngang gốc; **`frame_diff` rút mốc 0,9 sớm hơn cả 2 seed gốc** |
| Lặp khung (`frame_skip`) | A12 `skip=2`, A13 `skip=8` | A12: **> 3M / > 3M**; A13: **0,786M / 0,565M** | A12: **15/20 & 9/20**; A13: 19/20 & 19/20 | `skip=2` học quá chậm; `skip=8` nhanh theo số bước nhưng quy ra khung NES (`×8`) là 6,29M & 4,52M khung — ngang gốc |
| Chống học vẹt & thưởng | A14 `noop_max=0`, A15 bỏ phạt chết, A16 xu/quái ×10 | A14: 1,024M & 1,077M; A15: 1,196M; A16: **> 3M & 2,486M** | A14: **15/20 & 17/20**; A15: 20/20; A16: 14/20 & 18/20 | Bỏ NOOP bị sụp cuối ở cả 2 seed; tăng thưởng xu/quái ×10 chậm rõ ở cả 2 seed (*reward hacking*) |

**3 ý để nói:**
1. Cấu hình đầu vào gốc (`84×84`, `frame_skip=4`, `noop_max=30`, thưởng xu/quái nhỏ `0,05`) là lựa chọn cân bằng hợp lý: giảm `frame_skip=2`, bỏ `noop_max` hay tăng thưởng phụ đều làm hỏng việc học rõ rệt trên cả 2 seed.
2. Cải tiến đáng chú ý nhất phần A là **`frame_diff=true` (A11)**: giữ khung mới nhất và thay 3 khung cũ bằng hiệu khung liên tiếp giúp nổi bật trực tiếp chuyển động, không tốn thêm tham số (`1,69M`) và nhanh hơn cả 2 seed bản gốc.
3. Không cần phức tạp hóa đầu vào cho 1-1: `128×128` hay `frame_stack=8` tốn thêm RAM/CPU nhưng không nhanh hơn rõ.

---

## Slide 2: Hai bằng chứng rõ nhất qua 2 seed (A14 & A11 / A16)

**Tiêu đề:** Vì sao bắt buộc có NOOP ngẫu nhiên, và tác dụng của đưa thẳng chuyển động (`frame_diff`)

### 1. Bỏ NOOP ngẫu nhiên (`A14: noop_max=0`) → Học vẹt quỹ đạo, sụp khi thi thật
- **Khi huấn luyện** (xuất phát luôn ở frame 0): `A14` đạt `0,9` sớm ở `1,024M` (seed 1) và `1,077M` (seed 2), kết thúc 3M bước đạt **`0,98` và `1,00`**.
- **Khi chấm 20 lượt với `0..30` NOOP ngẫu nhiên** (`evaluate.py`): tụt xuống còn **`15/20`** (seed 1) và **`17/20`** (seed 2) — **sụp dưới `18/20` ở cả 2 seed** (eval 5 lượt trong lúc train ở seed 1 cũng chỉ `0,2–0,4`).
- **Giải thích:** môi trường Mario là tất định. Không có NOOP ngẫu nhiên, quái vật luôn đi đúng một pha cố định mỗi ván nên tác tử học thuộc nhịp nhảy mà không nhìn vị trí quái; khi gặp độ trễ NOOP ngẫu nhiên làm lệch pha quái là chết ngay.

### 2. Hai phát hiện đối lập về tín hiệu học (`A11` vs `A12` & `A16`)
- **`A11 (frame_diff=true)` — Đưa thẳng chuyển động:** `0,741M` (s1) và `0,983M` (s2), đều đạt **`20/20`**. Hiệu giữa 2 khung liên tiếp triệt tiêu nền tĩnh, chỉ giữ Mario và quái đang di chuyển (khi ghép lên IMPALA ở vòng sau thành K3 cũng góp phần giúp đạt `0,493M`).
- **`A16` (thưởng xu & hạ địch ×10) — *Reward hacking*:** chậm rõ ở cả 2 seed (`> 3M` ở s1 với `14/20`; `2,486M` ở s2 với `18/20`). Mario bị xao nhãng kiếm điểm phụ thay vì chạy thẳng về cờ.
- **`A12` (`frame_skip=2`) — Chân trời quá dài:** cả 2 seed đều không chạm nổi `0,9` trong 3M bước (`> 3M`), chấm chỉ đạt **`15/20`** và **`9/20`**, vì 3M bước mới bằng 6M khung NES (nửa gốc) và tầm nhìn $\gamma=0,9$ co còn 20 khung NES.

---

## Ghi chú cho người trình bày (không đưa lên slide)

- **Vì sao A13 (`frame_skip=8`) nhanh theo số bước (`0,786M` & `0,565M`) nhưng không chọn?** Một bước `frame_skip=8` tiêu 8 khung NES (gấp đôi gốc). Quy đổi sang số khung NES thực tế là `6,29M` (s1) và `4,52M` (s2), ngang bản gốc (`5,00M–5,64M` khung ở E01/E02), mà điều khiển thô hơn nên cả 2 seed đều mất 1 lượt (`19/20`).
- **Vì sao A4 (`frame_stack=1`) vẫn qua được `18/20`?** Trên màn 1-1 cố định, mạng có thể dựa vào bối cảnh/tư thế Mario ở từng khung để đoán hành động, nhưng kém ổn định hơn `2` và `4` khung (`20/20`).
- **Vì sao A15 (bỏ phạt chết) vẫn `20/20`?** Vì chết làm kết thúc lượt chơi ngay lập tức, tác tử mất toàn bộ phần thưởng tiến độ `x_pos` tương lai nên bản thân việc kết thúc sớm đã là hình phạt ngầm.
- **Giới hạn thống kê:** giống Phần B, mỗi mã lặp tối đa 2 seed nên phép thử hoán vị chỉ đạt `p` nhỏ nhất `1/6 ≈ 0,17`; kết luận "khác rõ" ở đây tuân theo Luật 5 của nhóm.
