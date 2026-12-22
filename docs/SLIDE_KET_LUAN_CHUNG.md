# Nội dung 1 slide: Kết luận chung của nhóm (thí nghiệm mở rộng 007)

Gửi A ghép vào cuối bài. Nguồn số liệu: `docs/THU_NGHIEM_MANG.md` (phần A, B, C và Vòng 2). "Mốc 0,9" là số bước đến khi tỉ lệ chạm cờ khi học đạt 0,9, màn 1-1, học từ đầu, 3M bước. Bản gốc có 3 seed: 1,249M / 1,409M / 0,934M.

---

**Tiêu đề:** Thử khoảng 45 thay đổi, mỗi lần đổi 1 thứ, ghi dự đoán trước khi chạy: học được gì?

**1. Cấu hình gốc đã gần tốt nhất.** Khoảng 30 thay đổi cho mốc 0,9 trong khoảng 0,9–1,6M, tức không cách bản gốc xa hơn mức chính 3 seed bản gốc lệch nhau (0,93–1,41M, lệch 0,48M); phần lớn chỉ có 1 seed:

| Phần | Đã thử, không hơn bản gốc rõ |
|---|---|
| A: đầu vào, hành động | cỡ ảnh 64/96/128, chồng 2/8 khung, tập nút 5/8/12, cắt HUD |
| B: mạng | lớp ẩn 128/256/1024, LayerNorm, 2 thân riêng, CoordConv (seed 1 1,89M nhưng seed 2 1,16M), Self-Attention |
| C: PPO | clip 0,1/0,3, hệ số critic 0,5, λ = 1, bỏ chuẩn hóa lợi thế, không giảm tốc độ học, cắt mất mát critic, bỏ chuẩn hóa thưởng |

→ Câu trả lời cho "vì sao chọn giá trị này": đã thử giá trị khác, không cái nào hơn rõ.

**2. Thứ làm hỏng việc học thì hỏng rõ, và đều đã được dự đoán trước:**

| Thay đổi | Kết quả | Vì sao |
|---|---|---|
| Bỏ tích chập (B6) | 0/20 | Mạng không nhận ra hình dạng |
| Lặp 2 khung (A12) | > 3M bước, 15/20 | Số quyết định mỗi màn gấp đôi |
| Thưởng xu, hạ địch gấp 10 (A16) | > 3M bước, 14/20 | Đi kiếm điểm thay vì về cờ (reward hacking) |
| Bỏ NOOP ngẫu nhiên lúc học (A14) | 15/20 khi chấm | Học vẹt một kịch bản |
| Entropy 0,05 (C4) | 2,50M bước | Khám phá quá nhiều |

**3. Hai cải tiến chứng minh được ở 1-1: IMPALA-CNN và tổ hợp K3 trên nền IMPALA.** IMPALA nhanh hơn cả 3 seed bản gốc, p = 0,05, cần khoảng 62% số bước. Có xu hướng nhưng chưa chứng minh: SiLU/GELU (3 seed, p = 0,10), frame_diff (A11, 0,741M), bỏ entropy (C3, 0,729M), mỗi cái 1 seed. Ghép lên IMPALA: B16 (+SiLU) sớm hơn IMPALA ở cả 3 seed theo cặp nhưng p = 0,20, chỉ là xu hướng; K3 (+SiLU +frame_diff +bỏ entropy) nhanh hơn cả 3 seed IMPALA, p = 0,05, trung bình 0,493M, bằng 41% số bước bản gốc. K3 là tổ hợp nên không tách được thứ nào góp bao nhiêu, và mới đo ở 1-1. Ở 6-1, tổ hợp M2 (có IMPALA) chỉ hơn Nature 7% số bước, 1 seed; 4-2 (M5): _(điền)_.

**4. Bài học phương pháp.** Ba seed bản gốc lệch nhau 0,48M. Một seed có thể đánh lừa (B10: seed 1 trông chậm rõ, seed 2 bình thường). Với 2 seed mỗi bên, p không thể xuống dưới 0,17. Nhóm giữ nguyên các dự đoán sai trong bảng và chỉ chạy đúng số seed đã định trước.

**Câu chốt:** "Phần lớn thay đổi không hơn cấu hình gốc, nên cấu hình gốc được giữ có căn cứ; những thứ phá việc học đều dự đoán và giải thích được; cải tiến chứng minh được ở 3 seed là IMPALA, và ghép thêm SiLU, frame_diff, bỏ entropy lên IMPALA (K3) thì còn nhanh hơn nữa."

---

## Ghi chú cho người trình bày

- "Khoảng 45" = A1–A16, B1–B15, C1–C12 (43 thay đổi lẻ) cộng các tổ hợp M1–M3, B16, K3. Nếu thầy hỏi con số chính xác: 43 thay đổi lẻ trên 1-1.
- Các kết quả 1 seed (phần lớn bảng) chỉ là "chưa phân biệt được", không phải "chắc chắn không có tác dụng".
- Mọi kết luận ở đây là cho màn 1-1; ở màn khó chỉ có M4/M5 (1 seed).
