# Ôn câu hỏi thuyết trình (phần B và phần chung)

Mỗi câu: câu hỏi thầy dễ hỏi → ý trả lời ngắn (nói được trong 30 giây) → số liệu hoặc chỗ trong code để dẫn. Số liệu lấy từ `docs/THU_NGHIEM_MANG.md`; code ở `mario_ppo/`.

---

## A. Kiến thức PPO (PLAN yêu cầu mọi người giải thích được)

**1. GAE là gì, vì sao λ = 0,95?**
- Lợi thế A_t cho biết hành động ở bước t tốt hơn mức critic dự đoán bao nhiêu. GAE lấy tổng có trọng số giảm dần của các sai số TD: δ_t = r_t + γ·V(s_{t+1}) − V(s_t), A_t = δ_t + γλ·A_{t+1}.
- λ cân bằng giữa lệch và nhiễu: λ = 0 chỉ dùng 1 bước (ít nhiễu, lệch nếu critic sai), λ = 1 là cộng hết phần thưởng thật tới cuối lượt (không lệch, rất nhiễu). 0,95 là giá trị chuẩn của PPO.
- Số đo của nhóm: C8 (λ = 1) đạt mốc 0,9 ở 1,126M, không khác bản gốc ở 1 seed.
- Code: `compute_gae` trong `ppo.py`, vòng lặp lùi từ cuối bộ đệm.

**2. Clip 0,2 để làm gì?**
- Tỉ số r = π_mới(a|s) / π_cũ(a|s). Mất mát: −min(r·A, clip(r, 0,8, 1,2)·A). Khi chính sách đã lệch quá 20% theo hướng có lợi thì gradient bị cắt, nên một lô dữ liệu học lại 4 epoch không đẩy chính sách đi quá xa.
- Số đo: C1 (0,1) 1,343M, C2 (0,3) 1,253M, đều như bản gốc → 0,2 không phải con số nhạy ở 1-1.
- Code: `clipped_policy_loss`.

**3. Vì sao chồng 4 khung?**
- Một khung đứng yên không cho biết Mario đang đi lên hay rơi xuống, quái đi hướng nào. 4 khung (cách nhau 4 khung NES vì lặp hành động 4 lần) cho thấy vận tốc và gia tốc.
- Số đo (phần A): 1 khung (A4) vẫn đạt 1,126M nhưng 18/20, trái giả thuyết "không học được"; 2 khung 1,106M; 8 khung 1,380M. → 4 là đủ, thêm không lợi.

**4. terminated khác truncated thế nào? Vì sao quan trọng?**
- terminated: lượt kết thúc thật (chết, chạm cờ). Tương lai bằng 0.
- truncated: lượt bị cắt (hết giới hạn thời gian, hoặc hết bộ đệm 256 bước khi lượt còn đang chạy). Tương lai vẫn còn, nên phải ước lượng bằng V(quan sát cuối).
- Nếu coi truncated như terminated thì critic học rằng trạng thái đó có giá trị 0 dù thật ra còn đi tiếp được → mục tiêu sai, học chậm và lệch.
- Code: `train.py` lấy `info["final_obs"]` của môi trường bị cắt, tính `v_fin`, đưa vào `compute_gae` qua `final_values`; cuối bộ đệm thì dùng `last_value`.

**5. γ = 0,9 nghĩa là agent nhìn xa bao nhiêu?**
- Tầm nhìn hiệu dụng khoảng 1/(1−γ) = 10 quyết định = 40 khung NES (lặp 4 khung). Đủ để thấy hố, quái sắp tới; thí nghiệm γ của C cho thấy 0,9 học nhanh hơn 0,99 ở 1-1.

---

## B. Phần mạng (B)

**6. Mạng của nhóm là gì?**
- Nature-CNN: 3 lớp tích chập (32, 64, 64 bộ lọc) + FC 512, ReLU, 1 thân chung cho actor và critic; đầu policy 7 nút, đầu value 1 nút. 1.688.232 tham số. Đầu vào 4×84×84 xám, chia 255 trong `forward`.

**7. Vì sao đầu policy khởi tạo gain 0,01?**
- Để logit ban đầu gần 0, chính sách gần đều trên 7 nút (entropy lúc đầu 1,94 ≈ ln 7 = 1,95), tránh lệch sẵn vào một nút từ trước khi học. B9 (gain 1,0) vẫn đạt mốc (1,065M) nhưng tỉ lệ chạm cờ tụt còn 0,29 quanh 2,1M.

**8. Vì sao 512 nút? Vì sao 1 thân chung?**
- 512 theo Nature-DQN; thử 128/256/1024 (B1–B3) không khác rõ. 1 thân chung rẻ hơn gấp đôi; 2 thân riêng (B4) không chậm hơn nhưng cũng không nhanh hơn rõ.

**9. Vì sao IMPALA nhanh hơn? Có chắc không?**
- Chắc về kết quả: 3/3 seed nhanh hơn 3/3 seed bản gốc, p = 0,05, cần khoảng 62% số bước.
- Cơ chế thì chưa chứng minh: IMPALA sâu hơn (15 lớp tích chập, có khối dư và max-pool), giữ thông tin không gian tốt hơn. Nhóm không đo cơ chế này, nên chỉ nói là giả thuyết.

**10. p = 0,05 nghĩa là gì? Sao không phải t-test?**
- Nếu kiến trúc không có tác dụng thì 6 lần chạy (3 IMPALA, 3 bản gốc) hoán đổi cho nhau được; có 20 cách chọn 3 lần làm "IMPALA", chỉ 1 cách cho kết quả "3 IMPALA nhanh nhất" → 1/20.
- Không dùng t-test vì 3 điểm mỗi bên không đủ để giả định phân phối chuẩn; phép thử hoán vị không cần giả định đó.

**11. Vì sao không chạy thêm seed để SiLU đạt p < 0,05?**
- Thấy p chưa đẹp rồi mới chạy thêm là "dừng tùy ý": cứ chạy tới khi đẹp thì sớm muộn cũng đẹp, kể cả khi không có tác dụng. Nhóm ghi trước là 3 seed và báo đúng p = 0,10.

**12. 20 lượt đánh giá có phải 20 lần thử độc lập không?**
- Không. 20 lượt là cùng một mạng, chỉ khác số bước NOOP lúc đầu. Đơn vị lặp lại để so kiến trúc là seed huấn luyện.

**13. Vì sao ReLU làm chết bộ lọc?**
- Ảnh đầu vào toàn số không âm. Bộ lọc lớp đầu có tổng trọng số âm thì ra âm với mọi ảnh → ReLU ra 0, đạo hàm 0, không bao giờ được cập nhật lại. Đo được 31–44% bộ lọc ngủ ở ReLU, 0% ở SiLU/GELU. Nhưng LeakyReLU (không chết) lại chậm (1,503M), nên đây mới là tương quan.

**14. Đã có IMPALA nhanh hơn, sao bản nộp vẫn dùng Nature-CNN?**
- Bản nộp được huấn luyện trước khi có thí nghiệm này và đã đạt flag_rate 1,00 ở cả 3 màn. IMPALA nhanh hơn về số bước học, không phải về điểm (điểm đã tối đa). Ở 4-2 (1 seed) các bản IMPALA của B không hơn Nature: B16 0/20, K3 0/20, K3e 15/20, Nature 16/20.

**15. Ghép IMPALA với SiLU thì sao?**
- Đã thử: B16 (IMPALA + SiLU) và K3 (IMPALA + SiLU + frame_diff + bỏ entropy), 3 seed mỗi bản, dự đoán ghi trước. Kết quả: B16 sớm hơn IMPALA ở cả 3 seed theo cặp nhưng p = 0,20, chỉ là xu hướng. K3 nhanh hơn cả 3 seed IMPALA, **p = 0,05**, trung bình 0,493M (41% số bước mạng mẫu). Dự đoán "không khác rõ" cho K3 bị sai.
- Nếu hỏi tiếp "vậy cái nào trong 3 thứ làm K3 nhanh": không tách được, vì K3 đổi 3 thứ cùng lúc. So với B16 thì K3 sớm hơn ở 2/3 seed (p = 0,10), tức frame_diff và bỏ entropy có xu hướng giúp ở 1-1. Ở 4-2 bỏ entropy hại rõ: K3 0/20, K3e (giữ entropy) 15/20, 1 seed.

**16. Sao không dùng LSTM, ảnh màu, trọng số huấn luyện sẵn?**
- LSTM: `train.py` làm phẳng và xáo trộn mẫu, không lưu trạng thái ẩn; `act(obs)` lúc chấm không biết khi nào hết lượt để xóa trí nhớ. Ảnh màu: chuyển xám nằm trong phần dùng chung với `evaluate.py`, đề cấm sửa. Trọng số sẵn: đề cấm trọng số ngoài nhóm.
