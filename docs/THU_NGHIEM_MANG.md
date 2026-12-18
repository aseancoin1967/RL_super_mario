# Thử nghiệm mở rộng (feature 007): mỗi người thử phần của mình

Mục tiêu: trả lời được câu "vì sao nhóm chọn cái này mà không chọn cái kia" bằng số đo của chính nhóm, không bằng "vì người ta hay dùng vậy". Mỗi người thử các lựa chọn thuộc phần mình đã cài, tự ghi giả thuyết, tự chạy, tự phân tích và tự trả lời khi thầy hỏi về phần đó.

## Luật chung (cả ba người theo đúng)

1. **Chỉ đổi một yếu tố mỗi lần chạy**, so với bản gốc. Bản gốc là cấu hình E01/E02 của thí nghiệm γ: màn 1-1, học từ đầu, γ = 0,9, không mẹo, 3M bước. E01 (seed 1) và E02 (seed 2) đã có sẵn, nên không chạy lại bản gốc.
2. **Lệnh gốc**, giống hệt E01, chỉ thêm phần đổi ở cuối:
   ```
   python -m mario_ppo.train run_dir=runs/1-1/thu-<MÃ>-s1 seed=1 algo.total_steps=3000000 algo.gamma=0.9 torch_threads=4 <PHẦN ĐỔI>
   ```
   Luôn khai báo `algo.total_steps=3000000`, kể cả khi định dừng sớm. **Không** chạy mặc định (5M) rồi dừng ở 3M: tốc độ học giảm dần theo tổng số bước khai báo, nên khai báo khác đi là vô tình đổi thêm một yếu tố thứ hai.
3. **Ghi giả thuyết trước khi chạy** vào bảng của mình bên dưới (một câu: "đổi X thì sẽ nhanh hơn/chậm hơn vì ..."). Đây là nguyên tắc 6 của nhóm.
4. **Thước đo:**
   - Chính: số bước để tỉ lệ chạm cờ khi học (cột `flag_rate` trong `progress.csv`) đạt 0,5 và 0,9.
   - Phụ: đánh giá 20 lượt ở checkpoint cuối, `python -m mario_ppo.evaluate --ckpt runs/1-1/thu-<MÃ>-s1/checkpoints/step_003002368.pt --episodes 20 --out ket-qua-thu-<MÃ>.json`.
   - Ghi thêm: bước/giây, số tham số, tên máy (CPU, GPU).
   - Không đạt mốc thì ghi "> 3M".
5. **Quy tắc kết luận (ghi trước):** hai seed bản gốc đạt 0,9 ở 1,249M và 1,409M bước. Một biến thể chỉ được gọi là **khác rõ** khi mốc 0,9 của nó nằm ngoài [1,25M; 1,41M] hơn 0,3M, tức **< 0,95M hoặc > 1,71M**. Ngoài ra, E01 và E02 đều đạt 20/20 khi đánh giá ở 3M; biến thể nào đạt mốc 0,9 bình thường nhưng đánh giá cuối **dưới 18/20** (tức sụp về cuối) cũng ghi là **khác rõ (sụp cuối)**. Còn lại ghi "chưa phân biệt được (1 seed)". 20 lượt đánh giá của một lần chạy *không* phải 20 lần thử độc lập. Đơn vị lặp lại là seed.
6. **Không sửa** `mario_ppo/evaluate.py`, nhánh `eval_mode` của `env.py`, `configs/default.yaml` và các test có sẵn. Mọi biến thể ở đây chỉ đổi cấu hình hoặc dùng tùy chọn mới của `model.py`; `evaluate.py` đọc cấu hình từ checkpoint nên chấm đúng.
7. **Máy:** nút cổ chai là CPU chạy giả lập NES, không phải GPU (đã đo: một bước môi trường 10,4 ms; GPU chỉ làm phần cập nhật nhanh hơn). Thuê máy **nhiều nhân CPU**, GPU loại thường là đủ. Mỗi lần chạy dùng 16 tiến trình môi trường, khoảng 2 GB RAM, nên máy 32 nhân chạy song song được khoảng 2 lần chạy, máy 64 nhân khoảng 3 (mỗi lần 16 tiến trình môi trường + 4 luồng torch; muốn chạy 4 lần thì hạ `torch_threads=2`). Trên vast.ai, số "CPU" ghi trong danh sách thường là luồng, không phải nhân thật. So sánh theo **số bước**, không theo thời gian, nên chạy khác máy vẫn so được (ghi rõ máy).

## Phần của A: đầu vào và hành động (11 lần chạy)

| Mã | Phần đổi | Câu hỏi trả lời được | Giả thuyết (A ghi trước khi chạy) | Mốc 0,5 | Mốc 0,9 | 20 lượt |
|---|---|---|---|---|---|---|
| A1 | `env.size=64 model.obs_size=64` | ảnh nhỏ hơn có đủ thấy hố và quái không? | | | | |
| A2 | `env.size=96 model.obs_size=96` | ảnh to hơn có giúp không? | | | | |
| A3 | `env.size=128 model.obs_size=128` | (như trên, 4,8 triệu tham số) | | | | |
| A4 | `env.frame_stack=1` | không chồng khung thì có học được không? | | | | |
| A5 | `env.frame_stack=2` | 2 khung (chỉ thấy vận tốc) có đủ không? | | | | |
| A6 | `env.frame_stack=8` | nhìn xa hơn về quá khứ có lợi không? | | | | |
| A7 | `env.actions=right_only` | 5 nút (gốc 7): bỏ lùi và nhảy tại chỗ thì sao? | | | | |
| A8 | `env.actions=complex` | 12 nút (gốc 7) có học chậm hơn không? | | | | |
| A9 | `env.actions=simple_down` | 8 nút (gốc 7 + nút xuống) có ích ở 1-1 không? | | | | |
| A10 | `model.crop_hud=12` | thanh điểm, thời gian ở trên cùng có làm nhiễu không? (cài trong `model.py`, không phải wrapper; tham số giảm 1,69M → 1,23M) | | | | |
| A11 | `model.frame_diff=true` | giữ khung mới nhất, thay 3 khung cũ bằng hiệu giữa các khung liên tiếp: đưa thẳng chuyển động có học nhanh hơn không? (cài trong `model.py`) | | | | |

## Phần của B: kiến trúc mạng (9 lần chạy)

| Mã | Phần đổi | Câu hỏi trả lời được | Giả thuyết (B ghi trước khi chạy) | Mốc 0,5 | Mốc 0,9 | 20 lượt |
|---|---|---|---|---|---|---|
| B1 | `model.hidden=128` | vì sao lớp ẩn 512 mà không 128? | | | | |
| B2 | `model.hidden=256` | (như trên) | | | | |
| B3 | `model.hidden=1024` | to hơn có tốt hơn không? | | | | |
| B4 | `model.shared=false` | vì sao 1 mạng chung mà không 2 mạng? | | | | |
| B5 | `model.arch=impala` | mạng sâu hơn (khối dư) có đáng không? (trên CPU máy B chậm khoảng 4 lần; chạy máy có GPU) | | | | |
| B6 | `model.arch=mlp` | có thật cần tích chập không? (1 lớp ẩn, 14,46 triệu tham số, gấp 8,6 lần bản gốc) | | | | |
| B7 | `model.layer_norm=true` | chuẩn hóa lớp ẩn có giúp ổn định không? | | | | |
| B8 | `model.activation=gelu` | vì sao ReLU? | | | | |
| B9 | `model.policy_gain=1.0` | vì sao đầu chính sách khởi tạo 0,01? | | | | |

## Phần của C: thuật toán PPO (10 lần chạy)

| Mã | Phần đổi | Câu hỏi trả lời được | Giả thuyết (C ghi trước khi chạy) | Mốc 0,5 | Mốc 0,9 | 20 lượt |
|---|---|---|---|---|---|---|
| C1 | `algo.clip_coef=0.1` | vì sao cắt 0,2? | | | | |
| C2 | `algo.clip_coef=0.3` | (như trên) | | | | |
| C3 | `algo.ent_coef=0.0` | bỏ thưởng khám phá thì sao? | | | | |
| C4 | `algo.ent_coef=0.05` | khám phá nhiều hơn thì sao? | | | | |
| C5 | `algo.vf_coef=0.5` | vì sao hệ số critic 0,25? | | | | |
| C6 | `algo.update_epochs=8` | 8 epoch (gốc 4): học lại dữ liệu nhiều lần hơn có lợi không? | | | | |
| C7 | `algo.num_minibatches=4` | lô 1024 mẫu (gốc 512): lô to hơn thì sao? (số lần cập nhật mỗi vòng cũng giảm từ 32 xuống 16) | | | | |
| C8 | `algo.gae_lambda=1.0` | vì sao λ = 0,95? | | | | |
| C9 | `algo.norm_adv=false` | chuẩn hóa lợi thế có cần không? | | | | |
| C10 | `algo.anneal_lr=false` | vì sao giảm dần tốc độ học? | | | | |

## Sau vòng 1

- Biến thể nào **khác rõ** (theo luật 5), hoặc cần cho câu trả lời trong slide: người phụ trách chạy thêm seed 2 (và seed 3 nếu kịp) để kết luận chắc.
- Mỗi người chọn 2 kết quả đáng nói nhất của phần mình, làm 1 slide dự phòng: bảng số và một câu kết luận.
- Ý tưởng chung B + C (nếu còn thời gian): critic dự đoán riêng 5 giá trị, một cho mỗi loại thưởng (tiến độ, thời gian, chết, xu, hạ địch), để nhìn thấy tác tử đang kiếm thưởng từ đâu. Ý này đụng cả `model.py` lẫn hàm loss.

## Những thứ không thử trong bản nộp được (và lý do)

- **Ảnh màu:** ảnh bị chuyển xám ở `GrayResize` trong phần dùng chung của `make_env`, mà `evaluate.py` gọi với `eval_mode=True`. Muốn dùng màu phải sửa phần này hoặc `evaluate.py`, mà đề cấm cả hai.
- **LSTM/GRU:** hai lý do. (a) Lúc học, `train.py` làm phẳng 4096 bước thành các mẫu rời và `ppo.py` xáo trộn chúng (`randperm`), không lưu trạng thái ẩn, nên không học theo chuỗi được nếu không viết lại vòng học. (b) Lúc chấm, `act(obs)` không nhận cờ hết lượt nên không biết lúc nào phải xóa trí nhớ. Chồng khung là cách nhớ ngắn hạn mà vẫn giữ giao diện.
- **Trọng số huấn luyện sẵn (ResNet, ViT trên ImageNet...):** đề cấm trọng số ngoài nhóm. Kiến trúc có khối dư học từ đầu thì được phép, và nhóm thử ở B5.
