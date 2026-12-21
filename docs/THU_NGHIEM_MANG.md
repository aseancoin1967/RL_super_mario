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

## Phần của A: đầu vào và hành động (16 lần chạy)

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
| A12 | `env.frame_skip=2` | lặp 2 khung (gốc 4): điều khiển mịn hơn hay chân trời dài gấp đôi làm học chậm hơn? *(Lưu ý khi so: 3M bước = 6M khung NES, bằng 1/2 gốc 12M khung; giữ γ=0,9 cũng làm tầm nhìn co còn 20 khung NES thay vì 40 khung — nên so thêm theo số khung hình `bước × frame_skip`)* | | | | |
| A13 | `env.frame_skip=8` | lặp 8 khung (gốc 4): giảm độ dài chân trời có học nhanh hơn không hay nhảy bị thô và hụt hố? *(Lưu ý khi so: 3M bước = 24M khung NES, gấp đôi gốc 12M khung; giữ γ=0,9 cũng làm tầm nhìn giãn ra 80 khung NES thay vì 40 khung — nên so thêm theo số khung hình `bước × frame_skip`)* | | | | |
| A14 | `env.noop_max=0` | bỏ NOOP ngẫu nhiên lúc học: tác tử có học vẹt một kịch bản rồi sụp khi chấm `evaluate.py` (0..30 NOOP) không? | | | | |
| A15 | `"env.weights=[1.0,1.0,0.0,0.05,0.05]"` | bỏ phạt chết trong `ScalarizeReward`: tác tử có liều lĩnh hay kẹt ở hố hơn không? | | | | |
| A16 | `"env.weights=[1.0,1.0,2.0,0.5,0.5]"` | tăng thưởng xu và hạ địch gấp 10 lần: có làm Mario xao nhãng việc chạy về cờ (reward hacking) không? | | | | |

## Phần của B: kiến trúc mạng (14 lần chạy)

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
| B10 | `model.coord_conv=true` | ghép 2 kênh lưới tọa độ tĩnh `[-1, 1]` có giúp CNN căn khoảng cách nhảy qua hố chuẩn hơn không? | | | | |
| B11 | `model.arch=impala model.impala_scale=2` | IMPALA-Large (kênh 32-64-64 chuẩn Procgen) có vượt bản hẹp 16-32-32 ở B5 không? | | | | |
| B12 | `model.arch=impala model.res_gain=0.2` | hạ gain khởi tạo lớp conv thứ hai trong khối dư để giữ phương sai ổn định qua 6 khối cộng dư? | | | | |
| B13 | `model.spatial_attn=true` | thêm tầng Self-Attention không gian sau tích chập (lai CNN–Transformer) có giúp nhìn quan hệ vật cản không? | | | | |
| B14 | `model.activation=silu` | hàm kích hoạt trơn SiLU (hay dùng trong RL hiện đại) so với ReLU/GELU thế nào? | | | | |

## Phần của C: thuật toán PPO (12 lần chạy)

C1–C12 học từ đầu ở 1-1 với seed 1 và cùng mạng Nature-84 (1.688.232 tham số). Hai mốc ghi số bước đầu tiên mà `flag_rate` khi học đạt 50% và 90%. Cột **20 lượt** ghi số lần chạm cờ khi chấm riêng checkpoint bước 3.002.368 với seed 2026. Cột **SPS** lấy số bước/giây ở dòng cuối của `progress.csv`. Các bảng M1–M4 bên dưới dùng cùng cách tính.

| Mã | Phần đổi | Câu hỏi trả lời được | Giả thuyết (C ghi trước khi chạy) | Mốc 0,5 | Mốc 0,9 | 20 lượt | SPS |
|---|---|---|---|---:|---:|---:|---:|
| C1 | `algo.clip_coef=0.1` | vì sao cắt 0,2? | Thu hẹp ngưỡng cắt xuống 0,1 sẽ làm mốc 0,5 đến muộn hơn vì PPO ngừng khuyến khích tăng xác suất của hành động có lợi sớm hơn. | 753.664 | 1.343.488 | 19/20 | 622,4 |
| C2 | `algo.clip_coef=0.3` | (như trên) | Nới ngưỡng cắt lên 0,3 sẽ giúp đạt mốc 0,5 sớm hơn vì PPO có thể tăng xác suất của các pha nhảy thành công nhiều hơn trong mỗi vòng học. | 565.248 | 1.253.376 | 20/20 | 621,8 |
| C3 | `algo.ent_coef=0.0` | bỏ thưởng khám phá thì sao? | Bỏ thưởng entropy sẽ làm mốc 0,9 đến muộn hơn vì tác tử dễ lặp lại cách chạy đã có thưởng và ít thử thời điểm nhảy mới khi gặp hố. | 425.984 | 729.088 | 20/20 | 630,9 |
| C4 | `algo.ent_coef=0.05` | khám phá nhiều hơn thì sao? | Tăng thưởng entropy lên 0,05 sẽ làm mốc 0,9 đến muộn hơn vì tác tử vẫn hay thử hành động khác ngay cả khi đã học được cách nhảy đúng. | 1.425.408 | 2.498.560 | 18/20 | 605,2 |
| C5 | `algo.vf_coef=0.5` | vì sao hệ số critic 0,25? | Tăng hệ số critic lên 0,5 sẽ làm mốc 0,5 đến muộn hơn vì các lớp dùng chung chịu ảnh hưởng mạnh hơn từ sai số dự đoán giá trị, nhất là đầu quá trình học. | 684.032 | 1.261.568 | 20/20 | 565,4 |
| C6 | `algo.update_epochs=8` | 8 epoch (gốc 4): học lại dữ liệu nhiều lần hơn có lợi không? | Tăng từ 4 lên 8 epoch sẽ giúp đạt mốc 0,5 sau ít bước môi trường hơn vì tác tử học lại mỗi pha vượt chướng ngại thành công nhiều lần hơn. | 491.520 | 1.413.120 | 19/20 | 142,4 |
| C7 | `algo.num_minibatches=4` | lô 1024 mẫu (gốc 512): lô to hơn thì sao? (số lần cập nhật mỗi vòng cũng giảm từ 32 xuống 16) | Tăng kích thước lô lên 1.024 mẫu sẽ làm mốc 0,5 đến muộn hơn vì mỗi vòng học chỉ còn 16 lần cập nhật trọng số thay vì 32. | 921.600 | 1.540.096 | 20/20 | 586,7 |
| C8 | `algo.gae_lambda=1.0` | vì sao λ = 0,95? | Tăng λ lên 1 sẽ làm mốc 0,9 đến muộn hơn vì lợi thế ước lượng phụ thuộc nhiều hơn vào phần thưởng ở các bước xa và dễ dao động giữa các lượt chơi. | 634.880 | 1.126.400 | 20/20 | 592,5 |
| C9 | `algo.norm_adv=false` | chuẩn hóa lợi thế có cần không? | Bỏ chuẩn hóa lợi thế sẽ làm mốc 0,9 đến muộn hơn vì độ lớn của lợi thế thay đổi giữa các lô, khiến mức ảnh hưởng của phần thưởng entropy lên cập nhật chính sách cũng thay đổi. | 585.728 | 1.572.864 | 20/20 | 614,6 |
| C10 | `algo.anneal_lr=false` | vì sao giảm dần tốc độ học? | Giữ nguyên tốc độ học sẽ giúp đạt mốc 0,5 sớm hơn nhưng dễ làm giảm số lượt thắng khi chấm cuối vì các bước cập nhật lớn vẫn có thể phá vỡ cách nhảy đã học. | 622.592 | 1.343.488 | 20/20 | 593,3 |
| C11 | `algo.clip_vloss=true` | bật cắt mất mát critic (đã cài trong `ppo.py` nhưng mặc định tắt): có giúp ổn định hơn không? | Bật cắt giá trị sẽ làm mốc 0,5 đến muộn hơn vì khi dự đoán ban đầu lệch xa mục tiêu, hàm mất mát ít khuyến khích critic sửa sai quá 0,2 trong một vòng học. | 512.000 | 1.196.032 | 19/20 | 152,6 |
| C12 | `env.normalize_reward=false` | bỏ chuẩn hóa phần thưởng động lúc học ảnh hưởng thế nào tới thang đo và `value_loss` của critic? | Bỏ chuẩn hóa thưởng sẽ làm mốc 0,5 đến muộn hơn vì dự kiến giá trị mục tiêu có biên độ lớn hơn, khiến `value_loss` tăng và critic chi phối cập nhật các lớp dùng chung. | 729.088 | 1.212.416 | 20/20 | 618,2 |

**Kết quả theo luật 5.** Hai biến thể thay hệ số entropy vượt ngưỡng phân biệt. C3 bỏ thưởng entropy và đạt 90% sau 729.088 bước, sớm hơn dự đoán. C4 tăng hệ số lên 0,05 và cần 2.498.560 bước, muộn hơn như dự đoán. C4 vẫn thắng 18/20 nên chưa thuộc nhóm sụp cuối. Mười biến thể còn lại chưa phân biệt được với bản gốc sau một seed.

**Máy chạy.** C6 và C11 chạy trên Kaggle (Xeon 2 GHz, 4 vCPU, Tesla T4, 1 luồng Torch). C9 và C12 bắt đầu trên Kaggle rồi tiếp tục từ bước 2.502.656 trên laptop. Cả hai đã đạt mốc 0,9 trước khi chuyển máy, còn SPS trong bảng chỉ phản ánh đoạn chạy tiếp. Các mã còn lại chạy trọn trên laptop (Ryzen 7 7840HS, RTX 3050 Laptop 6 GB, 4 luồng Torch).

## Vòng 2: tổ hợp kiến trúc hiện đại và đối chứng màn khó

M1–M3 thử các tổ hợp kiến trúc và cách xử lý ảnh trên 1-1. M4 so sánh tổ hợp được chọn với Nature-84 trên 6-1. Năm lần chạy ban đầu đều học từ đầu với seed 1, γ = 0,9 trên Ryzen 7 5800H và RTX 3060 Laptop 6 GB. M2 được lặp lại với seed 2 trên Ryzen 7 7840HS và RTX 3050 Laptop 6 GB. Khi nhiều yếu tố cùng thay đổi, kết quả chỉ cho biết hiệu quả của cả tổ hợp.

### M1–M3 — Màn 1-1

| Mã | Cấu hình | Giả thuyết ghi trong giao thức trước khi chạy | Mốc 0,5 | Mốc 0,9 | 20 lượt | SPS | Tham số |
|---|---|---|---:|---:|---:|---:|---:|
| E01 | Nature-84, seed 1 | Đối chứng | 585.728 | 1.249.280 | 20/20 | 580,2 | 1.688.232 |
| E02 | Nature-84, seed 2 | Đối chứng | 675.840 | 1.409.024 | 20/20 | 589,7 | 1.688.232 |
| M1 | `model.arch=impala model.layer_norm=true model.res_gain=0.2` | LayerNorm và gain nhỏ ở khối dư giúp M1 đạt 90% sớm hơn B5. | 352.256 | 1.273.856 | 18/20 | 406,9 | 2.085.848 |
| M2 (seed 1) | `env.size=96 model.obs_size=96 model.arch=impala model.impala_scale=2 model.layer_norm=true model.res_gain=0.2 model.crop_hud=14` | Ảnh nét hơn, cắt HUD và tăng số kênh giúp M2 cần ít bước hơn M1 nhưng tốn thêm thời gian mỗi lần cập nhật. | 413.696 | **589.824** | 20/20 | 309,8 | 4.720.040 |
| M2 (seed 2) | Giữ nguyên cấu hình M2, học từ đầu | Kiểm tra xem M2 có tiếp tục đạt 90% trước 950.000 bước và thắng ít nhất 18/20 khi chấm cuối. | **274.432** | **716.800** | 20/20 | 211,4 | 4.720.040 |
| M3 | `env.size=128 model.obs_size=128 model.arch=impala model.layer_norm=true model.res_gain=0.2 model.coord_conv=true model.crop_hud=18 model.hidden=256` | CoordConv và ảnh độ phân giải cao giúp định vị chướng ngại, đạt 50% sớm hơn M1. | 446.464 | 929.792 | 19/20 | 322,2 | 1.935.864 |

**Chọn M2 cho M4 dựa trên seed 1.** Cả ba tổ hợp đạt ít nhất 18/20. M1 đạt 50% sớm nhất, còn M2 đạt 90% sớm nhất. M3 cũng đạt 90% trước ngưỡng 950.000 bước, nhưng đạt 50% muộn hơn M1. Cần kết quả B5 để kiểm tra giả thuyết của M1.

#### M2 qua hai seed trên 1-1

**Trên màn 1-1, cấu hình M2 dùng IMPALA-Large cần ít hơn 50,85% số bước môi trường so với Nature-84 để lần đầu đạt tỉ lệ chạm cờ 90% khi học.** Trung bình hai seed, M2 cần 653.312 bước, còn Nature-84 cần 1.329.152 bước. Mức giảm là 52,8% ở seed 1 so với E01 và 49,1% ở seed 2 so với E02. Cả hai seed M2 đều đạt mốc này trước ngưỡng 950.000 bước đã đặt và đều thắng 20/20 khi chấm cuối, ngang với Nature-84.

- **Quá trình học.** Seed 2 chạm 50% sớm hơn 139.264 bước. Từ 50% lên 90%, seed 2 cần 442.368 bước, còn seed 1 cần 176.128 bước. Vì vậy seed 2 chạm 90% lần đầu muộn hơn 126.976 bước. Nếu xét thêm chuỗi 25 lần cập nhật liên tiếp đều đạt ít nhất 90%, seed 2 bắt đầu chuỗi đầu tiên ở bước 1.167.360, sớm hơn seed 1 ở bước 1.273.856.
- **Đánh giá cuối.** Với cùng seed đánh giá 2026 và cùng chuỗi NOOP, cả hai đều chạm cờ ở x = 3.161 trong cả 20 lượt. Số bước trung vị để thắng là 264 ở seed 1 và 269 ở seed 2. Hai mươi lượt mỗi checkpoint chỉ đánh giá chính sách đã học. Số lần huấn luyện độc lập của M2 là hai.

**Có thể quy mức cải thiện cho riêng IMPALA không?** Chưa. M2 đồng thời đổi kiến trúc, tăng độ phân giải lên 96×96, cắt HUD, bật LayerNorm và giảm gain của khối dư. M1 cũng dùng IMPALA nhưng giữ ảnh 84×84 và đạt 90% ở bước 1.273.856, muộn hơn E01 cùng seed 24.576 bước. Cần đối chứng B5 và B11 với Nature-84 trên cùng đầu vào để tách ảnh hưởng của kiến trúc. Với hai seed, kết quả cho thấy **M2 cải thiện rõ hiệu quả sử dụng mẫu** theo tiêu chí của nhóm. Chưa đủ bằng chứng để khẳng định ý nghĩa thống kê hoặc suy ra mức tiết kiệm thời gian tương ứng khi chạy trên các máy khác nhau.

### M4 — Học từ đầu trên 6-1

Giả thuyết trước khi chạy là tổ hợp được chọn sẽ đạt 90% sau ít bước hơn Nature-84 và giữ được tỉ lệ thắng khi chấm cuối. Cả hai dùng `level=6-1`, không nạp trọng số từ 1-1.

| Mã | Cấu hình | Mốc 0,5 | Mốc 0,9 | 20 lượt | SPS | Tham số | Phút đến 0,9 |
|---|---|---:|---:|---:|---:|---:|---:|
| M4-Nature | Nature-84 | 454.656 | 745.472 | 20/20 | 567,2 | 1.688.232 | 22,95 |
| M4-M2 | M2 như trên | 405.504 | 692.224 | 20/20 | 307,7 | 4.720.040 | 38,87 |

**M4-M2 tiết kiệm 53.248 bước (7,1%) để đạt 90%, còn M4-Nature đạt mốc đó sớm hơn 15,9 phút** theo SPS tại mốc. Cả hai thắng 20/20, mỗi lượt đều mất 248 bước. Kết quả này ủng hộ giả thuyết ở seed 1. Ngưỡng 950.000 bước của 1-1 không áp dụng cho 6-1.

**Chờ kết quả seed 2 trên 6-1** của M4-Nature và M4-M2. Giữ cố định M2 để so sánh giữa hai seed.

### M5 — Chuyển giao từ 6-1 sang 4-2

**Câu hỏi.** Khi hai tác tử đã học cùng số bước trên 6-1, tổ hợp M2 có cần ít bước học thêm trên 4-2 hơn Nature-84 để vượt màn với cùng độ tin cậy không?

Đã chấm trực tiếp hai checkpoint M4 trên 4-2 với seed đánh giá 2026. Dấu **—** chỉ các kết quả đang chờ huấn luyện trên 4-2.

| Mã | Khởi tạo từ M4, seed 1 | Giả thuyết trước khi học 4-2 | 20 lượt trước khi học 4-2 | Mốc 0,5 | Mốc 0,9 | Lần đầu ≥16/20 | 20 lượt ở 4,5M |
|---|---|---|---:|---:|---:|---:|---:|
| M5-Nature | M4-Nature, Nature-CNN 84×84 | Mạng nhỏ có thể tốn ít thời gian thực hơn để đạt mốc 0,9 nhờ tốc độ cập nhật cao. | 0/20 | — | — | — | — |
| M5-M2 | M4-M2, giữ nguyên cấu hình M2 ở bảng trên | Ảnh 96×96 đã cắt HUD và IMPALA-Large có thể giúp tác tử nhận ra chướng ngại sớm hơn, đạt mốc 0,9 sau ít bước hơn và vẫn đạt ít nhất 16/20 ở 4,5M. | 0/20 | — | — | — | — |

**Giao thức riêng của M5**

1. Dùng `init_from=runs/round2/s1/<M4-Nature hoặc M4-M2>/checkpoints/step_003002368.pt` tương ứng. Hai nguồn đều học từ đầu trên 6-1. Giữ đúng đầu vào và kiến trúc của từng nguồn, khởi tạo lại optimizer và bộ đếm bước. Chỉ dùng `resume` khi tiếp tục chính lần chạy 4-2 bị gián đoạn.
2. Cả hai dùng `level=4-2 seed=1 algo.gamma=0.9 torch_threads=4`, 16 môi trường, 256 bước mỗi lượt cập nhật và `env.weights=[1.0,1.0,2.0,0.0,0.0]` như R07. Không thêm FlagBonus hay NoProgressTruncation. R06 từng kẹt ở x = 1.234 khi còn thưởng xu và hạ địch. R07 chỉ là [mốc tham khảo](../specs/006-extra-level-4-2/eval-results.md) vì có lịch sử học 1-1 và 6-1 khác M4.
3. Khai báo **`algo.total_steps=10000000`** ngay từ đầu để giữ lịch giảm tốc độ học của R07. Dừng cả hai sau checkpoint 4,5M đầu tiên (bước 4.501.504). Không dừng khi một bản vượt trước. Nếu muốn kéo dài, tách riêng giai đoạn sau mốc này.
4. Lưu checkpoint mỗi 500.000 bước. Chấm riêng từng checkpoint bằng `python -m mario_ppo.evaluate --ckpt <checkpoint> --level 4-2 --episodes 20 --seed 2026 --out <tệp JSON riêng>`. Mỗi bản có 9 lần chấm. Phân biệt với 5 lượt chấm nhanh trong `evals.csv`.
5. So sánh số bước 4-2 tới lần đầu `flag_rate` khi học đạt 0,5 và 0,9, lần đầu chấm đạt ≥16/20 và số lượt thắng tại cùng checkpoint 4,5M. Ghi thêm phút đến mốc, SPS, tham số và vị trí x khi thua. Chưa đạt thì ghi “> 4,5M”. Chỉ coi giả thuyết M2 được ủng hộ trong lần thử này nếu đạt 0,9 sớm hơn và đạt ≥16/20 ở 4,5M. Báo riêng nếu tỉ lệ thắng cuối thấp hơn Nature.

So sánh hai tổ hợp đã học chuyển giao. Không quy kết kết quả cho riêng kiến trúc, độ phân giải hay khâu cắt HUD. Không áp ngưỡng 0,95M và 1,71M của 1-1 lên 4-2. Một seed chỉ cho kết quả thăm dò.

## Sau vòng 1

- Biến thể nào **khác rõ** (theo luật 5), hoặc cần cho câu trả lời trong slide: người phụ trách chạy thêm seed 2 (và seed 3 nếu kịp) để kết luận chắc.
- Mỗi người chọn 2 kết quả đáng nói nhất của phần mình, làm 1 slide dự phòng: bảng số và một câu kết luận.
- Ý tưởng chung B + C (nếu còn thời gian): critic dự đoán riêng 5 giá trị, một cho mỗi loại thưởng (tiến độ, thời gian, chết, xu, hạ địch), để nhìn thấy tác tử đang kiếm thưởng từ đâu. Ý này đụng cả `model.py` lẫn hàm loss.

## Những thứ không thử trong bản nộp được (và lý do)

- **Ảnh màu:** ảnh bị chuyển xám ở `GrayResize` trong phần dùng chung của `make_env`, mà `evaluate.py` gọi với `eval_mode=True`. Muốn dùng màu phải sửa phần này hoặc `evaluate.py`, mà đề cấm cả hai.
- **LSTM/GRU:** hai lý do. (a) Lúc học, `train.py` làm phẳng 4096 bước thành các mẫu rời và `ppo.py` xáo trộn chúng (`randperm`), không lưu trạng thái ẩn, nên không học theo chuỗi được nếu không viết lại vòng học. (b) Lúc chấm, `act(obs)` không nhận cờ hết lượt nên không biết lúc nào phải xóa trí nhớ. Chồng khung là cách nhớ ngắn hạn mà vẫn giữ giao diện.
- **Trọng số huấn luyện sẵn (ResNet, ViT trên ImageNet...):** đề cấm trọng số ngoài nhóm. Kiến trúc có khối dư học từ đầu thì được phép, và nhóm thử ở B5.
