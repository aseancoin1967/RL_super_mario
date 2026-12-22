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
| A1 | `env.size=64 model.obs_size=64` | ảnh nhỏ hơn có đủ thấy hố và quái không? | Giảm ảnh xuống 64×64 thì sẽ học chậm hơn hoặc dễ hụt hố/quái vì chi tiết nhỏ ở xa bị mờ khi thu nhỏ. | 0,909M | 1,618M | 19/20 (chưa phân biệt được, 1 seed; laptop RTX 3050, 370 sps, 0,61M tham số). Mốc 0,9 muộn hơn E02 0,21M nhưng vẫn dưới ngưỡng 1,71M; 1 lượt dừng ở x = 2760 |
| A2 | `env.size=96 model.obs_size=96` | ảnh to hơn có giúp không? | Tăng ảnh lên 96×96 thì sẽ học chậm hơn chút ở đầu vì số tham số tăng nhưng vẫn chạm cờ tốt nhờ ảnh rõ hơn. | 0,705M | 1,126M | 20/20 (chưa phân biệt được, 1 seed; laptop RTX 3050, 353 sps, 2,18M tham số). Học mượt, chạm cờ 100% lúc đánh giá |
| A3 | `env.size=128 model.obs_size=128` | (như trên, 4,8 triệu tham số) | Tăng ảnh lên 128×128 thì sẽ học chậm hơn nhiều vì mạng Nature-CNN phình lên 4,8 triệu tham số, cần nhiều mẫu hơn để hội tụ. | 0,492M | 1,212M | 20/20 (chưa phân biệt được, 1 seed; laptop RTX 3050, 223 sps, 4,80M tham số). Mốc 0,5 sớm nhất nhóm ảnh nhưng mốc 0,9 vẫn trong vùng gốc và chạy chậm hơn rõ do mạng 4,80M tham số |
| A4 | `env.frame_stack=1` | không chồng khung thì có học được không? | Chỉ dùng 1 khung (`frame_stack=1`) thì sẽ học rất chậm hoặc không chạm cờ vì tác tử không thấy được hướng và vận tốc di chuyển. | 0,668M | 1,126M | 18/20 (chưa phân biệt được, 1 seed; laptop RTX 3050, 394 sps, 1,68M tham số). **Trái giả thuyết "không chạm cờ"**: vẫn đạt 0,9 và vừa chạm ngưỡng 18/20 (2 lượt dừng ở x = 2471), nhưng bớt ổn định hơn 2/4 khung |
| A5 | `env.frame_stack=2` | 2 khung (chỉ thấy vận tốc) có đủ không? | Giảm xuống 2 khung thì sẽ học tương đương hoặc hơi chậm hơn 4 khung vì vẫn thấy vận tốc tức thời nhưng thiếu thông tin gia tốc nhảy. | 0,958M | 1,106M | 20/20 (chưa phân biệt được, 1 seed; laptop RTX 3050, 276 sps, 1,68M tham số). Khớp giả thuyết: 2 khung đủ thấy vận tốc tức thời để qua 1-1 hoàn hảo |
| A6 | `env.frame_stack=8` | nhìn xa hơn về quá khứ có lợi không? | Tăng lên 8 khung thì sẽ học chậm hơn vì nhiều khung quá khứ dư thừa làm tăng nhiễu ở tầng tích chập đầu. | 0,573M | 1,380M | 19/20 (chưa phân biệt được, 1 seed; laptop RTX 3050, 183 sps, 1,70M tham số). Khớp giả thuyết: thêm khung cũ không giúp nhanh hơn gốc mà chạy nặng hơn; 1 lượt dừng ở x = 1797 |
| A7 | `env.actions=right_only` | 5 nút (gốc 7): bỏ lùi và nhảy tại chỗ thì sao? | Thu gọn còn 5 nút `right_only` thì sẽ học nhanh hơn vì loại bỏ các hành động đi lùi và đứng yên thừa thãi ở màn 1-1. | 0,565M | 1,077M | 20/20 (chưa phân biệt được, 1 seed; laptop RTX 3050, 419 sps, 1,69M tham số). Sớm hơn E01 0,17M nhưng chưa vượt ngưỡng < 0,95M |
| A8 | `env.actions=complex` | 12 nút (gốc 7) có học chậm hơn không? | Mở rộng lên 12 nút `complex` thì sẽ học chậm hơn vì không gian hành động lớn làm việc thăm dò mất nhiều bước hơn. | 0,647M | 1,208M | 20/20 (chưa phân biệt được, 1 seed; laptop RTX 3050, 382 sps, 1,69M tham số). Giả thuyết "chậm hơn" không thấy rõ trên 1-1 |
| A9 | `env.actions=simple_down` | 8 nút (gốc 7 + nút xuống) có ích ở 1-1 không? | Thêm nút xuống (`simple_down`) thì sẽ học chậm hơn chút hoặc tương đương gốc vì màn 1-1 hầu như không cần cúi nhưng lại thêm 1 nhánh khám phá. | s1: 0,541M<br>s2: 0,541M | s1: 0,942M<br>s2: 0,815M | s1: 20/20 (**khác rõ: nhanh hơn** sát ngưỡng 0,95M; laptop RTX 3050, 300 sps). s2: 20/20 (**khác rõ: nhanh hơn**; laptop RTX 3050, 435 sps). **Khác rõ (< 0,95M) ở cả 2 seed**, ngược giả thuyết "chậm hơn chút"; lưu ý 2 seed mỗi bên chỉ đạt p nhỏ nhất 1/6 (nếu kể thêm E05 0,934M ở seed 3 của nhóm thì chưa đủ ý nghĩa thống kê) |
| A10 | `model.crop_hud=12` | thanh điểm, thời gian ở trên cùng có làm nhiễu không? (cài trong `model.py`, không phải wrapper; tham số giảm 1,69M → 1,23M) | Cắt 12 hàng HUD trên cùng thì sẽ học nhanh hơn chút vì bỏ được vùng chữ/số gây nhiễu và giảm tham số từ 1,69M xuống 1,23M. | 0,709M | 1,233M | 19/20 (chưa phân biệt được, 1 seed; laptop RTX 3050, 291 sps, 1,23M tham số). Giảm được 27% tham số nhưng tốc độ hội tụ ngang bản gốc trên 1-1; 1 lượt dừng ở x = 2468 |
| A11 | `model.frame_diff=true` | giữ khung mới nhất, thay 3 khung cũ bằng hiệu giữa các khung liên tiếp: đưa thẳng chuyển động có học nhanh hơn không? (cài trong `model.py`) | Dùng hiệu khung liên tiếp (`frame_diff=true`) thì sẽ học nhanh hơn vì làm nổi bật trực tiếp chuyển động của Mario và quái. | s1: 0,418M<br>s2: 0,504M | s1: 0,741M<br>s2: 0,983M | s1: 20/20 (**khác rõ: nhanh hơn**; Kaggle T4, 143 sps). s2: 20/20 (**chưa phân biệt được** theo ngưỡng < 0,95M; laptop RTX 3050, 280 sps). Qua 2 seed: cả 2 seed đều đạt 0,5 và 0,9 sớm hơn cả E01 (1,249M) và E02 (1,409M), khớp chiều giả thuyết "học nhanh hơn" (chỉ seed 1 vượt ngưỡng < 0,95M, seed 2 sát ngưỡng) |
| A12 | `env.frame_skip=2` | lặp 2 khung (gốc 4): điều khiển mịn hơn hay chân trời dài gấp đôi làm học chậm hơn? *(Lưu ý khi so: 3M bước = 6M khung NES, bằng 1/2 gốc 12M khung; giữ γ=0,9 cũng làm tầm nhìn co còn 20 khung NES thay vì 40 khung — nên so thêm theo số khung hình `bước × frame_skip`)* | Giảm `frame_skip=2` thì sẽ học chậm hơn theo số bước vì chân trời dài gấp đôi và 3M bước chỉ trải nghiệm bằng nửa số khung hình NES gốc. | s1: 2,138M<br>s2: 2,875M | s1: > 3M<br>s2: > 3M | s1: **15/20** (**khác rõ: chậm hơn**; Kaggle T4, 228 sps, flag_rate cuối 0,70, x_pos tb 2849). s2: **9/20** (**khác rõ: chậm hơn**; laptop RTX 3050, 427 sps, flag_rate cuối 0,49, x_pos tb 2612). **Khác rõ ở cả 2 seed**, khớp hoàn toàn giả thuyết: 3M bước chỉ bằng 6M khung NES (nửa gốc) và tầm nhìn γ=0,9 co còn 20 khung NES |
| A13 | `env.frame_skip=8` | lặp 8 khung (gốc 4): giảm độ dài chân trời có học nhanh hơn không hay nhảy bị thô và hụt hố? *(Lưu ý khi so: 3M bước = 24M khung NES, gấp đôi gốc 12M khung; giữ γ=0,9 cũng làm tầm nhìn giãn ra 80 khung NES thay vì 40 khung — nên so thêm theo số khung hình `bước × frame_skip`)* | Tăng `frame_skip=8` thì sẽ khó chạm cờ hơn hoặc hay chết hụt vì giữ phím 8 khung làm điều khiển quá thô khi nhảy qua hố. | s1: 0,328M<br>s2: 0,279M | s1: 0,786M<br>s2: 0,565M | s1: 19/20 (**khác rõ: nhanh hơn theo số bước**; GPU, 294 sps). s2: 19/20 (**khác rõ: nhanh hơn theo số bước**; laptop RTX 3050, 101 sps). **Khác rõ theo số bước ở cả 2 seed** (< 0,95M, ngược giả thuyết), nhưng quy ra khung NES thực tế (`×8`): s1 = 6,29M khung, s2 = 4,52M khung (tương đương bản gốc 5,00–5,64M khung); cả 2 seed đều hụt đúng 1/20 lượt (19/20) |
| A14 | `env.noop_max=0` | bỏ NOOP ngẫu nhiên lúc học: tác tử có học vẹt một kịch bản rồi sụp khi chấm `evaluate.py` (0..30 NOOP) không? | Bỏ `noop_max=0` lúc học thì sẽ đạt mốc nhanh hơn khi train nhưng sẽ sụp dưới 18/20 khi chấm `evaluate.py` vì học vẹt một quỹ đạo cố định. | s1: 0,573M<br>s2: 0,373M | s1: 1,024M<br>s2: 1,077M | s1: **15/20** (**khác rõ: sụp cuối**; Kaggle T4, 146 sps, train cuối 0,98, eval lúc học 0,2–0,4, x_pos tb 2852). s2: **17/20** (**khác rõ: sụp cuối**; laptop RTX 3050, 308 sps, train cuối 1,00, eval lúc học 0,6–0,8, x_pos tb 3058). **Khác rõ (< 18/20) ở cả 2 seed**, khớp hoàn toàn giả thuyết: học vẹt theo pha cố định lúc train nên sụp khi chấm 0..30 NOOP |
| A15 | `"env.weights=[1.0,1.0,0.0,0.05,0.05]"` | bỏ phạt chết trong `ScalarizeReward`: tác tử có liều lĩnh hay kẹt ở hố hơn không? | Bỏ phạt chết trong `ScalarizeReward` thì sẽ học chậm hơn vì mất tín hiệu phạt trực tiếp khi rơi hố hoặc đụng quái. | 0,586M | 1,196M | 20/20 (chưa phân biệt được, 1 seed; Kaggle T4, 146 sps, 1,69M tham số). Giả thuyết "chậm hơn" không được xác nhận: bỏ phạt chết vẫn học tốt vì chết làm mất toàn bộ phần thưởng tiến độ tương lai |
| A16 | `"env.weights=[1.0,1.0,2.0,0.5,0.5]"` | tăng thưởng xu và hạ địch gấp 10 lần: có làm Mario xao nhãng việc chạy về cờ (reward hacking) không? | Tăng thưởng xu và hạ địch gấp 10 lần thì sẽ chạm cờ chậm hơn vì tác tử dễ bị xao nhãng ăn xu/săn quái thay vì chạy thẳng về đích. | s1: 1,909M<br>s2: 1,122M | s1: > 3M<br>s2: 2,486M | s1: **14/20** (**khác rõ: chậm hơn và sụp cuối**; Kaggle T4, 142 sps, x_pos tb 2865). s2: 18/20 (**khác rõ: chậm hơn**; laptop RTX 3050, 301 sps, x_pos tb 3060). **Khác rõ (> 1,71M) ở cả 2 seed**, khớp hoàn toàn giả thuyết: thưởng xu/quái ×10 gây reward hacking |

## Phần của B: kiến trúc mạng (14 lần chạy)

| Mã | Phần đổi | Câu hỏi trả lời được | Giả thuyết (B ghi trước khi chạy) | Mốc 0,5 | Mốc 0,9 | 20 lượt |
|---|---|---|---|---|---|---|
| B1 | `model.hidden=128` | vì sao lớp ẩn 512 mà không 128? | (ghi 2026-12-18, trước khi chạy) Mốc 0,9 **không khác rõ** bản gốc (vẫn trong 0,95M–1,71M): màn 1-1 ngắn, ít loại vật cản, 128 nút vẫn đủ giữ thông tin cần để chọn 7 nút; nếu có khác thì là chậm hơn, không nhanh hơn. | 0,676M | 1,458M | 20/20 (chưa phân biệt được, 1 seed) |
| B2 | `model.hidden=256` | (như trên) | (ghi 2026-12-18, trước khi chạy) Mốc 0,9 **không khác rõ** bản gốc: như B1, 256 nút đủ cho 1-1 ngắn. | 0,717M | 1,569M | 20/20 (chưa phân biệt được, 1 seed) |
| B3 | `model.hidden=1024` | to hơn có tốt hơn không? | (ghi 2026-12-18, trước khi chạy) Mốc 0,9 **không khác rõ** bản gốc: 512 đã dư cho 1-1; thêm nút không thêm thông tin vì đầu vào FC vẫn chỉ là 3136 đặc trưng từ tích chập. | 0,573M | 0,954M | 20/20 (chưa phân biệt được, 1 seed; sát ngưỡng 0,95M) |
| B4 | `model.shared=false` | vì sao 1 mạng chung mà không 2 mạng? | (ghi 2026-12-18, trước khi chạy) Mốc 0,9 **chậm hơn** bản gốc: thân của actor không được critic giúp học đặc trưng (hố, ống, quái), phải tự học từ tín hiệu lợi thế nhiễu hơn. | s1: 0,606M<br>s2: 0,774M | s1: 0,905M<br>s2: 1,094M | s1: 20/20 (**khác rõ: nhanh hơn**; Kaggle T4). s2: 20/20 (**không khác rõ**; Kaggle T4). Qua 2 seed: giả thuyết "chậm hơn" **không được xác nhận** (cả 2 seed đều đạt 0,9 sớm hơn cả 2 seed bản gốc), nhưng "nhanh hơn rõ" chỉ thấy ở seed 1. Mốc 0,5 của s2 muộn hơn cả 2 seed bản gốc |
| B5 | `model.arch=impala` | mạng sâu hơn (khối dư) có đáng không? (trên CPU máy B chậm khoảng 4 lần; chạy máy có GPU) | (ghi 2026-12-18, trước khi chạy) Mốc 0,9 **nhanh hơn hoặc ngang** bản gốc: mắt sâu hơn nhìn kỹ hơn, nhưng 1-1 đơn giản nên lợi thế có thể không vượt nhiễu seed. | s1: 0,414M<br>s2: 0,381M | s1: 0,836M<br>s2: 0,692M | s1: 20/20 (**khác rõ: nhanh hơn**; Kaggle T4). s2: 20/20 (**khác rõ: nhanh hơn**; Kaggle T4, 124 sps). **Mã duy nhất khác rõ ở cả 2 seed**: seed 2 đạt 0,9 sớm hơn E02 0,72M, tức chỉ cần khoảng một nửa số bước. Khớp giả thuyết. Lưu ý: 2 seed mỗi bên thì phép thử hoán vị chỉ đạt p nhỏ nhất 1/6, nên "khác rõ" ở đây là theo luật 5 của nhóm, chưa phải ý nghĩa thống kê |
| B6 | `model.arch=mlp` | có thật cần tích chập không? (1 lớp ẩn, 14,46 triệu tham số, gấp 8,6 lần bản gốc) | (ghi 2026-12-18, trước khi chạy) Mốc 0,9 **chậm hơn rõ** (hoặc không đạt 0,9 trong 3M): không có tích chập thì mạng phải học lại cùng một vật (ống, quái) ở mỗi vị trí trên ảnh. | không đạt (flag_rate khi học cao nhất 0,02) | không đạt | **0/20**, x_pos trung bình 1344 (**khác rõ: thất bại hoàn toàn**, 1 seed; Kaggle CPU). Khớp giả thuyết. Eval 5 lượt trong lúc học ở 2,0/2,5/3,0M đều 0/5 |
| B7 | `model.layer_norm=true` | chuẩn hóa lớp ẩn có giúp ổn định không? | (ghi 2026-12-18, trước khi chạy) Mốc 0,9 **không khác rõ**; có thể KL và value_loss ít giật hơn. | 0,561M | 1,004M | 20/20 (không khác rõ, 1 seed; Kaggle CPU). Phần mốc khớp; phần "KL ít giật hơn" **ngược lại**: approx_kl trung bình 0,0103, lệch chuẩn 0,0057, cao nhất 0,052, so với B1–B3 trung bình 0,0036–0,0071, cao nhất ≤ 0,020; value_loss tương đương (trung bình 0,075 so với 0,082–0,098). So tạm với B1–B3 vì log E01/E02 không có trên máy B |
| B8 | `model.activation=gelu` | vì sao ReLU? | (ghi 2026-12-18, trước khi chạy) Mốc 0,9 **không khác rõ** bản gốc: mạng nông 3 conv, đổi hàm kích hoạt ít ảnh hưởng. | s1: 0,455M<br>s2: 0,512M | s1: 0,815M<br>s2: 1,196M | s1: 20/20 (**khác rõ: nhanh hơn**; laptop). s2: 18/20 (**không khác rõ**, vừa đúng ngưỡng 18/20; Kaggle CPU). Qua 2 seed: chỉ seed 1 khác rõ, nên chưa đủ để nói giả thuyết "không khác rõ" sai. Cả 2 seed vẫn đạt 0,5 và 0,9 sớm hơn cả 2 seed bản gốc |
| B9 | `model.policy_gain=1.0` | vì sao đầu chính sách khởi tạo 0,01? | (ghi 2026-12-18, trước khi chạy) Mốc 0,9 **chậm hơn** bản gốc: gain 1,0 làm chính sách ban đầu lệch hẳn về vài nút, entropy thấp, ít khám phá lúc đầu. | 0,659M | 1,065M | 20/20 (**không khác rõ** về mốc, 1 seed; giả thuyết "chậm hơn" không được xác nhận). Nhưng **kém ổn định**: sau khi đạt 0,9, flag_rate khi học rơi xuống 0,28–0,53 trong đoạn 2,08–2,17M ở cả 3 lần chạy tiếp từ checkpoint 2,0M (lần cuối thấp nhất 0,29 ở 2,159M), sau đó hồi lại 0,98 ở 3M; eval 5 lượt trong lúc học ở 2,5M chỉ 0,8. Chạy trên laptop, bị ngắt 2 lần (hết RAM, đóng console) và resume từ 2,0M |
| B10 | `model.coord_conv=true` | ghép 2 kênh lưới tọa độ tĩnh `[-1, 1]` có giúp CNN căn khoảng cách nhảy qua hố chuẩn hơn không? | (ghi 2026-12-18, trước khi chạy) Mốc 0,9 **không khác rõ**: lớp FC 3136→512 đã gắn với từng vị trí trên ảnh nên mạng vốn biết vị trí; 2 kênh tọa độ là thừa. | s1: 0,578M<br>s2: 0,651M | s1: 1,892M<br>s2: 1,159M | s1: 19/20 (**khác rõ: chậm hơn**; Kaggle CPU). Mốc 0,5 bình thường nhưng từ 0,5 lên 0,9 mất 1,31M (bản gốc 0,66–0,73M). 1 lượt chấm dừng ở x = 2761. s2: 19/20 (**không khác rõ**; Kaggle CPU), từ 0,5 lên 0,9 mất 0,51M. Qua 2 seed: kết quả "chậm hơn" của seed 1 **không lặp lại**, khớp giả thuyết "không khác rõ". Ví dụ cho thấy 1 seed có thể đánh lừa |
| B11 | `model.arch=impala model.impala_scale=2` | IMPALA-Large (kênh 32-64-64 chuẩn Procgen) có vượt bản hẹp 16-32-32 ở B5 không? | (ghi 2026-12-18, trước khi chạy) Mốc 0,9 **không khác rõ B5**: 1-1 ít loại vật thể, 16-32-32 bộ lọc đã đủ, gấp đôi kênh không giúp thêm. | 0,299M | 0,696M | 20/20 (**khác rõ so với bản gốc: nhanh hơn**, 1 seed; Kaggle T4). So với B5 sớm hơn 0,14M, nhỏ hơn độ lệch giữa 2 seed bản gốc (E01 1,249M, E02 1,409M, lệch 0,16M) nên **chưa phân biệt được với B5**, khớp giả thuyết |
| B12 | `model.arch=impala model.res_gain=0.2` | hạ gain khởi tạo lớp conv thứ hai trong khối dư để giữ phương sai ổn định qua 6 khối cộng dư? | (ghi 2026-12-18, trước khi chạy) So với B5: **ổn định hơn** (entropy, value_loss ít giật lúc đầu) nhưng mốc 0,9 **không khác rõ**. | 0,406M | 0,795M | 20/20 (**khác rõ so với bản gốc: nhanh hơn**, 1 seed; Kaggle T4). So với B5 (0,836M) sớm hơn 0,04M, **chưa phân biệt được**, khớp giả thuyết. Về ổn định: value_loss ở lần cập nhật đầu tiên (bước 4.096) là 5,3, so với 60,6 ở B5; từ lần cập nhật thứ hai trở đi hai bản gần như nhau (đều dưới 0,5). Tức là res_gain 0,2 chỉ làm êm **lúc khởi đầu**, chưa thấy khác biệt về sau |
| B13 | `model.spatial_attn=true` | thêm tầng Self-Attention không gian sau tích chập (lai CNN–Transformer) có giúp nhìn quan hệ vật cản không? | (ghi 2026-12-18, trước khi chạy) Mốc 0,9 **không khác rõ** (nếu khác thì chậm hơn lúc đầu): tầng attention thêm vào có nhánh cộng dư nên không làm hỏng, nhưng 1-1 không cần nhìn quan hệ xa. | 0,750M | 1,511M | 20/20 (không khác rõ, 1 seed; Kaggle CPU). Khớp giả thuyết. Mốc 0,5 muộn hơn cả 2 seed bản gốc (0,586M; 0,676M), hợp với "chậm hơn lúc đầu" nhưng chênh nhỏ, chưa phân biệt được |
| B14 | `model.activation=silu` | hàm kích hoạt trơn SiLU (hay dùng trong RL hiện đại) so với ReLU/GELU thế nào? | (ghi 2026-12-18, trước khi chạy) Mốc 0,9 **không khác rõ** bản gốc (như B8). | s1: 0,492M<br>s2: 0,446M | s1: 0,766M<br>s2: 1,024M | s1: 20/20 (**khác rõ: nhanh hơn**; laptop). s2: 20/20 (**không khác rõ**; Kaggle CPU). Qua 2 seed: chỉ seed 1 khác rõ. Cả 2 seed vẫn đạt 0,5 và 0,9 sớm hơn cả 2 seed bản gốc, cùng chiều với B8 (GELU). Nói được: "hàm kích hoạt trơn **có xu hướng** nhanh hơn ReLU, chưa đủ seed để kết luận" |
| B15 | `model.activation=leaky_relu` | lợi thế của SiLU/GELU đến từ việc **không làm chết bộ lọc**, hay từ việc **trơn**? LeakyReLU giống hệt ReLU (gấp khúc, không trơn), chỉ khác là vùng âm có độ dốc 0,01 nên bộ lọc không chết hẳn. Cùng gain √2, cùng seed 1 nên trọng số khởi tạo trùng E01, B8, B14 | (ghi 2026-12-21 00:30, trước khi chạy; thêm sau khi có chẩn đoán) Nếu giả thuyết "bộ lọc chết làm ReLU chậm" đúng: conv1 gần như không có bộ lọc ngủ, và mốc 0,9 gần B8/B14 (khoảng 0,77–0,9M), sớm hơn E01 (1,249M) ít nhất 0,3M. Nếu mốc 0,9 gần E01 (≥ 1,1M) thì lợi thế nằm ở độ trơn, không phải ở bộ lọc chết. Chỉ 1 seed nên chỉ là phép thử có cặp với E01, không phải kết luận chung | 0,627M | 1,503M | 19/20 (không khác rõ, 1 seed; laptop, 186 sps). **Dự đoán "nhanh như B8/B14" sai**: mốc 0,9 muộn hơn cả E01 (1,249M) 0,25M, và muộn hơn B14 0,74M. Đường học không đều: flag_rate khi học 0,83 ở 1,0M, tụt 0,73 ở 1,25M rồi mới lên 0,9 ở 1,50M. conv1: không bộ lọc nào ngủ ở τ = 0,025 (bộ lọc không chết hẳn, đúng như thiết kế), nhưng ở τ = 0,1 thì 34–44% bộ lọc **yếu**, gần như E01 (41–44%); SiLU/GELU chỉ 0–6%. Tức là độ dốc 0,01 giữ cho bộ lọc còn gradient, nhưng tín hiệu ra quá nhỏ nên bộ lọc vẫn gần như vô dụng. Gradient (3 lô): cos 0,33 → 0,18, ‖g_c‖/‖g_a‖ 3,3 → 4,8, giống nhóm ReLU. KL tb 0–1M 0,0075, ngang bản gốc |

### Phát hiện phụ khi chạy B6: nhiều luồng torch hơn lại chậm hơn

Máy Colab runtime TPU v5e-1, chỉ dùng CPU: AMD EPYC 7B13, 12 nhân thật × 2 luồng = 24 vCPU, RAM 48 GB. Chip TPU không dùng.

1. **Nút cổ chai đổi chỗ theo kiến trúc.** Laptop chạy mạng Nature: nghẽn ở giả lập NES (khoảng 10 ms/bước). Colab chạy B6 (MLP 14,46M tham số) với `torch_threads=16`: chỉ được **103 sps**. `top` cho thấy CPU rảnh 78%, chờ đĩa 0%. Mỗi tiến trình game chỉ bận khoảng 9% thời gian (1 phút 55 giây CPU trong 22 phút). Tiến trình chính (mạng + vòng PPO) thì bận suốt. Tức là các game phải ngồi chờ mạng.
2. **Thời gian cập nhật một lô 512 của B6 theo số luồng** (đo trên máy trên, trong lúc B6 vẫn chạy, nên số tuyệt đối có thể lệch nhưng thứ tự rõ):

   | `torch_threads` | 2 | **4** | 8 | 12 | 16 |
   |---|---|---|---|---|---|
   | 1 lô 512 | 245,6 ms | **168,4 ms** | 181,8 ms | 381,0 ms | 447,9 ms |
   | 32 lô (1 vòng cập nhật) | 7,86 s | **5,39 s** | 5,82 s | 12,19 s | 14,33 s |

   16 luồng chậm **2,7 lần** so với 4 luồng. Từ 12 luồng trở lên thì thời gian tăng vọt.
3. **Giải thích có thể** (chưa đo tách riêng từng nguyên nhân):
   - **Tranh nhân:** 16 game + 16 luồng torch = 32 việc trên 12 nhân thật. Các luồng phải chia nhau một nhân qua siêu phân luồng, và hệ điều hành phải liên tục đổi việc.
   - **Chờ luồng chậm nhất:** mỗi phép nhân ma trận chia cho N luồng, rồi phải đợi tất cả xong (đồng bộ OpenMP). Chỉ cần một luồng bị game chen ngang là cả N luồng phải chờ.
   - **Băng thông RAM:** ma trận trọng số 28.224 × 512 (khoảng 58 MB) cộng gradient và trạng thái Adam không vừa bộ nhớ đệm. Thêm luồng không thêm đường truyền RAM, chỉ làm các luồng tranh nhau.
4. **Bài học:** máy nhiều nhân không có nghĩa là nên đặt nhiều luồng torch. Số luồng torch nên vào khoảng số nhân thật trừ đi phần dành cho các tiến trình môi trường. `torch_threads=4` của lệnh gốc là hợp lý. Sau khi đo, B6 được chạy lại từ đầu với `torch_threads=4`, đúng lệnh gốc. Tốc độ sau khi đổi: khoảng **184 sps**, so với 103 sps lúc dùng 16 luồng, tức **nhanh hơn 1,8 lần**. Thời gian B6 giảm từ khoảng 8,1 giờ xuống khoảng 4,5 giờ.

### Chẩn đoán cơ chế: vì sao B4, B8, B14 nhanh hơn bản gốc ở seed 1 (đo sau khi chạy)

**Cập nhật sau seed 2 (2026-12-21):** chỉ B5 (IMPALA) còn khác rõ ở seed 2 (mốc 0,9 0,692M). Còn B4, B8 và B14 đều **không còn khác rõ** theo luật 5: mốc 0,9 lần lượt là 1,094M, 1,196M và 1,024M, đều nằm trong khoảng 0,95–1,71M. Tuy vậy, cả 6 lần chạy (3 mã × 2 seed) vẫn đạt mốc 0,9 sớm hơn cả 2 seed bản gốc (1,249M; 1,409M). Vì vậy câu đúng mức là: "**có xu hướng** nhanh hơn, chưa đủ seed để kết luận". Phần chẩn đoán dưới đây giải thích vì sao seed 1 nhanh hơn, không chứng minh có lợi thế chung.

Ở seed 1, ba mã đi ngược giả thuyết theo chiều "nhanh hơn": B4 (2 thân riêng), B8 (GELU), B14 (SiLU). Ngoài ra B9 chậm hơn và kém ổn định. Để hiểu vì sao, B đo thêm 3 thứ trên checkpoint và log đã có (đo ngày 2026-12-20 và 2026-12-21, không huấn luyện thêm). Đây là quan hệ **tương quan**, chưa phải chứng minh nguyên nhân. Bản gốc E01/E02 (C chạy, feature 004) được lấy từ Drive của C: config.yaml đúng cấu hình gốc, có checkpoint 0,5M, 1,0M, 3M.

**Vì sao so được:** mọi mã đều dùng seed 1, và `train.py` gọi `torch.manual_seed(seed)` ngay trước khi tạo mạng. Vì vậy B9 (ReLU, 512), B8 (GELU) và B14 (SiLU) **bắt đầu từ cùng một bộ trọng số**, chỉ khác hàm kích hoạt. E01 (bản gốc seed 1) cũng bắt đầu từ đúng bộ trọng số đó, nên E01, B8, B14 là một bộ so sánh có cặp: cùng điểm xuất phát, chỉ khác hàm kích hoạt. E02 là bản gốc seed 2.

**1. KL không giải thích được sự khác biệt.** KL trung bình trong 0–1M bước (bỏ lần cập nhật đầu): bản gốc E01/E02 0,0073/0,0076; B14 (SiLU) 0,0088; B8 (GELU) 0,0090. Tức là SiLU/GELU có bước cập nhật to hơn bản gốc khoảng 20%. Nhưng B9 có KL còn cao hơn (0,0093) mà mốc 0,9 vẫn 1,065M, không nhanh hơn bản gốc rõ; B13 và B7 có KL khoảng 0,015 mà lại chậm. Tương quan hạng (Spearman) giữa KL và mốc 0,9 trên các mã B: ρ = −0,47 (n = 13). Kết luận: KL to hơn **không đủ** để giải thích vì sao SiLU nhanh hơn.

Phụ: so với bản gốc thật, B7 (LayerNorm) giật hơn rõ: KL trung bình 0,015 (gấp đôi bản gốc), cao nhất 0,052 (bản gốc 0,011–0,013). Điều này khớp với nhận xét ở dòng B7 trong bảng (lúc đó tạm so với B1–B3).

**2. ReLU để mất bộ lọc ở lớp tích chập đầu, SiLU cứu lại được.** Ảnh đầu vào toàn số không âm (0–1). Một bộ lọc conv1 có tổng trọng số âm thì cho kết quả âm với **mọi** ảnh. Với ReLU, bộ lọc đó ra 0 và có đạo hàm 0, nên không bao giờ được cập nhật nữa (chết vĩnh viễn). SiLU/GELU vẫn có đạo hàm khác 0 ở vùng âm, nên gradient còn kéo bộ lọc về được. Đo trên 2048 khung cố định (1024 từ B9 và 1024 từ B14, cùng một bộ cho mọi mã), ở 6 mốc 0,5–3,0M:

| conv1 (32 bộ lọc) | Lúc khởi tạo: không bao giờ dương | Sau khi học (0,5–3M): không bao giờ dương | Ngủ, τ = 0,025 | Mốc 0,9 |
|---|---|---|---|---|
| **E01: bản gốc ReLU, seed 1** | 34% (11/32) | 37,5–40,6%: không hồi lại, còn chết thêm | 41–44% | 1,249M |
| B9: ReLU, seed 1 (đầu policy gain 1,0) | 34% | 37,5–40,6% | 44–47% | 1,065M |
| E02: bản gốc ReLU, seed 2 | 16% | 19–22% | 31% | 1,409M |
| B8: GELU, seed 1 | 34% | 28% | 0% | 0,815M |
| B14: SiLU, seed 1 | 34% | 15,6%: hồi được hơn một nửa | 0% | 0,766M |

"Ngủ" theo định nghĩa của Sokar và cộng sự (ICML 2023): độ lớn kích hoạt trung bình của một nơ-ron chia cho trung bình của cả tầng, nhỏ hơn hoặc bằng τ. Với SiLU/GELU, một bộ lọc "không bao giờ dương" vẫn truyền tín hiệu âm nhỏ và vẫn có gradient, nên nó không ngủ. Ở lớp FC: E01 chết 8–12%, E02 10–13%, B9 7–12%, B1 (128 nút) 28–37%, B3 (1024 nút) khoảng 6%. B7 (LayerNorm) đưa FC về khoảng 0% nhưng conv1 vẫn ngủ 50–59%.

**Phản chứng (phải nói khi trình bày):**
- B4 (ReLU, 2 thân riêng): conv1 của thân actor ngủ tới 62–66%, vậy mà B4 học **nhanh hơn**.
- **E02 so với E01 (mạnh nhất):** cùng là bản gốc ReLU, E02 chỉ có 19–22% bộ lọc conv1 chết sau khi học, khoảng một nửa của E01 (37,5–40,6%), vậy mà E02 đạt mốc 0,9 **muộn hơn** (1,409M so với 1,249M). Nếu bộ lọc chết làm chậm thì phải ngược lại.

Kết luận đúng mức: "SiLU/GELU giữ được bộ lọc sống" là hiện tượng **đo được**, nhưng **chưa chứng minh** được đó là lý do chúng học nhanh hơn.

**3. Gradient của critic lớn hơn gradient của actor trên thân chung, nhưng hai bên không kéo ngược nhau.** Lấy lô 16 × 256 bước từ môi trường huấn luyện, tách loss thành phần actor (loss chính sách bị cắt trừ ent_coef × entropy) và phần critic (vf_coef × value_loss), rồi tính gradient của từng phần lên tham số thân chung. Đo ở checkpoint 0,5M và 1,0M. **Mỗi checkpoint đo trên 3 lô độc lập** (seed 7, 8, 9 cho cả môi trường lẫn việc lấy mẫu hành động). Số ghi dạng trung bình [thấp nhất, cao nhất] qua 3 lô.

Lần đo đầu (2026-12-20) chỉ dùng 1 lô và không cố định seed lấy mẫu hành động; chạy lại thì cos đổi hẳn (ví dụ B14 ở 0,5M: 0,44 rồi −0,004). Vì vậy các số của lần đó **đã bỏ**, thay bằng bảng dưới.

| Mã | cos(g_actor, g_critic) cả lô, 0,5M | cos cả lô, 1,0M | cos thấp nhất theo minibatch (0,5M / 1,0M) | ‖g_critic‖ / ‖g_actor‖, 0,5M | ‖g_critic‖ / ‖g_actor‖, 1,0M |
|---|---|---|---|---|---|
| E01 (ReLU, seed 1) | 0,01 [−0,12; 0,12] | 0,13 [−0,19; 0,42] | −0,28 / −0,44 | 3,2 [2,8; 3,6] | 5,3 [4,2; 6,0] |
| E02 (ReLU, seed 2) | 0,11 [−0,18; 0,45] | 0,23 [0,02; 0,58] | −0,30 / −0,36 | 3,4 [3,3; 3,6] | 5,9 [5,0; 7,6] |
| B9 (ReLU, gain 1,0) | 0,33 [0,07; 0,57] | 0,12 [0,01; 0,18] | −0,21 / −0,29 | 3,0 [2,2; 3,7] | 5,7 [4,7; 6,4] |
| B8 (GELU) | 0,01 [−0,15; 0,18] | 0,34 [0,28; 0,41] | −0,27 / −0,15 | 3,1 [3,1; 3,1] | 4,7 [3,4; 5,8] |
| B14 (SiLU) | 0,18 [0,06; 0,28] | 0,13 [−0,03; 0,33] | −0,26 / −0,24 | 2,7 [2,0; 3,4] | 7,5 [6,3; 9,7] |
| B7 (LayerNorm) | −0,00 [−0,12; 0,09] | −0,06 [−0,27; 0,06] | −0,24 / −0,34 | 1,6 [1,6; 1,7] | 2,5 [2,3; 2,9] |

(Ngưỡng của 2 vectơ ngẫu nhiên cùng kích thước là 1/√d ≈ 0,0008.)

- **cos dao động mạnh giữa các lô** (ví dụ E01 ở 1,0M: từ −0,19 đến 0,42), nên không mã nào có xu hướng "kéo ngược nhau" nhất quán. Trung bình thường hơi dương, tức là hai gradient gần như vuông góc hoặc hơi cùng hướng. Ý "critic và actor tranh nhau thân chung" **không được ủng hộ**.
- **Tỉ lệ độ lớn thì ổn định**: ở mọi mạng không có LayerNorm, gradient critic lớn gấp **khoảng 3 lần** gradient actor ở 0,5M và **5–7,5 lần** ở 1,0M, dù đã nhân vf_coef = 0,25. Khoảng [thấp nhất, cao nhất] của 3 lô hẹp. Cả gradient còn bị giới hạn chuẩn ở 0,5, nên phần dành cho actor nhỏ đi.
- Hiện tượng lấn át **không giải thích được SiLU**: B14 có tỉ lệ cao nhất ở 1,0M (7,5) mà vẫn đạt 0,9 sớm nhất trong nhóm thân chung 512.
- LayerNorm (B7) giảm tỉ lệ còn khoảng một nửa (1,6 và 2,5), nhưng B7 không nhanh hơn rõ.
- Với B4 (2 thân riêng): giả thuyết "thân actor không bị critic lấn át nên học nhanh hơn" vẫn có thể đúng, nhưng chưa được kiểm tra trực tiếp. Ở seed 2, B4 cũng không còn nhanh hơn rõ. Lưu ý: Adam chuẩn hóa độ lớn theo từng tham số, nên tỉ lệ gradient không chuyển thẳng thành tỉ lệ cập nhật.

**Việc cần làm để chứng minh nguyên nhân (chưa chạy, mỗi lần đổi 1 yếu tố, theo lệnh gốc):**

| Mã đề xuất | Phần đổi | Dự đoán nếu giả thuyết đúng |
|---|---|---|
| **B15 (đã chạy, xong 2026-12-21 04:52)** | `model.activation=leaky_relu` | Chọn LeakyReLU thay vì ELU: LeakyReLU giữ nguyên dạng gấp khúc của ReLU, chỉ bỏ vùng đạo hàm 0, nên tách được đúng một yếu tố "bộ lọc chết". ELU vừa trơn vừa không chết, nên không tách được. Dự đoán và kết quả xem dòng B15 trong bảng và đoạn ngay dưới |
| (chưa đặt) | `algo.vf_coef=0.1` | Giảm lấn át của critic trên thân chung. Nếu mốc 0,9 gần B4 (0,905M) thì giả thuyết "critic lấn át" được củng cố |

**Kết quả B15 (LeakyReLU, seed 1): giả thuyết "chỉ cần bộ lọc không chết" bị bác ở seed này.** Dự đoán ghi trước: nếu bộ lọc chết là nguyên nhân thì mốc 0,9 khoảng 0,77–0,9M; nếu ≥ 1,1M thì lợi thế nằm ở chỗ khác. Kết quả: **1,503M**, muộn hơn cả E01 (1,249M). Đo conv1 cho thấy lý do có thể: với độ dốc 0,01, bộ lọc "không bao giờ dương" vẫn còn gradient (0% ngủ ở τ = 0,025) nhưng tín hiệu ra nhỏ cỡ 1% nên vẫn yếu (34–44% ở τ = 0,1, gần bằng E01). SiLU/GELU có vùng âm cho tín hiệu đáng kể (SiLU nhỏ nhất khoảng −0,28) nên bộ lọc vẫn **dùng được**, không chỉ "còn sống" (0–6% ở τ = 0,1). Giả thuyết được sửa lại: điều quan trọng có thể là bộ lọc ở vùng âm **còn đóng góp tín hiệu**, không phải chỉ còn đạo hàm khác 0. Giả thuyết mới này mới chỉ khớp sau khi thấy dữ liệu, chưa được kiểm tra. Lưu ý: B15 và E01 đều nằm trong khoảng "không khác rõ" (0,95–1,71M), và chỉ có 1 seed, nên đây là một dự đoán thất bại chứ không phải kết luận LeakyReLU kém hơn ReLU.

Seed 2 của B4, B8, B14, B10 (chạy trên Kaggle, xong ngày 2026-12-20 và 2026-12-21) là một phép thử: ở seed 2, ReLU lúc khởi tạo chỉ mất 16% bộ lọc conv1, so với 34% ở seed 1. **Kết quả:** khoảng cách giữa SiLU/GELU và bản gốc thu hẹp lại. B14 đạt 0,9 sớm hơn E02 0,39M (seed 1: sớm hơn E01 0,48M); B8 sớm hơn E02 0,21M (seed 1: 0,43M). Điều này **hợp với** giả thuyết "SiLU/GELU có lợi nhờ cứu bộ lọc": khi ReLU mất ít bộ lọc hơn thì lợi thế cũng nhỏ đi. Nhưng chỉ có 2 seed, và độ lệch giữa 2 seed bản gốc đã là 0,16M, nên đây chỉ là gợi ý, không phải bằng chứng.

**Đo conv1 trên checkpoint seed 2 (2026-12-21; dự đoán ghi trước khi đo: B8/B14 seed 2 gần 0% ngủ, E02 khoảng 19–22% "không bao giờ dương").** Cùng 2048 khung cố định như trên. E02 và B8/B14 seed 2 bắt đầu từ cùng một bộ trọng số, nên đây là **cặp so sánh thứ hai**.

| conv1 (32 bộ lọc), seed 2 | Không bao giờ dương (0,5–3M) | Ngủ, τ = 0,025 | Mốc 0,9 |
|---|---|---|---|
| E02: ReLU | 19–22% | 31% | 1,409M |
| B8 s2: GELU | 9,4% (lúc khởi tạo 16%: hồi lại) | 0% | 1,196M |
| B14 s2: SiLU | 6,3% (hồi lại) | 0% | 1,024M |
| B4 s2: ReLU, 2 thân, thân actor | 22–34% | 34–53% | 1,094M |
| B10 s2: ReLU + CoordConv | 28–41% | 31–44% | 1,159M |

Dự đoán **đúng**: ở cả 2 cặp (seed 1 và seed 2), SiLU/GELU không có bộ lọc ngủ, còn ReLU thì có. Tuy nhiên B4 s2 và B10 s2 có nhiều bộ lọc ngủ hơn E02 mà vẫn đạt 0,9 sớm hơn E02. Đây là thêm hai phản chứng cho ý "bộ lọc ngủ làm chậm", cùng kiểu với E02 so với E01.

**Thống kê cho mẫu nhỏ (tính 2026-12-21).** Cách tính: giả sử đổi kiến trúc không có tác dụng gì, thì các lần chạy hoán đổi cho nhau được, và xác suất để 2 lần chạy bản gốc tình cờ là 2 lần chậm nhất bằng 1 / (số cách chọn 2 trong n).
- B4, B8, B14 (6 lần chạy) đều đạt 0,9 sớm hơn cả 2 seed bản gốc: p = 1/28 ≈ **0,036**.
- Chỉ xét SiLU và GELU (4 lần chạy): p = 1/15 ≈ **0,067**, chưa qua ngưỡng 0,05.
- Một mã có 2 seed so với 2 seed bản gốc: p nhỏ nhất có thể đạt là 1/6 ≈ 0,17. Nghĩa là **với 2 seed mỗi bên thì không bao giờ chứng minh được khác biệt ở mức 0,05**, dù kết quả có đẹp đến đâu. Cần ít nhất 3 seed mỗi bên (p nhỏ nhất 0,05), tốt hơn là 4 (0,014).
- Phải nói kèm hai điểm yếu. (1) **Chọn sau khi thấy kết quả:** B4, B8, B14 được chọn ra vì nhanh ở seed 1, trong số 14 mã, nên p = 0,036 đánh giá thấp xác suất tình cờ. Phép thử công bằng chỉ là seed 2. (2) **Bản gốc có thể là seed chậm:** ở seed 1 có 9/13 mã nhanh hơn E01, kể cả B9 chỉ đổi gain đầu policy; ở seed 2 cả 4/4 mã nhanh hơn E02, kể cả B10. Bản gốc chỉ có 2 seed, nên rất có thể cả hai đều nằm ở phía chậm của phân bố. Khi đó các chữ "nhanh hơn" ở trên phần lớn là do mốc so sánh thấp.
- Đã kiểm tra khả năng lệch hệ thống: code huấn luyện từ 2026-11-30 đến nay chỉ đổi `model.py` (mặc định đã có test giữ đúng mạng cũ); cấu hình E01/E02 giống các lần chạy B, chỉ khác `video: true` (chỉ quay lúc chấm). E01/E02 chạy GPU của C, các lần chạy B chạy CPU. Khác máy làm đường đi ngẫu nhiên khác nhau nhưng không làm lệch về một phía.

**Đợt seed 3 trên vast.ai (dự đoán ghi 2026-12-21 11:53, TRƯỚC KHI CHẠY).** Năm lần chạy, cùng lệnh gốc ở luật 2 (thêm `video=false`, chỉ tắt quay video lúc chấm, không ảnh hưởng việc học), chạy song song trên một máy vast.ai (ghi tên máy, bước/giây khi có). E05 (lúc ghi dự đoán đặt tên E03, đổi thành E05 ngày 2026-12-21 vì E03, E04 đã là 2 lần chạy γ = 0,99 của thí nghiệm 004; chỉ đổi tên, không đổi gì khác) là **seed mới** của bản gốc, không phải chạy lại E01/E02.

| Mã | Thư mục | Phần đổi | Dự đoán (ghi trước) | Mốc 0,5 | Mốc 0,9 | 20 lượt |
|---|---|---|---|---|---|---|
| E05 | `runs/1-1/exp-gamma09-s3` | (bản gốc), `seed=3` | Mốc 0,9 nằm trong 0,95–1,71M như E01/E02. Nếu E05 < 0,95M thì E01/E02 nhiều khả năng là 2 seed chậm, và các chữ "nhanh hơn" ở trên phải hạ xuống. | 0,532M | 0,934M | 19/20. **Dự đoán sai**: 0,934M < 0,95M, tức bản gốc seed 3 tự nó đã 'khác rõ' so với E01/E02. E01/E02 đúng là 2 seed chậm. 334 sps; vast.ai #66771259 (88 vCPU, RTX 3060), 5 lần chạy song song |
| B5 s3 | `runs/1-1/thu-B5-s3` | `model.arch=impala`, `seed=3` | Mốc 0,9 **< 0,95M** (khác rõ, nhanh hơn), và sớm hơn cả 3 seed bản gốc (E01, E02, E05). | 0,369M | 0,688M | 20/20. **Dự đoán đúng**: < 0,95M và sớm hơn cả 3 seed bản gốc. 263 sps |
| B14 s3 | `runs/1-1/thu-B14-s3` | `model.activation=silu`, `seed=3` | Mốc 0,9 **sớm hơn E05** (cùng seed nên cùng trọng số khởi tạo, so có cặp), nhưng có thể vẫn trong 0,95–1,71M (không khác rõ theo luật 5). 20 lượt ≥ 18/20. | 0,623M | 0,844M | 20/20. **Dự đoán đúng** nhưng sát: sớm hơn E05 0,09M. 321 sps |
| B8 s3 | `runs/1-1/thu-B8-s3` | `model.activation=gelu`, `seed=3` | Như B14 s3: sớm hơn E05, có thể không khác rõ. 20 lượt ≥ 18/20. | 0,549M | 0,840M | 20/20. **Dự đoán đúng** nhưng sát: sớm hơn E05 0,09M. 337 sps |
| B11 s2 | `runs/1-1/thu-B11-s2` | `model.arch=impala model.impala_scale=2`, `seed=2` | Giữ giả thuyết ghi 2026-12-18: **không khác rõ B5**, cụ thể là chênh với B5 s2 (0,692M) dưới 0,16M (bằng độ lệch giữa E01 và E02). Vẫn < 0,95M so với bản gốc. | 0,328M | 0,823M | 20/20. **Dự đoán đúng**: chậm hơn B5 s2 (0,692M) 0,13M, dưới 0,16M. 226 sps |

Cách kết luận (ghi trước khi chạy):
- **IMPALA (B5):** phép thử hoán vị một phía trên mốc 0,9, 3 seed B5 so với 3 seed bản gốc. Nếu cả 3 seed B5 sớm hơn cả 3 seed bản gốc thì p = 1/20 = **0,05**; lệch 1 seed thì p ≥ 0,1, khi đó chỉ nói "có xu hướng".
- **Hàm trơn (B8 + B14):** phép thử chính là **seed 3**, vì seed 1 và 2 đã được nhìn trước khi đặt giả thuyết. So có cặp B8 s3 và B14 s3 với E05. Phép phụ: gộp 6 lần chạy hàm trơn (B8, B14 × seed 1–3) so với 3 seed bản gốc, p nhỏ nhất 1/84 ≈ 0,012; phải nói kèm rằng seed 1–2 bị chọn sau khi thấy kết quả.
- **IMPALA-Large (B11):** chỉ 2 seed, không tính p; so có cặp với B5 cùng seed.
- Báo p thật đúng như tính được, không đổi cách gộp sau khi thấy kết quả.

**Kết quả đợt seed 3 (tính 2026-12-21, sau khi chạy).** Phép thử hoán vị một phía trên mốc 0,9, dùng tổng hạng (Mann–Whitney; phần ghi trước chỉ nói "hoán vị một phía", việc chọn tổng hạng làm thống kê là quyết định sau khi chạy, nhưng với B5 thì thống kê nào cũng cho cùng 1/20), 3 seed bản gốc: E01 1,249M, E02 1,409M, E05 0,934M.
- **IMPALA (B5): p = 1/20 = 0,05.** Cả 3 seed B5 (0,836M; 0,692M; 0,688M) đều sớm hơn cả 3 seed bản gốc, kể cả E05 là seed bản gốc nhanh nhất. Đây là mức nhỏ nhất có thể có với 3 seed mỗi bên. Trung bình B5 0,739M so với bản gốc 1,197M, tức cần khoảng **62% số bước**.
- **SiLU (B14): p = 2/20 = 0,10. GELU (B8): p = 2/20 = 0,10.** Ở mỗi mã, seed 2 (1,024M; 1,196M) chậm hơn E05 (0,934M). Phép chính ghi trước là seed 3 so có cặp với E05: cả B14 s3 và B8 s3 đều sớm hơn E05, đúng dự đoán, nhưng chỉ hơn 0,09M, nhỏ hơn nhiều so với độ lệch giữa các seed bản gốc (0,934–1,409M).
- **Gộp hàm trơn (6 lần chạy so với 3 bản gốc): p = 4/84 ≈ 0,048.** Chỉ vừa dưới 0,05, và seed 1–2 đã bị chọn sau khi thấy kết quả (như ghi trước), nên con số này đánh giá thấp xác suất tình cờ. Câu đúng mức vẫn là: "hàm trơn **có xu hướng** nhanh hơn, chưa chứng minh được".
- **IMPALA-Large (B11):** seed 1 sớm hơn B5 0,14M, seed 2 muộn hơn B5 0,13M. Không thấy lợi gì từ việc gấp đôi số kênh ở 1-1, khớp giả thuyết ghi 2026-12-18. B11 chạy chậm hơn B5 (226 so với 263 sps khi chạy song song).
- **E05 sai dự đoán, và điều đó quan trọng:** bản gốc seed 3 đạt 0,9 ở 0,934M, dưới ngưỡng "khác rõ" 0,95M của luật 5. Nghĩa là luật 5 đặt theo 2 seed chậm nên quá chặt về phía "nhanh hơn". Các chữ "khác rõ: nhanh hơn" chỉ dựa vào 1 seed ở bảng trên (B4 s1, B8 s1, B14 s1, B11, B12) cần đọc với lưu ý này. Riêng IMPALA vẫn đứng vững vì thắng cả E05.

**B16: IMPALA + SiLU (dự đoán ghi 2026-12-21 17:10, TRƯỚC KHI CHẠY).** Câu hỏi: B5 (IMPALA) và B14 (SiLU) đều nhanh hơn bản gốc khi đổi riêng, vậy ghép lại có nhanh hơn IMPALA không? So với **B5**, chỉ khác đúng hàm kích hoạt. Đã kiểm tra: cùng seed thì B16 và B5 có trọng số khởi tạo trùng nhau (`torch.equal`), cùng 2.084.824 tham số. Lệnh gốc ở luật 2, thêm `video=false model.arch=impala model.activation=silu`, chạy 3 seed song song trên vast.ai.

| Mã | Thư mục | Seed | Dự đoán (ghi trước) | Mốc 0,5 | Mốc 0,9 | 20 lượt |
|---|---|---|---|---|---|---|
| B16 s1 | `runs/1-1/thu-B16-s1` | 1 | **Không khác rõ B5**: chênh với B5 cùng seed dưới 0,16M. Lý do: SiLU giúp mạng Nature vì cứu bộ lọc conv1 bị chết; IMPALA có max-pool và khối dư nên có thể không có nhiều bộ lọc chết để cứu, và lợi ích của hai thay đổi không cộng dồn. Vẫn < 0,95M so với bản gốc. 20 lượt ≥ 18/20. | 0,381M | 0,750M | 20/20. **Dự đoán đúng**: sớm hơn B5 s1 (0,836M) 0,086M, dưới 0,16M. 315 sps; vast.ai #66771259, 6 lần chạy song song |
| B16 s2 | `runs/1-1/thu-B16-s2` | 2 | (như trên) | 0,307M | 0,520M | 20/20. **Dự đoán sai sát**: sớm hơn B5 s2 (0,692M) 0,172M, vượt ngưỡng 0,16M một chút. 215 sps |
| B16 s3 | `runs/1-1/thu-B16-s3` | 3 | (như trên) | 0,365M | 0,586M | 20/20. **Dự đoán đúng**: sớm hơn B5 s3 (0,688M) 0,102M, dưới 0,16M. 214 sps |

Cách kết luận (ghi trước): phép thử hoán vị một phía, tổng hạng, 3 seed B16 so với 3 seed B5 (0,836M; 0,692M; 0,688M). Chỉ gọi "IMPALA + SiLU tốt hơn IMPALA" khi p = 0,05 (cả 3 seed B16 sớm hơn cả 3 seed B5, tức đều < 0,688M). Kèm so có cặp từng seed. Chỉ chạy 3 seed, không chạy thêm dù kết quả thế nào. Bản nộp không đổi trong mọi trường hợp.

**K3: IMPALA + SiLU + frame_diff + bỏ thưởng entropy (dự đoán ghi 2026-12-21 17:22, TRƯỚC KHI CHẠY).** Câu hỏi: ghép cả 3 thứ có dấu hiệu nhanh hơn khi thử riêng trên mạng Nature (B14 SiLU 3 seed p = 0,10; A11 frame_diff 0,741M, 1 seed; C3 `ent_coef=0` 0,729M, 1 seed) lên IMPALA thì có nhanh hơn IMPALA không? So với **B5**. Đây là tổ hợp nên đổi 3 thứ cùng lúc: kết quả chỉ cho biết tác dụng của cả tổ hợp, không tách được từng thứ. Đã kiểm tra: cùng seed thì trọng số khởi tạo trùng B5 (frame_diff không thêm tham số). Lệnh gốc ở luật 2, thêm `video=false model.arch=impala model.activation=silu model.frame_diff=true algo.ent_coef=0.0`, 3 seed.

| Mã | Thư mục | Seed | Dự đoán (ghi trước) | Mốc 0,5 | Mốc 0,9 | 20 lượt |
|---|---|---|---|---|---|---|
| K3 s1 | `runs/1-1/thu-K3-s1` | 1 | **Không khác rõ B5** (chênh với B5 cùng seed dưới 0,16M). Lý do: dữ liệu nhóm đã 2 lần cho thấy ghép thêm lên IMPALA không cộng dồn (M1 IMPALA + LayerNorm + res_gain 1,274M, chậm hơn B5 0,836M; B11 gấp đôi kênh không hơn B5); và cả 3 thành phần đều có thể đang sửa cùng một điểm yếu của mạng Nature. 20 lượt ≥ 18/20. | 0,258M | 0,430M | 19/20. **Dự đoán sai**: sớm hơn B5 s1 (0,836M) 0,406M, gấp 2,5 lần ngưỡng 0,16M. 213 sps; vast.ai #66771259, 6 lần chạy song song |
| K3 s2 | `runs/1-1/thu-K3-s2` | 2 | (như trên) | 0,258M | 0,578M | 20/20. **Dự đoán đúng** ở seed này: sớm hơn B5 s2 (0,692M) 0,115M, dưới 0,16M. 229 sps |
| K3 s3 | `runs/1-1/thu-K3-s3` | 3 | (như trên) | 0,258M | 0,471M | 20/20. **Dự đoán sai**: sớm hơn B5 s3 (0,688M) 0,217M. 229 sps |

Cách kết luận (ghi trước): như B16. Phép thử hoán vị một phía, tổng hạng, 3 seed K3 so với 3 seed B5. Chỉ gọi "tổ hợp K3 tốt hơn IMPALA" khi p = 0,05 (cả 3 seed K3 đều < 0,688M). Kèm so có cặp từng seed và so với B16. Chỉ chạy 3 seed. Bản nộp không đổi. Rủi ro riêng: `ent_coef=0` làm giảm khám phá, nên dù K3 nhanh ở 1-1 cũng không suy ra được là tốt ở màn khó.

**Kết quả B16 và K3 (tính 2026-12-22, sau khi chạy).** Cùng cách đã ghi trước: phép thử hoán vị một phía, tổng hạng, mốc 0,9, 3 seed mỗi bên. B5: 0,836M; 0,692M; 0,688M.

| So sánh | Mốc 0,9 trung bình | p | Có cặp theo seed |
|---|---|---|---|
| B16 so với B5 | 0,618M so với 0,739M (bằng 84%) | 4/20 = **0,20** | sớm hơn cả 3 seed (0,09; 0,17; 0,10M) |
| K3 so với B5 | 0,493M so với 0,739M (bằng 67%) | 1/20 = **0,05** | sớm hơn cả 3 seed (0,41; 0,12; 0,22M) |
| K3 so với B16 | 0,493M so với 0,618M | 2/20 = 0,10 | sớm hơn ở seed 1, 3; muộn hơn 0,06M ở seed 2 |
| K3 so với bản gốc (E01, E02, E05) | 0,493M so với 1,197M (bằng 41%) | 1/20 = 0,05 | |

- **B16 (IMPALA + SiLU): chưa chứng minh tốt hơn IMPALA.** B16 s1 (0,750M) muộn hơn B5 s2, s3, nên không đạt điều kiện ghi trước (cả 3 seed < 0,688M); p = 0,20. Có cặp thì cả 3 seed đều sớm hơn B5, nên nói đúng mức là "có xu hướng", giống SiLU trên mạng Nature. Dự đoán "không khác rõ" đúng ở seed 1, 3, sai sát ở seed 2 (0,172M so với ngưỡng 0,16M).
- **K3 (IMPALA + SiLU + frame_diff + `ent_coef=0`): tổ hợp nhanh hơn IMPALA, p = 0,05.** Cả 3 seed K3 đều sớm hơn cả 3 seed B5. Đây là mức nhỏ nhất có thể có với 3 seed mỗi bên. **Dự đoán "không khác rõ" sai** (sai ở seed 1, 3). Lý do ghi trước (ghép lên IMPALA không cộng dồn, như M1, B11) không đúng với tổ hợp này.
- **Không tách được phần đóng góp.** K3 đổi 3 thứ cùng lúc. So với B16 (chỉ khác frame_diff và `ent_coef=0`), K3 sớm hơn ở 2/3 seed, p = 0,10: hai thứ thêm vào có xu hướng giúp, nhưng không biết thứ nào. Mỗi thứ khi thử riêng trên mạng Nature chỉ có 1 seed (A11, C3).
- **Giới hạn.** Chỉ đo ở 1-1. K3 s1 chấm cuối 19/20 (2 seed còn lại 20/20). `ent_coef=0` bỏ thưởng khám phá, nên ở màn khó có thể học kém hơn; chưa thử. Tốc độ (khoảng 215–230 sps khi chạy 6 lần song song) ngang B16, tức frame_diff gần như không làm chậm.
- **Về bản nộp:** phần ghi trước nói "bản nộp không đổi". Nếu nhóm đổi bản nộp sau khi thấy kết quả này thì đó là quyết định mới, đặt sau khi chạy, phải ghi rõ như vậy trong báo cáo.

**Màn khó: B16, K3, K3e trên 6-1 rồi 4-2 (dự đoán ghi 2026-12-22 12:05, TRƯỚC KHI CHẠY).** Câu hỏi: lợi thế của các bản nền IMPALA ở 1-1 có giữ được ở màn khó không, và bỏ thưởng entropy có hại ở màn khó không? Mỗi bản 1 seed (seed 1), cùng đường với M4/M5 của C: **học 6-1 từ đầu** 3M bước (trọng số ngẫu nhiên, không nạp checkpoint 1-1), chấm `step_003002368.pt` trên 6-1, rồi **nạp sang 4-2** (`init_from`, khai báo `algo.total_steps=10000000`, `env.weights=[1.0,1.0,2.0,0.0,0.0]`), dừng sau checkpoint 4.501.504, chấm 9 checkpoint 4-2 (20 lượt, seed 2026). Lệnh chung lấy y như M4-Nature/M5-Nature, chỉ thêm tham số của từng bản. Script (ngoài repo, chạy trên Vast.ai): `run_B16_61_42.sh` (B chạy B16), `run_K3_K3e_61_42.sh` (C chạy K3, K3e). Thư mục `runs/6-1/<bản>-s1`, `runs/4-2/<bản>-transfer-nofarm-s1`.

Mốc so sánh là **M4-Nature, M5-Nature seed 1** (cùng đường học). **Không so với R07**: R07 học qua 1-1 và 6-1 trước (R05) và học lâu hơn, nên khác cả đường lẫn số bước.

| Bản | Tham số đổi so với Nature | frame_diff | ent_coef | Dự đoán 6-1 (mốc 0,9) | Dự đoán 4-2 (chấm ở 4.501.504) | 6-1: mốc 0,5 / 0,9 / 20 lượt | 4-2: mốc 0,5 / 0,9 / 20 lượt ở 4,5M |
|---|---|---|---|---|---|---|---|
| M4/M5-Nature (C, đã chạy) | | | 0,01 | 0,745M | 16/20; mốc 0,5 2,50M, mốc 0,9 4,20M | 0,455M / 0,745M / 20/20 | 2,50M / 4,20M / 16/20 |
| B16 | `model.arch=impala model.activation=silu` | không | 0,01 | **< 0,745M** | **≥ 16/20**, ngang K3e (chênh dưới 4 lượt) | 0,295M / 0,516M / 20/20 (đúng dự đoán) | không đạt / không đạt / **0/20** (sai dự đoán) |
| K3 | B16 + `model.frame_diff=true algo.ent_coef=0.0` | có | 0 | **< 0,745M** | **< 16/20**, và ít hơn K3e; mốc 0,9 ở 4-2 không đạt trong 4,5M | 0,225M / 0,516M / 20/20 (đúng dự đoán) | không đạt / không đạt / **0/20** (đúng dự đoán) |
| K3e | B16 + `model.frame_diff=true` | có | 0,01 | **< 0,745M** | **≥ 16/20**, hơn K3 | 0,328M / 0,705M / 20/20 (đúng dự đoán, sát: sớm hơn 0,04M) | 1,28M / không đạt / **15/20** (sai sát: hơn K3 nhưng thiếu 1 lượt so với ngưỡng 16) |

Lý do dự đoán:
- **6-1:** cả 3 bản nền IMPALA đều nhanh hơn Nature ở 1-1 (B5, B16, K3 đều < 0,95M ở cả 3 seed), và 6-1 học từ đầu cũng dễ như 1-1 (Nature cần khoảng 0,7M). Rủi ro đã biết: M4-M2 thắng Nature ở seed 1 nhưng thua ở seed 2, nên 1 seed có thể đánh lừa.
- **4-2, entropy:** ở 1-1, entropy của K3 tụt còn 0,37–0,42 ở 0,5M và 0,12–0,23 ở 3M, trong khi B5, B16 còn 0,50–0,68 ở 3M (đo từ `progress.csv`). Nạp sang 4-2 từ một chính sách gần như tất định mà không có thưởng khám phá thì khó tìm cách vượt chỗ khó mới. M5-Nature giữ entropy cũng chỉ đạt 16/20 ở 4,5M.
- **4-2, frame_diff (K3e so với B16):** không có lý do rõ để nghĩ frame_diff giúp hay hại ở 4-2, nên dự đoán ngang nhau.

Cách đọc kết quả (ghi trước): chỉ 1 seed mỗi bản nên **không tính p**, chỉ là thử một lần. 20 lượt chấm có nhiễu khoảng ±2 lượt, nên **chênh dưới 4 lượt coi là ngang**. K3 so với K3e đọc là tác dụng của entropy; K3e so với B16 đọc là tác dụng của frame_diff. Bản nộp 6-1 (R05) và 4-2 (R07) **không đổi** trong mọi trường hợp. Hạn cứng: 23:00 ngày 2026-12-22; chưa chạy xong thì dừng, báo kết quả tới checkpoint đã có và ghi rõ là chưa xong.

**Kết quả B16 (ghi 2026-12-22 15:13, sau khi chạy).** Chạy trên Vast.ai, đủ bước: 6-1 dừng ở 3.002.368, 4-2 dừng ở 4.509.696. 6-1: mốc 0,9 ở 0,516M, sớm hơn M4-Nature (0,745M) khoảng 31%, chấm 20/20, **đúng dự đoán**. 4-2: **0/20 ở cả 9 checkpoint** (0,5M đến 4,5M), khi học chạm cờ cao nhất 2%, trong khi M5-Nature đạt 16/20 ở 4,5M, **sai dự đoán** (chênh 16 lượt, quá xa ngưỡng 4 lượt). Chỗ kẹt đọc từ `eval/step_*.json`: tới 2M gần như mọi lượt dừng ở x = 1234 (chỗ ống cao, cũng là chỗ R06 kẹt); từ 2,5M vượt được nhưng nhiều lượt chạy tới x 3538–3569, xa hơn chỗ R07 thắng (x = 3161), mà không thắng. **Video xác nhận** (chấm lại trên máy B 15:23, ra đúng từng lượt như Vast; video là lượt xa nhất x = 3569): Mario nhảy theo bục thang máy lên **trên trần**, chạy trên trần qua luôn ống ngang là lối ra thật (chỗ R07 thắng, x 3161), vào khu "WELCOME TO WARP ZONE!" rồi đứng ở mép phải trên trần, không xuống, cho tới khi đồng hồ về 000 (các lượt x 3538–3569 dài khoảng 2000 bước). Cách giải thích: thưởng tiến theo x vẫn tăng khi đi trên trần, nên đường này là cực trị cục bộ; lối ra thật bắt đầu ở x nhỏ hơn nên mạng ít khi thử. Video và ảnh ghép khung: `runs/4-2/B16-transfer-nofarm-s1/video/`. Chỉ 1 seed: không kết luận được IMPALA kém ở 4-2 (M5-M2, cũng nền IMPALA, đạt 15/20), chỉ nói được: lợi thế ở 1-1 và 6-1 **không tự chuyển sang 4-2**. Không chạy thêm seed (luật không mở lần chạy mới sau trưa 22/12). Kết quả: `E:\BTL_RL\vast\ket-qua-B16-61-42.zip` (ngoài repo).

**Kết quả K3, K3e (ghi 2026-12-22, sau khi chạy; C chạy, số lấy từ mục "K3 và K3e" của C ở phần Vòng 2).** 6-1: K3 đạt mốc 0,9 ở 0,516M, K3e ở 0,705M, cả hai 20/20, đúng dự đoán; K3e chỉ sớm hơn M4-Nature 0,04M nên lợi thế rất nhỏ. 4-2 ở 4,5M: K3 0/20 (mốc 0,5 không đạt; ở 3,5M cả 20 lượt dừng ở x = 1234, cùng chỗ B16 và R06 kẹt), **đúng dự đoán**. K3e 15/20 (mốc 0,5 ở 1,28M, mốc 0,9 không đạt; điểm lên xuống: 10/20 ở 1,5M rồi 1/20 ở 2M), **sai sát**: thiếu 1 lượt so với ngưỡng 16 đã ghi; theo luật chênh dưới 4 lượt thì ngang M5-Nature (16/20).

Đọc theo cách đã ghi trước (1 seed, không tính p):
- **Entropy (K3 so với K3e):** 0/20 so với 15/20, chênh 15 lượt. Phù hợp giả thuyết bỏ thưởng entropy làm chính sách cứng lại và kẹt ở 4-2. Lưu ý: hai bản đã khác entropy từ 6-1 nên checkpoint nguồn khác nhau; không tách được ảnh hưởng ở 6-1 với ở 4-2.
- **frame_diff (K3e so với B16):** 15/20 so với 0/20, nhưng **không đọc là frame_diff giúp**: B16 hỏng vì đi đường trên trần (xem video), và hai bản xuất phát từ hai checkpoint 6-1 khác nhau. Một seed không tách được frame_diff với chuyện chọn đường.
- **Tổng:** 6-1 đúng cả 3 dự đoán. 4-2 đúng 1 (K3), sai 2 (B16 sai rõ, K3e sai sát). Không bản nào nền IMPALA của B vượt M5-Nature ở 4-2. Lợi thế ở 1-1 và 6-1 không chuyển sang 4-2. Bản nộp 6-1 (R05) và 4-2 (R07) không đổi, như đã ghi trước.

**Chạy lại:** script `scripts/chan_doan.py`. Chạy từ thư mục repo (cần có `runs/1-1/thu-B*-s*`, và bản gốc của C ở `runs/1-1/exp-gamma09-s1`, `-s2`): `python scripts/chan_doan.py --phan 1 2 3 4`. Kết quả nằm trong `runs/chan-doan/phan1.csv` đến `phan4.csv`; phần 3 có thêm `phan3-tong-hop.csv` (3 lô, seed 7, 8, 9). Đo riêng vài mã: `--ma E02 B8s2 B14s2 --hau-to=_seed2` (kết quả seed 2 ở `phan1_seed2.csv`, `phan2_seed2.csv`). Trên Windows, nếu gặp lỗi `charmap codec` khi in tiếng Việt thì đặt `PYTHONUTF8=1`. Biểu đồ chấm ở slide: `python scripts/ve_bieu_do_cham.py docs/hinh/bieu-do-cham-phan-B.png`.

## Phần của C: thuật toán PPO (12 cấu hình, 14 lần chạy)

C1–C12 học từ đầu ở 1-1 với seed 1 và cùng mạng Nature-84 (1.688.232 tham số). Nhóm chạy lại C3 và C4 từ đầu với seed 2 vì cả hai vượt ngưỡng phân biệt ở seed 1. Hai mốc ghi số bước đầu tiên mà `flag_rate` khi học đạt 50% và 90%. Cột **20 lượt** ghi số lần chạm cờ khi chấm riêng checkpoint bước 3.002.368 với seed 2026. Cột **SPS** lấy số bước/giây ở dòng cuối của `progress.csv`. Các bảng M1–M4 bên dưới dùng cùng cách tính.

| Mã | Phần đổi | Câu hỏi trả lời được | Giả thuyết (C ghi trước khi chạy) | Mốc 0,5 | Mốc 0,9 | 20 lượt | SPS |
|---|---|---|---|---:|---:|---:|---:|
| C1 | `algo.clip_coef=0.1` | vì sao cắt 0,2? | Thu hẹp ngưỡng cắt xuống 0,1 sẽ làm mốc 0,5 đến muộn hơn vì PPO ngừng khuyến khích tăng xác suất của hành động có lợi sớm hơn. | 753.664 | 1.343.488 | 19/20 | 622,4 |
| C2 | `algo.clip_coef=0.3` | (như trên) | Nới ngưỡng cắt lên 0,3 sẽ giúp đạt mốc 0,5 sớm hơn vì PPO có thể tăng xác suất của các pha nhảy thành công nhiều hơn trong mỗi vòng học. | 565.248 | 1.253.376 | 20/20 | 621,8 |
| C3 (seed 1) | `algo.ent_coef=0.0` | Bỏ thưởng khám phá thì sao? | Bỏ thưởng entropy sẽ làm mốc 0,9 đến muộn hơn vì tác tử dễ lặp lại cách chạy đã có thưởng và ít thử thời điểm nhảy mới khi gặp hố. | 425.984 | 729.088 | 20/20 | 630,9 |
| C3 (seed 2) | `algo.ent_coef=0.0` | C3 có tiếp tục đạt 90% sớm hơn bản gốc? | Lặp lại C3, đối chiếu với E02. | 425.984 | 700.416 | 19/20 | 616,9 |
| C4 (seed 1) | `algo.ent_coef=0.05` | Khám phá nhiều hơn thì sao? | Tăng thưởng entropy lên 0,05 sẽ làm mốc 0,9 đến muộn hơn vì tác tử vẫn hay thử hành động khác ngay cả khi đã học được cách nhảy đúng. | 1.425.408 | 2.498.560 | 18/20 | 605,2 |
| C4 (seed 2) | `algo.ent_coef=0.05` | C4 có tiếp tục đạt 90% muộn hơn bản gốc? | Lặp lại C4, đối chiếu với E02. | 1.601.536 | 2.998.272 | 17/20 | 606,6 |
| C5 | `algo.vf_coef=0.5` | vì sao hệ số critic 0,25? | Tăng hệ số critic lên 0,5 sẽ làm mốc 0,5 đến muộn hơn vì các lớp dùng chung chịu ảnh hưởng mạnh hơn từ sai số dự đoán giá trị, nhất là đầu quá trình học. | 684.032 | 1.261.568 | 20/20 | 565,4 |
| C6 | `algo.update_epochs=8` | 8 epoch (gốc 4): học lại dữ liệu nhiều lần hơn có lợi không? | Tăng từ 4 lên 8 epoch sẽ giúp đạt mốc 0,5 sau ít bước môi trường hơn vì tác tử học lại mỗi pha vượt chướng ngại thành công nhiều lần hơn. | 491.520 | 1.413.120 | 19/20 | 142,4 |
| C7 | `algo.num_minibatches=4` | lô 1024 mẫu (gốc 512): lô to hơn thì sao? (số lần cập nhật mỗi vòng cũng giảm từ 32 xuống 16) | Tăng kích thước lô lên 1.024 mẫu sẽ làm mốc 0,5 đến muộn hơn vì mỗi vòng học chỉ còn 16 lần cập nhật trọng số thay vì 32. | 921.600 | 1.540.096 | 20/20 | 586,7 |
| C8 | `algo.gae_lambda=1.0` | vì sao λ = 0,95? | Tăng λ lên 1 sẽ làm mốc 0,9 đến muộn hơn vì lợi thế ước lượng phụ thuộc nhiều hơn vào phần thưởng ở các bước xa và dễ dao động giữa các lượt chơi. | 634.880 | 1.126.400 | 20/20 | 592,5 |
| C9 | `algo.norm_adv=false` | chuẩn hóa lợi thế có cần không? | Bỏ chuẩn hóa lợi thế sẽ làm mốc 0,9 đến muộn hơn vì độ lớn của lợi thế thay đổi giữa các lô, khiến mức ảnh hưởng của phần thưởng entropy lên cập nhật chính sách cũng thay đổi. | 585.728 | 1.572.864 | 20/20 | 614,6 |
| C10 | `algo.anneal_lr=false` | vì sao giảm dần tốc độ học? | Giữ nguyên tốc độ học sẽ giúp đạt mốc 0,5 sớm hơn nhưng dễ làm giảm số lượt thắng khi chấm cuối vì các bước cập nhật lớn vẫn có thể phá vỡ cách nhảy đã học. | 622.592 | 1.343.488 | 20/20 | 593,3 |
| C11 | `algo.clip_vloss=true` | bật cắt mất mát critic (đã cài trong `ppo.py` nhưng mặc định tắt): có giúp ổn định hơn không? | Bật cắt giá trị sẽ làm mốc 0,5 đến muộn hơn vì khi dự đoán ban đầu lệch xa mục tiêu, hàm mất mát ít khuyến khích critic sửa sai quá 0,2 trong một vòng học. | 512.000 | 1.196.032 | 19/20 | 152,6 |
| C12 | `env.normalize_reward=false` | bỏ chuẩn hóa phần thưởng động lúc học ảnh hưởng thế nào tới thang đo và `value_loss` của critic? | Bỏ chuẩn hóa thưởng sẽ làm mốc 0,5 đến muộn hơn vì dự kiến giá trị mục tiêu có biên độ lớn hơn, khiến `value_loss` tăng và critic chi phối cập nhật các lớp dùng chung. | 729.088 | 1.212.416 | 20/20 | 618,2 |

### Ảnh hưởng của thưởng entropy trên màn 1-1

**Ở cả hai seed, C3 đạt tỉ lệ chạm cờ 90% sớm nhất, tiếp theo là bản gốc rồi đến C4.** Bảng dưới so sánh trung bình số bước của cùng hai seed huấn luyện. Cột cuối ghi riêng kết quả chấm 20 lượt của từng seed.

| Cấu hình | Hệ số entropy | Số bước trung bình đến 90% | So với E01/E02 | Thắng cuối (seed 1 / seed 2) |
|---|---:|---:|---:|---:|
| C3 | 0 | 714.752 | Giảm 46,22% | 20/20 và 19/20 |
| Bản gốc (E01, E02) | 0,01 | 1.329.152 | Mốc đối chiếu | 20/20 và 20/20 |
| C4 | 0,05 | 2.748.416 | Tăng 106,78% | 18/20 và 17/20 |

- **C3 trái với giả thuyết ban đầu.** Khi bỏ thưởng entropy, cả hai seed đều đạt 90% trước 950.000 bước. C3 tiết kiệm bước học nhưng chưa cho thấy lợi thế về tỉ lệ thắng cuối so với bản gốc.
- **C4 đúng với giả thuyết ban đầu.** Cả hai seed đều cần hơn 1.710.000 bước để đạt 90%. Seed 2 chỉ đạt mốc này ở lần cập nhật áp chót và thắng 17/20 khi chấm cuối. Theo luật 5, C4 thuộc nhóm học chậm. Kết quả này chưa cho thấy tác tử từng chơi tốt rồi sụp về cuối.

Hai seed cho cùng chiều kết quả trên 1-1. Chưa đủ dữ liệu để kết luận hệ số 0 là tối ưu trên các màn khác. Mười cấu hình C còn lại chưa phân biệt được với bản gốc sau một seed.

**Máy chạy.** C6 và C11 chạy trên Kaggle (Xeon 2 GHz, 4 vCPU, Tesla T4, 1 luồng Torch). C9 và C12 bắt đầu trên Kaggle rồi tiếp tục từ bước 2.502.656 trên laptop. Cả hai đã đạt mốc 0,9 trước khi chuyển máy, còn SPS trong bảng chỉ phản ánh đoạn chạy tiếp. Các mã còn lại chạy trọn trên laptop (Ryzen 7 7840HS, RTX 3050 Laptop 6 GB, 4 luồng Torch).

## Vòng 2: tổ hợp kiến trúc hiện đại và đối chứng màn khó

M1–M3 thử các tổ hợp kiến trúc và cách xử lý ảnh trên 1-1. M4 so sánh tổ hợp được chọn với Nature-84 trên 6-1. Năm lần chạy ban đầu đều học từ đầu với seed 1, γ = 0,9 trên Ryzen 7 5800H và RTX 3060 Laptop 6 GB. Nhóm lặp lại M2 với seed 2 trên Ryzen 7 7840HS và RTX 3050 Laptop 6 GB, rồi với seed 3 trên Kaggle (Xeon 2 GHz, 4 vCPU, Tesla T4). Cả ba lần giữ nguyên cấu hình mạng, môi trường và PPO. Seed 3 dùng một luồng Torch, hai seed đầu dùng bốn luồng.

### M1–M3 — Màn 1-1

| Mã | Cấu hình | Giả thuyết ghi trong giao thức trước khi chạy | Mốc 0,5 | Mốc 0,9 | 20 lượt | SPS | Tham số |
|---|---|---|---:|---:|---:|---:|---:|
| E01 | Nature-84, seed 1 | Đối chứng | 585.728 | 1.249.280 | 20/20 | 580,2 | 1.688.232 |
| E02 | Nature-84, seed 2 | Đối chứng | 675.840 | 1.409.024 | 20/20 | 589,7 | 1.688.232 |
| M1 | `model.arch=impala model.layer_norm=true model.res_gain=0.2` | LayerNorm và gain nhỏ ở khối dư giúp M1 đạt 90% sớm hơn B5. | 352.256 | 1.273.856 | 18/20 | 406,9 | 2.085.848 |
| M2 (seed 1) | `env.size=96 model.obs_size=96 model.arch=impala model.impala_scale=2 model.layer_norm=true model.res_gain=0.2 model.crop_hud=14` | Ảnh nét hơn, cắt HUD và tăng số kênh giúp M2 cần ít bước hơn M1 nhưng tốn thêm thời gian mỗi lần cập nhật. | 413.696 | **589.824** | 20/20 | 309,8 | 4.720.040 |
| M2 (seed 2) | Giữ nguyên cấu hình M2, học từ đầu | Kiểm tra xem M2 có tiếp tục đạt 90% trước 950.000 bước và thắng ít nhất 18/20 khi chấm cuối. | **274.432** | **716.800** | 20/20 | 211,4 | 4.720.040 |
| M2 (seed 3) | Giữ nguyên cấu hình M2, học từ đầu | Đối chiếu với Nature-84 (E05) và IMPALA (B5) cùng seed. | 356.352 | **557.056** | 20/20 | 106,2 | 4.720.040 |
| M3 | `env.size=128 model.obs_size=128 model.arch=impala model.layer_norm=true model.res_gain=0.2 model.coord_conv=true model.crop_hud=18 model.hidden=256` | CoordConv và ảnh độ phân giải cao giúp định vị chướng ngại, đạt 50% sớm hơn M1. | 446.464 | 929.792 | 19/20 | 322,2 | 1.935.864 |

**Chọn M2 cho M4 dựa trên seed 1.** Cả ba tổ hợp đạt ít nhất 18/20. M1 đạt 50% sớm nhất, còn M2 đạt 90% sớm nhất. M3 cũng đạt 90% trước ngưỡng 950.000 bước, nhưng đạt 50% muộn hơn M1. Giả thuyết của M1 chưa được ủng hộ ở seed 1 vì M1 cần khoảng 1,274 triệu bước để đạt 90%, nhiều hơn B5 cùng seed (0,836 triệu).

#### M2 qua ba seed trên 1-1

**Trên 1-1, M2 cần trung bình ít hơn khoảng 48,1% số bước môi trường so với Nature-84 để lần đầu đạt tỉ lệ chạm cờ 90% khi học.** Cả ba seed M2 đều thắng 20/20 khi chấm cuối. Ngay cả lần M2 đạt 90% muộn nhất (716.800 bước) cũng sớm hơn lần Nature-84 tốt nhất (E05, khoảng 934.000 bước).

| Cấu hình | Mốc 90% seed 1 | Seed 2 | Seed 3 | Trung bình | Thắng cuối theo thứ tự seed 1, 2, 3 |
|---|---:|---:|---:|---:|---|
| Nature-84 (E01, E02, E05) | 1,249M | 1,409M | 0,934M | 1,197M | 20/20, 20/20, 19/20 |
| IMPALA (B5) | 0,836M | 0,692M | 0,688M | 0,739M | 20/20, 20/20, 20/20 |
| IMPALA-Large và các thay đổi của M2 | **0,590M** | 0,717M | **0,557M** | **0,621M** | 20/20, 20/20, 20/20 |

Mỗi ô mốc 90% tính theo triệu bước, làm tròn đến nghìn bước. M2 cần trung bình 621.227 bước. Số liệu E05 và B5 lấy từ bảng phần B.

- **Quá trình học.** Seed 2 đạt 50% sớm nhất nhưng cần thêm 442.368 bước để lên 90%, lâu nhất trong ba seed. Seed 3 đạt 90% sớm nhất và cũng bắt đầu chuỗi 25 lần cập nhật liên tiếp đạt ít nhất 90% sớm nhất, ở bước 1.126.400. Mốc bắt đầu chuỗi này ở seed 1 và 2 lần lượt là 1.273.856 và 1.167.360.
- **Đánh giá cuối.** Với seed đánh giá 2026 và cùng chuỗi NOOP, cả ba bản M2 đều chạm cờ ở x = 3.161 trong cả 20 lượt. Số bước trung vị để thắng lần lượt là 264, 269 và 264. Đơn vị lặp lại là ba seed huấn luyện.

#### IMPALA cải thiện được gì so với Nature-84?

**Trên 1-1, chỉ đổi kiến trúc từ Nature-84 sang IMPALA (B5) giúp giảm khoảng 38% số bước để lần đầu đạt 90% khi học.** Với cùng đầu vào 84×84, B5 cần trung bình 0,739 triệu bước so với 1,197 triệu của Nature-84 (E01, E02, E05). Ngay cả lần B5 chậm nhất (0,836 triệu) cũng đạt mốc sớm hơn lần Nature-84 nhanh nhất (0,934 triệu). Phép thử hoán vị một phía ở phần B cho p = 0,05. Đây là mức nhỏ nhất có thể với ba seed mỗi nhóm, và nhóm đã xem kết quả hai seed đầu trước khi lên kế hoạch chạy seed 3.

**M2 cần ít hơn khoảng 15,9% số bước so với B5 trung bình qua ba seed.** M2 đạt 90% sớm hơn B5 ở seed 1 và 3 nhưng muộn hơn ở seed 2. Theo phép hoán vị tổng hạng một phía như phần B, M2 so với Nature-84 có p = 0,05 và M2 so với B5 có p = 0,20. Đây là phân tích thăm dò vì nhóm chọn M2 sau khi xem seed 1 và chỉ có ba seed mỗi cấu hình. Chưa đủ bằng chứng để kết luận M2 vượt B5.

Mức giảm 48,1% so với Nature-84 thuộc về cả tổ hợp M2 gồm IMPALA-Large, ảnh 96×96, cắt HUD, LayerNorm và gain nhỏ ở khối dư. Các tỉ lệ giảm đo số bước học. Thời gian chạy còn phụ thuộc vào cấu hình máy và tốc độ xử lý mỗi bước.

### M4 — Học từ đầu trên 6-1

Giả thuyết trước khi chạy là tổ hợp được chọn sẽ đạt 90% sau ít bước hơn Nature-84 và giữ được tỉ lệ thắng khi chấm cuối. Cả hai dùng `level=6-1`, không nạp trọng số từ 1-1. Nhóm giữ nguyên ứng viên M2 khi lặp lại với seed 2. M4 seed 2 và M5 chạy trên Xeon Gold 6152 và RTX 3060. Số phút đến mốc tính theo SPS tại mốc đó.

| Mã | Seed | Mốc 0,5 | Mốc 0,9 | 20 lượt | SPS | Tham số | Phút đến 0,9 |
|---|---|---:|---:|---:|---:|---:|---:|
| M4-Nature | 1 | 454.656 | 745.472 | 20/20 | 567,2 | 1.688.232 | 22,95 |
| M4-M2 | 1 | 405.504 | **692.224** | 20/20 | 307,7 | 4.720.040 | 38,87 |
| M4-Nature | 2 | 385.024 | **655.360** | 20/20 | 295,0 | 1.688.232 | 33,60 |
| M4-M2 | 2 | 462.848 | 868.352 | 20/20 | 192,5 | 4.720.040 | 85,08 |

**Lợi thế về số bước của M2 trên 1-1 không lặp lại nhất quán trên 6-1.** Để đạt 90%, M2 cần ít hơn Nature-84 53.248 bước ở seed 1 nhưng nhiều hơn 212.992 bước ở seed 2. Trung bình hai seed, Nature-84 cần 700.416 bước, M2 cần 780.288 bước. Thứ hạng đảo chiều nên hai seed chưa đủ để khẳng định cấu hình nào luôn cần ít bước hơn.

**Nếu ưu tiên thời gian huấn luyện trên 6-1, nhóm chọn Nature-84.** Trong từng cặp cùng máy, Nature-84 đạt mốc 90% sớm hơn M2 lần lượt 15,92 và 51,48 phút. Cả bốn lần chấm cuối đều thắng 20/20, mỗi lượt mất đúng 248 bước.

### M5 — Chuyển giao từ 6-1 sang 4-2

**Câu hỏi.** Khi hai tác tử đã học cùng số bước trên 6-1, tổ hợp M2 có cần ít bước học thêm trên 4-2 hơn Nature-84 để vượt màn với cùng độ tin cậy không?

Hai checkpoint M4 seed 1 đều thắng 20/20 trên 6-1 nhưng đều đạt 0/20 khi chấm trực tiếp trên 4-2 với seed đánh giá 2026. Các mốc dưới đây chỉ tính bước học thêm trên 4-2. Ký hiệu **> 4,5M** nghĩa là chưa đạt trong ngân sách.

| Mã | Khởi tạo từ M4, seed 1 | Giả thuyết trước khi học 4-2 | 20 lượt trước khi học 4-2 | Mốc 0,5 | Mốc 0,9 | Lần đầu ≥16/20 | 20 lượt ở 4,5M |
|---|---|---|---:|---:|---:|---:|---:|
| M5-Nature | M4-Nature, Nature-CNN 84×84 | Mạng nhỏ có thể tốn ít thời gian thực hơn để đạt mốc 0,9 nhờ tốc độ cập nhật cao. | 0/20 | 2.502.656 | 4.198.400 | 4.501.504 | **16/20** |
| M5-M2 | M4-M2, giữ nguyên cấu hình M2 ở bảng trên | Ảnh 96×96 đã cắt HUD và IMPALA-Large có thể giúp tác tử nhận ra chướng ngại sớm hơn, đạt mốc 0,9 sau ít bước hơn và vẫn đạt ít nhất 16/20 ở 4,5M. | 0/20 | **1.708.032** | > 4,5M | > 4,5M | 15/20 |

**Giao thức riêng của M5**

1. Dùng `init_from=runs/round2/s1/<M4-Nature hoặc M4-M2>/checkpoints/step_003002368.pt` tương ứng. Hai nguồn đều học từ đầu trên 6-1. Giữ đúng đầu vào và kiến trúc của từng nguồn, khởi tạo lại optimizer và bộ đếm bước. Chỉ dùng `resume` khi tiếp tục chính lần chạy 4-2 bị gián đoạn.
2. Cả hai dùng `level=4-2 seed=1 algo.gamma=0.9 torch_threads=4`, 16 môi trường, 256 bước mỗi lượt cập nhật và `env.weights=[1.0,1.0,2.0,0.0,0.0]` như R07. Không thêm FlagBonus hay NoProgressTruncation. R06 từng kẹt ở x = 1.234 khi còn thưởng xu và hạ địch. R07 chỉ là [mốc tham khảo](../specs/006-extra-level-4-2/eval-results.md) vì có lịch sử học 1-1 và 6-1 khác M4.
3. Khai báo **`algo.total_steps=10000000`** ngay từ đầu để giữ lịch giảm tốc độ học của R07. Dừng cả hai sau checkpoint 4,5M đầu tiên (bước 4.501.504). Không dừng khi một bản vượt trước. Nếu muốn kéo dài, tách riêng giai đoạn sau mốc này.
4. Lưu checkpoint mỗi 500.000 bước. Chấm riêng từng checkpoint bằng `python -m mario_ppo.evaluate --ckpt <checkpoint> --level 4-2 --episodes 20 --seed 2026 --out <tệp JSON riêng>`. Mỗi bản có 9 lần chấm. Phân biệt với 5 lượt chấm nhanh trong `evals.csv`.
5. So sánh số bước 4-2 tới lần đầu `flag_rate` khi học đạt 0,5 và 0,9, lần đầu chấm đạt ≥16/20 và số lượt thắng tại cùng checkpoint 4,5M. Ghi thêm phút đến mốc, SPS, tham số và vị trí x khi thua. Chưa đạt thì ghi “> 4,5M”. Chỉ coi giả thuyết M2 được ủng hộ trong lần thử này nếu đạt 0,9 sớm hơn và đạt ≥16/20 ở 4,5M. Báo riêng nếu tỉ lệ thắng cuối thấp hơn Nature.

#### Kết quả M5 qua chín checkpoint

Mỗi ô ghi số lượt chạm cờ khi chấm riêng từng checkpoint 20 lượt với seed đánh giá 2026. Các mốc trong tiêu đề được làm tròn theo triệu bước.

| Mã | 0,5M | 1M | 1,5M | 2M | 2,5M | 3M | 3,5M | 4M | 4,5M |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| M5-Nature | 0 | 0 | 0 | 0 | 5 | 11 | 11 | 15 | **16** |
| M5-M2 | 0 | 0 | 3 | 10 | **15** | 7 | 12 | 11 | **15** |

| Mã | Tham số | SPS | Phút đến 50% | Phút đến 90% | Giờ train | Vị trí x khi thua ở lần chấm cuối |
|---|---:|---:|---:|---:|---:|---|
| M5-Nature | 1.688.232 | 308,7 | 127,63 | 225,94 | 4,05 | Cả 4 lượt ở 1.234 |
| M5-M2 | 4.720.040 | 210,3 | 147,80 | Chưa đạt | 5,95 | 699, 2.055, 2.081, 2.207, 3.010 |

**M2 cần ít bước hơn ở giai đoạn đầu, nhưng chưa đạt tiêu chí chuyển giao đã đặt.** M2 chạm 50% khi học sớm hơn 794.624 bước. Do tốc độ xử lý thấp hơn, M2 vẫn mất thêm khoảng 20 phút để đạt mốc này. Khi chấm ở 2,5M, M2 thắng 15/20 so với 5/20 của Nature. Đến 3M, M2 giảm còn 7/20. Trong toàn bộ lần học, `flag_rate` của M2 cao nhất là 84% và chưa có checkpoint nào thắng 16/20.

Nature đạt 90% khi học và lần đầu thắng 16/20 ở checkpoint cuối. M2 thắng 15/20 dù có vị trí x trung bình cao hơn (2.873,35 so với 2.775,60). Bốn lượt thua của Nature đều dừng ở cùng một vị trí, còn các lượt thua của M2 phân bố ở nhiều đoạn. Với một seed huấn luyện và chênh lệch cuối chỉ một lượt thắng, kết quả này chưa đủ để kết luận Nature luôn tốt hơn trên 4-2. Phép so sánh hai tổ hợp cũng chưa tách được tác động riêng của kiến trúc, độ phân giải và việc cắt HUD.

### M6 — Giảm tốc độ học của M2 trên 4-2

**Cơ sở.** Trong 122 lần cập nhật cuối của M5 (499.712 bước), `approx_kl` trung bình của M2 là 0,0313 so với 0,0105 của Nature. Tỉ lệ mẫu có tỉ số xác suất vượt khoảng cắt của PPO (`clipfrac`) lần lượt là 16,06% và 7,14%. Các số đo gợi ý chính sách M2 thay đổi mạnh hơn. Chúng chưa chứng minh nguyên nhân của lần giảm từ 15 xuống 7 lượt thắng.

**Giả thuyết trước khi chạy.** Giảm tốc độ học ban đầu của M5-M2 từ `algo.lr=0.00025` xuống `algo.lr=0.0001` sẽ giúp chính sách thay đổi ít hơn qua mỗi lần cập nhật, giảm mức tụt điểm giữa các checkpoint và đạt ít nhất 16/20 khi chấm cuối.

**Thiết kế.** Chỉ đổi `algo.lr` so với M5-M2. Nạp lại trọng số từ `runs/round2/s1/M4-M2/checkpoints/step_003002368.pt`, khởi tạo optimizer mới và bắt đầu ở bước 0 trên 4-2 với seed 1. Giữ lịch giảm tuyến tính trong 10 triệu bước, dừng sau 4.501.504 bước và chấm cả chín checkpoint như M5. Đối chứng là M5-M2 đã chạy, không chọn lại checkpoint theo điểm cao nhất.

| Mã | LR ban đầu | Mốc 0,5 | Mốc 0,9 | Lần đầu ≥16/20 | Thắng cuối | KL trung bình 122 cập nhật cuối | Mức giảm lớn nhất giữa hai lần chấm liên tiếp |
|---|---:|---:|---:|---:|---:|---:|---:|
| M5-M2 | 0,00025 | 1.708.032 | > 4,5M | > 4,5M | 15/20 | 0,0313 | 8 lượt |
| M6 | 0,0001 | **1.552.384** | **1.982.464** | **2.002.944** | **18/20** | **0,0117** | **0 lượt** |

**Cách kết luận.** Tiêu chí chính là thắng ít nhất 16/20 ở 4,5M. Để ủng hộ cả giả thuyết về độ ổn định, M6 còn phải có KL trung bình thấp hơn M5-M2 trong cùng 122 cập nhật cuối và mức giảm lớn nhất giữa hai lần chấm liên tiếp dưới 8 lượt. Nếu KL giảm nhưng điểm cuối không cải thiện, chỉ kết luận chính sách thay đổi ít hơn. Báo cả mốc 50% và 90% để kiểm tra liệu tốc độ học thấp hơn có làm chậm quá trình học.

#### Kết quả M6 qua chín checkpoint

Mỗi ô ghi số lượt chạm cờ trong 20 lượt chấm riêng với seed đánh giá 2026. Các mốc trong tiêu đề được làm tròn theo triệu bước.

| Mã | 0,5M | 1M | 1,5M | 2M | 2,5M | 3M | 3,5M | 4M | 4,5M |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| M5-M2 | 0 | 0 | 3 | 10 | 15 | 7 | 12 | 11 | 15 |
| M6 | 0 | 0 | 8 | 17 | 17 | 17 | 18 | 18 | **18** |

**Kết quả seed 1 ủng hộ giả thuyết giảm tốc độ học trên 4-2.** M6 đạt cả ba tiêu chí đã đặt trước. Ở checkpoint cuối, M6 thắng 18/20, vượt ngưỡng 16/20 và hơn M5-M2 ba lượt. KL trung bình trong 122 cập nhật cuối giảm khoảng 62,5%, từ 0,0313 xuống 0,0117. Số lượt thắng của M6 giữ nguyên hoặc tăng qua cả chín checkpoint. Riêng từ 2,5M đến 3M, M6 giữ 17/20, còn M5-M2 giảm từ 15/20 xuống 7/20.

Khi huấn luyện, M6 đạt mốc 50% sớm hơn M5-M2 155.648 bước và lần đầu chạm 90% ở bước 1.982.464. M5-M2 đạt cao nhất 84% trong 4,5 triệu bước. M6 chạy trên Ryzen 7 7840HS và RTX 3050 Laptop 6 GB, mất khoảng 6 giờ 06 phút để học và 20 phút để chấm. Hai phép chạy dùng máy khác nhau và chỉ có một seed huấn luyện cho mỗi mức LR. Kết quả mô tả độ ổn định qua các checkpoint trong lần thử này. Cần lặp lại qua nhiều seed để đánh giá độ ổn định giữa các lần chạy.

### K3 và K3e — Ảnh hưởng của thưởng entropy trên 6-1 và 4-2

**Câu hỏi.** Bỏ thưởng entropy có giúp học nhanh hơn trên 6-1 và liệu lợi thế đó có giữ được khi chuyển sang 4-2?

K3 và K3e cùng dùng ảnh 84×84, IMPALA, SiLU, `frame_diff=true` và LR ban đầu 0,00025. K3 đặt `ent_coef=0`, K3e đặt `ent_coef=0.01` trên cả hai màn. Mỗi cấu hình học từ đầu trên 6-1 với seed 1, rồi dùng checkpoint riêng ở bước 3.002.368 để học thêm 4.501.504 bước trên 4-2 với cùng trọng số thưởng `[1, 1, 2, 0, 0]`. Mốc 50% và 90% lấy từ `flag_rate` khi huấn luyện. Điểm đánh giá đếm số lượt thắng trong 20 lượt với seed đánh giá 2026.

#### Màn 6-1

| Cấu hình | Seed | Bước đạt 50% | Bước đạt 90% | Đánh giá cuối |
|---|---:|---:|---:|---:|
| M4-M2 | 1 | 405.504 | 692.224 | 20/20 |
| M4-M2 | 2 | 462.848 | 868.352 | 20/20 |
| K3 | 1 | **225.280** | **516.096** | 20/20 |
| K3e | 1 | 327.680 | 704.512 | 20/20 |

**K3 đạt cả hai mốc sớm nhất trên 6-1.** Để đạt 90%, K3 cần ít hơn 25,4% số bước so với M2 seed 1 và ít hơn 26,7% so với K3e. K3e đạt 50% trước M2 seed 1 nhưng đạt 90% muộn hơn 12.288 bước. Cả bốn lần chạy đều thắng 20/20 khi chấm cuối. K3 và K3e cùng có trung vị 248 bước để về đích. M6 dùng lại checkpoint M4-M2 seed 1 nên không có lần huấn luyện 6-1 riêng.

#### Màn 4-2

Số lượt thắng trên 20 lượt ở từng checkpoint, chỉ tính bước học thêm trên 4-2. M5-M2 giữ LR ban đầu 0,00025, còn M6 giảm xuống 0,0001.

| Cấu hình | 0,5M | 1M | 1,5M | 2M | 2,5M | 3M | 3,5M | 4M | 4,5M |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| M5-M2 | 0 | 0 | 3 | 10 | 15 | 7 | 12 | 11 | 15 |
| M6 | 0 | 0 | 8 | **17** | **17** | **17** | **18** | **18** | **18** |
| K3 | 0 | 0 | 0 | 7 | 0 | 0 | 0 | 0 | 0 |
| K3e | 0 | **1** | **10** | 1 | 10 | 9 | 13 | 14 | 15 |

| Cấu hình | Bước đạt 50% | Bước đạt 90% | KL trung bình 122 cập nhật cuối | Mức giảm lớn nhất giữa hai lần chấm liên tiếp |
|---|---:|---:|---:|---:|
| M5-M2 | 1.708.032 | > 4,5M | 0,0313 | 8 lượt |
| M6 | 1.552.384 | **1.982.464** | **0,0117** | **0 lượt** |
| K3 | > 4,5M | > 4,5M | 0,0985 | 7 lượt |
| K3e | **1.282.048** | > 4,5M | 0,0433 | 9 lượt |

**K3 mất lợi thế khi chuyển sang 4-2.** Sau khi thắng 7/20 ở 2M, K3 đạt 0/20 trong cả năm lần chấm còn lại. Tại 3,5M, cả 20 lượt đều kết thúc ở `x = 1234`. Đến 4,5M, K3 vẫn có 16/20 lượt dừng tại đó và không lượt nào vượt qua vị trí này. K3e không có lượt nào dừng đúng tại đây ở lần chấm cuối. Vị trí trung bình cuối lượt đạt 3.061,3 với K3e và 1.188,15 với K3.

**K3e học sớm nhất, M6 giữ kết quả tốt nhất trên 4-2.** K3e đạt mốc 50% trước M6 270.336 bước nhưng tụt từ 10/20 ở 1,5M xuống 1/20 ở 2M. K3e phục hồi lên 15/20 ở 4,5M, ngang M5-M2. Trong bốn cấu hình, chỉ M6 vượt ngưỡng 16/20 ở lần chấm cuối, với 18/20 và điểm không giảm qua chín checkpoint.

**Kết luận cho seed 1.** Kết quả phù hợp với giả thuyết bỏ thưởng entropy giúp học nhanh trên 6-1, còn duy trì thưởng entropy giúp giảm nguy cơ mắc kẹt trên 4-2. K3 và K3e đã dùng hệ số entropy khác nhau từ 6-1 nên hai checkpoint nguồn cũng khác nhau. Chưa thể tách riêng tác động của thưởng entropy trong giai đoạn học 4-2. So sánh với M2 và M6 còn khác cả đầu vào và kiến trúc. Bằng chứng trực tiếp cho tác động của LR đến từ cặp M5-M2 và M6 dùng chung checkpoint nguồn.

## Sau vòng 1

- Biến thể nào **khác rõ** (theo luật 5), hoặc cần cho câu trả lời trong slide: người phụ trách chạy thêm seed 2 (và seed 3 nếu kịp) để kết luận chắc.
- Mỗi người chọn 2 kết quả đáng nói nhất của phần mình, làm 1 slide dự phòng: bảng số và một câu kết luận.
- Ý tưởng chung B + C (nếu còn thời gian): critic dự đoán riêng 5 giá trị, một cho mỗi loại thưởng (tiến độ, thời gian, chết, xu, hạ địch), để nhìn thấy tác tử đang kiếm thưởng từ đâu. Ý này đụng cả `model.py` lẫn hàm loss.

## Những thứ không thử trong bản nộp được (và lý do)

- **Ảnh màu:** ảnh bị chuyển xám ở `GrayResize` trong phần dùng chung của `make_env`, mà `evaluate.py` gọi với `eval_mode=True`. Muốn dùng màu phải sửa phần này hoặc `evaluate.py`, mà đề cấm cả hai.
- **LSTM/GRU:** hai lý do. (a) Lúc học, `train.py` làm phẳng 4096 bước thành các mẫu rời và `ppo.py` xáo trộn chúng (`randperm`), không lưu trạng thái ẩn, nên không học theo chuỗi được nếu không viết lại vòng học. (b) Lúc chấm, `act(obs)` không nhận cờ hết lượt nên không biết lúc nào phải xóa trí nhớ. Chồng khung là cách nhớ ngắn hạn mà vẫn giữ giao diện.
- **Trọng số huấn luyện sẵn (ResNet, ViT trên ImageNet...):** đề cấm trọng số ngoài nhóm. Kiến trúc có khối dư học từ đầu thì được phép, và nhóm thử ở B5.
