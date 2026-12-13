# Kế hoạch làm việc: Đồ án Mario PPO (nhóm 3 người, 4 tuần)

Chi tiết kỹ thuật: [HUONG_DAN.md](HUONG_DAN.md). Cách dùng spec-kit: [HUONG_DAN_SPECKIT.md](HUONG_DAN_SPECKIT.md). Đề bài: [de-bai.md](../de-bai.md).

Ngày dưới đây tính từ khi bắt đầu (18/11/2026). **Chỉnh lại theo hạn nộp của thầy** nếu khác.

---

## 1. Mục tiêu và điểm

| Hạng mục | Điểm | Mục tiêu của nhóm | Mốc |
|---|---|---|---|
| A. Cài đặt | 30 | 35/35 test qua | Hết tuần 1 |
| B. Màn 1-1 | 25 | flag_rate ≥ 0.8 (16/20) theo `evaluate.py` | Hết tuần 2 |
| C. Màn thưởng | 15 | flag_rate ≥ 0.8, ≤ 10M bước | Hết tuần 3 |
| D. Báo cáo | 25 | Đủ 6 mục, ≤ 8 trang PDF | Tuần 4 |
| E. Trình bày | 5 | 10 phút + demo video | Tuần 4 |
| Thưởng | +10 | Màn ngoài danh sách, chỉ khi B và C đã xong | Tuần 3–4 nếu dư máy |

Điểm B, C tính theo `điểm · min(1, f/0.8)`: luôn nộp checkpoint tốt nhất có được, kể cả khi chưa đạt 0.8.

---

## 2. Vai trò

Đề viết cho 4 người; nhóm có 3 nên mỗi người giữ một module ở tuần 1 và **một máy huấn luyện** từ tuần 2.

| Vai trò | Thành viên | Module tuần 1 | Máy từ tuần 2 | Phần báo cáo |
|---|---|---|---|---|
| **A: Môi trường & đánh giá** | Đạt | `wrappers.py` (FrameSkip, GrayResize, ScalarizeReward) + wrapper mẹo huấn luyện | Máy 2: chạy thử chọn màn thưởng, rồi phân tích thất bại | Cài đặt (wrappers), Phân tích thất bại |
| **B: Mạng & huấn luyện** | _(điền tên)_ | `model.py` (ActorCritic) + `test_pipeline` | Máy 1: lần chạy chính 1-1, rồi màn thưởng | Thiết lập huấn luyện, Đường cong học |
| **C: Thuật toán PPO & thí nghiệm** | _(điền tên)_ | `ppo.py` (GAE, các loss, ppo_update) | Máy 3: cấu hình thay thế 1-1, rồi thí nghiệm so sánh | Cài đặt (PPO), Thí nghiệm so sánh, slide |

Quy tắc chung:
- **Review chéo**: A review B, B review C, C review A. Không merge vào `main` khi chưa có người review.
- **Mỗi người phải giải thích được cả 3 module** khi vấn đáp: GAE, clip ratio, vì sao 4 khung xếp chồng, terminated khác truncated.
- **Họp 15 phút** 2 lần/tuần (gợi ý thứ 2 và thứ 5): mỗi người nói đã làm gì, đồ thị đang thế nào, đang kẹt ở đâu.

---

## 3. Lịch 4 tuần

### Tuần 1 (18/11 – 24/11): Cài đặt. Mốc: 35/35 test qua

| Ngày | Việc | Ai |
|---|---|---|
| 18–19/11 | Cài `uv` + Build Tools C++, `uv sync`, chạy `pytest -q` (test fail do TODO là bình thường) | Cả nhóm, mỗi máy |
| 18–19/11 | `/speckit-constitution`, `/speckit-specify` feature 001, clarify, plan, tasks | Một người làm, cả nhóm duyệt |
| 19–22/11 | Viết module của mình, chạy test tương ứng | A: wrappers, B: model, C: ppo |
| 22–23/11 | Ghép code, chạy `test_pipeline`, review chéo | Cả nhóm |
| 23–24/11 | Chạy thử ngắn trên mỗi máy: `python -m mario_ppo.train algo.total_steps=200000`, ghi **tốc độ (bước/giây)** của từng máy | Cả nhóm |

Đầu ra: `pytest` 35/35 (chụp màn hình cho báo cáo), tốc độ từng máy, bảng ngân sách thời gian chạy.

**Trạng thái**: 35/35 đạt ngày 25/11 (PR #6 merge), trễ 1 ngày so với mốc. Việc chạy thử 200k bước trên mỗi máy dời sang đầu tuần 2.

### Tuần 2 (25/11 – 1/12): Màn 1-1. Mốc: checkpoint 1-1 đạt flag_rate ≥ 0.8

Chi tiết và task từng người: [specs/002-train-1-1/](../specs/002-train-1-1/) ([tasks.md](../specs/002-train-1-1/tasks.md)). Do tuần 1 trễ 1 ngày: 25–26/11 chạy thử 200k bước trên mỗi máy rồi khởi chạy R01, R02. Các mốc còn lại của tuần giữ nguyên.

| Việc | Ai / Máy |
|---|---|
| Lần chạy chính 1-1 (R01): `configs/default.yaml`, 5M bước, seed 1. Nếu xong 5M chưa đạt 0.8 mà còn tăng thì chạy tiếp tới tối đa 8M ([spec 002](../specs/002-train-1-1/spec.md) FR-005, [research R3](../specs/002-train-1-1/research.md)) | B / Máy nhanh nhất |
| Cấu hình thay thế 1-1 (R02): `configs/1-1-tricks.yaml` = `NoProgressTruncation(200)` + `FlagBonus(5)`, 5M bước. Đổi 2 yếu tố vì đây là phương án dự phòng, không phải thí nghiệm so sánh ([plan 002](../specs/002-train-1-1/plan.md)) | C / Máy nhanh thứ hai |
| Viết 2 wrapper mẹo + `tests/test_tricks.py` (viết test trước) + bật trong `env.py` + `configs/1-1-tricks.yaml` ([tasks 002](../specs/002-train-1-1/tasks.md) T010–T016). Script vẽ đường cong và histogram x chuyển sang tuần 3 (feature 004) | A |
| Theo dõi mỗi checkpoint 500k: `evals.csv` + video. **Mốc 1M bước**: nếu x trung bình (cột `x_pos` của `progress.csv`) < 600 thì dừng lại soát pipeline ([research R4](../specs/002-train-1-1/research.md)) | B, C |
| Cuối tuần: chạy thử 1M bước (chuyển giao từ checkpoint 1-1 tốt nhất) trên 2–3 màn ứng viên: 2-1, 3-1, 6-1 hoặc 1-2. **Chọn màn thưởng** có x trung bình xa nhất so với độ dài màn | A / Máy 2 |
| Chạy `evaluate.py` 20 lượt trên checkpoint 1-1 tốt nhất | B |

### Tuần 3 (2/12 – 8/12): Màn thưởng + thí nghiệm so sánh

| Việc | Ai / Máy |
|---|---|
| Huấn luyện màn thưởng, khởi tạo từ checkpoint 1-1 (ghi rõ trong báo cáo), ngân sách ≤ 10M bước | B / Máy 1 |
| Thí nghiệm so sánh: chỉ đổi **một** yếu tố (gợi ý γ = 0.9 và 0.99 trên 1-1), **2 seed** mỗi cấu hình, 2–3M bước mỗi lần. Viết giả thuyết **trước** khi chạy. Script vẽ đường cong từ `progress.csv` và histogram x cuối lượt từ JSON (feature 004) | C / Máy 3 (và Máy 2 khi rảnh) |
| Phân tích thất bại màn thưởng: Mario chết ở đâu (histogram x), xem video, đề xuất mẹo | A / Máy 2 |
| (Tùy chọn) Màn ngoài danh sách để lấy điểm thưởng, chỉ khi màn thưởng đã ổn | Máy rảnh |

### Tuần 4 (9/12 – 15/12): Báo cáo, demo, nộp bài

| Ngày | Việc | Ai |
|---|---|---|
| 9–10/12 | Chạy `evaluate.py` chính thức cho 1-1 và màn thưởng, lưu JSON + video | B |
| 9–12/12 | Viết báo cáo theo phần đã giao (mục 2), vẽ hình | Cả nhóm |
| 12–13/12 | Ghép báo cáo ≤ 8 trang, slide 10 phút | C ghép slide, A ghép báo cáo |
| 13–14/12 | Tập trình bày, mỗi người tự trả lời được câu hỏi về cả 3 module | Cả nhóm |
| 14–15/12 | Đóng gói `nhom-<số>.zip`, kiểm tra danh sách ở mục 6 | A |

---

## 4. Quy tắc dùng máy và lưu kết quả

- Mỗi máy **một lần chạy dài tại một thời điểm**; ghi vào bảng chạy (mục 5) trước khi bắt đầu.
- Đặt `run_dir` có tên rõ ràng: `run_dir=runs/1-1/baseline-s1`, `runs/1-1/gamma099-s1`, ...
- `runs/`, `*.pt`, `*.mp4` **không commit lên git** (đã có trong `.gitignore`). Checkpoint tốt nhất và `config.yaml`, `progress.csv`, `evals.csv` của các lần chạy nộp: chép lên **Google Drive chung** của nhóm.
- Lần chạy bị ngắt: chạy tiếp bằng `resume=<checkpoint.pt>`, không chạy lại từ đầu.
- Ghi lại **phần cứng** (CPU, số lõi, GPU), thời gian chạy và bước/giây cho mỗi lần chạy: đề bắt buộc có trong báo cáo.

## 5. Bảng theo dõi lần chạy (cập nhật liên tục)

| Mã | Màn | Thay đổi so với default | Seed | Bước | Máy | Bước/giây | flag_rate (20 lượt) | Ghi chú |
|---|---|---|---|---|---|---|---|---|
| R01 | 1-1 | (không) | 1 | 5.001.216 | Máy C | 377 | **1.00** (step_005001216) | baseline; B phụ trách, C khởi chạy. Không bị ngắt, không kéo dài. Thời gian 3 giờ 41 phút (tổng bước / sps cuối; sps đo bằng đồng hồ của train.py từ lúc bắt đầu vòng lặp, gồm cả đánh giá ở checkpoint). Checkpoint nộp: 5M |
| R02 | 1-1 | `NoProgressTruncation(200)` + `FlagBonus(5)` | 1 | 5.001.216 | Máy A | 302 | **1.00** (step_005001216; 4M, 4.5M cũng 1.00) | dự phòng; C phụ trách, A khởi chạy. Không bị ngắt. Thời gian 4 giờ 36 phút (đo như R01). 302 bước/giây cao hơn lần chạy thử trên máy A (171): chờ A xác nhận. Không nộp: R01 cũng 1.00 với cấu hình đơn giản hơn |
| E01 | 1-1 | `total_steps=3M`, `gamma=0.9` (thí nghiệm 004) | 1 | 3.002.368 | Máy C (RTX 3050 CUDA) | 580.2 | **1.00** (step_003002368) | thí nghiệm γ (C); từ đầu, không mẹo, không bị ngắt. Thời gian 1 giờ 26 phút 15 giây. Đạt `flag_rate ≥ 0.5` tại 585.728, `≥ 0.9` tại 1.249.280 |
| E02 | 1-1 | `total_steps=3M`, `gamma=0.9` (thí nghiệm 004) | 2 | 3.002.368 | Máy C (RTX 3050 CUDA) | 589.7 | **1.00** (step_003002368) | thí nghiệm γ (C); từ đầu, không mẹo, không bị ngắt. Thời gian 1 giờ 24 phút 51 giây. Đạt `flag_rate ≥ 0.5` tại 675.840, `≥ 0.9` tại 1.409.024 |
| E03 | 1-1 | `total_steps=3M`, `gamma=0.99` (thí nghiệm 004) | 1 | 3.002.368 | Máy C (RTX 3050 CUDA) | 580.3 | **0.95** (step_003002368, 19/20) | thí nghiệm γ (C); từ đầu, không mẹo, không bị ngắt. Thời gian 1 giờ 26 phút 14 giây. Đạt `flag_rate ≥ 0.5` tại 1.183.744, `≥ 0.9` tại 2.146.304; 1 lượt chết x=2469 |
| E04 | 1-1 | `total_steps=3M`, `gamma=0.99` (thí nghiệm 004) | 2 | 3.002.368 | Máy C (RTX 3050 CUDA) | 593.9 | **1.00** (step_003002368) | thí nghiệm γ (C); từ đầu, không mẹo, không bị ngắt. Thời gian 1 giờ 24 phút 15 giây. Đạt `flag_rate ≥ 0.5` tại 675.840, `≥ 0.9` tại 1.523.712 |
| R03 | 2-1 | `init_from` R01 5M (`level=2-1`, `algo.total_steps=10000000`) | 1 | 1.003.520 | Máy C | 555 | (không đánh giá 20 lượt: thua) | chạy thử chọn màn (feature 003, T013); C khởi chạy, dừng sau checkpoint 1.003.520. Theo giờ sửa tệp trong zip Drive (đã cộng 15 ra giờ Việt Nam): bắt đầu 01/12 11:58, checkpoint 1M 12:28, khoảng 30 phút (khớp tổng bước / sps). Ở 1M (100 lượt): x 1843.7 / 3193 = 0.577, flag_rate 0.06. Không chọn |
| R04 | 3-1 | `init_from` R01 5M (`level=3-1`, `algo.total_steps=10000000`) | 1 | 1.003.520 | Máy A | 261 | (không đánh giá 20 lượt: thua) | chạy thử chọn màn (feature 003, T014); A khởi chạy, dừng sau checkpoint 1.003.520 (`progress.csv` có thêm vài dòng tới 1.024.000 trước khi Ctrl+C). Theo giờ sửa tệp trong zip Drive (đã cộng 15 ra giờ Việt Nam): bắt đầu 01/12 09:33, checkpoint 1M 10:37, khoảng 1 giờ 4 phút (khớp tổng bước / sps). Ở 1M (100 lượt): x 2468.3 / 3193 = 0.773, flag_rate 0.44. Không chọn |
| R05 | 6-1 | `init_from` R01 5M (`level=6-1`, `algo.total_steps=10000000`) | 1 | 10.002.432 | Máy B (0 → 1M), máy C (1M → 10M) | 171 (B), 580 (C) | **1.00** (step_009003008, nộp); 9.5M 0.95; 10M 0.95; 1M 0.90 | **lần chạy nộp màn thưởng**. Chạy tiếp trên máy C từ step_001003520 (`resume`, T018), không bị ngắt, GPU RTX 3050 (CUDA), 14:48:45 → 19:07:50 ngày 01/12 (C báo), 4 giờ 19 phút; tổng 6-1 5 giờ 56 phút. 4M: không kẹt (flag_rate 0.98, x_pos 2964.6 so với 0.93, 2899.5 ở 3M), không cần R06. Lệnh nộp chạy 2 lần cùng 1.00. Đoạn đầu: chạy thử chọn màn (feature 003, T015); B khởi chạy 30/11 23:19:51, tự dừng 01/12 00:58:15 sau dòng eval 1.003.520 (không bị ngắt khác). Thời gian 1 giờ 37 phút (đo như R01). Ở 1M (100 lượt): x 2861.4 / 2969 = 0.964, flag_rate 0.86. **Thắng chọn màn** (01/12, T016): tỉ lệ cao nhất, hơn 3-1 0.191, hơn 2-1 0.387 |
| R06 | 4-2 | `init_from` R05 6-1 9M (`level=4-2`, `algo.total_steps=10000000`) | 1 | 4.026.368 | Máy C (RTX 3050 CUDA) | 646 | 0.00 (3M, 3.5M, 4M) | **thất bại** (feature 006). 17:44:19 → 19:28:30 ngày 05/12 (C báo), không bị ngắt. Kẹt ở x 1234: Mario nhảy tại chỗ trước ống cao để kiếm điểm quái. Ở 4M đứng cày được 174.8 thưởng mỗi lượt (phần quái 144.8), chạm cờ chỉ được 106.0 theo cùng trọng số. C phát hiện và dừng ở 4M, báo B sáng 06/12; B đưa các hướng xử lý, C chọn bỏ thưởng xu, quái → R07 (specs/006 eval-results mục 2a) |
| R07 | 4-2 | `init_from` R05 6-1 9M (`level=4-2`, `algo.total_steps=10000000`), **trọng số thưởng xu và quái 0.05 → 0** | 1 | 4.554.752 | Máy C (RTX 3050 CUDA) | 545 | **1.00** (step_004501504, nộp); 4M 0.90; 3.5M 0.85; 3M 0.80; 2.5M 0.85 | **lần chạy nộp điểm thưởng** (feature 006). C chọn cách giải này trong các hướng B đưa (06/12) và chạy. Không nối tiếp R06; chỉ khác R06 ở hai trọng số này. Không `NoProgressTruncation`, không `FlagBonus`. 10:41:19 → 13:01:11 ngày 06/12 (C báo), không bị ngắt. Dừng sớm vì đã có checkpoint ≥ 0.95. Chạm cờ gần 0 tới 2.3M, đạt 0.5 ở 2.453.504. B chạy lại lệnh nộp trên máy B ngày 12/12: 1.00, giống từng lượt với máy C |

Tốc độ đo khi chạy thử 200k bước (`algo.total_steps=200000`, cấu hình mặc định 16 env, `torch_threads=4`):

| Máy | Người | CPU | Lõi/luồng | RAM | GPU | Bước/giây | 5M bước mất | Ghi chú |
|---|---|---|---|---|---|---|---|---|
| B | B | Intel i5-1135G7 | 4/8 | 7.8 GB | không | 148 | ≈ 9.4 giờ | 25/11; x trung bình ở 200k: 875 |
| A | A | Intel i5-12450HX | 8/12 | 12 GB DDR5 (11.7 GB dùng được) | RTX 3050 6 GB Laptop + Intel UHD tích hợp (không dùng: torch bản CPU) | 171 | ≈ 8.1 giờ | 25/11; x trung bình ở 200k: 917 |
| C | C | AMD Ryzen 7 7840HS | 8/16 | 16 GB DDR5 | RTX 3050 6 GB Laptop + Radeon 780M tích hợp (không dùng: torch bản CPU) | 322 | ≈ 4.3 giờ | 25/11; x trung bình ở 200k: 949 |

Chọn máy (25/11): R01 chạy trên máy C (nhanh nhất), R02 trên máy A (nhanh thứ hai), đúng research R9 của feature 002. Máy B để trống, dùng để đánh giá checkpoint. Người bấm chạy khác người phụ trách: người có máy chạy lệnh, chạy tiếp khi bị ngắt và cứ mỗi 500k bước chép `progress.csv`, `evals.csv`, `videos/` lên Drive. Người phụ trách theo dõi mốc 1M, đánh giá và chọn checkpoint.

---

## 6. Quy trình git

- `main`: chỉ chứa code đã chạy được và đã review. Không push thẳng lên `main`.
- Mỗi người làm trên **nhánh cá nhân** (vd. `huyhung`), thường xuyên `git pull origin main` để cập nhật.
- Xong một phần: push nhánh, mở **Pull Request** vào `main`, người review (theo vòng A→B→C→A) duyệt rồi merge.
- Commit: `.specify/`, `.claude/skills/`, `specs/`, `docs/`, code, `configs/`. Không commit: `runs/`, `.venv/`, `*.pt`, `*.mp4`, `.specify/feature.json`.
- **Không sửa** `mario_ppo/evaluate.py` và nhánh `eval_mode` của `mario_ppo/env.py`. Trước khi nộp, kiểm tra bằng `git diff <commit-đầu> -- mario_ppo/evaluate.py`.

## 7. Rủi ro và cách xử lý

| Rủi ro | Dấu hiệu | Cách xử lý |
|---|---|---|
| Không cài được `nes-py` trên Windows | Lỗi build C++ khi `pip install -e .` | Cài VS Build Tools (C++); nếu vẫn lỗi, dùng WSL2 Ubuntu hoặc Colab (`!pip install -q -e .`) |
| Môi trường Mario crash khi `reset()` | `OSError: access violation reading 0x...` | Đường dẫn repo/`.venv` có dấu tiếng Việt: chuyển repo sang thư mục chỉ có ký tự ASCII rồi tạo lại `.venv` |
| Máy chậm (< 100 bước/giây) | Tốc độ đo ở tuần 1 | Giảm `num_envs`; dồn lần chạy dài cho máy nhanh nhất; dùng Colab/Kaggle cho lần chạy phụ |
| 1-1 không học sau 1M bước | x trung bình < 600 | Soát lại GAE, dấu loss, chuẩn hóa ảnh; xem video; thử `right_only` |
| Màn thưởng quá khó | flag_rate ≈ 0 sau 3–4M bước | Đổi sang màn ứng viên khác từ lần chạy thử tuần 2; thêm mẹo `NoProgressTruncation` |
| Một người bận, chậm tiến độ | Task trong `tasks.md` không được tick | Báo trong buổi họp; người khác nhận phần đó; ghi rõ trong mục Phân công |

## 8. Danh sách nộp bài (`nhom-<số>.zip`)

- [ ] Toàn bộ mã nguồn, `config.yaml` của mỗi lần chạy nộp, `progress.csv`, `evals.csv`
- [ ] Checkpoint tốt nhất cho 1-1 và màn thưởng
- [ ] JSON + video do `evaluate.py` sinh, đúng lệnh ở Mục 4 của đề
- [ ] Báo cáo PDF ≤ 8 trang (ghi rõ màn thưởng, chuyển giao hay từ đầu, bảng pytest, phân công)
- [ ] Slide trình chiếu
- [ ] `evaluate.py` và nhánh `eval_mode` của `env.py` không bị sửa
