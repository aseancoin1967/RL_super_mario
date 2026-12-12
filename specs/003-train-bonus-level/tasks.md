# Tasks: Huấn luyện tác tử vượt màn thưởng

**Input**: Design documents from `/specs/003-train-bonus-level/`
**Prerequisites**: [plan.md](plan.md), [spec.md](spec.md), [research.md](research.md), [data-model.md](data-model.md), [contracts/transfer-and-runs.md](contracts/transfer-and-runs.md), [quickstart.md](quickstart.md)

**Tests**: chỉ phần code mới (khóa `init_from`) có test, trong tệp mới `tests/test_transfer.py`. Test viết trước, chạy
thấy đỏ, rồi mới cài vào `train.py` (constitution IV, spec FR-004). Không chạy thử màn nào khi chưa qua toàn bộ test (dự kiến 59). Phần
huấn luyện kiểm bằng số liệu (`progress.csv`, giao thức đánh giá 20 lượt).

**Người làm**: mỗi task ghi người phụ trách theo bảng phân công ở [plan.md](plan.md): **(B)** code `init_from`, chạy
thử 6-1, chọn màn, lần chạy chính, đánh giá, hồ sơ; **(A)** đo độ dài màn, chạy thử 3-1, review PR, phân tích thất bại;
**(C)** chạy thử 2-1, cho mượn máy C cho lần chạy chính; **(cả nhóm)**. Lọc khi chạy `/speckit-implement`, ví dụ
"chỉ làm task (B)".

## Format: `[ID] [P?] [Story] (Người) Mô tả`

- **[P]**: chạy song song được với task khác (khác tệp hoặc khác máy, không phụ thuộc task chưa xong).
- **[Story]**: US1 `init_from`, US2 chọn màn, US3 lần chạy chính, US4 đánh giá, US5 hồ sơ và phân tích thất bại (theo
  [spec.md](spec.md)).

---

## Phase 1: Setup

- [X] T001 (cả nhóm) `git pull origin main`; đặt `.specify/feature.json` = `{"feature_directory":"specs/003-train-bonus-level"}` (không commit); tải checkpoint nguồn R01 từ Drive về đúng đường dẫn `runs/1-1/baseline-s1/checkpoints/step_005001216.pt`, kiểm bằng `Test-Path` → `True`; đọc phần của mình trong specs/003-train-bonus-level/quickstart.md. 01/12: cả 3 máy đã chạy R03–R05 với `init_from` checkpoint R01 5M (có trong 3 `config.yaml`), nên coi như xong

---

## Phase 2: Foundational

**Purpose**: xác nhận điểm xuất phát trước khi sửa `train.py`.

- [X] T002 (B) `uv sync` (cài `matplotlib` mà feature 004 thêm vào pyproject.toml); `python -m pytest -q` → dự kiến 53 passed (35 của feature 001 + 7 của `tests/test_tricks.py` + 11 của `tests/test_plot.py`); ghi số thật để so sau T008. 30/11: `uv sync` cài matplotlib 3.11.2 + 7 gói; 53 passed

**Checkpoint**: toàn bộ test qua (dự kiến 53) → bắt đầu US1. T011 (đo độ dài màn) không cần chờ, làm song song được ngay.

---

## Phase 3: User Story 1 - Khởi tạo từ checkpoint 1-1 (Priority: P1, người làm: B, A review) 🎯 MVP

**Goal**: khóa `init_from` chỉ nạp trọng số; số bước, bộ tối ưu, lịch tốc độ học bắt đầu lại (FR-001 đến FR-004).

**Independent Test**: `pytest -q tests/test_transfer.py` → 6 passed; lần chạy ngắn ở quickstart bước 1 in dòng
`init from ...`, `progress.csv` bắt đầu ở `global_step` 4096, `lr` dòng đầu 0.00025.

### Test trước (phải thấy đỏ)

- [X] T003 [US1] (B) Tạo tests/test_transfer.py với đủ 6 test ở specs/003-train-bonus-level/contracts/transfer-and-runs.md mục 3: dùng `ActorCritic` thật từ `mario_ppo.model` và cấu hình đọc bằng `load_config([])` của `mario_ppo.train`; checkpoint giả lưu bằng `torch.save({"model": ..., "optimizer": ..., "global_step": 5001216, "config": OmegaConf.to_container(cfg)}, tmp_path / "ck.pt")`; mạng nguồn và mạng đích tạo với hai `torch.manual_seed` khác nhau để test 1 có ý nghĩa; test 2 kiểm `len(opt.state) == 0` sau khi nạp; test 3, 4 sửa `config["env"]["actions"]` (`simple` → `right_only`, kéo theo số hành động khác) và `config["env"]["frame_stack"]` trong checkpoint giả rồi `pytest.raises(ValueError, match="actions")` / `match="frame_stack"`; test 5, 6 gọi `check_start_options` với `OmegaConf.merge` thêm `init_from` và/hoặc `resume`. Không tạo môi trường Mario
- [X] T004 [US1] (B) Chạy `python -m pytest -q tests/test_transfer.py` → lỗi vì chưa có `check_start_options`, `load_init_weights` trong mario_ppo/train.py (đỏ); ghi kết quả đỏ vào nhật ký. 30/11: đỏ, `ImportError: cannot import name 'check_start_options'`

### Cài đặt

- [X] T005 [US1] (B) Thêm hàm `check_start_options(cfg)` vào mario_ppo/train.py (trên `def train`): nếu `cfg.get("init_from")` và `cfg.get("resume")` cùng có giá trị thì `raise ValueError("init_from và resume không dùng cùng nhau: ...")`; ngược lại không làm gì (contract mục 2)
- [X] T006 [US1] (B) Thêm hàm `load_init_weights(model, path, cfg_dict, device)` vào mario_ppo/train.py: `torch.load(path, map_location=device, weights_only=False)`; so `ck["config"]` với `cfg_dict` ở `env.actions`, `env.frame_stack`, `model` (thiếu = `{}`), khác thì `ValueError` nêu tên chỗ khác và hai giá trị; `model.load_state_dict(ck["model"])`, bắt `RuntimeError` → `ValueError` kèm thông báo gốc; không đụng optimizer, không trả `global_step`; in `init from <path> (step <global_step> of level <level>)`
- [X] T007 [US1] (B) Gọi hai hàm trong `train(cfg)` ở mario_ppo/train.py: `check_start_options(cfg)` ở dòng đầu hàm (trước khi tạo `run_dir`); ngay sau khi tạo `model` và `opt`, trước nhánh `resume` có sẵn: `if cfg.get("init_from"): load_init_weights(model, cfg.init_from, OmegaConf.to_container(cfg, resolve=True), device)`; không đổi dòng nào khác
- [X] T008 [US1] (B) `python -m pytest -q tests/test_transfer.py` → 6 passed; `python -m pytest -q` → 59 passed (53 + 6); `git diff --stat` chỉ có mario_ppo/train.py và tests/test_transfer.py; `git diff -- mario_ppo/evaluate.py mario_ppo/env.py configs/default.yaml` rỗng. 30/11: 6 passed, 59 passed; train.py +27 dòng; 3 tệp cấm sửa không đổi
- [X] T009 [US1] (B) Chạy lệnh ở specs/003-train-bonus-level/quickstart.md bước 1 (`level=2-1 init_from=... algo.total_steps=8192 eval_episodes=0 run_dir=runs/thu/init-check`): thấy dòng `init from ... (step 5001216 of level 1-1)`; dòng đầu runs/thu/init-check/progress.csv có `global_step` 4096 và `lr` 0.00025; runs/thu/init-check/config.yaml có `init_from`; chạy lại có thêm `resume=runs/1-1/baseline-s1/checkpoints/step_005001216.pt` → dừng ngay với lỗi `init_from và resume ...`. Xóa runs/thu/init-check sau khi kiểm. 30/11: in `init from ... (step 5001216 of level 1-1)`; progress.csv 4096 lr 0.00025, 8192 lr 0.000125; config.yaml có init_from, level 2-1; thêm resume → ValueError, không tạo run_dir; 56 giây, 179 bước/giây máy B; đã xóa runs/thu/init-check
- [X] T010 [US1] (B) Tự đọc lại; push nhánh, mở PR (mario_ppo/train.py, tests/test_transfer.py, specs/003-train-bonus-level/tasks.md); mô tả PR ghi kết quả đỏ của T004 và 59 passed của T008; A review, merge khi được đồng ý; báo cả nhóm `git pull` để chạy thử. 30/11: PR #18, A review, merge (40f163f)

**Checkpoint**: PR merge, 59 passed trên cả 3 máy → bắt đầu chạy thử (US2).

---

## Phase 4: User Story 2 - Chọn màn thưởng bằng lần chạy thử (Priority: P1, cả nhóm chạy, B tổng hợp)

**Goal**: 3 lần chạy thử 1M bước chỉ khác màn, một màn được chọn kèm lý do (FR-005, FR-006).

**Independent Test**: specs/003-train-bonus-level/eval-results.md có bảng 3 màn (độ dài, x ở 1M, tỉ lệ, flag_rate) và
màn được chọn.

**Lưu ý**: T011 (A) không cần code mới, làm **ngay** song song với US1.

- [X] T011 [P] [US2] (A) Đo độ dài màn theo specs/003-train-bonus-level/research.md R3: script nhỏ để ngoài repo (không commit) dùng `nes_py.app.play_human.play_human(env, callback=...)` với `env = gym_super_mario_bros.make("SuperMarioBros-<màn>-v0")`, callback in `env.unwrapped._x_position` khi `env.unwrapped._flag_get` thành `True`; chơi 1-1 trước, phải ra khoảng 3161 (so `x_pos` lượt chạm cờ trong ket-qua-1-1.json); rồi 2-1, 3-1, 6-1; gửi 4 số cho B. Nếu công cụ không chạy (lỗi phiên bản gym): báo B dùng phương án dự phòng của R3, ghi lỗi gặp phải. 30/11 (B chuẩn bị): công cụ ở e:\BTL_RL\tools\do_do_dai_man.py (ngoài repo); phải dùng `env.unwrapped` vì wrapper gym 0.26 đòi step 5 giá trị (lỗi `expected 5, got 4`); `--check` không mở cửa sổ đã chạy được; chưa chơi tay 30/11: B làm thay A. 1-1 chơi tay 3161; thêm chế độ bot `--auto` (tìm theo chiều sâu, mỗi tầng một trình giả lập giữ điểm lưu): 1-1 3161 (khớp), 2-1 3193, 3-1 3193, 6-1 2969; mỗi màn 2–5 phút; đã sửa crash phím của nes_py (`list.remove`)
- [X] T012 (B) Tạo specs/003-train-bonus-level/eval-results.md với bảng màn ứng viên theo specs/003-train-bonus-level/data-model.md (cột: màn, độ dài, máy, x ở 1M, tỉ lệ, flag_rate ở 1M, chọn); điền độ dài từ T011. Ghi trước ba dòng R03 (2-1, máy C), R04 (3-1, máy A), R05 (6-1, máy B) vào bảng ở docs/PLAN.md mục 5: thay đổi so với mặc định = `init_from R01 5M`, seed 1. 30/11: đã tạo eval-results.md và ghi trước dòng R03–R05 trong PLAN.md; còn điền độ dài khi có T011
- [X] T013 [P] [US2] (C) Sau khi PR T010 merge và `pytest -q` → 59 passed trên máy C: chạy R03 theo specs/003-train-bonus-level/quickstart.md bước 3 (`level=2-1 run_dir=runs/2-1/transfer-s1 seed=1 torch_threads=4 algo.total_steps=10000000 init_from=runs/1-1/baseline-s1/checkpoints/step_005001216.pt`); ghi giờ bắt đầu; thấy dòng `[eval] step 1003520: ...` thì Ctrl+C; ghi giờ dừng và `sps` dòng cuối; chép `progress.csv`, `evals.csv`, `config.yaml`, `checkpoints/step_000503808.pt` (hoặc checkpoint 500k có thật) và `checkpoints/step_001003520.pt` lên Drive thư mục `2-1/`. 01/12: đã có trên Drive (đủ hai checkpoint 500k, 1M), 555 bước/giây, khoảng 30 phút
- [X] T014 [P] [US2] (A) Như T013 trên máy A với `level=3-1 run_dir=runs/3-1/transfer-s1` (R04); chép lên Drive thư mục `3-1/`. 01/12: đã có trên Drive (chỉ checkpoint 1M, không có 500k), 261 bước/giây, khoảng 1 giờ 4 phút
- [X] T015 [P] [US2] (B) Như T013 trên máy B với `level=6-1 run_dir=runs/6-1/transfer-s1` (R05); máy B chậm nhất (khoảng 148 bước/giây, khoảng 1.9 giờ), khởi chạy sớm nhất có thể. 30/11: R05 bắt đầu 23:19:51 trên máy B, chạy nền, tự dừng sau dòng eval 1.003.520; tự dừng 01/12 00:58:15 ở 1.003.520 (171 bước/giây, 1 giờ 37 phút); ở 1M x 2861.4 (0.964 độ dài), flag_rate 0.86; đánh giá 20 lượt checkpoint 1M: 0.90. File cho Drive gom ở e:\BTL_RL\drive-upload\6-1\; 01/12 B đã tải lên Drive
- [X] T016 [US2] (B) Khi đủ 3 lần chạy thử (một lần lỗi thì xét 2 màn còn lại, ghi lý do; còn máy rảnh thì có thể chạy thử 1-2 thay thế): đọc `x_pos`, `flag_rate` ở dòng đầu tiên có `global_step ≥ 1000000` trong 3 tệp `progress.csv`; điền bảng ở specs/003-train-bonus-level/eval-results.md; chọn theo research R6 (tỉ lệ cao nhất; chênh < 0.02 thì `flag_rate`; vẫn sát thì đánh giá 20 lượt checkpoint 1M của hai màn bằng `python -m mario_ppo.evaluate --ckpt ... --level <màn> --episodes 20 --seed 2026 --out runs/<màn>/transfer-s1/eval/step_001003520.json`); ghi màn thắng và lý do vào eval-results.md và cột ghi chú docs/PLAN.md mục 5 (SC-004: trong 1 ngày). 01/12: chọn 6-1 (tỉ lệ 0.964, so với 3-1 0.773 và 2-1 0.577)

**Checkpoint**: đã chọn màn thưởng.

---

## Phase 5: User Story 3 - Lần chạy chính trên màn thưởng (Priority: P1, người làm: B, trên máy C)

**Goal**: chạy tiếp lần chạy thử của màn thắng tới 10M bước, dự phòng nếu kẹt ở 4M (FR-007 đến FR-012).

**Independent Test**: `runs/<màn>/transfer-s1/checkpoints/` có checkpoint tới khoảng 10M (hoặc dừng ở 4M và có R06);
`progress.csv` nối tiếp không trùng bước.

- [X] T017 [US3] (B) Nếu màn thắng chạy thử ở máy A hoặc B: chép cả thư mục `runs/<màn>/transfer-s1/` sang máy C (qua Drive hoặc USB), cùng đường dẫn; kiểm có `checkpoints/step_001003520.pt` và `progress.csv`. 01/12: B tải `drive-upload/6-1` lên Drive, C chép về máy C; checkpoint 1M trên máy C giống từng byte bản máy B
- [X] T018 [US3] (B) Trên máy C (cắm sạc, tắt Sleep): theo specs/003-train-bonus-level/quickstart.md bước 5: `Copy-Item config.yaml config-0-1M.yaml`; chạy dòng python cắt `progress.csv` giữ `global_step ≤ 1003520`; chạy `python -m mario_ppo.train level=<màn> run_dir=runs/<màn>/transfer-s1 seed=1 torch_threads=4 algo.total_steps=10000000 resume=runs/<màn>/transfer-s1/checkpoints/step_001003520.pt`; thấy `resumed from ... at step 1003520`; dòng `progress.csv` mới đầu tiên có `global_step` 1007616; ghi giờ bắt đầu vào docs/PLAN.md. 01/12: C chạy trên máy C, không bị ngắt; `config.yaml` mới có `resume=.../step_001003520.pt`, `config-0-1M.yaml` giống từng byte cấu hình gốc; `progress.csv` giữ nguyên 245 dòng đầu, dòng mới đầu tiên 1.007.616, không trùng/nhảy bước, dừng ở 10.002.432; giờ C báo 12/12: 14:48:45 → 19:07:50; C chưa gửi và dòng `resumed from`
- [X] T019 [US3] (B) Mỗi mốc 500k: đọc dòng `[eval]` trong console và `evals.csv`, xem `videos/step_*.mp4`; ghi ngắn vào nhật ký Mario thường dừng ở x nào (nguồn cho T028 của A). 01/12: làm sau khi chạy xong (không theo dõi trực tiếp): evals.csv 1.00 ở 15/18 checkpoint từ 1.5M; lượt hụt: 3M x 2804, 2807, 2405; 6M x 1372; 6.5M x 2808; ghi trong nhật ký B và research.md
- [X] T020 [US3] (B) Mốc 4M (research R7, quickstart bước 6): so dòng đầu tiên có `global_step ≥ 4000000` với dòng đầu tiên có `global_step ≥ 3000000` trong runs/<màn>/transfer-s1/progress.csv; nếu `flag_rate < 0.05` và `x_pos` tăng chưa tới 5%: Ctrl+C, chạy R06 trên máy C bằng lệnh ở quickstart bước 6 (`--config configs/1-1-tricks.yaml level=<màn> run_dir=runs/<màn>/transfer-tricks-s1 ... init_from=...`), thêm dòng R06 vào docs/PLAN.md mục 5 với lý do và hai số đã so; nếu không kẹt: ghi "4M: không kẹt (flag_rate ..., x_pos ... so với ...)" vào cột ghi chú dòng lần chạy chính. 01/12: 4M: không kẹt (flag_rate 0.98, x_pos 2964.6 so với 0.93, 2899.5 ở 3M); không cần R06
- [X] T021 [US3] (B) Nếu lần chạy chính hoặc R06 bị ngắt: chạy lại đúng lệnh đang dùng + `resume=<checkpoint cuối>.pt` (với R06 cũng cắt `progress.csv` về bước của checkpoint đó trước khi chạy tiếp); ghi lần resume vào docs/PLAN.md. `algo.total_steps=10000000` giữ nguyên để chuỗi checkpoint không vượt 10.002.432 bước (FR-011). 01/12: không bị ngắt, không cần resume thêm

**Checkpoint**: lần chạy chính (hoặc R06) tới khoảng 10M bước.

---

## Phase 6: User Story 4 - Đánh giá chính thức và chọn checkpoint nộp (Priority: P1, người làm: B)

**Goal**: checkpoint nộp có flag_rate cao nhất theo giao thức của đề với `--level <màn>` (FR-013 đến FR-015).

**Independent Test**: chạy lại lệnh của đề trên checkpoint chọn ra cùng flag_rate.

- [X] T022 [US4] (B) Đánh giá 3 checkpoint cuối của lần chạy chính bằng vòng lặp ở specs/003-train-bonus-level/quickstart.md bước 7 (`--level <màn> --episodes 20 --seed 2026`), lưu vào runs/<màn>/transfer-s1/eval/step_*.json; nếu có R06 chạy tới cuối thì đánh giá thêm 3 checkpoint cuối của R06 vào runs/<màn>/transfer-tricks-s1/eval/. 01/12: 9.003.008: 1.00; 9.502.720: 0.95; 10.002.432: 0.95 (máy B)
- [X] T023 [US4] (B) Lập bảng checkpoint (lần chạy, bước, flag_rate, mean_x_pos) trong specs/003-train-bonus-level/eval-results.md. 01/12: bảng ở eval-results.md mục 2, thêm dòng checkpoint 1M (0.90)
- [X] T024 [US4] (B) Chọn checkpoint flag_rate cao nhất (hòa: mean_x_pos); ở thư mục gốc chạy `python -m mario_ppo.evaluate --ckpt <ckpt> --level <màn> --episodes 20 --seed 2026 --out ket-qua-<màn>.json --video <màn>.mp4`; chạy lại lần hai, xác nhận cùng flag_rate (SC-003); ghi kết quả vào eval-results.md. 01/12: chọn step_009003008.pt; lệnh nộp chạy 2 lần cùng flag_rate 1.00, JSON giống hệt; tạo ket-qua-6-1.json, 6-1.mp4

**Checkpoint**: có `ket-qua-<màn>.json`, `<màn>.mp4` (SC-001 nếu ≥ 0.8; chưa đạt vẫn nộp checkpoint tốt nhất).

---

## Phase 7: User Story 5 - Hồ sơ và phân tích thất bại (Priority: P2, người làm: B hồ sơ, A phân tích)

**Goal**: đủ hồ sơ để tái tạo và số liệu cho "Thiết lập huấn luyện", "Đường cong học", "Phân tích thất bại" (FR-016,
FR-017).

**Independent Test**: người khác chỉ đọc bảng theo dõi, eval-results.md và Drive là biết màn nào, chuyển giao từ đâu,
cấu hình, phần cứng, số bước, thời gian, kết quả, và Mario hay chết ở đâu.

- [X] T025 [P] [US5] (B) Điền đủ dòng R03, R04, R05 (và R06 nếu có) trong docs/PLAN.md mục 5: thay đổi so với mặc định, khởi tạo, seed, bước cuối, máy, bước/giây (tổng bước / thời gian đo thật), flag_rate 20 lượt (nếu có), ghi chú (giờ bắt đầu/kết thúc, resume, quyết định 4M). A, C gửi giờ và `sps` của lần chạy thử trên máy mình. 01/12: dòng R03–R05 đủ; giờ R03, R04 suy từ giờ tệp trong zip Drive (12/12 sửa lại: cộng 15, không phải 7); dòng R05 ghi đủ hai đoạn
- [X] T026 [P] [US5] (B) Chép lên Google Drive nhóm, thư mục `<màn>/`: config.yaml, config-0-1M.yaml, progress.csv, evals.csv của lần chạy nộp, checkpoint chọn, ket-qua-<màn>.json, <màn>.mp4; ghi đường dẫn checkpoint nguồn R01 (không commit vào git). 01/12: tệp gom ở e:\BTL_RL\drive-upload\6-1-nop\ (thêm 4 JSON đánh giá, 2 hình, DOC-TRUOC.txt ghi checkpoint nguồn); 01/12 B đã tải lên Drive
- [X] T027 [US5] (B) Viết vào specs/003-train-bonus-level/eval-results.md mục "Thiết lập huấn luyện": màn, "chuyển giao từ checkpoint 1-1 R01 step_005001216", bảng cấu hình cuối, phần cứng, số bước trên màn thưởng (và 5M của 1-1 ghi riêng), tổng thời gian, bước/giây (SC-007). 01/12: viết ở eval-results.md mục 3; GPU của đoạn máy C suy từ tốc độ, chờ C xác nhận
- [X] T028 [US5] (A) Đánh giá 20 lượt một checkpoint giữa lần chạy (ví dụ checkpoint gần 5M) bằng `python -m mario_ppo.evaluate --ckpt ... --level <màn> --episodes 20 --seed 2026 --out runs/<màn>/transfer-s1/eval/step_<bước>.json`; từ `x_pos` của JSON này và JSON checkpoint nộp lập phân bố x cuối lượt (script feature 004 nếu đã có; chưa có thì bảng tần suất theo khoảng 100 pixel); xem video và ghi chú của B ở T019; viết mục "Phân tích thất bại" ở cuối specs/003-train-bonus-level/research.md: vùng hay chết, chướng ngại, mẹo đã thử hoặc đề xuất. 01/12: B làm thay A (A bận): đánh giá 20 lượt thêm 500k, 1.5M, 3M, 5M, 6M, 6.5M; phát lại 23 lượt chết bằng e:\BTL_RL\tools\death_frames.py, xem ảnh 12 lượt; 2 histogram; mục ở cuối research.md

---

## Phase 8: Polish & Cross-Cutting Concerns

- [X] T029 [P] (B) `git diff 8840995 -- mario_ppo/evaluate.py` rỗng; `git diff 8840995 -- mario_ppo/env.py` chỉ có dòng import và các dòng trong khối `if not eval_mode:` (từ feature 002); `git diff origin/main -- configs/default.yaml tests/test_*.py` không đổi tệp test có sẵn (constitution I, IV) 01/12: evaluate.py, default.yaml không đổi; env.py chỉ dòng import + khối mẹo (từ 002); tests/ chỉ thêm test_tricks, test_plot, test_transfer
- [X] T030 [P] (B) Thêm vào cuối specs/003-train-bonus-level/research.md mục "Quan sát khi huấn luyện": approx_kl, clipfrac, entropy, x_pos diễn biến thế nào sau khi chuyển giao, 3 màn chạy thử khác nhau ra sao (không kết luận nhân quả; R06 nếu có đổi 2 yếu tố, constitution VI). 01/12: đã viết phần 3 lần chạy thử 0 → 1M. 01/12: thêm phần lần chạy chính 1M → 10M
- [X] T031 (B) Chạy `/speckit-converge` cho specs/003-train-bonus-level, lặp đến khi báo Converged. 01/12: Converged ngay lần đầu (18 FR, 7 SC, 5 user story, 7 nguyên tắc constitution; 59 passed; evaluate.py, default.yaml không đổi), không thêm phase Convergence

---

## Dependencies & Execution Order

### Phase Dependencies

- **Phase 1**: không phụ thuộc.
- **Phase 2**: T002 cần T001.
- **US1 (B)**: T003 → T004 (đỏ) → T005 → T006 → T007 → T008 (59 passed) → T009 → T010 (PR, A review).
- **US2**: T011 (A) chỉ cần Phase 1, **làm song song ngay**; T012 cần T011; T013–T015 cần PR T010 đã merge;
  T016 cần T012 và T013–T015.
- **US3 (B)**: cần T016. T017 chỉ khi màn thắng không chạy ở máy C.
- **US4 (B)**: cần lần chạy chính (hoặc R06) xong.
- **US5**: T025, T026, T027 sau US4; T028 (A) sau T024.
- **Polish**: T029 bất cứ lúc nào sau T008; T030, T031 cuối cùng.

### Dòng thời gian

```
Ngày 1     B: T003–T010 (test đỏ → init_from → 59 passed → PR) ──► A review, merge
           A: T011 đo độ dài 1-1, 2-1, 3-1, 6-1 ─────────────────► B: T012
                                                                      │
Ngày 2     máy C: T013 R03 2-1 (~45 phút) ┐                           │
           máy A: T014 R04 3-1 (1–1.6 giờ)├──► B: T016 chọn màn ◄─────┘
           máy B: T015 R05 6-1 (~1.9 giờ) ┘          │
                                                     ▼
Ngày 2–3   máy C: T017–T018 chạy tiếp 1M → 10M (~6.6 giờ), T020 ở 4M (R06 nếu kẹt, thêm ~7.4 giờ)
                                                     ▼
Ngày 3–4   B: T022 → T023 → T024 ──► B: T025–T027, A: T028 ──► T029–T031
```

### Parallel Opportunities

- A đo độ dài màn (T011) trong khi B viết test và code (T003–T010).
- T013, T014, T015 chạy cùng lúc trên 3 máy.
- Trong lúc lần chạy chính chiếm máy C: máy A, B dùng cho thí nghiệm γ (feature 004).
- T025 và T026; T029 và T030.

---

## Parallel Example: hôm nay

```text
B: /speckit-implement làm việc trên specs/003-train-bonus-level, chỉ làm task (B) T002–T010
A: chạy T011 (đo độ dài màn), rồi review PR của B
C: /speckit-plan cho specs/004-gamma-experiment
```

---

## Implementation Strategy

### MVP: `init_from` + một lần chạy thử

1. Phase 2 → US1 (59 passed, PR merge).
2. **DỪNG và KIỂM**: quickstart bước 1 đúng (bước bắt đầu 4096, lr đầu 0.00025, có dòng `init from`). Chưa đúng thì
   chưa chạy thử màn nào.

### Tăng dần

US2 chọn màn → US3 lần chạy chính → US4 đánh giá → US5 hồ sơ. Mỗi bước có checkpoint kiểm riêng ở trên.

### Dự phòng

R06 ở mốc 4M (T020). Hết 10M mà chưa đạt 0.8 vẫn nộp checkpoint tốt nhất (điểm tính theo tỉ lệ).

### Thời gian

Hạn 8/12/2026 (SC-005). Chạy thử xong trong ngày 2; lần chạy chính khởi chạy buổi tối ngày 2, đánh giá ngày 3. Nếu
có R06: thêm khoảng 7.4 giờ, vẫn trước 8/12.

---

## Notes

- Không sửa `mario_ppo/evaluate.py`, nhánh đánh giá của `env.py`, `tests/` có sẵn, `configs/default.yaml`,
  `configs/1-1-tricks.yaml`.
- `runs/`, `*.pt`, `*.mp4`, `ket-qua-*.json` không commit; chép lên Drive.
- Chỉ tick `[X]` task của mình, khi đã có kết quả thật. `git pull` trước khi sửa `tasks.md`.
- Chạy tiếp (resume) giữ nguyên mã lần chạy và `run_dir`; R06 là mã mới.
