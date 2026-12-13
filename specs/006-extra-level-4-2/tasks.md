# Tasks: Điểm thưởng +10, huấn luyện màn ngoài danh sách 4-2

**Input**: Design documents from `/specs/006-extra-level-4-2/`
**Prerequisites**: [plan.md](plan.md), [spec.md](spec.md), [research.md](research.md), [data-model.md](data-model.md), [contracts/run-and-handoff.md](contracts/run-and-handoff.md), [quickstart.md](quickstart.md)

**Tests**: feature không đổi mã nên không có test mới. Constitution IV: `python -m pytest -q` phải ra 59 passed trên
máy C (chạy trong PowerShell) trước khi khởi chạy R06. Phần huấn luyện được kiểm bằng số liệu (`progress.csv`,
`evals.csv`, JSON đánh giá 20 lượt).

**Người làm**: **(B)** phụ trách: theo dõi, quyết định, đánh giá, hồ sơ; **(C)** máy C: kiểm môi trường, khởi chạy,
chạy tiếp, đánh giá 20 lượt trong lúc chạy, gửi tệp; **(người dùng)** quyết khi kẹt. Lọc khi chạy
`/speckit-implement`, ví dụ "chỉ làm task (B)".

**Quy tắc chung** (theo [contract §2](contracts/run-and-handoff.md)): chạy tới 10M; đánh giá 20 lượt khi `flag` 100
lượt ≥ 0.60 hoặc ≥ 4/5 lượt nhanh chạm cờ; chỉ dừng sớm khi có checkpoint ≥ 0.95 hoặc máy C cần dùng việc khác; 0.8–0.9
không dừng; kẹt (từ 2M) thì B báo người dùng, không ai tự bật mẹo, đổi màn, đổi cấu hình hay đổi máy.

## Format: `[ID] [P?] [Story] (Người) Mô tả`

- **[P]**: làm song song được (khác tệp hoặc khác máy, không phụ thuộc task chưa xong).
- **[Story]**: US1 lần chạy chính, US2 theo dõi + dừng + kẹt, US3 đánh giá và chọn checkpoint, US4 hồ sơ (theo
  [spec.md](spec.md)).

---

## Phase 1: Setup

- [X] T001 (B) Khi người dùng bảo: commit specs/006-extra-level-4-2/ (spec.md, plan.md, research.md, data-model.md, contracts/run-and-handoff.md, quickstart.md, checklists/requirements.md, tasks.md) trên nhánh `huyhung`, mở PR; A review, merge khi được đồng ý. Không có dòng ghi công, không add `ket-qua-*.json`, `runs/`, docs/NHAT_KY_B.md. 05/12: commit 3329af3, PR #25 merge (d426daa) theo lệnh người dùng, chưa qua A review
- [X] T002 (B) Gửi C đường dẫn specs/006-extra-level-4-2/quickstart.md và contracts/run-and-handoff.md (sau khi T001 merge); hẹn giờ khởi chạy muộn nhất 8/12 khoảng 12:00 ([research R9](research.md)); ghi giờ hẹn vào docs/NHAT_KY_B.md. 05/12 (trước 17:10): B đã nhắn C (feature 006 đã ở main, pull rồi đọc quickstart + contract, việc T003–T006, T009, T011, T015, khởi chạy muộn nhất trưa 8/12); chờ C báo giờ khởi chạy

---

## Phase 2: Foundational (máy C, chặn mọi user story)

- [X] T003 (C) Trên máy C: `git pull origin main`; `Test-Path runs/6-1/transfer-s1/checkpoints/step_009003008.pt` → `True` (không có thì tải từ Drive, thư mục 6-1 nộp, về đúng đường dẫn này). 12/12: xong theo kết quả (R06, R07 đều có `init_from` checkpoint này trong `config.yaml` và entropy lần cập nhật đầu là 1.06, không phải khoảng 1.94 như học từ đầu)
- [ ] T004 (C) Trên máy C, trong PowerShell: `python -m pytest -q` → 59 passed; báo B con số thật. Không phải 59 passed thì dừng, không khởi chạy, báo B. 12/12: chưa có bằng chứng C chạy test trước khi huấn luyện; hỏi C. Cùng mã nguồn đó qua hết test trên máy A và B
- [X] T005 (C) Trên máy C: `python -c "import torch; print(torch.cuda.is_available())"`; báo B kết quả (True = CUDA, False = CPU) để ghi vào dòng R06. 12/12: C báo dùng GPU (CUDA, torch 2.11.0+cu128)

**Checkpoint**: 59 passed trên máy C, có checkpoint nguồn → bắt đầu US1.

---

## Phase 3: User Story 1 - Lần chạy chính trên 4-2 (Priority: P1, người phụ trách: B, người chạy: C) 🎯 MVP

**Goal**: R06 chạy trên máy C từ bước 0 với trọng số 6-1 9M, cấu hình giống R05 trừ màn và nguồn khởi tạo, ngân sách
10M (FR-001 đến FR-006).

**Independent Test**: console có `init from runs/6-1/transfer-s1/checkpoints/step_009003008.pt (step 9003008 of level 6-1)`;
dòng đầu runs/4-2/transfer-s1/progress.csv có `global_step` 4096, `lr` 0.00025; runs/4-2/transfer-s1/config.yaml chỉ
khác runs/6-1/transfer-s1/config-0-1M.yaml ở `level`, `run_dir`, `init_from`.

- [X] T006 [US1] (C) Khởi chạy đúng lệnh "Khởi chạy" ở contracts/run-and-handoff.md §1 (`level=4-2 run_dir=runs/4-2/transfer-s1 seed=1 torch_threads=4 algo.total_steps=10000000 init_from=runs/6-1/transfer-s1/checkpoints/step_009003008.pt`); ghi giờ bắt đầu (giờ máy, giờ Việt Nam); gửi B runs/4-2/transfer-s1/config.yaml, 3 dòng đầu console, giờ bắt đầu. 12/12: R06 chạy đúng cấu hình, 17:44:19 → 19:28:30 ngày 05/12 (C báo). R07 là lần chạy thêm, đổi trọng số xu, quái về 0, 10:41:19 → 13:01:11 ngày 06/12
- [X] T007 [US1] (B) Kiểm R06 khởi chạy đúng: so runs/4-2/transfer-s1/config.yaml (C gửi) với runs/6-1/transfer-s1/config-0-1M.yaml, chỉ được khác `level` (6-1 → 4-2), `run_dir`, `init_from` (R01 5M → R05 9M); dòng console `init from ... (step 9003008 of level 6-1)` có mặt. Sai ở bất kỳ chỗ nào thì báo C dừng ngay và báo người dùng. 12/12 (sau khi lần chạy đã xong): `config.yaml` của R06 chỉ khác ở `level`, `run_dir`, `init_from`; R07 khác thêm hai trọng số thưởng. Không có dòng console `init from`
- [X] T008 [US1] (B) Thêm dòng R06 vào bảng mục 5 của docs/PLAN.md theo mẫu ở specs/006-extra-level-4-2/data-model.md §5, cột bước ghi "đang chạy", cột máy ghi "Máy C (CUDA/CPU theo T005)", ghi chú có giờ bắt đầu. 12/12: thêm thẳng dòng R06, R07 hoàn chỉnh, không có giai đoạn "đang chạy"
- [X] T009 [US1] (C) Chỉ khi lần chạy bị ngắt: sao runs/4-2/transfer-s1/config.yaml thành `config-0-<N>.yaml`, cắt runs/4-2/transfer-s1/progress.csv tới dòng `global_step ≤ N` (như lệnh ở specs/003-train-bonus-level/quickstart.md bước 5), rồi chạy lệnh "Chạy tiếp" ở contract §1 với `resume=runs/4-2/transfer-s1/checkpoints/step_<N>.pt`, không kèm `init_from`; thấy `resumed from ... at step N`; báo B giờ ngắt, giờ chạy lại, N. Không bị ngắt thì đánh dấu xong khi lần chạy dừng, ghi "không bị ngắt". không phát sinh: R06, R07 đều không bị ngắt (C báo, `progress.csv` liền mạch)

**Checkpoint**: R06 đang chạy, cấu hình đã kiểm → US2 bắt đầu từ checkpoint 500k đầu tiên.

---

## Phase 4: User Story 2 - Theo dõi, dừng sớm và điểm quyết định khi kẹt (Priority: P1, người làm: B, C đánh giá trên máy C)

**Goal**: mỗi checkpoint 500k có bản ghi mốc và kết luận; đánh giá 20 lượt đúng ngưỡng; dừng đúng quy tắc; kẹt thì
người dùng quyết (FR-007, FR-007a, FR-008).

**Independent Test**: tại một mốc bất kỳ, specs/006-extra-level-4-2/eval-results.md mục 2a có dòng của mốc đó với
`flag`, `x` 100 lượt, 5 lượt nhanh và kết luận (`chạy tiếp` / `đánh giá 20 lượt` / `dừng sớm (≥ 0.95)` / `kẹt, chờ người dùng`).

- [X] T010 [US2] (B) Tạo specs/006-extra-level-4-2/eval-results.md với khung 3 mục: 1 "Chạy thử zero-shot", 2a "Theo dõi mốc R06" (bảng cột: mốc, `flag` 100 lượt, `x` 100 lượt, 5 lượt nhanh flag_rate và x, ngưỡng kích hoạt có/không, kẹt có/không (từ 2M), kết luận), 2b "Đánh giá 20 lượt và checkpoint nộp", 3 "Thiết lập huấn luyện" 05/12: đã tạo khung 4 mục (1, 2a, 2b, 3)
- [X] T011 [US2] (C) Ở mỗi checkpoint N (khoảng 15 phút một lần): đọc dòng tiến trình (`flag`) và dòng `[eval] step N: flag_rate F ...`; nếu `flag ≥ 0.60` hoặc `F ≥ 0.80` thì ở cửa sổ PowerShell thứ hai chạy lệnh "Đánh giá 20 lượt" ở contract §1 với `--out runs/4-2/transfer-s1/eval/step_<N>.json` và gửi tệp JSON cho B. Chép runs/4-2/transfer-s1/progress.csv, evals.csv, videos/ lên Drive ở mỗi checkpoint 500k (quy ước docs/PLAN.md mục 5). Lặp tới khi lần chạy dừng. 12/12: C đã đánh giá mọi mốc chạm ngưỡng của R07 (2.5M → 4.5M) và 3M, 3.5M, 4M của R06
- [X] T012 [US2] (B) Ở mỗi lần C gửi CSV hoặc JSON: điền dòng các mốc mới vào eval-results.md mục 2a theo specs/006-extra-level-4-2/data-model.md §2 (`flag`, `x` lấy ở dòng đầu tiên của progress.csv có `global_step ≥ N`; 5 lượt nhanh lấy ở dòng N của evals.csv); kiểm C đã đánh giá đủ mọi mốc chạm ngưỡng, thiếu thì nhắc C. Lặp tới khi lần chạy dừng. 12/12: điền một lần sau khi C gửi đủ tệp, không theo từng mốc; mục 2a (R06), 2b (R07)
- [X] T013 [US2] (B) Từ mốc 2M, ở mỗi mốc: kiểm kẹt theo [research R6](research.md) (dòng A đầu tiên `global_step ≥ N`, dòng B đầu tiên `global_step ≥ N − 1M`; kẹt nếu `A.flag_rate < 0.05` và `A.x_pos < 1.05 · B.x_pos`; x giảm mà flag tăng thì không coi là kẹt). Kẹt thì báo người dùng hai dòng A, B, x của 5 lượt nhanh gần nhất, video mốc gần nhất; lần chạy giữ nguyên; ghi quyết định của người dùng vào eval-results.md mục 2a và cột ghi chú dòng R06 ở docs/PLAN.md. Quyết định là đổi cấu hình thì đó là lần chạy mới, mã mới, cần người dùng xác nhận kế hoạch trước. 12/12: tính lại sau khi xong, không báo kịp lúc chạy. R06 đủ điều kiện kẹt từ 2M; R07 không kẹt ở mốc nào
- [X] T014 [US2] (B) Quyết dừng theo contracts/run-and-handoff.md §2: (a) có JSON 20 lượt `flag_rate ≥ 0.95` thì báo C Ctrl+C ngay (checkpoint đó đã lưu, không chờ checkpoint kế tiếp); (b) C báo máy C cần dùng việc khác thì đồng ý để C dừng sau checkpoint gần nhất, rồi báo người dùng; (c) thấy lần chạy không thể tới 10M trước 9/12 (ví dụ bị ngắt lâu) thì báo người dùng, dừng theo quyết định của người dùng; máy C hỏng thì báo người dùng, không tự chuyển máy. JSON 0.8–0.9 thì ghi nhận, không dừng. Không có các trường hợp trên thì lần chạy tự dừng ở 10.002.432. Ghi lý do dừng và giờ dừng vào eval-results.md mục 2a. 12/12: C tự dừng R06 ở 4M vì kẹt và dừng R07 sau 4.5M (1.00, điều kiện a); B không quyết lúc chạy vì nhận số liệu sau. Lý do và giờ dừng ở mục 2a, 2b
- [X] T015 [US2] (C) Khi lần chạy dừng: ghi giờ kết thúc; tải lên Drive thư mục 4-2 của nhóm: runs/4-2/transfer-s1/ gồm config*.yaml, progress.csv, evals.csv, videos/, eval/*.json, các checkpoint đã có JSON và 3 checkpoint cuối; báo B số lần bị ngắt. 12/12: Drive `4-2-weight_0.05` (R06), `4-2-weight_0.00` (R07); không ngắt lần nào

**Checkpoint**: lần chạy đã dừng, tệp đã lên Drive → US3.

---

## Phase 5: User Story 3 - Đánh giá chính thức và chọn checkpoint nộp (Priority: P1, người làm: B)

**Goal**: có bảng 20 lượt của mọi checkpoint đã đánh giá, checkpoint nộp có tỉ lệ chạm cờ chính thức cao nhất,
`ket-qua-4-2.json` và `4-2.mp4` tái lập được (FR-009 đến FR-011).

**Independent Test**: chạy lại lệnh "Tệp nộp" ở contract §1 trên checkpoint đã chọn ra cùng `flag_rate` như trong bảng.

- [X] T016 [US3] (B) Tải tệp C gửi ở T015 từ Drive về máy B, đặt đúng runs/4-2/transfer-s1/ (checkpoints/, eval/, progress.csv, evals.csv, config*.yaml); kiểm progress.csv không trùng hoặc nhảy bước (nếu có chạy tiếp), dòng cuối đúng bước dừng. Suy giờ từ giờ tệp trong zip thì cộng 15 giờ. 12/12: R06 ở `runs/4-2/transfer-s1/`, R07 ở `runs/4-2/transfer-nofarm-s1/`; `progress.csv` cả hai không trùng, không nhảy bước
- [X] T017 [US3] (B) Đánh giá 20 lượt (lệnh "Đánh giá 20 lượt" ở contract §1) cho từng checkpoint trong 3 checkpoint cuối của runs/4-2/transfer-s1/checkpoints/ chưa có JSON trong runs/4-2/transfer-s1/eval/; ghi thời gian mỗi lần đánh giá. 12/12: 3 checkpoint cuối của R07 đã có JSON từ C; B chạy lại 4.5M, khoảng 2 phút mỗi lần
- [X] T018 [US3] (B) Lập bảng ở eval-results.md mục 2b: mọi tệp runs/4-2/transfer-s1/eval/step_*.json (global_step, flag_rate, x trung bình, x xa nhất, ai chạy, máy); chọn checkpoint nộp theo FR-010 (flag_rate cao nhất, hòa thì x trung bình cao hơn); ghi lý do. 12/12: mục 2c, nộp R07 `step_004501504.pt` (1.00)
- [X] T019 [US3] (B) Chạy lệnh "Tệp nộp" ở contract §1 hai lần trên checkpoint đã chọn (`--out ket-qua-4-2.json --video 4-2.mp4`, lần 2 ra tệp tạm trong scratchpad); so hai JSON phải cùng `flag_rate` (và cùng `x_pos`); ghi kết quả vào eval-results.md mục 2b. Nếu checkpoint nộp có `flag_rate` 0.00: không tạo tệp nộp, báo người dùng quyết nộp hay không. 12/12: B chạy 3 lần, cùng 1.00 và cùng `x_pos`, `steps`

**Checkpoint**: có ket-qua-4-2.json, 4-2.mp4 ở thư mục gốc repo (không commit) → US4.

---

## Phase 6: User Story 4 - Hồ sơ cho báo cáo và tái lập (Priority: P2, người làm: B)

**Goal**: người khác tái tạo được checkpoint nộp và báo cáo có đủ số liệu 4-2 (FR-012, FR-013, SC-006, SC-007).

**Independent Test**: chỉ từ eval-results.md, dòng R06 ở docs/PLAN.md và thư mục Drive, biết màn, chuỗi khởi tạo 1-1 →
6-1 → 4-2 với số bước từng đoạn, cấu hình, máy, thiết bị, giờ, bước/giây, kết quả 20 lượt, lý do chọn 4-2.

- [X] T020 [P] [US4] (B) Điền eval-results.md mục 1: bảng zero-shot 10 màn ở specs/006-extra-level-4-2/data-model.md §4 (nguồn runs/zero-shot/*.json, 05/12, checkpoint 6-1 9M đứng yên, 20 lượt, seed 2026) và lý do chọn 4-2 (người dùng quyết; 9/20 lượt chết trước x 350, 5/20 dừng ở x 1234 ở ống xanh cao). Làm được ngay sau T010, không cần chờ lần chạy 05/12: đã điền bảng 10 màn (tính lại từ JSON, khớp) và lý do chọn 4-2
- [X] T021 [US4] (B) Điền eval-results.md mục 3 "Thiết lập huấn luyện": máy C (CPU, lõi, RAM, GPU), thiết bị dùng (T005), lệnh khởi chạy, giờ bắt đầu và kết thúc, số lần ngắt, tổng bước, bước/giây (cột `sps` dòng cuối progress.csv), thời gian; chuỗi khởi tạo 1-1 5.001.216 → 6-1 9.003.008 → 4-2 <bước của checkpoint nộp> (tích lũy); "chuyển giao, không mẹo". 12/12: xong, cột R07 và R06
- [X] T022 [P] [US4] (B) Vẽ đường cong: `python -m mario_ppo.plot curves --run "R06=runs/4-2/transfer-s1/progress.csv" --title "4-2 (R06, chuyển giao từ 6-1 9M)" --out runs/figures/4-2-curves.png --summary` (PowerShell); ghi các mốc `--summary` in ra vào eval-results.md mục 3 (lưu ý: chạy tiếp làm bộ đếm 100 lượt khởi động lại, kiểm cột `episodes` trước khi dùng mốc). 12/12: hình vẽ chung R06 và R07
- [X] T023 [US4] (B) Hoàn thiện dòng R06 ở docs/PLAN.md mục 5: bước thật, máy và thiết bị, bước/giây, flag_rate 20 lượt của checkpoint nộp và vài checkpoint khác, ghi chú (giờ, ngắt, lý do dừng, quyết định khi kẹt nếu có, lệnh nộp chạy 2 lần cùng kết quả). 12/12: dòng R06, R07
- [X] T024 [US4] (B) Thêm phần 4-2 vào docs/bao-cao/nhap-B-thiet-lap-va-duong-cong.md: mục 2 thêm cột hoặc đoạn 4-2 (cấu hình giống 6-1, khởi tạo từ 6-1 9M, phần cứng, bước, thời gian); mục 3 thêm hình runs/figures/4-2-curves.png và 1–2 đoạn nhận xét có số kiểm từ progress.csv. 12/12: cột R07 và đoạn R06 so với R07
- [X] T025 [US4] (B) Gom tệp nộp vào e:\BTL_RL\drive-upload\4-2-nop\ (ngoài repo): config*.yaml, progress.csv, evals.csv, checkpoint nộp, mọi eval/*.json, ket-qua-4-2.json, 4-2.mp4, runs/figures/4-2-curves.png, runs/zero-shot/4-2_from-6-1-9M.json; báo người dùng tải lên Drive; tick khi người dùng báo đã tải. 12/12: không gom `drive-upload/4-2-nop` vì C đã để sẵn trên Drive; B chỉ tải thêm `ket-qua-4-2.json`, `4-2.mp4`, `4-2-curves.png` lên `4-2-weight_0.00`. JSON zero-shot chỉ có trên máy B, số liệu ở mục 1

---

## Phase 7: Polish & kiểm cuối

- [X] T026 (B) Kiểm ràng buộc: `git diff 8840995 -- mario_ppo/evaluate.py` rỗng (constitution I, so với mã khởi đầu của thầy); `git diff b9db130 -- mario_ppo/env.py configs/default.yaml` rỗng (feature này không sửa); `python -m pytest -q` (PowerShell) → 59 passed; ghi kết quả vào docs/NHAT_KY_B.md. 12/12: cả hai `git diff` rỗng; 65 passed (59 cũ + 6 test của feature 005)
- [X] T027 (B) Khi người dùng bảo: commit specs/006-extra-level-4-2/eval-results.md, tasks.md, docs/PLAN.md, docs/bao-cao/nhap-B-thiet-lap-va-duong-cong.md; mở PR; A review, merge khi được đồng ý. Không có dòng ghi công; không add `ket-qua-*.json`, `runs/`, docs/NHAT_KY_B.md. 13/12: commit, mở PR và merge theo lệnh người dùng, chưa qua A review
- [X] T028 (B) Chạy `/speckit-converge` cho specs/006-extra-level-4-2/ để đối chiếu spec, plan, tasks với kết quả thật. 13/12: đã chạy, 0 lỗi CRITICAL, sinh ra T029 và T030, cả hai đã xong

---

## Dependencies & Execution Order

- **Phase 1 → Phase 2 → US1 → US2 → US3 → US4 → Polish.** Đây là một lần chạy duy nhất nên các story nối tiếp nhau theo thời gian, không độc lập như feature có mã.
- T001 → T002 (C cần tài liệu đã merge). T003 → T004 → T005 → T006 (constitution IV: test qua mới chạy).
- T006 → T007, T008. T009 chỉ phát sinh khi bị ngắt, xen vào bất kỳ lúc nào trong US1–US2.
- T010 trước T012. T011 và T012 lặp song song suốt lần chạy; T013 từ mốc 2M; T014 kết thúc US2; T015 sau khi dừng.
- T016 → T017 → T018 → T019.
- T020 làm được ngay sau T010 (không phụ thuộc lần chạy). T021, T023, T024 sau T019. T022 sau T016. T025 sau T019, T022.
- T026 → T027 → T028.

## Parallel Opportunities

- T020 (bảng zero-shot) và T022 (vẽ hình) đánh dấu [P]: khác phần tệp, không chờ nhau.
- Trong lúc chạy (khoảng 5 giờ): C làm T011 trên máy C, B làm T012, T013 trên máy B và có thể làm sẵn T020.
- Đánh giá 20 lượt của C (T011) chạy trên CPU song song với huấn luyện trên máy C.

```text
Trong lúc R06 chạy:
  Máy C: T011 (mỗi mốc: đọc console, đánh giá nếu chạm ngưỡng, gửi JSON)
  Máy B: T012 + T013 (điền mốc, kiểm kẹt) ; T020 (bảng zero-shot)
```

## Implementation Strategy

- **MVP = US1**: R06 chạy đúng cấu hình trên máy C. Không có nó thì không có điểm thưởng.
- Sau đó US2 suốt lần chạy (khoảng 5 giờ ở 580 bước/giây), US3 ngay khi dừng (vài phút mỗi lần đánh giá), US4 trước khi viết báo cáo.
- Hạn: R06 khởi chạy muộn nhất 8/12 khoảng 12:00 để huấn luyện xong trước 9/12 (SC-004).
- Kẹt: không ai tự sửa; B báo người dùng (T013). Đây là điểm dừng bắt buộc của luồng.

## Phase 8: Convergence

- [X] T029 (B, người dùng xác nhận trước) Ghi quyết định khi R06 kẹt vào specs/006-extra-level-4-2/eval-results.md mục 2a và cột ghi chú dòng R06, R07 ở docs/PLAN.md mục 5: ai quyết dừng R06 (19:28 ngày 05/12), ai quyết đổi trọng số xu, quái về 0 cho R07 (10:41 ngày 06/12), khi nào, lý do; nếu C tự quyết thì ghi đúng như vậy và ghi người dùng có chấp nhận sau đó không. Sửa câu "lúc đó B chưa biết có lần chạy trước" ở đầu eval-results.md: người dùng đã biết R06 kẹt lúc 09:16 ngày 06/12, chỉ số liệu R06 tới 12/12 mới có per FR-008, SC-005, US2/AC3 (partial). 13/12: B xác nhận: B đưa các hướng xử lý, C chọn bỏ thưởng xu, quái và chạy R07; ghi ở eval-results.md mục 2a và hai dòng R06, R07 của docs/PLAN.md
- [X] T030 (B) Ghi R07 vào các tài liệu còn chỉ mô tả R06: thêm dòng Clarifications ở spec.md (FR-002 đổi: trọng số xu, quái 0.05 → 0 sau khi R06 kẹt; bản nộp là R07, `runs/4-2/transfer-nofarm-s1`); contracts/run-and-handoff.md §1 và data-model.md §1 trỏ tới lệnh và cấu hình R07 ở eval-results.md mục 3; quickstart.md ghi rõ lệnh khởi chạy là của R06 (thất bại) và thay lệnh vẽ ở bước cuối bằng lệnh hai `--run` R06, R07 (lệnh hiện tại ghi đè runs/figures/4-2-curves.png bằng hình chỉ có R06) per FR-002, SC-006, plan: Summary (contradicts). 13/12: xong ở spec.md, contracts/run-and-handoff.md, data-model.md, quickstart.md; hai lệnh khởi chạy R06, R07 ra đúng `config.yaml` đã lưu, lệnh vẽ chạy được
