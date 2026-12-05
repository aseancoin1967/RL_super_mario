# Implementation Plan: Điểm thưởng +10, huấn luyện màn ngoài danh sách 4-2

**Branch**: `006-extra-level-4-2` (làm trên nhánh cá nhân `huyhung`) | **Date**: 2026-12-05 | **Spec**: [spec.md](spec.md)

**Input**: Feature specification from `specs/006-extra-level-4-2/spec.md`

## Summary

Một lần chạy PPO mới (R06) trên màn 4-2, khởi tạo trọng số từ checkpoint 6-1 đã nộp (`step_009003008.pt`, R05) bằng
`init_from` có sẵn từ feature 003. Cấu hình giống R05 trừ màn và nguồn khởi tạo, không mẹo, seed 1,
`algo.total_steps=10000000`, chạy toàn bộ trên máy C. Lần chạy chạy tới 10M; trong lúc chạy, C đánh giá 20 lượt
(giao thức của đề) trên máy C mỗi khi một checkpoint chạm ngưỡng kích hoạt và gửi JSON cho B. Chỉ dừng sớm khi đã có
checkpoint ≥ 0.95 hoặc máy C cần dùng việc khác. Kẹt (từ mốc 2M) thì B báo người dùng, không tự đổi gì. Xong thì B
chọn checkpoint có tỉ lệ chạm cờ chính thức cao nhất, tạo `ket-qua-4-2.json` và `4-2.mp4`, ghi hồ sơ.

Feature không thêm hay sửa mã Python. Toàn bộ công việc là vận hành, đánh giá và hồ sơ.

## Technical Context

**Language/Version**: Python 3.10–3.12 (`.venv` từ `uv sync`), không đổi.

**Primary Dependencies**: PyTorch, `mo-gymnasium` (`mo-supermario-v0`), nes-py, `numpy<2`; tất cả đã khóa trong `uv.lock`.

**Storage**: tệp trong `runs/4-2/transfer-s1/` (config, progress.csv, evals.csv, checkpoints, videos, eval/*.json); bản
sao lên Google Drive chung. Không commit `runs/`, `*.pt`, `*.mp4`.

**Testing**: `python -m pytest -q` (59 test). Không thêm test vì không đổi mã. Chạy trong PowerShell: trong Git Bash,
`tests/test_plot.py::test_cli_curves_and_hist` hỏng do bảng mã cp1252 của tiến trình con (xem [research R8](research.md)).

**Target Platform**: Windows 11, máy C (Ryzen 7 7840HS 8/16, 16 GB, RTX 3050 6 GB). Khoảng 580 bước/giây ở đoạn
1M → 10M của R05.

**Project Type**: đồ án RL dòng lệnh (`python -m mario_ppo.train`, `python -m mario_ppo.evaluate`).

**Performance Goals**: 10M bước trong khoảng 4 giờ 50 phút ở 580 bước/giây; mỗi lần đánh giá 20 lượt vài phút.

**Constraints**: hạn huấn luyện xong trước 9/12/2026; ngân sách ≤ 10M bước trên 4-2; không sửa `evaluate.py`, nhánh
`eval_mode`, `configs/default.yaml`; không mẹo; đầu vào mạng chỉ là khung hình.

**Scale/Scope**: 1 lần chạy, khoảng 20 checkpoint (mỗi 500k), một số lần đánh giá 20 lượt, 1 dòng bảng theo dõi.

Không còn mục NEEDS CLARIFICATION.

## Constitution Check

*GATE: Must pass before Phase 0 research. Re-check after Phase 1 design.*

| Nguyên tắc | Đánh giá | Ghi chú |
|---|---|---|
| I. Bất biến giao thức đánh giá | Đạt | Không sửa mã. Đánh giá bằng đúng lệnh Mục 4 của đề với `--level 4-2`. Cuối feature kiểm `git diff 8840995 -- mario_ppo/evaluate.py` rỗng (so với mã khởi đầu của thầy, đúng câu chữ nguyên tắc I) và `git diff b9db130 -- mario_ppo/env.py configs/default.yaml` rỗng (feature này không sửa) |
| II. Đầu vào chỉ là khung hình | Đạt | Không đổi mạng, không đổi wrapper |
| III. Không dùng trọng số ngoài nhóm | Đạt | Chuyển giao từ checkpoint 6-1 của nhóm (vốn chuyển giao từ 1-1 của nhóm). Báo cáo ghi chuỗi 1-1 5.001.216 → 6-1 9.003.008 → 4-2 |
| IV. Test trước, huấn luyện sau | Đạt, có điều kiện | `pytest -q` 59 passed trên máy B (05/12, PowerShell). C MUST chạy `pytest -q` trên máy C ngay trước khi khởi chạy |
| V. Tái lập được | Đạt | `run_dir` `runs/4-2/transfer-s1`, `config.yaml` tự lưu có `init_from`; dòng R06 trong `docs/PLAN.md` mục 5; ghi phần cứng, thiết bị (CPU hay CUDA), thời gian, bước/giây; bị ngắt thì `resume` |
| VI. Một yếu tố, giả thuyết trước | Không áp dụng | Không phải thí nghiệm so sánh. Tiêu chí (ngưỡng kích hoạt, dừng sớm, kẹt) đã viết trong spec trước khi chạy |
| VII. Giữ giao diện ActorCritic | Đạt | Không đổi `model.py` |
| Quy trình nhóm | Ghi chú | Số feature 006 và màn 4-2 do người dùng (B) quyết 05/12; báo nhóm trước khi chạy. Nhánh `huyhung` đã chứa main mới nhất (b9db130) |

Kết luận: không vi phạm, không cần Complexity Tracking.

**Kiểm lại sau Phase 1**: thiết kế không thêm mã, không thêm khóa cấu hình, không đổi giao thức đánh giá. Vẫn đạt cả
7 nguyên tắc.

## Project Structure

### Documentation (this feature)

```text
specs/006-extra-level-4-2/
├── spec.md
├── plan.md              # tệp này
├── research.md          # Phase 0: quyết định vận hành R1–R8
├── data-model.md        # Phase 1: lần chạy, bản ghi mốc, kết quả đánh giá, bảng zero-shot
├── quickstart.md        # Phase 1: lệnh cho C và B theo thứ tự
├── contracts/
│   └── run-and-handoff.md   # Phase 1: lệnh, tệp, tin nhắn C ↔ B, quy tắc quyết định
├── checklists/requirements.md
├── eval-results.md      # tạo khi chạy: bảng zero-shot, bảng checkpoint, thiết lập huấn luyện
└── tasks.md             # Phase 2 (/speckit-tasks)
```

### Source Code (repository root)

Không đổi mã. Tệp được dùng, không sửa:

```text
mario_ppo/train.py       # init_from, resume, checkpoint mỗi 500k, eval 5 lượt
mario_ppo/evaluate.py    # giao thức chấm (KHÔNG sửa)
mario_ppo/plot.py        # vẽ đường cong cho báo cáo
configs/default.yaml     # KHÔNG sửa
runs/6-1/transfer-s1/checkpoints/step_009003008.pt   # nguồn khởi tạo (máy C đã có, Drive có bản sao)
runs/4-2/transfer-s1/    # thư mục lần chạy mới (không commit)
runs/zero-shot/          # bằng chứng chọn màn (không commit)
docs/PLAN.md             # thêm dòng R06
```

**Structure Decision**: giữ cấu trúc repo hiện có; feature chỉ thêm tài liệu trong `specs/006-extra-level-4-2/` và một
dòng trong `docs/PLAN.md`.

## Complexity Tracking

Không có vi phạm.
