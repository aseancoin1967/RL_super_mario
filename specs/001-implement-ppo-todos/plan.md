# Implementation Plan: Cài đặt các hàm TODO của PPO

**Branch**: `001-implement-ppo-todos` (code trên nhánh cá nhân, merge qua PR) | **Date**: 2026-11-25 | **Spec**: [spec.md](spec.md)

**Input**: Feature specification from `/specs/001-implement-ppo-todos/spec.md`

## Summary

Cài 13 chỗ `NotImplementedError` trong `mario_ppo/wrappers.py`, `mario_ppo/model.py`, `mario_ppo/ppo.py`
đúng theo docstring, để 35/35 bài kiểm tra công khai qua (hạng mục A, 30 điểm). Cách làm:

- **Wrappers (A)**: bỏ khung có max-pool hai khung cuối; ảnh xám theo độ sáng bằng OpenCV rồi resize
  84×84; gộp phần thưởng bằng tích vô hướng, kiểm tra số trọng số.
- **Mạng (B)**: Nature-CNN dùng chung thân (conv 32-64-64, FC 512), hai đầu `policy` và `value`,
  khởi tạo trực giao bằng hàm `_init` có sẵn (thân √2, policy 0.01, value 1.0).
- **PPO (C)**: GAE duyệt ngược có phân biệt terminated/truncated; mất mát cắt, mất mát giá trị (có bản
  cắt), approx_kl `(ratio−1)−log ratio`, chuẩn hóa lợi thế theo mini-batch, vòng cập nhật nhiều epoch
  với cắt chuẩn gradient `cfg.max_grad_norm` (mặc định 0.5) và dừng sớm theo `target_kl`.

## Technical Context

**Language/Version**: Python 3.12 (`.python-version`; pyproject cho phép 3.10–3.12)

**Primary Dependencies**: PyTorch (bản CPU từ PyPI trên Windows), opencv-python-headless,
numpy<2, gymnasium/mo-gymnasium 1.3.2, gym-super-mario-bros 7.4.0, nes-py 8.2.1, omegaconf

**Storage**: tệp cục bộ: `runs/<màn>/<run>/` (config.yaml, progress.csv, evals.csv, checkpoints/*.pt,
videos/*.mp4); không thuộc phạm vi feature này ngoài lượt chạy thử

**Testing**: pytest (`tests/`, 35 bài; `pythonpath = ["."]`)

**Target Platform**: Windows 11 trên máy từng thành viên (CPU nhiều lõi; GPU tùy chọn), đường dẫn ASCII

**Project Type**: thư viện Python + CLI huấn luyện/đánh giá (`python -m mario_ppo.train`, `python -m mario_ppo.evaluate`)

**Performance Goals**: không có mục tiêu tốc độ trong feature này; đo bước/giây ở lượt chạy thử 200k
(đề gợi ý 100–500 bước/giây với 8–16 lõi). Code PPO MUST vector hóa trên chiều N (không lặp từng môi trường).

**Constraints**: chữ ký hàm theo docstring; `cfg` truy cập bằng thuộc tính (`cfg.clip_coef`) vì
train.py truyền OmegaConf còn test truyền `SimpleNamespace`; `forward` nhận `uint8` trả `float32`;
không sửa `evaluate.py`, nhánh `eval_mode`, `tests/`

**Scale/Scope**: 13 hàm/phương thức, 3 tệp, khoảng 150 dòng code; mỗi đoạn thu 16 × 256 = 4096 mẫu

## Constitution Check

*GATE: Must pass before Phase 0 research. Re-check after Phase 1 design.*

| # | Nguyên tắc | Kiểm tra trong plan này | Trước P0 | Sau P1 |
|---|---|---|---|---|
| I | Bất biến giao thức đánh giá | Chỉ sửa 3 tệp `wrappers.py`, `model.py`, `ppo.py`; không đụng `evaluate.py`, `env.py`. Quickstart có bước diff kiểm tra | ✅ | ✅ |
| II | Đầu vào mạng chỉ là khung hình | `forward(obs)` chỉ nhận tensor `(B, C, 84, 84)`; không tham số nào khác ([contracts](contracts/interfaces.md)) | ✅ | ✅ |
| III | Tự cài, không trọng số ngoài | Chỉ dùng `torch.nn`, `torch.distributions`, `cv2`, `numpy`; không SB3/CleanRL; không tải trọng số | ✅ | ✅ |
| IV | Test trước, huấn luyện sau | Mỗi phần có bộ test riêng; thứ tự wrappers → model → gae → ppo → pipeline; chạy thử dài chỉ sau 35/35 | ✅ | ✅ |
| V | Tái lập | Lượt chạy thử 200k dùng `run_dir` có tên, ghi bước/giây và phần cứng ([quickstart](quickstart.md)) | ✅ | ✅ |
| VI | Thí nghiệm một yếu tố | Không áp dụng (feature không có thí nghiệm) | N/A | N/A |
| VII | Giữ giao diện ActorCritic | Giữ `ActorCritic(n_actions, in_channels=4)`, `self.policy`, `self.value`, `act` có sẵn; không thêm tham số bắt buộc | ✅ | ✅ |

Kết quả: qua cổng, không có vi phạm cần biện minh.

## Project Structure

### Documentation (this feature)

```text
specs/001-implement-ppo-todos/
├── plan.md              # File này
├── research.md          # Phase 0: các quyết định kỹ thuật và lý do
├── data-model.md        # Phase 1: shape, dtype, quan hệ dữ liệu của đoạn thu
├── quickstart.md        # Phase 1: các bước kiểm chứng
├── contracts/
│   └── interfaces.md    # Phase 1: chữ ký hàm, đầu vào/đầu ra, bất biến
├── checklists/
│   └── requirements.md  # Checklist chất lượng spec
└── tasks.md             # Phase 2 (/speckit-tasks, chưa tạo)
```

### Source Code (repository root)

```text
mario_ppo/
├── wrappers.py      # SỬA (A): FrameSkip.step, GrayResize.__init__/observation, ScalarizeReward.__init__/step
├── model.py         # SỬA (B): ActorCritic.__init__, ActorCritic.forward
├── ppo.py           # SỬA (C): compute_gae, clipped_policy_loss, value_loss, approx_kl_and_clipfrac,
│                    #          ppo_loss, ppo_update
├── env.py           # KHÔNG SỬA trong feature này (nhánh eval_mode cấm sửa vĩnh viễn)
├── train.py         # KHÔNG SỬA (có sẵn, gọi compute_gae/ppo_update/ActorCritic)
└── evaluate.py      # CẤM SỬA

tests/               # CẤM SỬA
├── test_wrappers.py # 7 bài (A)
├── test_model.py    # 5 bài (B)
├── test_gae.py      # 8 bài (C)
├── test_ppo.py      # 10 bài (C)
└── test_pipeline.py # 5 bài (B ghép, cả nhóm)

configs/default.yaml # KHÔNG SỬA (đọc các khóa algo.*, env.*)
```

**Structure Decision**: giữ nguyên cấu trúc kho mã khởi đầu của giảng viên; feature chỉ điền thân
hàm vào 3 tệp. Ba tệp độc lập nên A, B, C làm song song; điểm hội tụ duy nhất là `test_pipeline.py`.

## Phân công và thứ tự

| Bước | Ai | Phụ thuộc | Cổng qua |
|---|---|---|---|
| 1 | A: wrappers | không | `pytest -q tests/test_wrappers.py` 7/7 |
| 1 | B: model | không | `pytest -q tests/test_model.py` 5/5 |
| 1 | C: GAE rồi PPO | không | `test_gae.py` 8/8, `test_ppo.py` 10/10 |
| 2 | B ghép, cả nhóm review | bước 1 của cả 3 | `test_pipeline.py` 5/5, toàn bộ 35/35 |
| 3 | Mỗi người trên máy mình | bước 2 | chạy thử 200k bước, ghi bước/giây |

## Complexity Tracking

Không có vi phạm constitution, không cần biện minh.
