<!--
Sync Impact Report
- Version change: (mẫu trống) → 1.0.0
- Modified principles: thay toàn bộ 5 placeholder bằng 7 nguyên tắc:
  I. Bất biến của giao thức đánh giá
  II. Đầu vào mạng chỉ là khung hình
  III. Tự cài đặt, không dùng trọng số ngoài nhóm
  IV. Test trước, huấn luyện sau (KHÔNG THƯƠNG LƯỢNG)
  V. Tái lập được mọi lần chạy
  VI. Thí nghiệm một yếu tố, giả thuyết trước
  VII. Giữ giao diện ActorCritic
- Added sections: "Ràng buộc kỹ thuật", "Quy trình làm việc nhóm"
- Removed sections: không
- Templates:
  ✅ .specify/templates/plan-template.md: mục "Constitution Check" lấy cổng từ file này, không cần sửa
  ✅ .specify/templates/spec-template.md: không có ràng buộc mâu thuẫn, không cần sửa
  ✅ .specify/templates/tasks-template.md: test "OPTIONAL" trong mẫu; nguyên tắc IV yêu cầu task
     chạy test có sẵn trong tests/ trước task huấn luyện; /speckit-tasks phải sinh các task đó.
     Không sửa mẫu để tránh xung đột khi nâng cấp spec-kit.
  ✅ .claude/skills/speckit-*/SKILL.md: không có tham chiếu lỗi thời
  ✅ docs/HUONG_DAN_SPECKIT.md, docs/PLAN.md: đã khớp với 7 nguyên tắc
- Follow-up TODOs: không
-->

# Mario PPO Constitution

Đồ án cuối kỳ Học tăng cường: tự cài PPO actor-critic và huấn luyện tác tử chơi
`mo-supermario-v0` từ điểm ảnh. Nguồn yêu cầu: `de-bai.md`. Nếu tài liệu trong `docs/`
lệch với docstring trong `mario_ppo/*.py` hoặc `tests/`, docstring là hợp đồng chính thức.

## Core Principles

### I. Bất biến của giao thức đánh giá

- KHÔNG được sửa `mario_ppo/evaluate.py`.
- KHÔNG được sửa nhánh `eval_mode` của `mario_ppo/env.py`.
- Mọi mẹo huấn luyện (định hình thưởng, cắt lượt, NOOP ngẫu nhiên, chuẩn hóa thưởng) chỉ được
  đặt trong khối `if not eval_mode:` của `make_env`.
- Phần quan sát (FrameSkip, GrayResize, FrameStack) MUST giống hệt khi huấn luyện và khi đánh giá.
- Trước khi nộp, `git diff <commit-đầu> -- mario_ppo/evaluate.py` MUST rỗng.

Lý do: giảng viên chấm bằng chính `evaluate.py` trên checkpoint nhóm nộp (Mục 3.5 và 4 của đề).

### II. Đầu vào mạng chỉ là khung hình

- Đầu vào của mạng MUST chỉ là quan sát đã tiền xử lý: tensor `uint8` shape `(B, 4, 84, 84)`.
- KHÔNG được đưa RAM trò chơi, tọa độ, `info` hay bất kỳ đặc trưng thủ công nào vào mạng.
- `info` (ví dụ `x_pos`, `flag_get`) CHỈ được dùng để tính phần thưởng hoặc quyết định cắt lượt
  khi huấn luyện.

Lý do: quy định 2 ở Mục 3.5 của đề; vi phạm làm mất điểm hạng mục B và C.

### III. Tự cài đặt, không dùng trọng số ngoài nhóm

- Các thành phần bị chấm (wrapper, ActorCritic, GAE, các loss, `ppo_update`) MUST do nhóm tự viết.
  KHÔNG dùng stable-baselines3, CleanRL hay thư viện RL tương tự để thay các thành phần này.
- KHÔNG dùng checkpoint hoặc trọng số huấn luyện sẵn từ ngoài nhóm. Học chuyển giao chỉ từ
  checkpoint của chính nhóm, và báo cáo MUST ghi rõ chuyển giao hay huấn luyện từ đầu.
- Code do AI viết MUST được thành viên phụ trách đọc hiểu từng dòng trước khi merge.

Lý do: quy định 3 ở Mục 3.5 của đề; vấn đáp hỏi trực tiếp công thức và cách cài.

### IV. Test trước, huấn luyện sau (KHÔNG THƯƠNG LƯỢNG)

- Mỗi hàm TODO MUST qua đúng nhóm test tương ứng trong `tests/` trước khi coi là xong:
  wrappers → `test_wrappers.py`, model → `test_model.py`, GAE → `test_gae.py`,
  PPO → `test_ppo.py`, toàn bộ → `test_pipeline.py`.
- KHÔNG được sửa hoặc xóa test có sẵn để làm test qua.
- KHÔNG chạy huấn luyện dài (> 200 nghìn bước) khi `pytest -q` chưa báo toàn bộ test qua.

Lý do: hạng mục A (30 điểm) tính bằng tỉ lệ test qua; lỗi cài đặt làm hỏng mọi lần chạy dài.

### V. Tái lập được mọi lần chạy

Mỗi lần chạy dùng cho báo cáo hoặc nộp bài MUST lưu và ghi lại:

- `config.yaml`, seed, `progress.csv`, `evals.csv` (train.py tự sinh trong `run_dir`);
- `run_dir` có tên mô tả, ví dụ `runs/1-1/baseline-s1`;
- phần cứng (CPU, số lõi, GPU), tổng số bước, thời gian chạy, tốc độ bước/giây;
- một dòng trong bảng theo dõi lần chạy ở `docs/PLAN.md` mục 5.

Mọi checkpoint nộp MUST tái tạo được từ cấu hình đã nộp. Lần chạy bị ngắt MUST chạy tiếp bằng
`resume=<checkpoint.pt>`, không chạy lại từ đầu với cấu hình khác mà vẫn coi là cùng một lần chạy.

Lý do: quy định 4 ở Mục 3.5 và Mục 6.2 của đề.

### VI. Thí nghiệm một yếu tố, giả thuyết trước

- Mỗi thí nghiệm so sánh MUST chỉ đổi đúng một yếu tố so với cấu hình gốc; mọi thứ khác giữ nguyên.
- Giả thuyết và tiêu chí đánh giá MUST được viết (trong `specs/` hoặc báo cáo) trước khi chạy.
- SHOULD chạy 2 seed cho mỗi cấu hình khi đủ thời gian máy.

Lý do: Mục 6.4 của đề; đổi nhiều yếu tố một lúc thì không kết luận được nguyên nhân.

### VII. Giữ giao diện ActorCritic

- `ActorCritic(n_actions, in_channels=4)`, `forward(obs) -> (logits (B, n_actions), value (B,))`
  và `act(obs)` MUST giữ nguyên tên, chữ ký và shape khi đổi kiến trúc.
- Tên thuộc tính `self.policy` và `self.value` MUST được giữ.
- Chữ ký các hàm có docstring trong `mario_ppo/` MUST không đổi.

Lý do: `train.py`, `evaluate.py` và test gọi đúng giao diện này.

## Ràng buộc kỹ thuật

- Python 3.10–3.12; môi trường tạo bằng `uv sync` từ `uv.lock`. Thêm hoặc đổi thư viện: sửa
  `pyproject.toml`, chạy `uv lock`, commit cả hai file.
- `numpy<2` là bắt buộc (nes-py 8.2.1 không chạy với NumPy 2).
- Đường dẫn repo và `.venv` MUST chỉ chứa ký tự ASCII (nes_py không mở được ROM ở đường dẫn có dấu).
- KHÔNG commit `runs/`, `.venv/`, `*.pt`, `*.mp4`, `.specify/feature.json`. Checkpoint và log của
  các lần chạy nộp được chép lên Google Drive chung của nhóm.
- Cấu hình mặc định ở `configs/default.yaml`; thay đổi cho từng lần chạy SHOULD ghi đè trên dòng
  lệnh hoặc trong file cấu hình riêng, không sửa thẳng giá trị mặc định khi đang có lần chạy dùng nó.

## Quy trình làm việc nhóm

- Nhóm 3 người, vai trò theo `docs/PLAN.md`: A (môi trường & đánh giá), B (mạng & huấn luyện),
  C (thuật toán PPO & thí nghiệm).
- Mỗi người làm trên nhánh cá nhân; `git pull origin main` trước khi chạy bất kỳ `/speckit-*` nào.
- Không push thẳng lên `main`. Mọi thay đổi vào `main` qua Pull Request, có người review theo
  vòng A → B → C → A.
- Số feature `specs/NNN-...` được chốt trong buổi họp nhóm trước khi chạy `/speckit-specify`.
- `tasks.md`: mỗi người chỉ tick `[X]` task của mình, và chỉ tick khi test tương ứng đã qua.
- Mỗi thành viên MUST tự giải thích được cả ba module (wrappers, mạng, PPO) khi vấn đáp.

## Governance

- Constitution này đứng trên mọi tài liệu khác trong repo, trừ đề bài (`de-bai.md`) và docstring
  của giảng viên.
- Sửa constitution cần cả nhóm đồng ý trong buổi họp hoặc qua PR có đủ 3 người duyệt.
- Phiên bản theo semantic versioning: MAJOR khi bỏ hoặc định nghĩa lại một nguyên tắc; MINOR khi
  thêm nguyên tắc hoặc mở rộng đáng kể; PATCH khi sửa câu chữ.
- Mỗi PR và mỗi lần `/speckit-plan`, `/speckit-analyze` MUST đối chiếu với các nguyên tắc trên.
  Vi phạm nguyên tắc I, II, III hoặc IV chặn merge.
- Hướng dẫn chi tiết khi làm việc: `docs/HUONG_DAN.md`, `docs/HUONG_DAN_SPECKIT.md`, `docs/PLAN.md`.

**Version**: 1.0.0 | **Ratified**: 2026-11-25 | **Last Amended**: 2026-11-25
