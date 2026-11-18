# Hướng dẫn dùng spec-kit trong đồ án Mario PPO

Spec-kit (của GitHub) là bộ skill cho Claude Code giúp làm việc theo kiểu **"viết đặc tả trước, code sau"**. Thay vì bảo AI "viết PPO đi", nhóm mô tả *cần gì* trong `spec.md`, rồi để AI lập *kế hoạch* (`plan.md`) và chia *công việc* (`tasks.md`), có điểm dừng để người duyệt ở mỗi bước. Lợi ích cho đồ án:

- Mọi quyết định (trọng số thưởng, siêu tham số, kiến trúc) đều có văn bản, nên dùng lại được để viết báo cáo.
- `tasks.md` là bảng việc chung cho 3 người, đánh dấu `[X]` khi xong, nên mục "Phân công" của báo cáo có sẵn bằng chứng.
- Các quy định của đề (không sửa `evaluate.py`, không đọc RAM, ...) được ghi vào *constitution*, nên AI kiểm tra lại ở mọi bước.

Xem thêm [HUONG_DAN.md](HUONG_DAN.md) (kiến trúc, công thức) và [PLAN.md](PLAN.md) (lịch, phân công).

---

## 1. Cài đặt cho từng thành viên

Repo đã có sẵn spec-kit (thư mục `.specify/` và `.claude/skills/speckit-*`). Mỗi người chỉ cần:

```powershell
git pull                          # lấy .specify/ và .claude/skills/
uv tool install specify-cli       # (tùy chọn) CLI, chỉ cần khi muốn nâng cấp hoặc cài lại
```

Sau đó **mở thư mục `RL_super_mario` làm workspace** trong VSCode (không mở thư mục cha `SUPER_MARIO`), rồi mở Claude Code. Gõ `/speckit` trong ô chat, nếu thấy danh sách skill hiện ra là được. Nếu chưa thấy, khởi động lại Claude Code.

> Nếu cần cài lại từ đầu: `specify init --here --force --integration claude --script ps --ignore-agent-tools`
> (`--ignore-agent-tools` cần thiết khi dùng Claude Code trong VSCode, vì lệnh `claude` không có trên PATH.)

---

## 2. Các skill và thứ tự dùng

```
 (1 lần)  /speckit-constitution
              │
 (mỗi tính năng)
              ▼
 /speckit-specify ──► /speckit-clarify ──► /speckit-plan ──► /speckit-checklist
   spec.md             hỏi ≤5 câu,          plan.md,           checklists/*.md
                       ghi vào spec.md      research.md, ...
              ┌───────────────────────────────────────────────────┘
              ▼
 /speckit-tasks ──► /speckit-analyze ──► /speckit-implement ──► /speckit-converge
   tasks.md          báo cáo mâu thuẫn    code theo tasks.md,    so code với spec,
                     (không sửa file)     đánh dấu [X]           thêm task còn thiếu
                                                ▲                       │
                                                └──── lặp đến khi "Converged"
```

| Skill | Khi nào dùng | Sinh ra / sửa | Bắt buộc? |
|---|---|---|---|
| `/speckit-constitution` | Một lần đầu dự án; sửa khi đổi quy định | `.specify/memory/constitution.md` | Có |
| `/speckit-specify <mô tả>` | Bắt đầu một tính năng mới | `specs/NNN-ten/spec.md`, `checklists/requirements.md` | Có |
| `/speckit-clarify` | Spec còn chỗ mơ hồ | Thêm câu trả lời vào `spec.md` | Nên dùng |
| `/speckit-plan <gợi ý kỹ thuật>` | Sau khi spec đã ổn | `plan.md`, `research.md`, `data-model.md`, `contracts/`, `quickstart.md` | Có |
| `/speckit-checklist <chủ đề>` | Muốn kiểm tra chất lượng yêu cầu | `checklists/<chủ-đề>.md` | Tùy chọn |
| `/speckit-tasks` | Sau plan | `tasks.md` | Có |
| `/speckit-analyze` | Trước khi code, kiểm tra spec, plan, tasks có khớp nhau | Chỉ báo cáo, không sửa file | Nên dùng |
| `/speckit-implement` | Viết code | Code + đánh dấu `[X]` trong `tasks.md` | Có |
| `/speckit-converge` | Sau implement | Chỉ **thêm** task còn thiếu vào cuối `tasks.md` | Có |
| `/speckit-taskstoissues` | Đẩy tasks thành GitHub Issues | Issues trên GitHub | Tùy chọn, cần GitHub MCP |

Chữ sau tên skill là **đối số**: viết tiếng Việt thoải mái, càng cụ thể càng tốt.

---

## 3. Đi qua một ví dụ đầy đủ: tính năng 001 (cài đặt các hàm TODO)

### Bước 0: Constitution (làm một lần, một người làm, cả nhóm duyệt)

```
/speckit-constitution Đồ án RL: tự cài PPO actor-critic cho mo-supermario-v0. Nguyên tắc bắt buộc:
(1) Không sửa mario_ppo/evaluate.py và nhánh eval_mode của env.py; mẹo huấn luyện chỉ nằm trong khối `if not eval_mode:` của make_env.
(2) Đầu vào mạng chỉ là khung hình đã tiền xử lý (4×84×84); không dùng RAM, tọa độ hay info làm đầu vào.
(3) Không dùng checkpoint/trọng số ngoài nhóm; không dùng stable-baselines3 cho các thành phần bị chấm.
(4) Test-first: mọi hàm TODO phải qua tests/ tương ứng trước khi huấn luyện dài.
(5) Tái lập: mỗi lần chạy lưu config.yaml, seed, progress.csv, evals.csv, phần cứng, thời gian.
(6) Thí nghiệm so sánh chỉ đổi một yếu tố mỗi lần, có giả thuyết trước khi chạy.
(7) Giữ giao diện forward/act của ActorCritic khi đổi kiến trúc.
```

Đọc lại `.specify/memory/constitution.md`, sửa tay nếu cần, rồi commit.

### Bước 1: Specify (mô tả *cái gì* và *vì sao*, chưa nói *làm thế nào*)

```
/speckit-specify Cài đặt các hàm còn TODO trong mario_ppo/wrappers.py (FrameSkip, GrayResize,
ScalarizeReward), mario_ppo/model.py (ActorCritic.__init__, forward) và mario_ppo/ppo.py
(compute_gae, clipped_policy_loss, value_loss, approx_kl_and_clipfrac, ppo_loss, ppo_update)
đúng theo docstring. Tiêu chí hoàn thành: pytest qua toàn bộ tests/test_wrappers.py,
test_model.py, test_gae.py, test_ppo.py, test_pipeline.py. Ba người làm song song:
A làm wrappers, B làm model, C làm ppo.
```

Kết quả: thư mục `specs/001-.../` với `spec.md`. **Đọc kỹ `spec.md`**: user story, yêu cầu chức năng (FR-xxx), tiêu chí thành công. Chỗ nào AI chưa chắc sẽ có đánh dấu `[NEEDS CLARIFICATION]`.

### Bước 2: Clarify

```
/speckit-clarify tập trung vào xử lý terminated/truncated trong GAE và định dạng đầu vào của mạng
```

AI hỏi lần lượt tối đa 5 câu, mỗi câu có đáp án gợi ý. Trả lời ngắn (vd. "A", hoặc tự viết). Câu trả lời được ghi thẳng vào `spec.md`.

### Bước 3: Plan (lúc này mới nói *làm thế nào*)

```
/speckit-plan Python 3.12, PyTorch, OpenCV, numpy<2 (theo pyproject.toml của thầy). Mạng Nature-CNN
(conv 32-64-64, FC 512), khởi tạo orthogonal (gain √2, policy 0.01, value 1). approx_kl dùng
ước lượng (ratio−1)−log(ratio). ppo_update chuẩn hóa advantage theo minibatch, clip grad 0.5.
Không đổi chữ ký hàm trong docstring.
```

Kết quả: `plan.md` (kiến trúc, cấu trúc file, đối chiếu với constitution), `research.md` (các lựa chọn và lý do), `contracts/` (chữ ký hàm, shape tensor). **Đây là nguồn tốt cho mục "Cài đặt" của báo cáo.**

### Bước 4 (tùy chọn): Checklist

```
/speckit-checklist tính đúng đắn số học của PPO và GAE
```

Lưu ý: nếu còn checklist có mục `- [ ]` chưa tick, `/speckit-implement` sẽ dừng lại hỏi có làm tiếp không.

### Bước 5: Tasks

```
/speckit-tasks đánh dấu rõ task nào của A (wrappers), B (model), C (ppo); viết/chạy test trước
```

`tasks.md` có dạng:

```
## Phase 1: Setup
- [ ] T001 Cài môi trường từ kho mã khởi đầu, chạy pytest để xác nhận test đang fail đúng chỗ TODO
## Phase 3: User Story 1 - Wrappers (A)
- [ ] T005 [P] [US1] Cài FrameSkip trong mario_ppo/wrappers.py
- [ ] T006 [P] [US1] Cài GrayResize trong mario_ppo/wrappers.py
...
```

- `[P]`: chạy song song được (khác file, không phụ thuộc nhau), tức là 3 người làm cùng lúc.
- `[US1]`, `[US2]`: thuộc user story nào trong spec.

### Bước 6: Analyze

```
/speckit-analyze
```

AI liệt kê chỗ spec, plan, tasks mâu thuẫn hoặc thiếu (vd. FR nào không có task). Skill này không sửa file; nhóm tự quyết định sửa hay bỏ qua.

### Bước 7: Implement (mỗi người làm phần của mình)

```
/speckit-implement chỉ làm các task [US1] (wrappers), chạy pytest tests/test_wrappers.py sau mỗi task
```

Dùng đối số để **lọc task theo người**. AI viết code và đánh dấu `[X]` vào task đã xong.

> Với đồ án này: **tự đọc hiểu từng dòng code AI viết**. Khi vấn đáp, giảng viên hỏi công thức GAE, vì sao clip ratio, ... Nhóm phải tự trả lời được.

### Bước 8: Converge

```
/speckit-converge
```

AI so code thực tế với spec và tasks, rồi **thêm** các task còn thiếu vào cuối `tasks.md` (không sửa code, không xóa task). Nếu có task mới, chạy lại `/speckit-implement`. Lặp đến khi AI báo **Converged**.

---

## 4. Áp dụng cho các tính năng còn lại

Không phải tính năng nào cũng là "viết code". Với huấn luyện và thí nghiệm, spec-kit dùng để **chốt cấu hình, giả thuyết và tiêu chí thành công trước khi chạy**, còn việc chạy dài thì người làm thủ công trên máy riêng.

| # | Mô tả cho `/speckit-specify` | Implement thực chất là | Người chính |
|---|---|---|---|
| 001 | (như trên) | Code các hàm TODO | A, B, C |
| 002 | `Huấn luyện PPO vượt màn 1-1, flag_rate ≥ 0.8 theo evaluate.py (20 lượt, seed 2026), 2–5M bước. Có wrapper định hình thưởng chỉ khi huấn luyện (thưởng chạm cờ, cắt lượt khi không tiến).` | `configs/1-1.yaml`, wrapper thưởng trong `if not eval_mode:` | B |
| 003 | `Huấn luyện màn thưởng <màn> ≤ 10M bước, khởi tạo từ checkpoint 1-1 của nhóm, flag_rate ≥ 0.8.` | Config + chạy chuyển giao | B, A |
| 004 | `Thí nghiệm so sánh γ=0.9 và γ=0.99 trên 1-1, giữ nguyên mọi thứ khác, 2 seed mỗi cấu hình. Giả thuyết: ... Kèm script vẽ đường cong học (return, x, flag_rate, entropy, approxKL, clipfrac) và histogram x cuối lượt.` | Script vẽ + config | C |
| 005 | `Đóng gói nộp bài: chạy evaluate.py cho 1-1 và màn thưởng, gom config.yaml, progress.csv, evals.csv, checkpoint, JSON, video vào nhom-<số>.zip.` | Script đóng gói | A |

Mẹo với 002 và 003: trong `/speckit-clarify`, để AI hỏi về trọng số phần thưởng, tập hành động và ngân sách. Câu trả lời trở thành "bảng cấu hình cuối cùng" cho báo cáo.

---

## 5. Làm việc nhóm với spec-kit và git

**Feature đang làm.** Spec-kit ghi feature hiện tại vào `.specify/feature.json` *trên máy mỗi người* (file này đã được đưa vào `.gitignore`). Các skill `plan`, `tasks`, `implement`, ... sẽ làm việc trên feature đó. Khi chuyển sang feature khác:

```powershell
# cách 1: sửa file
'{"feature_directory":"specs/002-train-1-1"}' | Set-Content -Encoding utf8 .specify/feature.json
# cách 2: nói thẳng trong đối số
/speckit-implement làm việc trên specs/002-train-1-1
```

**Nhánh git.** Bản cài hiện tại không tự tạo nhánh. Quy ước nhóm: **mỗi người một nhánh cá nhân** (vd. `huyhung`), các feature phân biệt bằng thư mục `specs/NNN-ten/`:

```powershell
git checkout huyhung            # nhánh của mình
git pull origin main            # lấy thay đổi mới nhất của nhóm trước khi chạy /speckit-*
```

Hai người cùng chạy `/speckit-specify` trên hai nhánh khác nhau có thể cùng lấy một số `NNN`. Để tránh trùng, **chốt số feature trong buổi họp** (xem bảng ở mục 4), rồi nói rõ trong đối số, vd. `/speckit-specify (feature 002) ...`.

Khi xong: push nhánh, mở Pull Request vào `main`, một người khác review (A→B→C→A), rồi merge.

**Ai được sửa gì:**
- `constitution.md`: chỉ sửa khi cả nhóm đồng ý.
- `spec.md`, `plan.md`: người chính của feature sửa; người khác góp ý qua PR.
- `tasks.md`: ai cũng được tick `[X]` cho task của mình. Tránh hai người cùng sửa một lúc (dễ conflict), nên pull trước khi chạy `/speckit-implement`.

**Commit những gì:** `.specify/` (trừ `feature.json`), `.claude/skills/`, toàn bộ `specs/`. Không commit checkpoint `.pt`, `runs/`, video (đã có trong `.gitignore`).

---

## 6. Lỗi thường gặp

| Hiện tượng | Cách xử lý |
|---|---|
| Gõ `/speckit` không thấy skill | Mở đúng thư mục `RL_super_mario` làm workspace; khởi động lại Claude Code |
| `ERROR: Feature directory not found` | Chưa chạy `/speckit-specify`, hoặc `feature.json` trỏ sai: sửa như mục 5 |
| Lỗi chạy script `.ps1` (execution policy) | `Set-ExecutionPolicy RemoteSigned -Scope CurrentUser` |
| `/speckit-implement` dừng hỏi về checklist | Tick hết mục trong `checklists/`, hoặc trả lời "yes" để làm tiếp |
| `/speckit-taskstoissues` không chạy | Cần GitHub MCP server; không bắt buộc, bỏ qua được |
| AI viết code vi phạm quy định đề (vd. đọc `info` làm input) | Chỉ ra điều trong constitution; chạy `/speckit-analyze` để soát lại |
| Nâng cấp spec-kit | `uv tool install --force specify-cli`, rồi chạy lại lệnh `specify init ...` ở mục 1 |

---

## 7. Tóm tắt một dòng cho mỗi feature

```
git checkout <nhánh-của-mình> && git pull origin main → /speckit-specify → /speckit-clarify → /speckit-plan → /speckit-tasks
→ /speckit-analyze → /speckit-implement → /speckit-converge (lặp) → PR → review → merge
```
