# Research: Cài đặt các hàm TODO của PPO

Mọi mục "NEEDS CLARIFICATION" đã được giải bằng docstring, bài kiểm tra và yêu cầu của nhóm. Mỗi mục
ghi: quyết định, lý do, phương án khác. Tệp này là nguồn cho mục "Cài đặt" của báo cáo.

## R1. Max-pool hai khung cuối trong FrameSkip

- **Decision**: giữ quan sát của hai khung cuối cùng đã chạy; trả `np.maximum(khung_áp_cuối, khung_cuối)`.
  Nếu chỉ chạy được một khung (lượt kết thúc ngay khung đầu) thì trả khung đó. Phần thưởng cộng dồn
  dạng véc-tơ `np.float32`; `terminated, truncated, info` lấy của khung cuối.
- **Rationale**: NES vẽ một số sprite xen kẽ giữa các khung; lấy max hai khung cuối giữ được mọi sprite.
  Docstring và `test_frameskip_max_pools_last_two_frames` yêu cầu đúng hành vi này.
- **Alternatives considered**: chỉ lấy khung cuối (mất sprite nhấp nháy); max cả 4 khung (nhòe chuyển động).

## R2. Ảnh xám theo độ sáng

- **Decision**: `cv2.cvtColor(obs, cv2.COLOR_RGB2GRAY)` rồi `cv2.resize(..., (size, size), interpolation=cv2.INTER_AREA)`,
  kiểu `uint8`; `observation_space = Box(0, 255, (size, size), np.uint8)`.
- **Rationale**: test `grayresize_uses_luminance_not_channel_mean` phân biệt độ sáng (0.299R + 0.587G + 0.114B)
  với trung bình ba kênh. `INTER_AREA` là lựa chọn thông dụng khi thu nhỏ ảnh, ít răng cưa.
- **Alternatives considered**: trung bình ba kênh (sai test); `INTER_LINEAR` (cũng qua test, nhưng răng cưa
  hơn khi thu nhỏ 240→84). Nếu test kiểm giá trị cụ thể theo một kiểu nội suy, theo test.

## R3. Kiểm tra số trọng số trong ScalarizeReward

- **Decision**: `n = env.unwrapped.reward_space.shape[0]` nếu có thuộc tính `reward_space`, ngược lại 5;
  ném `ValueError` khi `len(weights) != n`. `step` trả `float(np.dot(w, r_vec))`, gán `info["vector_reward"] = r_vec`.
- **Rationale**: đúng docstring; lỗi được bắt ngay khi tạo môi trường thay vì lúc huấn luyện.
- **Alternatives considered**: tự cắt hoặc đệm trọng số (che lỗi cấu hình).

## R4. Kiến trúc mạng: Nature-CNN

- **Decision**: `x = obs.float() / 255` → Conv(C→32, 8, s4) → ReLU → Conv(32→64, 4, s2) → ReLU →
  Conv(64→64, 3, s1) → ReLU → Flatten (64·7·7 = 3136) → Linear(3136→512) → ReLU; đầu
  `self.policy = Linear(512→n_actions)`, `self.value = Linear(512→1)`; `value.squeeze(-1)`.
- **Rationale**: kiến trúc chuẩn cho Atari/NES 84×84, đủ nhỏ để chạy CPU, đúng gợi ý trong
  `docs/HUONG_DAN.md` mục 3.2. Thân dùng chung giảm tham số và để critic giúp học đặc trưng.
- **Alternatives considered**: IMPALA-CNN (mạnh hơn nhưng chậm hơn trên CPU; để dành cho feature 002
  nếu 1-1 khó); thân tách riêng actor/critic (gấp đôi chi phí).

## R5. Khởi tạo trọng số

- **Decision**: dùng hàm `_init` có sẵn (trực giao, bias 0): gain √2 cho mọi lớp thân, 0.01 cho
  `policy`, 1.0 cho `value`.
- **Rationale**: gain 0.01 làm logits gần 0 nên phân phối ban đầu gần đều
  (`test_initial_policy_is_close_to_uniform` yêu cầu lệch < 0.05). √2 hợp với ReLU.
- **Alternatives considered**: khởi tạo mặc định của PyTorch (logits ban đầu lớn, chính sách thiên lệch, có
  thể trượt test gần đều).

## R6. GAE: terminated khác truncated

- **Decision**: duyệt ngược `t = T−1 … 0`, vector hóa trên N. Ở `t = T−1`: những cột chưa terminated/truncated
  coi như truncated với `final_values = last_value` (làm trên bản sao, không sửa tensor đầu vào).
  `V_next = final_values_t` nếu truncated, ngược lại `values_{t+1}`;
  `δ_t = r_t + γ(1−term_t)V_next − v_t`; `A_t = δ_t + γλ(1−term_t)(1−trunc_t)A_{t+1}`; `returns = A + values`.
- **Rationale**: lượt bị cắt chưa phải trạng thái cuối nên phải bootstrap; lượt kết thúc thật thì tương lai = 0.
  Khi bước vừa kết thúc vừa bị cắt, `train.py` đã đặt `trunc = trunc & ~term`, và hệ số `(1−term)` cũng ưu
  tiên kết thúc thật. Tám test GAE kiểm từng trường hợp này.
- **Alternatives considered**: gộp `done = term | trunc` và đặt tương lai = 0 (sai với truncated, làm critic
  đánh giá thấp trạng thái ở giới hạn thời gian); sửa trực tiếp `truncated` đầu vào (tác dụng phụ lên bộ đệm
  của train.py).

## R7. Mất mát chính sách, giá trị và approx_kl

- **Decision**:
  - `ratio = exp(new_logp − old_logp)`; `policy_loss = −mean(min(ratio·A, clamp(ratio, 1−ε, 1+ε)·A))`.
  - `value_loss = mean((V − R)²)`; khi `cfg.clip_vloss` thì bản cắt với `clip = cfg.clip_coef`.
  - `approx_kl = mean((ratio − 1) − log_ratio)` (ước lượng k3 của Schulman), `clipfrac = mean(|ratio − 1| > ε)`,
    tính trong `torch.no_grad()` và trả `float`.
- **Rationale**: đúng docstring và yêu cầu nhóm. k3 không chệch và luôn ≥ 0, ổn định hơn `−mean(log_ratio)`.
  Không có hệ số 1/2 vì test so khớp số tính tay (`value_loss = 2.04`).
- **Alternatives considered**: k1 `mean(−log_ratio)` (có thể âm, nhiễu); Huber loss cho critic (lệch test).

## R8. Chuẩn hóa lợi thế theo mini-batch

- **Decision**: trong `ppo_loss`, nếu `cfg.norm_adv`: `A = (A − A.mean()) / (A.std(unbiased=False) + 1e-8)`
  trên đúng mini-batch đang xét; `returns` giữ nguyên (tính từ lợi thế thô).
- **Rationale**: docstring và `test_total_loss_normalised_advantages` dùng độ lệch chuẩn tổng thể;
  `1e-8` tránh chia 0 khi lợi thế gần bằng nhau. Mục tiêu critic không được dùng lợi thế đã chuẩn hóa.
- **Alternatives considered**: chuẩn hóa trên toàn đoạn thu (lệch docstring); std không chệch (lệch số test).

## R9. Vòng cập nhật

- **Decision**: `B = len(batch["obs"])`, `mb = B // cfg.num_minibatches`. Mỗi epoch: `torch.randperm(B)` trên
  thiết bị của dữ liệu, cắt thành `num_minibatches` mảnh; mỗi mảnh: `model(obs)` → `Categorical(logits)` →
  `new_logp`, `entropy` → `ppo_loss` → `zero_grad` → `backward` → `clip_grad_norm_(model.parameters(), cfg.max_grad_norm)`
  → `step`. Cộng dồn stats; sau mỗi epoch, nếu `cfg.target_kl is not None` và KL trung bình của epoch đó
  `> target_kl` thì dừng. Trả trung bình stats trên mọi mini-batch đã chạy, thêm `minibatch_updates`.
- **Rationale**: đúng docstring; test yêu cầu `minibatch_updates == 16` với 4 epoch × 4 mini-batch, và
  `< 40` khi dừng sớm. Ngưỡng cắt gradient lấy từ `cfg.max_grad_norm` (mặc định 0.5 trong `configs/default.yaml`),
  không viết cứng, để đổi được khi thí nghiệm.
- **Alternatives considered**: kiểm tra KL sau từng mini-batch (dừng giữa epoch, lệch docstring);
  viết cứng 0.5 (khó thí nghiệm).

## R10. Truy cập cấu hình

- **Decision**: luôn đọc `cfg.<khóa>` bằng thuộc tính, không dùng `cfg["khóa"]`.
- **Rationale**: `train.py` truyền `cfg.algo` (OmegaConf DictConfig), test truyền `SimpleNamespace`; cả hai hỗ trợ
  truy cập thuộc tính, chỉ OmegaConf hỗ trợ `[]`.
- **Alternatives considered**: `getattr(cfg, k, mặc_định)` cho khóa tùy chọn: chỉ cần nếu sau này thêm khóa mới
  vào cấu hình mà test không có.

## Lỗi đã gặp (B)

Phần `model.py` (ActorCritic) không gặp lỗi đáng kể: `pytest -q tests/test_model.py` → 5 passed. Các lỗi dưới đây
gặp khi ghép và chạy pipeline trên Windows.

### 1. `train.py` không tạo được môi trường song song trên Windows

- **Hiện tượng**: `ValueError: cannot find context for 'forkserver'` khi `train.py` tạo `AsyncVectorEnv`; hai bài
  trong `tests/test_pipeline.py` fail vì lỗi này, không phải vì code của nhóm.
- **Nguyên nhân**: mã khởi đầu viết cứng `context="forkserver"`. Windows chỉ có cách khởi tạo tiến trình `spawn`
  (`multiprocessing.get_all_start_methods()` trả về `['spawn']`); Linux/macOS mới có `forkserver`.
- **Cách sửa** (PR #2, chỉ sửa `_make_vec_env` trong `mario_ppo/train.py`): dùng `forkserver` nếu hệ điều hành có,
  ngược lại dùng `spawn`. Trên Linux (máy chấm) hành vi giữ nguyên như bản gốc; `evaluate.py` không dùng hàm này.
- **Kiểm chứng**: sau khi sửa, hai bài pipeline chuyển sang fail ở `compute_gae` (chưa cài lúc đó) thay vì lỗi
  `forkserver`; khi PPO của C merge, `pytest -q` → 35 passed trên Windows.

### 2. Lệnh `pytest` báo `uv trampoline failed to canonicalize script path`

- **Hiện tượng**: sau khi kích hoạt `.venv`, gõ `pytest -q` báo lỗi trên ngay, trong khi `python` vẫn chạy bình thường.
- **Nguyên nhân**: `.venv` được tạo khi repo còn ở `E:\projects\RL_super_mario`, sau đó repo được chuyển sang
  `E:\BTL_RL\RL_super_mario`. Các tệp `.exe` trong `.venv\Scripts\` (như `pytest.exe`) do uv tạo ra ghi cứng đường
  dẫn tuyệt đối tới `python.exe` cũ, nên không chạy được ở chỗ mới.
- **Cách sửa**: gọi qua `python -m pytest -q`, `python -m mario_ppo.train ...` (`python.exe` không bị ảnh hưởng);
  hoặc chạy `uv sync --reinstall` để uv tạo lại các tệp `.exe` theo đường dẫn mới.
- **Bài học**: tạo `.venv` sau khi đã đặt repo ở chỗ cố định; nếu chuyển repo thì tạo lại `.venv`.

### 3. Nhầm cỡ phần thưởng khi thiết kế mẹo chạm cờ (feature 002)

- **Hiện tượng**: bản nháp spec 002 đặt thưởng chạm cờ 15 với lý do "cùng cỡ phạt chết".
- **Nguyên nhân**: `mo-supermario-v0` đã co giãn phần thưởng theo hệ số 5/150, nên phạt chết thực tế chỉ khoảng
  −25·5/150 ≈ −0,83 (nhân trọng số 2 thành ≈ −1,67), và cả màn 1-1 cho khoảng 105 điểm thành phần x. Thưởng 15 sẽ
  lớn bất thường so với phạt chết.
- **Cách sửa**: đặt thưởng chạm cờ 5 (khoảng 5% tổng thưởng x của cả màn) trước khi A cài wrapper.
- **Bài học**: đọc thang đo thật của phần thưởng trong môi trường trước khi chọn hệ số định hình thưởng.

## Lỗi đã gặp (C)

Phần `mario_ppo/ppo.py` (GAE, các mất mát PPO, `ppo_update`) qua đủ 18/18 bài kiểm tra (`test_gae.py` 8, `test_ppo.py` 10)
mà không gặp lỗi thuật toán lớn, chỉ cần lưu ý sao chép `truncated` và `final_values` trong `compute_gae` để không sửa tensor
đầu vào tại chỗ ở bước cuối t = T - 1, và dùng `std(unbiased=False)` khi chuẩn hóa lợi thế trên mini-batch. Các lỗi thực tế
gặp nhiều hơn ở bước vẽ đồ thị, môi trường GPU và huấn luyện màn 4-2.

### 1. Lỗi tách nhãn chứa dấu `=` trong `mario_ppo/plot.py` (feature 004)

- **Hiện tượng**: chạy lệnh `python -m mario_ppo.plot curves --group "gamma=0.9=runs/.../progress.csv,..."` báo
  `Không tìm thấy tệp tiến trình: '0.9=runs\...'`.
- **Nguyên nhân**: hàm `_parse_label_value` dùng `spec.split("=", 1)` nên tách tại dấu `=` đầu tiên bên trong nhãn
  (`gamma=0.9`) thay vì dấu `=` ngăn cách giữa nhãn và đường dẫn.
- **Cách sửa**: đổi sang `spec.rsplit("=", 1)` và bổ sung test hồi quy dùng nhãn có dấu `=` trong `tests/test_plot.py`.

### 2. Biểu đồ histogram `x_pos` bị chồng cột khi nhiều lần chạy đều chạm cờ (feature 004)

- **Hiện tượng**: khi vẽ chồng 4 lần chạy E01–E04 trên cùng một trục, 79/80 lượt đều chạm cờ ở x = 3161 nên 4 cột đè lên
  nhau thành một khối duy nhất, không phân biệt được từng cấu hình.
- **Cách sửa**: đổi `plot_x_hist` sang dạng các hàng con tách biệt chung trục hoành (small multiples), ghi trực tiếp số lượt
  trên đỉnh mỗi cột, và thêm tùy chọn `--metric steps` để vẽ phân bố số bước hoàn thành mỗi lượt.

### 3. `uv sync` mặc định cài PyTorch bản CPU trên máy có GPU

- **Hiện tượng**: máy C có RTX 3050 6 GB nhưng `torch.cuda.is_available()` trả về `False`; chạy R01 trên CPU đạt khoảng 377
  bước/giây.
- **Nguyên nhân**: `uv.lock` lấy `torch` từ PyPI, trên Windows mặc định là bản CPU (phù hợp với máy B không có GPU).
- **Cách sửa**: cài đè cục bộ `torch==2.11.0+cu128` vào `.venv` máy C bằng `uv pip install --no-deps --force-reinstall` (giữ
  `numpy<2`, không sửa `pyproject.toml`/`uv.lock` để không ảnh hưởng máy khác), tốc độ tăng lên khoảng 550–650 bước/giây cho
  feature 003, 004 và 006.

### 4. Reward hacking (cày điểm) trên màn 4-2 với trọng số mặc định (feature 006)

- **Hiện tượng**: R06 (trọng số mặc định `[1, 1, 2, 0.05, 0.05]`) kẹt suốt 4 triệu bước tại ống xanh x = 1234
  (`flag_rate` = 0.00), nhưng `ep_return` tăng từ 106 (mốc 500k) lên 144–165 (các mốc từ 1.5M, cao nhất 173) và độ dài lượt ở
  các mốc đó phình lên khoảng 1.200–1.400 bước.
- **Nguyên nhân**: tách riêng 5 thành phần thưởng của một lượt trên checkpoint 4M cho thấy tác tử đứng cày điểm (score =
  77.900, riêng thành phần enemy = +126.50, tổng `ep_return` = +157.20), cao hơn hẳn lợi tức của việc đi về đích (khoảng 100).
  Đo lại trung bình 20 lượt cũng ra kết luận này (174.8 so với 106.0, xem
  [eval-results 006 mục 2a](../006-extra-level-4-2/eval-results.md)).
- **Cách sửa**: chạy lần mới R07 chỉ đổi trọng số thưởng xu và quái về 0 (`env.weights=[1, 1, 2, 0, 0]`, không thêm wrapper
  mẹo) → đã qua ống ở mốc 500k (`x_pos` = 2352) và đạt `flag_rate` = 1.00 (20/20) ở 4.5M bước.

## Lỗi đã gặp (A)

Phần `mario_ppo/wrappers.py` (`FrameSkip`, `GrayResize`, `ScalarizeReward`, `NoProgressTruncation`, `FlagBonus`) qua đủ 14/14 bài kiểm tra (`test_wrappers.py` 7, `test_tricks.py` 7). Các lỗi thực tế gặp chủ yếu ở cấu hình môi trường Windows và kiểm thử CLI:

### 1. Ràng buộc `numpy<2` cho `nes-py 8.2.1` (feature 001)

- **Hiện tượng**: khi thử cài mới trên môi trường có NumPy ≥ 2, `nes-py 8.2.1` bị tràn số nguyên khi khởi tạo/bước trong trình giả lập NES.
- **Cách sửa**: giữ chặt `numpy<2` (`1.26.4`) trong `pyproject.toml` và `uv.lock`, không nâng cấp NumPy khi cài thêm thư viện cho các feature sau.

### 2. Lỗi bảng mã `cp1252` (`charmap`) khi chạy `pytest` trên PowerShell (feature 004, 005)

- **Hiện tượng**: chạy `.venv\Scripts\python.exe -m pytest -q` trên PowerShell Windows làm `tests/test_plot.py::test_cli_curves_and_hist` báo `UnicodeEncodeError: 'charmap' codec can't encode character '\u0110'` vì tiến trình con của `mario_ppo.plot` in tiếng Việt có dấu ra `stdout`.
- **Nguyên nhân**: mặc định trên Windows, `subprocess.run(..., text=True)` kế thừa bảng mã `cp1252` thay vì UTF-8.
- **Cách sửa**: đặt `$env:PYTHONUTF8 = "1"` trước khi chạy `pytest`, đồng thời trong `mario_ppo/package.py` (`verify`) chủ động truyền `PYTHONUTF8="1"` vào biến môi trường của các tiến trình con (`pytest`, `evaluate`).

### 3. Lỗi `lstrip("./")` làm sót `.specify/feature.json` khi kiểm tra gói nộp (feature 005)

- **Hiện tượng**: khi chạy `tests/test_package.py::test_verify_detects_modified_evaluate_and_forbidden_files`, hàm `_is_forbidden` bỏ sót tệp cấm `.specify/feature.json` bên trong tệp zip.
- **Nguyên nhân**: `rel_path.lstrip("./")` xóa toàn bộ các ký tự `.` và `/` ở đầu chuỗi, biến `.specify/feature.json` thành `specify/feature.json` nên không khớp tập `FORBIDDEN_EXACT`.
- **Cách sửa**: đổi sang `rel_path.replace("\\", "/").removeprefix("./").lstrip("/")` → toàn bộ 6/6 test trong `tests/test_package.py` (tổng 65/65 test toàn dự án) đều qua.
