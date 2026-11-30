# Contract: khởi tạo từ checkpoint và quy ước lần chạy (feature 003)

## 1. Khóa cấu hình `init_from`

| Khóa | Kiểu | Mặc định | Ý nghĩa |
|---|---|---|---|
| `init_from` | đường dẫn `.pt` hoặc không có | không có (không cần thêm vào `configs/default.yaml`) | Khởi tạo trọng số mạng từ checkpoint này; số bước, bộ tối ưu, lịch tốc độ học bắt đầu lại |

Đặt bằng dòng lệnh: `init_from=runs/1-1/baseline-s1/checkpoints/step_005001216.pt`. Đọc trong code bằng
`cfg.get("init_from")` vì `default.yaml` không có khóa này.

## 2. Hai hàm mới trong `mario_ppo/train.py`

```text
check_start_options(cfg) -> None
    Nếu cả cfg.get("init_from") và cfg.resume đều có giá trị:
        raise ValueError, thông báo nêu rõ "init_from và resume không dùng cùng nhau"
    Ngược lại: không làm gì.

load_init_weights(model, path, cfg_dict, device) -> None
    ck = torch.load(path, map_location=device, weights_only=False)
    So ck["config"] với cfg_dict ở 3 chỗ: env.actions, env.frame_stack, model (dict, thiếu = {}).
        Khác ở chỗ nào: raise ValueError, thông báo nêu chỗ khác và hai giá trị.
    model.load_state_dict(ck["model"]); lỗi khớp tham số -> raise ValueError kèm thông báo gốc.
    KHÔNG đụng optimizer, KHÔNG trả global_step.
    In một dòng: "init from <path> (step <ck['global_step']> of level <ck['config']['level']>)".
```

Trong `train(cfg)`: gọi `check_start_options(cfg)` ở đầu hàm (trước khi tạo thư mục lần chạy); sau khi tạo `model`
và `opt`, nếu `cfg.get("init_from")` thì gọi `load_init_weights(...)`; nhánh `resume` giữ nguyên. Không đổi gì khác.

## 3. Test: `tests/test_transfer.py` (tệp mới, viết trước khi cài)

Dùng `ActorCritic` thật (nhỏ, nhanh trên CPU) và checkpoint giả lưu vào `tmp_path` theo đúng khóa của `checkpoint()`
trong `train.py` (`model`, `optimizer`, `global_step`, `config`). Không tạo môi trường Mario.

| # | Test | Mong đợi |
|---|---|---|
| 1 | Nạp checkpoint cùng cấu hình | mọi tham số của mạng mới bằng checkpoint |
| 2 | Bộ tối ưu không bị đụng | trạng thái Adam của `opt` mới vẫn rỗng sau khi nạp |
| 3 | `env.actions` khác (`simple` → `right_only`) | `ValueError`, thông báo có `actions` |
| 4 | `env.frame_stack` khác | `ValueError`, thông báo có `frame_stack` |
| 5 | `init_from` và `resume` cùng có | `check_start_options` ném `ValueError` |
| 6 | Chỉ một trong hai, hoặc không có cả hai | `check_start_options` không ném lỗi |

Chạy `pytest -q tests/test_transfer.py` trước khi cài thấy đỏ; sau khi cài `pytest -q` → số test trước + 6 passed (dự kiến 53 + 6 = 59: 42 của feature 001, 002; 11 của `tests/test_plot.py` feature 004; 6 mới).

## 4. Quy ước lần chạy

| Mã | Màn | Vai trò | `run_dir` | Khởi tạo | Máy gợi ý |
|---|---|---|---|---|---|
| R03 | 2-1 | chạy thử (thắng thì thành lần chạy chính) | `runs/2-1/transfer-s1` | `init_from` = R01 5M | C |
| R04 | 3-1 | chạy thử | `runs/3-1/transfer-s1` | `init_from` = R01 5M | A |
| R05 | 6-1 | chạy thử | `runs/6-1/transfer-s1` | `init_from` = R01 5M | B |
| R06 | màn thắng | dự phòng (chỉ khi kẹt ở 4M) | `runs/<màn>/transfer-tricks-s1` | `init_from` = R01 5M, `--config configs/1-1-tricks.yaml` | C |

Mọi lần chạy: seed 1, `torch_threads=4`, `algo.total_steps=10000000`, cấu hình mặc định ngoài `level`. Chạy tiếp
(resume) giữ nguyên mã và `run_dir`.

## 5. Tệp kết quả

- Đánh giá chính thức: `runs/<màn>/<lần chạy>/eval/step_*.json`.
- Checkpoint nộp: `ket-qua-<màn>.json`, `<màn>.mp4` ở thư mục gốc repo (không commit, chép lên Drive).
- Bảng: `specs/003-train-bonus-level/eval-results.md` (so sánh 3 màn chạy thử, bảng checkpoint, thiết lập huấn luyện).
