# Contracts: Feature 003 — `init_from` & Quy ước chạy màn thưởng

**Feature**: `003-train-bonus-level` | **Date**: 2026-11-27

## 1. Hợp đồng tùy chọn `init_from` trong `mario_ppo/train.py` & `configs/default.yaml`

### Cấu hình
Thêm vào `configs/default.yaml`:
```yaml
init_from: null         # checkpoint .pt để khởi tạo trọng số (bước = 0, optimizer mới)
```

### Quy tắc xác thực (Validation)
1. **Xung đột `resume` và `init_from`**:
   - Nếu `bool(cfg.resume) and bool(cfg.init_from)` là `True` → ném `ValueError` trước khi khởi tạo môi trường.
2. **Tải trọng số**:
   - Đọc `ck = torch.load(cfg.init_from, map_location=device, weights_only=False)`.
   - Kiểm tra `"model"` có trong `ck`; gọi `model.load_state_dict(ck["model"], strict=True)`.
   - Nếu thiếu key, thừa key, hoặc lệch shape (khác kiến trúc hoặc `n_actions`) → ném `ValueError` với thông báo nêu rõ `cfg.init_from` và chi tiết lỗi `state_dict`.
3. **Trạng thái huấn luyện sau khi nạp**:
   - `global_step == 0`
   - `opt` là `Adam` mới khởi tạo, không nạp `ck["optimizer"]`
   - `lr` ở bước đầu tiên = `cfg.algo.lr`
   - `run / "config.yaml"` lưu nguyên giá trị `init_from`.

## 2. Quy ước lệnh chạy

### Chạy thử 1M bước (3 máy song song)
```bash
python -m mario_ppo.train \
  level=<2-1|3-1|6-1> \
  init_from=runs/1-1/baseline-s1/checkpoints/step_005001216.pt \
  run_dir=runs/<level>/transfer-s1 \
  algo.total_steps=10000000 \
  seed=1 \
  torch_threads=4
```
- Dừng bằng `Ctrl+C` ngay sau khi checkpoint mốc `1M` (`step_001003520.pt`) và dòng `[eval]` tương ứng hoàn tất.

### Chạy tiếp màn thắng lên tối đa 10M (máy C)
```bash
python -m mario_ppo.train \
  resume=runs/<winning-level>/transfer-s1/checkpoints/step_001003520.pt \
  run_dir=runs/<winning-level>/transfer-s1 \
  torch_threads=4
```
*(Nếu chạy trên máy khác máy chạy thử: chép nguyên thư mục `runs/<winning-level>/transfer-s1/` sang máy C trước khi `resume`.)*

### Đánh giá chính thức (FR-013, FR-015)
```bash
python -m mario_ppo.evaluate \
  --ckpt <ckpt> \
  --level <winning-level> \
  --episodes 20 \
  --seed 2026 \
  --out ket-qua-<winning-level>.json \
  --video <winning-level>.mp4
```

## 3. Ràng buộc bất biến
- Không sửa `mario_ppo/evaluate.py` và nhánh `if eval_mode:` trong `mario_ppo/env.py`.
- Không sửa các test có sẵn trong `tests/`.
