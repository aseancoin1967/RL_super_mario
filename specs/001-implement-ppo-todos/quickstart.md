# Quickstart: kiểm chứng feature 001

Chạy trong PowerShell, tại thư mục gốc repo (đường dẫn chỉ ký tự ASCII).

## 0. Chuẩn bị

```powershell
uv sync
.venv\Scripts\activate
git pull origin main
pytest -q          # trước khi cài: 34 failed, 1 passed (NotImplementedError) là đúng
```

## 1. Mỗi người kiểm phần mình (làm song song)

| Người | Lệnh | Kỳ vọng |
|---|---|---|
| A | `pytest -q tests/test_wrappers.py` | 7 passed |
| B | `pytest -q tests/test_model.py` | 5 passed |
| C | `pytest -q tests/test_gae.py` | 8 passed |
| C | `pytest -q tests/test_ppo.py` | 10 passed |

Lọc một bài khi gỡ lỗi: `pytest -q -k frameskip`, `pytest -q -k truncated`.

## 2. Ghép và kiểm đầu-cuối (B, sau khi merge cả ba phần)

```powershell
pytest -q tests/test_pipeline.py     # 5 passed, mất vài chục giây
pytest -q                            # 35 passed -> chụp màn hình cho báo cáo
```

## 3. Kiểm tra không vi phạm quy định

```powershell
git diff 8840995 -- mario_ppo/evaluate.py tests/     # MUST rỗng
git diff 8840995 -- mario_ppo/env.py                 # MUST rỗng trong feature này
```

(`8840995` là commit chuyển sang kho mã khởi đầu của giảng viên.)

## 4. Chạy thử ngắn trên từng máy

```powershell
python -m mario_ppo.train algo.total_steps=200000 run_dir=runs/thu/smoke-<tên-máy>
```

Kỳ vọng:
- chạy hết không lỗi; có `runs/thu/smoke-<tên-máy>/progress.csv` và ít nhất một checkpoint;
- cột `sps` trong `progress.csv` cho tốc độ bước/giây; `approx_kl` thường < 0.03, `entropy` giảm chậm.

Ghi vào bảng ở `docs/PLAN.md` mục 5: máy, CPU, số lõi, GPU, bước/giây. Máy chậm thì thử thêm
`algo.num_envs=8`.

## 5. Kiểm script đánh giá chạy được trên checkpoint vừa sinh

```powershell
python -m mario_ppo.evaluate --ckpt runs/thu/smoke-<tên-máy>/checkpoints/<step>.pt --level 1-1 --episodes 2 --seed 2026 --out smoke.json
```

Kỳ vọng: in ra và ghi `flag_rate` (sau 200k bước thường bằng 0, như vậy là bình thường).

## Hoàn thành khi

- [ ] 35/35 test qua (SC-001)
- [ ] diff ở bước 3 rỗng (SC-004)
- [ ] mỗi máy chạy xong 200k bước và đã ghi bước/giây (SC-003)
