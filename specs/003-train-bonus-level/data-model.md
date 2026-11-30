# Data Model: feature 003

## Màn ứng viên

| Trường | Kiểu | Nguồn |
|---|---|---|
| màn | `2-1`, `3-1`, `6-1` (thay thế: `1-2`) | spec FR-005 |
| độ dài màn | số nguyên (pixel, vị trí x khi chạm cờ) | đo theo [research R3](research.md) |
| mã lần chạy thử | R03, R04, R05 | [contract](contracts/transfer-and-runs.md) mục 4 |
| máy | B, A hoặc C | như trên |
| x ở 1M | số thực | `x_pos` dòng đầu tiên có `global_step ≥ 1000000` trong `progress.csv` |
| tỉ lệ x / độ dài | số thực 0–1 | tính |
| flag_rate ở 1M | số thực | cùng dòng |

Bảng điền vào `eval-results.md`:

| Màn | Độ dài | Máy | x ở 1M | Tỉ lệ | flag_rate ở 1M | Chọn |
|---|---|---|---|---|---|---|
| 1-1 (kiểm cách đo) | ≈ 3161 | | | | | |
| 2-1 | | | | | | |
| 3-1 | | | | | | |
| 6-1 | | | | | | |

**Quy tắc**: tỉ lệ cao nhất thắng; chênh < 0.02 thì `flag_rate` cao hơn; vẫn sát thì đánh giá 20 lượt checkpoint 1M.

## Lần chạy

Như feature 002, thêm trường **khởi tạo** (`init_from` hoặc "chạy tiếp từ <checkpoint>").

Trạng thái:

```text
chạy thử (0 → 1M) ──thắng──► chạy chính (1M → 10M) ──xong──► đánh giá
        │                          │
        └─thua─► dừng, giữ hồ sơ   └─kẹt ở 4M (R7)─► dừng; R06 dự phòng (0 → 10M) ──► đánh giá
```

**Ràng buộc**: chuỗi checkpoint dẫn tới checkpoint nộp ≤ 10.002.432 bước (2442 lần cập nhật × 4096) (lần cập nhật cuối có thể vượt 10M chưa tới
4096 bước, như R01 ở 5.001.216). Không tính 5M của 1-1.

## Checkpoint

Như feature 002 (`model`, `optimizer`, `global_step`, `config`). `config` của checkpoint chạy thử có `init_from`;
checkpoint sau khi chạy tiếp thì không (nguồn khởi tạo ghi trong `config-0-1M.yaml`).

## Kết quả đánh giá chính thức

Như feature 002, thêm `level` = màn thưởng (tệp JSON đã có trường `level`).

## Bảng theo dõi

Dùng bảng `docs/PLAN.md` mục 5; cột "Thay đổi so với default" ghi `init_from R01 5M` (và mẹo nếu là R06).
