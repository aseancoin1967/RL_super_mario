# Thiết kế thí nghiệm so sánh: Hệ số chiết khấu γ (0.9 so với 0.99)

**Feature**: `004-gamma-experiment` | **Người thực hiện**: C | **Ngày chốt trước khi chạy**: 2026-11-28

> Tài liệu này được viết và commit **trước** thời điểm bắt đầu của mọi lần chạy thí nghiệm E01–E04 (tuân thủ
> đề bài Mục 6.4 và Constitution VI).

---

## 1. Câu hỏi nghiên cứu

Trên màn Super Mario Bros `1-1` với phần thưởng dày theo tiến độ `x_pos` (`[1, 1, 2, 0.05, 0.05]`, `frame_skip = 4`),
việc tăng hệ số chiết khấu từ mặc định **`γ = 0.9`** lên **`γ = 0.99`** ảnh hưởng thế nào đến:
1. Tốc độ học (số bước để đạt `flag_rate` 0.5 và 0.9 trên 100 lượt gần nhất),
2. Tỉ lệ chạm cờ và vị trí `x` trung bình khi đánh giá chính thức ở mốc 3 triệu bước, và
3. Độ ổn định giữa các seed (`seed = 1, 2`)?

---

## 2. Giả thuyết (viết trước khi chạy)

### Dự đoán chính
- **`γ = 0.9` sẽ học nhanh hơn và ổn định hơn `γ = 0.99` trong ngân sách 3 triệu bước trên màn `1-1`.**
  Cụ thể:
  1. **Tốc độ học**: `γ = 0.9` đạt mốc `flag_rate ≥ 0.5` và `≥ 0.9` (100 lượt gần nhất) sớm hơn `γ = 0.99`.
  2. **Đánh giá cuối (3M bước, 20 lượt)**: `γ = 0.9` có `flag_rate` trung bình cao hơn hoặc bằng `γ = 0.99`,
     và dao động giữa 2 seed nhỏ hơn.

### Lý do (cơ sở RL)
- **Chân trời hiệu dụng**: với `frame_skip = 4`, mỗi bước tác tử tương ứng 4 khung hình (~1/15 giây).
  - Ở `γ = 0.9`, chân trời chiết khấu hiệu dụng $1/(1 - \gamma) = 10$ bước tác tử (≈ 0.67 giây), khớp với tầm nhìn
    cần thiết để nhảy qua một ống cống, một hố hoặc một địch ngay trước mặt. Phần thưởng chính trên màn 1-1 là
    `Δx_pos` dày ở từng bước và phạt chết tức thời, nên tác tử không cần chiết khấu xa mới nhận được tín hiệu.
  - Ở `γ = 0.99`, chân trời chiết khấu kéo dài tới $1/(1 - \gamma) = 100$ bước tác tử (≈ 6.7 giây — hơn 1/3 toàn
    màn `1-1`, vốn chỉ dài ~270 bước tác tử). Với `gae_lambda = 0.95`, tích $\gamma \lambda$ tăng từ $0.855$ lên
    $0.9405$, làm tổng lợi tức chiết khấu có độ lớn và **phương sai ước lượng hàm giá trị (`value_loss`) cao hơn**,
    tín hiệu gán công (credit assignment) bị loãng trên nhiều hành động trước đó → mạng critic hội tụ chậm hơn và
    chính sách dễ nhiễu hơn trong giai đoạn đầu.
- **Khả năng bác bỏ (khi nào `γ = 0.99` thắng)**: nếu ở các đoạn cần chuỗi nhảy liên tiếp dài (như cụm bậc thang
  cuối màn), tầm nhìn xa giúp tránh đi vào bẫy sớm, `γ = 0.99` có thể học chậm lúc đầu nhưng đuổi kịp hoặc vượt
  `γ = 0.9` ở cuối 3M bước (hoặc đạt số bước hoàn thành màn ngắn hơn).

---

## 3. Thiết kế thí nghiệm một yếu tố

### Yếu tố thay đổi duy nhất
- **`algo.gamma`**: `0.9` (cấu hình đối chứng / mặc định) so với `0.99` (cấu hình thử nghiệm).

### Các yếu tố giữ nguyên tuyệt đối (khớp `configs/default.yaml`)

| Nhóm | Tham số giữ nguyên |
|---|---|
| Màn & môi trường | `level: "1-1"`, `actions: simple` (7 hành động), `frame_skip: 4`, `frame_stack: 4`, `size: 84`, `weights: [1.0, 1.0, 2.0, 0.05, 0.05]`, `noop_max: 30`, `normalize_reward: true` |
| Mẹo huấn luyện | **Tắt hoàn toàn** (không dùng `NoProgressTruncation`, không dùng `FlagBonus`) |
| Khởi tạo | **Từ đầu** (trọng số ngẫu nhiên, không chuyển giao) |
| Mạng | `ActorCritic` (Nature-CNN, mặc định `model: {}`) |
| Thuật toán PPO | `num_envs: 16`, `num_steps: 256` (4096 mẫu/lần cập nhật), `num_minibatches: 8`, `update_epochs: 4`, `lr: 2.5e-4`, `anneal_lr: true`, `adam_eps: 1e-5`, `gae_lambda: 0.95`, `clip_coef: 0.2`, `clip_vloss: false`, `norm_adv: true`, `ent_coef: 0.01`, `vf_coef: 0.25`, `max_grad_norm: 0.5`, `target_kl: null` |
| Ngân sách & checkpoint | `algo.total_steps: 3_000_000`, `checkpoint_every: 500_000`, `eval_episodes: 5`, `eval_max_steps: 3000` |
| Seed | `seed = 1` và `seed = 2` cho mỗi cấu hình (tổng 4 lần chạy: E01–E04) |

> **Lưu ý**: Không dùng lại lần chạy R01 của feature 002 làm E01 vì R01 có `total_steps = 5_000_000`, dẫn đến lịch
> giảm tuyến tính `lr` khác với lần chạy 3M bước.

### Danh sách 4 lần chạy

| Mã | Cấu hình | `algo.gamma` | `seed` | Thư mục `run_dir` |
|---|---|---|---|---|
| E01 | `gamma=0.9` | `0.9` | `1` | `runs/1-1/exp-gamma09-s1` |
| E02 | `gamma=0.9` | `0.9` | `2` | `runs/1-1/exp-gamma09-s2` |
| E03 | `gamma=0.99` | `0.99` | `1` | `runs/1-1/exp-gamma099-s1` |
| E04 | `gamma=0.99` | `0.99` | `2` | `runs/1-1/exp-gamma099-s2` |

---

## 4. Thước đo và quy tắc kết luận

### Thước đo
1. **Kết quả cuối (chính thức)**: `flag_rate` và `mean_x_pos` của checkpoint cuối (3M bước) theo đúng lệnh đề bài
   (`python -m mario_ppo.evaluate --ckpt <ckpt> --level 1-1 --episodes 20 --seed 2026`).
2. **Tốc độ học**: `global_step` đầu tiên trong `progress.csv` mà `flag_rate` (100 lượt gần nhất) đạt `≥ 0.5` và
   `≥ 0.9` (dùng `first_step_at_threshold` trong `mario_ppo/plot.py`).
3. **Đường cong học (gộp 2 seed: mean + min–max)**: `ep_return`, `x_pos`, `flag_rate`, `entropy`, `approx_kl`,
   `clipfrac` (và quan sát thêm `value_loss` nếu cần giải thích).

### Quy tắc kết luận (tránh kết luận quá số liệu với n = 2 seed)
- **Ủng hộ giả thuyết**:
  - `γ = 0.9` có `flag_rate` 20 lượt trung bình cao hơn rõ rệt so với `γ = 0.99` (khoảng `[min, max]` của 2 cấu hình
    không chồng lấn), **hoặc**
  - Cả hai cùng đạt `flag_rate` tương đương ở mốc 3M (vd. đều gần 1.00) nhưng **cả 2 seed** của `γ = 0.9` đều đạt
    mốc `flag_rate ≥ 0.5` và `≥ 0.9` sớm hơn cả 2 seed của `γ = 0.99`.
- **Bác bỏ giả thuyết**: điều ngược lại xảy ra (`γ = 0.99` vượt trội rõ rệt về `flag_rate` cuối hoặc tốc độ học mà
  khoảng `[min, max]` không chồng lấn).
- **Chưa đủ bằng chứng**: khoảng `[min, max]` giữa 2 seed của hai cấu hình chồng lấn nhau trên cả `flag_rate` cuối
  lẫn tốc độ học (tức chênh lệch giữa hai cấu hình nhỏ hơn hoặc tương đương độ dao động giữa 2 seed của cùng cấu
  hình). Trong trường hợp này, báo cáo ghi rõ **chưa đủ bằng chứng** để khẳng định cấu hình nào tốt hơn với 2 seed.
