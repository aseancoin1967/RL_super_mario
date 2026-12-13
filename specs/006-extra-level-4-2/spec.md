# Feature Specification: Điểm thưởng +10, huấn luyện màn ngoài danh sách 4-2

**Feature Branch**: `006-extra-level-4-2` (làm trên nhánh cá nhân, theo quy ước nhóm)

**Created**: 2026-12-05

**Status**: Draft

**Input**: User description: "(feature 006) Điểm thưởng +10: huấn luyện màn ngoài danh sách 4-2, chấm như hạng mục C (flag_rate theo evaluate.py, 20 lượt, seed 2026, điểm = 10·min(1, f/0.8)), ngân sách tối đa 10M bước trên 4-2. Khởi tạo bằng init_from từ checkpoint nộp 6-1 runs/6-1/transfer-s1/checkpoints/step_009003008.pt (R05, không mẹo, đã học 14.004.224 bước tích lũy), cấu hình giống R05, không mẹo, algo.total_steps=10000000 từ đầu, dừng sớm khi đạt ≥0.8. Chạy toàn bộ trên máy C (~580 bước/giây). Bằng chứng chọn màn: chạy thử zero-shot 6-1 9M trên 10 màn ngoài danh sách ngày 05/12 đều flag_rate 0.00; 4-2 x trung bình 653, xa nhất 1234 (kẹt ở ống cao). Nếu kẹt: không tự quyết, B thảo luận với người dùng. Không sửa evaluate.py, eval_mode, configs/default.yaml. Người chính: B; C chạy máy. Hạn: xong huấn luyện trước 9/12. Tham khảo: docs/NHAT_KY_B.md, docs/PLAN.md và các tệp trong specs/."

## Clarifications

### Session 2026-12-05

- Q: Khi nào đánh giá 20 lượt chính thức để kiểm dừng sớm? → A: B: khi tỉ lệ chạm cờ 100 lượt huấn luyện ≥ 0.6
  hoặc ≥ 4/5 lượt đánh giá nhanh chạm cờ. (Điều kiện dừng ban đầu "20 lượt ≥ 0.8" đã bị người dùng thay, xem dòng
  dưới.)
- Người dùng đổi điều kiện dừng (05/12, lúc plan): không dừng ở 0.8; chạy tới 10M rồi chọn checkpoint có tỉ lệ chạm
  cờ chính thức cao nhất; chỉ dừng sớm khi đã có checkpoint đạt ≥ 0.95 theo giao thức của đề, hoặc khi máy C cần
  dùng việc khác.
- Q: Từ mốc nào thì kiểm điều kiện kẹt? → A: B: từ mốc 2M (chạm cờ 100 lượt < 0.05 và x tăng < 5% trong 1M cuối);
  báo không dừng lần chạy.
- Q: Ai chạy đánh giá 20 lượt khi tới ngưỡng kiểm dừng sớm? → A: A: C chạy lệnh đánh giá của đề trên máy C (song
  song với huấn luyện), gửi JSON cho B; B quyết dừng.

### Session 2026-12-13 (ghi lại sau khi huấn luyện xong)

- Đổi cấu hình sau khi kẹt (theo FR-008): R06 chạy đúng FR-002 nhưng kẹt ở x 1234 vì cày điểm. Ngày 06/12 B đưa các hướng xử
  lý, C chọn đặt trọng số thưởng xu, quái từ 0.05 về 0 và chạy lại từ checkpoint 6-1 với mã mới R07
  (`runs/4-2/transfer-nofarm-s1`). Với R07, FR-002 được hiểu là: giống R05 trừ màn, nguồn khởi tạo, thư mục và hai trọng số
  này; các phần khác của FR-002 giữ nguyên.
- Checkpoint nộp là của **R07**, không phải R06. Những chỗ ghi R06 hoặc `runs/4-2/transfer-s1` trong spec, plan, research là kế
  hoạch trước khi chạy; kết quả thật ở [eval-results.md](eval-results.md).

## User Scenarios & Testing *(mandatory)*

Người dùng: B (phụ trách: chuẩn bị lệnh chạy, theo dõi, đánh giá, hồ sơ), C (có máy nhanh nhất, bấm chạy, chạy
tiếp khi bị ngắt, chép tệp lên Drive, chạy đánh giá 20 lượt trong lúc huấn luyện trên máy C), người dùng của B (người quyết khi kẹt), và giảng viên, người chạy lại
`evaluate.py --level 4-2` trên checkpoint nhóm nộp để chấm điểm thưởng (tối đa +10, `10 · min(1, f / 0.8)`).

Feature 003 đã xong (6-1 nộp, flag_rate 1.00). Feature này không thêm mã mới: tùy chọn khởi tạo từ checkpoint
(`init_from`) đã có từ feature 003.

### User Story 1 - Lần chạy chính trên 4-2 (Priority: P1, người phụ trách: B, người chạy: C)

C khởi chạy trên máy C một lần chạy mới trên màn 4-2, khởi tạo trọng số từ checkpoint 6-1 đã nộp, cấu hình giống
lần chạy 6-1 (R05) chỉ khác màn và nguồn khởi tạo, không mẹo, ngân sách khai báo 10 triệu bước ngay từ đầu.

**Why this priority**: là con đường duy nhất tới điểm thưởng; checkpoint 6-1 đứng yên đạt 0.00 trên 4-2.

**Independent Test**: lần chạy bắt đầu từ bước 0 với trọng số của checkpoint 6-1, có checkpoint ở mỗi mốc 500
nghìn bước, và cấu hình đã lưu ghi đúng màn 4-2, checkpoint nguồn và ngân sách 10 triệu bước.

**Acceptance Scenarios**:

1. **Given** checkpoint 6-1 `step_009003008.pt` có trên máy C, **When** C khởi chạy, **Then** lần chạy dùng màn
   4-2, trọng số đầu giống checkpoint, số bước bắt đầu từ 0, ngân sách khai báo 10 triệu bước, mọi tham số khác
   giống cấu hình đã lưu của R05.
2. **Given** lần chạy đang chạy, **When** tới mỗi mốc 500 nghìn bước, **Then** có checkpoint, 5 lượt đánh giá
   nhanh và video, và C chép tiến trình lên thư mục chung.
3. **Given** máy C bị tắt hoặc lần chạy bị ngắt, **When** chạy tiếp từ checkpoint gần nhất, **Then** số bước,
   trọng số, bộ tối ưu và lịch tốc độ học được nối tiếp, không bắt đầu lại từ 0.

---

### User Story 2 - Theo dõi, dừng sớm và điểm quyết định khi kẹt (Priority: P1, người làm: B, C đánh giá trên máy C)

B theo dõi tiến trình ở mỗi mốc 500 nghìn bước. Khi tác tử có dấu hiệu tốt, C kiểm bằng giao thức đánh giá của
đề trên máy C và gửi kết quả cho B. Lần chạy chạy tới 10 triệu bước; B chỉ quyết dừng sớm khi đã có checkpoint
đạt ≥ 0.95, hoặc C dừng khi máy C cần dùng việc khác. Khi tác tử kẹt, B không tự đổi gì: B báo số liệu cho người dùng và cùng quyết.

**Why this priority**: kết quả đánh giá trong lúc chạy là ứng viên nộp và cho biết khi nào đã đủ tốt (≥ 0.95) để
giải phóng máy C; quyết định khi kẹt đã được người dùng giữ lại cho mình.

**Independent Test**: tại một mốc bất kỳ, có bản ghi theo dõi (x trung bình, tỉ lệ chạm cờ 100 lượt, kết quả 5
lượt đánh giá nhanh) và kết luận "chạy tiếp", "đánh giá 20 lượt", "dừng sớm (≥ 0.95)" hoặc "kẹt, chờ người dùng".

**Acceptance Scenarios**:

1. **Given** một mốc 500 nghìn bước có tỉ lệ chạm cờ 100 lượt huấn luyện ≥ 0.6 hoặc ít nhất 4/5 lượt đánh giá
   nhanh chạm cờ, **When** C đánh giá checkpoint đó theo giao thức của đề trên máy C và gửi JSON cho B, **Then** nếu
   tỉ lệ chạm cờ ≥ 0.95 thì B quyết dừng và C dừng lần chạy; nếu thấp hơn (kể cả 0.8–0.9) thì chạy tiếp, kết quả
   được giữ để chọn checkpoint nộp.
4. **Given** máy C cần dùng việc khác trước khi tới 10 triệu bước, **When** C báo B, **Then** C dừng lần chạy sau
   checkpoint gần nhất và B chọn checkpoint nộp trong các checkpoint đã có (US3).
2. **Given** mốc từ 2 triệu bước trở đi có tỉ lệ chạm cờ 100 lượt < 0.05 và x trung bình tăng < 5% trong 1 triệu
   bước cuối, **When** B thấy điều kiện này, **Then** B báo người dùng kèm số liệu (x trung bình, vị trí hay chết,
   video gần nhất); lần chạy giữ nguyên, không bật mẹo, không đổi màn, không đổi cấu hình cho tới khi người dùng
   quyết.
3. **Given** người dùng đã quyết sau khi kẹt, **When** thực hiện, **Then** quyết định và lý do được ghi trong bảng
   theo dõi; nếu là thay đổi cấu hình thì là lần chạy mới có mã mới.

---

### User Story 3 - Đánh giá chính thức và chọn checkpoint nộp (Priority: P1, người làm: B)

Khi lần chạy dừng (hết 10 triệu bước, đã có checkpoint ≥ 0.95, máy C cần dùng việc khác, hoặc theo quyết định của
người dùng), B chạy giao thức đánh giá của đề với `--level 4-2` trên các checkpoint còn thiếu kết quả, chọn
checkpoint có tỉ lệ chạm cờ chính thức cao nhất, lưu tệp kết quả và video.

**Why this priority**: điểm thưởng chỉ tính theo kết quả này.

**Independent Test**: chạy lệnh đánh giá của đề với `--level 4-2` trên một checkpoint, nhận tệp kết quả có tỉ lệ
chạm cờ và vị trí x cuối của 20 lượt.

**Acceptance Scenarios**:

1. **Given** lần chạy đã dừng, **When** B gom kết quả đã có từ máy C và đánh giá thêm 3 checkpoint cuối (hoặc tất
   cả nếu ít hơn 3) theo giao thức của đề, **Then** có bảng tỉ lệ chạm cờ và x trung bình của mọi checkpoint đã đánh
   giá.
2. **Given** bảng đó, **When** chọn checkpoint nộp, **Then** chọn tỉ lệ chạm cờ cao nhất; hòa thì x trung bình cao
   hơn.
3. **Given** checkpoint đã chọn, **When** chạy lại đúng lệnh của đề, **Then** ra cùng tỉ lệ chạm cờ, có
   `ket-qua-4-2.json` và `4-2.mp4`.
4. **Given** hết 10 triệu bước mà chưa đạt 0.8, **When** chọn checkpoint, **Then** vẫn nộp checkpoint tốt nhất
   (điểm tính theo tỉ lệ) nếu tỉ lệ chạm cờ > 0.

---

### User Story 4 - Hồ sơ cho báo cáo và tái lập (Priority: P2, người làm: B)

Có đủ hồ sơ để tái tạo checkpoint nộp 4-2 và để báo cáo ghi màn ngoài danh sách: vì sao chọn 4-2, chuyển giao từ
đâu, cấu hình, phần cứng, số bước, thời gian, đường cong và kết quả.

**Why this priority**: đề và constitution V bắt buộc, nhưng không chặn việc đạt điểm.

**Independent Test**: người khác trong nhóm, chỉ từ hồ sơ đã lưu, biết màn, chuỗi khởi tạo (1-1 5M → 6-1 9M →
4-2), cấu hình, máy, số bước, thời gian, tốc độ, kết quả 20 lượt và bằng chứng chọn màn.

**Acceptance Scenarios**:

1. **Given** lần chạy 4-2, **When** mở bảng theo dõi của nhóm, **Then** có một dòng đủ mã, màn, thay đổi so với
   mặc định, nguồn khởi tạo, seed, số bước, máy, bước/giây, tỉ lệ chạm cờ 20 lượt, ghi chú (giờ suy từ tệp Drive
   ghi rõ đã đổi sang giờ Việt Nam).
2. **Given** kết quả chạy thử zero-shot ngày 05/12 trên 10 màn ngoài danh sách, **When** đọc hồ sơ feature, **Then**
   có bảng 10 màn (x trung bình, x xa nhất, tỉ lệ chạm cờ) và lý do chọn 4-2.
3. **Given** checkpoint nộp, **When** chép lên thư mục chung, **Then** có cấu hình, tiến trình, đánh giá nhanh,
   checkpoint nộp, `ket-qua-4-2.json`, `4-2.mp4` (không commit vào git).

---

### Edge Cases

- Tác tử không qua được ống xanh cao ở x khoảng 1234 (nơi 5/20 lượt zero-shot dừng): đây là dấu hiệu kẹt cụ thể
  nhất; B ghi trong theo dõi, chỉ báo người dùng khi đủ điều kiện kẹt (US2-2), hoặc sớm hơn nếu người dùng hỏi.
- Đoạn hố đầu màn (9/20 lượt zero-shot chết trước x 350): học lại kỹ năng nhảy hố có thể làm x trung bình dao
  động mạnh ở các mốc đầu; không coi là kẹt trước 2 triệu bước.
- Lần chạy chuyển giao làm tác tử quên cách chơi ban đầu (x trung bình tụt dưới mức zero-shot 653 ở các mốc đầu):
  ghi nhận, chạy tiếp; chỉ báo người dùng theo điều kiện kẹt.
- Tỉ lệ chạm cờ 20 lượt dao động giữa các checkpoint (như 6-1: 6M 0.80, 6.5M 0.95): vì vậy không dừng ở 0.8 mà
  chạy tiếp để có thêm checkpoint ứng viên; dừng sớm chỉ khi một checkpoint đạt ≥ 0.95 theo giao thức 20 lượt, không
  theo 5 lượt nhanh hay 100 lượt huấn luyện.
- Máy C cần dùng việc khác: là điều kiện dừng (b) của FR-007a, C báo B, B đồng ý để C dừng sau checkpoint gần nhất
  rồi báo người dùng (không cần người dùng duyệt).
- Máy C hỏng hoặc không chạy tiếp được: B báo người dùng; không tự chuyển sang máy khác (tốc độ máy A, B thấp hơn
  nhiều, 10 triệu bước có thể không kịp hạn).
- Không kịp hạn 9/12 (10 triệu bước ở khoảng 580 bước/giây mất khoảng 4 giờ 50 phút, chưa tính ngắt): khi thấy
  lần chạy không thể tới 10M trước hạn, B báo người dùng; dừng theo quyết định của người dùng và nộp checkpoint có tỉ
  lệ chạm cờ chính thức cao nhất tới lúc đó.
- Tỉ lệ chạm cờ 0.00 ở mọi checkpoint khi dừng: không có điểm thưởng; báo cáo vẫn có thể nêu kết quả, quyết định
  nộp hay không do người dùng.

## Requirements *(mandatory)*

### Functional Requirements

**Lần chạy chính (B phụ trách, C chạy)**

- **FR-001**: Lần chạy MUST dùng màn 4-2, khởi tạo trọng số từ checkpoint
  `runs/6-1/transfer-s1/checkpoints/step_009003008.pt` (R05) bằng tùy chọn khởi tạo có sẵn: số bước bắt đầu từ 0,
  bộ tối ưu mới, lịch tốc độ học bắt đầu từ giá trị đầu.
- **FR-002**: Cấu hình MUST giống cấu hình đã lưu của R05 trừ màn và nguồn khởi tạo; không bật mẹo huấn luyện nào;
  seed 1; ngân sách khai báo 10 triệu bước từ lúc khởi chạy và chạy hết 10 triệu bước trừ khi dừng sớm theo
  FR-007a.
- **FR-003**: Lần chạy MUST chạy trên máy C từ đầu tới khi dừng, có mã lần chạy mới và thư mục lần chạy có tên mô
  tả theo quy ước nhóm.
- **FR-004**: Mỗi mốc 500 nghìn bước MUST có checkpoint, 5 lượt đánh giá nhanh và video; C chép tiến trình lên thư
  mục chung để B theo dõi.
- **FR-005**: Lần chạy bị ngắt MUST được chạy tiếp từ checkpoint gần nhất (không bắt đầu lại, không đổi cấu hình).
- **FR-006**: Tổng số bước huấn luyện trên 4-2 của chuỗi checkpoint dẫn tới checkpoint nộp MUST không vượt 10
  triệu (không tính 5 triệu bước 1-1 và 9 triệu bước 6-1 trước đó).

**Theo dõi, dừng sớm, kẹt (B)**

- **FR-007**: Tại mốc có tỉ lệ chạm cờ 100 lượt huấn luyện ≥ 0.6 hoặc ít nhất 4/5 lượt đánh giá nhanh chạm cờ, C
  MUST đánh giá checkpoint đó theo giao thức của đề trên máy C (song song với huấn luyện) và gửi JSON cho B.
- **FR-007a**: Lần chạy MUST chạy tới 10 triệu bước, không dừng khi chỉ đạt 0.8. Chỉ dừng sớm khi (a) đã có
  checkpoint đạt ≥ 0.95 theo giao thức của đề (B quyết, C dừng), hoặc (b) máy C cần dùng việc khác (C báo B rồi
  dừng sau checkpoint gần nhất).
- **FR-008**: Tại mốc từ 2 triệu bước trở đi, nếu tỉ lệ chạm cờ 100 lượt < 0.05 và x trung bình tăng < 5% trong 1
  triệu bước cuối, B MUST báo người dùng kèm số liệu và MUST NOT tự bật mẹo, đổi màn, đổi cấu hình hay dừng lần
  chạy. Quyết định của người dùng MUST được ghi trong bảng theo dõi.

**Đánh giá và chọn checkpoint (B)**

- **FR-009**: Đánh giá chính thức MUST dùng đúng lệnh ở Mục 4 của đề với `--level 4-2` (20 lượt, seed 2026), trên
  mọi checkpoint đã chạm ngưỡng kích hoạt (FR-007) và 3 checkpoint cuối của lần chạy (hoặc tất cả nếu ít hơn 3).
- **FR-010**: Checkpoint nộp MUST là checkpoint có tỉ lệ chạm cờ chính thức cao nhất trong các checkpoint đã đánh
  giá; hòa thì x trung bình cao hơn.
- **FR-011**: MUST lưu `ket-qua-4-2.json` và `4-2.mp4` do script đánh giá sinh cho checkpoint nộp.

**Hồ sơ (B)**

- **FR-012**: Lần chạy MUST có một dòng trong bảng theo dõi của nhóm, ghi nguồn khởi tạo, phần cứng, số bước, thời
  gian chạy, bước/giây. Cấu hình, tiến trình, đánh giá nhanh và checkpoint nộp MUST được chép lên thư mục chung,
  không commit vào git.
- **FR-013**: Hồ sơ feature MUST có bảng chạy thử zero-shot 10 màn ngoài danh sách (05/12) và lý do chọn 4-2.

**Ràng buộc chung**

- **FR-014**: KHÔNG sửa script đánh giá, nhánh đánh giá của hàm tạo môi trường và cấu hình mặc định (constitution
  I); đầu vào mạng chỉ là khung hình (constitution II).
- **FR-015**: Toàn bộ test MUST qua trên nhánh dùng để chạy trước khi khởi chạy (constitution IV).

### Key Entities

- **Lần chạy 4-2**: mã, màn, nguồn khởi tạo (checkpoint 6-1 9M), cấu hình, seed, máy, số bước, thời gian,
  bước/giây; sinh tệp tiến trình, đánh giá nhanh, checkpoint, video.
- **Bản ghi theo dõi mốc**: mốc bước, x trung bình và tỉ lệ chạm cờ 100 lượt, kết quả 5 lượt đánh giá nhanh, kết
  luận (chạy tiếp / đánh giá 20 lượt / dừng sớm / kẹt chờ người dùng).
- **Kết quả đánh giá chính thức**: cho một checkpoint trên 4-2: tỉ lệ chạm cờ, vị trí x cuối, số bước NOOP đầu của
  20 lượt.
- **Kết quả chạy thử zero-shot**: 10 màn ngoài danh sách, mỗi màn tỉ lệ chạm cờ, x trung bình, x xa nhất của
  checkpoint 6-1 9M đứng yên.

## Success Criteria *(mandatory)*

### Measurable Outcomes

- **SC-001**: Checkpoint nộp đạt tỉ lệ chạm cờ ≥ 0.8 (ít nhất 16/20 lượt) trên 4-2 theo giao thức của đề, tương ứng
  +10 điểm thưởng; nếu không đạt, điểm theo tỉ lệ `10 · f / 0.8`.
- **SC-002**: Checkpoint nộp được huấn luyện trên 4-2 không quá 10 triệu bước.
- **SC-003**: Chạy lại lệnh đánh giá của đề trên checkpoint nộp ra đúng cùng tỉ lệ chạm cờ.
- **SC-004**: Huấn luyện xong (hết 10 triệu bước, hoặc dừng sớm theo FR-007a, hoặc theo quyết định của người dùng)
  trước 9/12/2026.
- **SC-005**: Mọi lần kẹt (theo FR-008) đều có quyết định của người dùng được ghi lại; không có thay đổi cấu hình
  nào không có quyết định đó.
- **SC-006**: Người khác trong nhóm tái tạo được lần chạy chỉ từ hồ sơ đã lưu, gồm checkpoint 6-1 nguồn (cho phép
  sai khác do ngẫu nhiên).
- **SC-007**: Có đủ số liệu cho báo cáo: tên màn, chuỗi khởi tạo 1-1 → 6-1 → 4-2 với số bước từng đoạn, cấu hình,
  phần cứng, thời gian, bước/giây, đường cong theo số bước, kết quả 20 lượt.

## Assumptions

- Feature 003 đã xong: `step_009003008.pt` (6-1 flag_rate 1.00) có trên máy B và Drive; tùy chọn `init_from` và
  test của nó đã merge vào `main`; `pytest -q` trên main 59 passed (01/12).
- Đề (Mục 3.3, 5) cho phép màn ngoài danh sách, chấm như hạng mục C với hệ số 10, và cho phép chuyển giao từ
  checkpoint của chính nhóm. Ngân sách 10 triệu bước cho màn thưởng của đề được áp tương tự cho 4-2 theo quyết định
  của người dùng.
- Số bước tích lũy trước khi vào 4-2 là 14.004.224 (1-1 5.001.216 + 6-1 9.003.008); báo cáo ghi cả con số này và
  số bước trên 4-2.
- Chọn 4-2 là quyết định của người dùng ngày 05/12, dựa trên chạy thử zero-shot (cả 10 màn 0.00; 4-2 x trung bình
  653, xa nhất 1234); không học thử nhiều màn. Kết quả chạy thử ở `runs/zero-shot/` (không commit) và nhật ký B.
- Không dùng mẹo cho nhất quán với 6-1 (người dùng quyết). Mẹo chỉ được cân nhắc nếu người dùng quyết sau khi kẹt.
- Máy C chạy khoảng 580 bước/giây (đoạn 1M → 10M của R05): 10 triệu bước khoảng 4 giờ 50 phút, đủ thời gian trước
  9/12 nếu khởi chạy trước 8/12.
- Điều kiện kẹt (chạm cờ < 0.05, x tăng < 5%/1M) lấy theo feature 003; mốc bắt đầu kiểm 2M do người dùng chọn ở
  bước clarify (05/12) để còn đủ thời gian cho một lần chạy mới trước 9/12 nếu cần.
- Ngưỡng kích hoạt đánh giá 20 lượt (chạm cờ 100 lượt ≥ 0.6 hoặc ≥ 4/5 nhanh) do người dùng chọn ở bước clarify
  (05/12): đánh giá 20 lượt chỉ mất vài phút nên chấp nhận đánh giá thừa để không bỏ lỡ checkpoint tốt.
- Người dùng đổi điều kiện dừng (05/12, lúc plan) từ "dừng khi đạt ≥ 0.8" trong mô tả ban đầu sang "chạy tới 10M,
  chỉ dừng sớm khi có checkpoint ≥ 0.95 hoặc máy C cần dùng việc khác", để có nhiều checkpoint ứng viên vì tỉ lệ chạm
  cờ dao động giữa các checkpoint.
- Đánh giá trong lúc chạy (FR-007) chạy trên máy C (người dùng chọn ở bước clarify, 05/12) để không mất thời gian chuyển
  checkpoint qua Drive; đánh giá chọn checkpoint nộp (US3) chạy trên máy B hoặc máy C. Kết quả xác định theo seed,
  không phụ thuộc máy (R05 chạy lệnh nộp 2 lần ra cùng JSON).
- Mã lần chạy R06, thư mục `runs/4-2/transfer-s1` (đã chốt ở research R2).
- Giờ sửa tệp trong zip tải từ Drive: cộng 15 giờ để ra giờ Việt Nam khi suy giờ chạy (sửa 12/12 theo giờ C báo).
