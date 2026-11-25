# Feature Specification: Huấn luyện tác tử vượt màn 1-1

**Feature Branch**: `002-train-1-1` (làm trên nhánh cá nhân, theo quy ước nhóm)

**Created**: 2026-11-25

**Status**: Draft

**Input**: User description: "(feature 002) Huấn luyện PPO vượt màn 1-1, flag_rate ≥ 0.8 theo evaluate.py (20 lượt, seed 2026), 2–5M bước. Có wrapper định hình thưởng chỉ khi huấn luyện (thưởng chạm cờ, cắt lượt khi không tiến). Người chính: B (mạng & huấn luyện), chạy lần chính trên máy nhanh nhất nhóm; C chạy cấu hình thay thế song song. Máy B (laptop 4 lõi/8 luồng, 7.8 GB RAM, không GPU) ước lượng 150–190 bước/giây. Phụ thuộc: feature 001 đạt 35/35 và train.py chạy được trên Windows (hiện lỗi forkserver)."

## User Scenarios & Testing *(mandatory)*

Người dùng: thành viên nhóm (B chạy lần chính, C chạy cấu hình thay thế, A viết mẹo huấn luyện) và
giảng viên, người chạy lại `evaluate.py` trên checkpoint nhóm nộp để chấm hạng mục B (25 điểm,
`25 · min(1, f / 0.8)`).

### User Story 1 - Lần chạy chính trên cấu hình mặc định (Priority: P1, người làm: B)

B chạy huấn luyện màn 1-1 với cấu hình mặc định của kho mã (mã lần chạy R01) trên máy nhanh nhất
nhóm, theo dõi tiến trình ở mỗi mốc 500 nghìn bước, và dừng sớm để soát lỗi nếu tác tử không tiến bộ.

**Why this priority**: đây là đường ngắn nhất tới 25 điểm; cấu hình mặc định của giảng viên được thiết
kế để vượt được 1-1.

**Independent Test**: sau khi chạy xong, đánh giá checkpoint cuối bằng giao thức của đề; không cần mẹo
huấn luyện hay lần chạy thay thế.

**Acceptance Scenarios**:

1. **Given** feature 001 đã đạt 35/35 và huấn luyện chạy được với nhiều môi trường song song trên máy
   được chọn, **When** B khởi chạy R01, **Then** mỗi 500 nghìn bước có một checkpoint, 5 lượt đánh giá
   nhanh và một video.
2. **Given** R01 đã chạy 1 triệu bước, **When** B xem vị trí x trung bình của các lượt gần nhất,
   **Then** nếu chưa vượt ngưỡng tiến bộ tối thiểu, B dừng lần chạy và soát lại pipeline trước khi chạy tiếp.
3. **Given** máy bị tắt hoặc lần chạy bị ngắt, **When** B chạy tiếp từ checkpoint gần nhất, **Then** số
   bước, trọng số và trạng thái bộ tối ưu được nối tiếp, không bắt đầu lại từ 0.

---

### User Story 2 - Mẹo huấn luyện chỉ dùng khi huấn luyện (Priority: P1, người làm: A viết, C chạy)

Nhóm có hai mẹo định hình phần thưởng bật được bằng cấu hình: cắt lượt khi Mario không tiến trong một
khoảng thời gian, và thưởng thêm khi chạm cờ. C chạy lần thay thế (R02) bật các mẹo này song song với R01.

**Why this priority**: là phương án dự phòng nếu R01 kẹt; chạy song song nên không tốn thêm thời gian lịch.

**Independent Test**: tạo môi trường huấn luyện có bật mẹo, cho Mario đứng yên, thấy lượt bị cắt (không
phải kết thúc thật); tạo môi trường đánh giá, thấy không có mẹo nào.

**Acceptance Scenarios**:

1. **Given** mẹo cắt lượt đang bật với ngưỡng N bước, **When** vị trí x không vượt mức cao nhất của lượt
   trong N bước tác tử liên tiếp, **Then** lượt bị đánh dấu là **bị cắt** (không phải kết thúc thật).
2. **Given** mẹo thưởng chạm cờ đang bật, **When** Mario chạm cờ, **Then** phần thưởng của bước đó cộng
   thêm một lượng cố định trước khi chuẩn hóa phần thưởng.
3. **Given** cấu hình mặc định (không khai báo khóa mẹo), **When** tạo môi trường huấn luyện, **Then**
   không mẹo nào được bật và hành vi giống hệt kho mã gốc.
4. **Given** chế độ đánh giá, **When** tạo môi trường, **Then** không mẹo nào được bật dù cấu hình có khai báo.

---

### User Story 3 - Đánh giá chính thức và chọn checkpoint nộp (Priority: P1, người làm: B)

Khi các lần chạy xong, B chạy giao thức đánh giá của đề (20 lượt, seed 2026) trên vài checkpoint cuối
của mỗi lần chạy, chọn checkpoint tốt nhất, và lưu tệp kết quả cùng video.

**Why this priority**: điểm hạng mục B chỉ tính theo kết quả này; đánh giá nhanh 5 lượt trong lúc huấn
luyện quá nhiễu để chọn checkpoint.

**Independent Test**: chạy lệnh đánh giá của đề trên một checkpoint bất kỳ, nhận tệp kết quả có tỉ lệ
chạm cờ và vị trí x cuối của 20 lượt.

**Acceptance Scenarios**:

1. **Given** các checkpoint của R01 và R02, **When** B đánh giá ít nhất 3 checkpoint cuối của mỗi lần chạy
   theo giao thức của đề, **Then** có bảng so sánh tỉ lệ chạm cờ và vị trí x trung bình của từng checkpoint.
2. **Given** bảng so sánh, **When** chọn checkpoint nộp, **Then** chọn tỉ lệ chạm cờ cao nhất; nếu bằng nhau
   thì chọn vị trí x trung bình cao hơn.
3. **Given** checkpoint đã chọn, **When** chạy lại đúng lệnh của đề, **Then** ra cùng tỉ lệ chạm cờ (giao
   thức xác định theo seed), và có tệp `ket-qua-1-1.json` cùng video `1-1.mp4`.

---

### User Story 4 - Hồ sơ tái lập và số liệu cho báo cáo (Priority: P2, người làm: B, C)

Mỗi lần chạy để lại đủ hồ sơ để tái tạo checkpoint và để viết hai mục báo cáo "Thiết lập huấn luyện" và
"Đường cong học".

**Why this priority**: bắt buộc theo đề (Mục 6, 7) và constitution V, nhưng không chặn việc đạt 25 điểm.

**Independent Test**: người khác trong nhóm, chỉ với hồ sơ đã lưu, đọc được đầy đủ cấu hình, phần cứng,
số bước, thời gian, tốc độ và kết quả của lần chạy.

**Acceptance Scenarios**:

1. **Given** một lần chạy đã xong, **When** mở bảng theo dõi lần chạy của nhóm, **Then** có đủ mã lần chạy,
   thay đổi so với mặc định, seed, số bước, máy, bước/giây, tỉ lệ chạm cờ 20 lượt và ghi chú.
2. **Given** lần chạy được chọn để nộp, **When** mở thư mục chung của nhóm, **Then** có tệp cấu hình, tệp
   tiến trình, tệp đánh giá nhanh và checkpoint tốt nhất của lần chạy đó.

---

### Edge Cases

- Máy ngủ, mất điện hoặc tắt giữa chừng: chạy tiếp từ checkpoint gần nhất; tối đa mất 500 nghìn bước.
- Tỉ lệ chạm cờ của đánh giá nhanh (5 lượt) dao động mạnh: không dùng để chọn checkpoint; dùng giao thức 20 lượt.
- Lợi tức tăng nhưng tỉ lệ chạm cờ không tăng: phần thưởng lệch mục tiêu; xem lại trọng số, bật thưởng chạm cờ.
- Entropy về gần 0 rất sớm (chính sách sụp): tăng hệ số entropy ở lần chạy sau.
- Ngưỡng cắt lượt quá nhỏ: cắt cả lúc Mario chờ hợp lý (đợi địch đi qua); ngưỡng mặc định phải đủ dài.
- Máy hết RAM khi chạy nhiều môi trường song song: giảm số môi trường và ghi rõ trong bảng cấu hình.
- R01 và R02 đều chưa đạt 0.8 khi hết ngân sách: vẫn nộp checkpoint tốt nhất (điểm tính theo tỉ lệ).

## Requirements *(mandatory)*

### Functional Requirements

**Lần chạy chính (B)**

- **FR-001**: R01 MUST dùng cấu hình mặc định của kho mã cho màn 1-1, seed 1, thư mục lần chạy có tên mô tả
  (ví dụ `runs/1-1/baseline-s1`). Mọi thay đổi bắt buộc do phần cứng (ví dụ số môi trường song song) MUST
  được ghi lại.
- **FR-002**: Mỗi lần chạy MUST lưu checkpoint, 5 lượt đánh giá nhanh và video ở mỗi mốc 500 nghìn bước.
- **FR-003**: Tại mốc 1 triệu bước, nếu vị trí x trung bình của các lượt gần nhất chưa đạt ngưỡng tiến bộ
  tối thiểu (mặc định 600), lần chạy MUST được dừng để soát pipeline trước khi chạy tiếp.
- **FR-004**: Lần chạy bị ngắt MUST được chạy tiếp từ checkpoint gần nhất, không chạy lại từ đầu.
- **FR-005**: Ngân sách mặc định của mỗi lần chạy là 5 triệu bước. Nếu tại 5 triệu bước checkpoint tốt nhất
  chưa đạt tỉ lệ chạm cờ 0.8 (giao thức 20 lượt) nhưng vị trí x trung bình hoặc tỉ lệ chạm cờ còn đang tăng,
  lần chạy được chạy tiếp (từ checkpoint cuối) tới tối đa 8 triệu bước. Quyết định kéo dài và số bước thực tế
  MUST được ghi trong bảng theo dõi.

**Mẹo huấn luyện (A viết, C chạy)**

- **FR-006**: Hệ thống MUST có mẹo cắt lượt: nếu vị trí x không vượt mức cao nhất của lượt trong N bước tác
  tử liên tiếp thì lượt bị đánh dấu là bị cắt (không phải kết thúc thật). N đọc từ cấu hình.
- **FR-007**: Hệ thống MUST có mẹo thưởng chạm cờ: cộng một lượng cố định (đọc từ cấu hình) vào phần thưởng
  của bước chạm cờ.
- **FR-008**: Các mẹo MUST tắt mặc định, chỉ bật khi cấu hình khai báo, và chỉ được bật trong nhánh huấn
  luyện (`if not eval_mode:`) của hàm tạo môi trường.
- **FR-009**: Các mẹo chỉ được đọc thông tin bước (`info`) để tính phần thưởng hoặc quyết định cắt lượt;
  KHÔNG được thay đổi quan sát hay đưa thông tin nào vào mạng.
- **FR-010**: R02 MUST là cấu hình mặc định cộng các mẹo trên, chạy song song với R01 trên máy khác; mọi khác
  biệt với R01 MUST được ghi trong bảng theo dõi.

**Đánh giá và chọn checkpoint (B)**

- **FR-011**: Đánh giá chính thức MUST dùng đúng lệnh ở Mục 4 của đề (20 lượt, seed 2026), trên ít nhất 3
  checkpoint cuối của mỗi lần chạy.
- **FR-012**: Checkpoint nộp MUST là checkpoint có tỉ lệ chạm cờ cao nhất; hòa thì chọn vị trí x trung bình cao hơn.
- **FR-013**: MUST lưu `ket-qua-1-1.json` và `1-1.mp4` do script đánh giá sinh cho checkpoint nộp.

**Hồ sơ (B, C)**

- **FR-014**: Mỗi lần chạy MUST có một dòng trong bảng theo dõi lần chạy của nhóm (mã, màn, thay đổi, seed,
  bước, máy, bước/giây, tỉ lệ chạm cờ 20 lượt, ghi chú) và ghi phần cứng, thời gian chạy.
- **FR-015**: Tệp cấu hình, tệp tiến trình, tệp đánh giá nhanh và checkpoint tốt nhất của lần chạy nộp MUST
  được chép lên thư mục chung của nhóm (không commit vào git).

**Ràng buộc chung**

- **FR-016**: KHÔNG sửa script đánh giá và nhánh đánh giá của hàm tạo môi trường (constitution I).
- **FR-017**: Huấn luyện MUST chạy được với nhiều môi trường song song trên máy Windows của nhóm. Lỗi kiểu
  tiến trình song song (`forkserver` không có trên Windows) được sửa **ngoài feature này**, bằng một PR nhỏ
  riêng thuộc feature 001 do B làm: dùng `forkserver` khi hệ điều hành có, ngược lại dùng `spawn`. Feature 002
  phụ thuộc PR đó đã merge.

### Key Entities

- **Lần chạy**: mã (R01, R02, ...), màn, cấu hình đầy đủ, seed, máy và phần cứng, số bước, thời gian, bước/giây;
  sinh ra tệp tiến trình, tệp đánh giá nhanh, các checkpoint và video.
- **Checkpoint**: trọng số mạng, trạng thái bộ tối ưu, số bước, cấu hình; tạo mỗi 500 nghìn bước.
- **Kết quả đánh giá chính thức**: cho một checkpoint: tỉ lệ chạm cờ, vị trí x cuối và số bước NOOP đầu của 20 lượt.
- **Bảng theo dõi lần chạy**: một dòng mỗi lần chạy, nằm trong kế hoạch chung của nhóm.

## Success Criteria *(mandatory)*

### Measurable Outcomes

- **SC-001**: Checkpoint nộp đạt tỉ lệ chạm cờ ≥ 0.8 (ít nhất 16/20 lượt) theo giao thức của đề, tương ứng 25/25
  điểm hạng mục B.
- **SC-002**: Đạt SC-001 trong 5 triệu bước; nếu phải kéo dài theo FR-005 thì không quá 8 triệu bước.
- **SC-003**: Chạy lại lệnh đánh giá của đề trên checkpoint nộp ra đúng cùng tỉ lệ chạm cờ.
- **SC-004**: Người khác trong nhóm tái tạo được lần chạy nộp chỉ từ hồ sơ đã lưu (cho phép sai khác do ngẫu nhiên).
- **SC-005**: Có checkpoint 1-1 và kết quả đánh giá 20 lượt trước ngày 1/12/2026 (mốc tuần 2), hoặc muộn nhất
  3/12/2026 nếu feature 001 xong muộn.
- **SC-006**: Có đủ số liệu cho hai mục báo cáo: bảng cấu hình cuối, phần cứng, số bước, thời gian, bước/giây,
  và đường cong theo số bước của lợi tức, vị trí x, tỉ lệ chạm cờ, entropy, approxKL, tỉ lệ cắt.

## Assumptions

- Feature 001 đạt 35/35 trước khi chạy R01 (constitution IV), và PR sửa lỗi `forkserver` trên Windows đã merge.

## Clarifications

### Session 2026-11-25

- Q: Ngân sách bước cho 1-1: dừng cứng 5M hay được kéo dài? → A: mặc định 5M; nếu chưa đạt 0.8 mà xu hướng còn
  tăng thì chạy tiếp tới tối đa 8M (đề chỉ "gợi ý" 2–5M cho 1-1; giới hạn cứng 10M chỉ áp dụng màn thưởng).
- Q: Lỗi `forkserver` trên Windows sửa ở đâu? → A: sửa ngay trong feature 001 bằng PR nhỏ riêng, B làm; chọn
  `forkserver` nếu có, ngược lại `spawn`. Trên Linux hành vi không đổi; `evaluate.py` không dùng đoạn code này.
- Máy chạy R01 là máy nhanh nhất nhóm, chọn theo số bước/giây đo ở task T030 của feature 001. Laptop của B
  (i5-1135G7, 4 lõi / 8 luồng, 7.8 GB RAM, không GPU) ước lượng 150–190 bước/giây: 5 triệu bước khoảng 7–9 giờ.
- Máy ít RAM dùng 8 môi trường song song thay vì 16; ghi rõ trong bảng cấu hình.
- Trọng số phần thưởng giữ mặc định `[1, 1, 2, 0.05, 0.05]`; NOOP ngẫu nhiên 0–30 bước khi huấn luyện giống
  điều kiện đánh giá.
- Ngưỡng mặc định của mẹo: cắt lượt sau 200 bước tác tử không tiến (khoảng 13 giây chơi), thưởng chạm cờ 5
  (phần thưởng đã co giãn 5/150: phạt chết sau trọng số ≈ −1.67, nên 5 ≈ 3 lần độ lớn phạt chết; xem
  research R6 của plan). Có thể chỉnh ở lần chạy sau, ghi lại trong bảng theo dõi.
- Ngưỡng tiến bộ ở mốc 1 triệu bước là vị trí x trung bình 600 (màn 1-1 dài khoảng 3200, tác tử ngẫu nhiên
  thường dừng ở khoảng 300–400).
- Thư mục chung của nhóm là Google Drive đã nêu trong `docs/PLAN.md`.
- Script vẽ đường cong và histogram vị trí x thuộc feature 004 (C); feature này chỉ bảo đảm dữ liệu được ghi đủ.
