# Feature Specification: Huấn luyện tác tử vượt màn thưởng

**Feature Branch**: `003-train-bonus-level` (làm trên nhánh cá nhân, theo quy ước nhóm)

**Created**: 2026-11-27

**Status**: Draft

**Input**: User description: "(feature 003) Huấn luyện PPO vượt một màn thưởng trong danh sách của đề (1-2, 1-4, 2-1, 3-1, 3-3, 4-1, 5-2, 6-1), flag_rate ≥ 0.8 theo evaluate.py (20 lượt, seed 2026, --level <màn>), ngân sách tối đa 10M bước. Khởi tạo từ checkpoint 1-1 của nhóm (R01 step_005001216, flag_rate 1.00) bằng học chuyển giao: chỉ nạp trọng số, số bước và bộ tối ưu bắt đầu lại; repo hiện chỉ có resume (nạp cả số bước và bộ tối ưu) nên cần thêm tùy chọn khởi tạo trong train.py, có test. Chọn màn: chạy thử song song 1M bước chuyển giao trên 3 ứng viên (mặc định 2-1, 3-1, 6-1 theo docs/PLAN.md), mỗi máy một màn, chọn màn có x trung bình xa nhất so với độ dài màn; lần chạy thử dùng total_steps 10M và dừng ở 1M để màn thắng chạy tiếp bằng resume. Người chính: B (mạng & huấn luyện); lần chạy chính trên máy nhanh nhất (máy C, khoảng 377 bước/giây); A phân tích thất bại màn thưởng (vị trí x cuối lượt, video). Mẹo NoProgressTruncation/FlagBonus đã có (feature 002) dùng làm dự phòng nếu kẹt. Phụ thuộc: feature 002 đã xong."

## User Scenarios & Testing *(mandatory)*

Người dùng: thành viên nhóm (B làm tùy chọn khởi tạo và lần chạy chính, cả nhóm chạy thử chọn màn, A phân tích
thất bại) và giảng viên, người chạy lại `evaluate.py` với `--level <màn thưởng>` trên checkpoint nhóm nộp để chấm
hạng mục C (15 điểm, `15 · min(1, f / 0.8)`).

### User Story 1 - Khởi tạo lần chạy mới từ checkpoint 1-1 (Priority: P1, người làm: B)

B cần bắt đầu một lần chạy trên màn khác bằng trọng số của checkpoint 1-1 đã vượt màn, nhưng số bước, bộ tối ưu
và lịch tốc độ học bắt đầu lại từ đầu. Hiện chỉ có "chạy tiếp" (nạp cả số bước và bộ tối ưu), không dùng được cho
việc này: nạp checkpoint 5M sẽ bắt đầu ở bước 5M với tốc độ học gần 0.

**Why this priority**: mọi lần chạy khác của feature (chạy thử, lần chạy chính, dự phòng) đều cần nó.

**Independent Test**: khởi tạo một lần chạy ngắn từ checkpoint 1-1 trên một màn khác; thấy trọng số mạng lúc
bắt đầu giống checkpoint, số bước bắt đầu từ 0, tốc độ học bắt đầu từ giá trị đầu, và cấu hình đã lưu ghi rõ
checkpoint nguồn.

**Acceptance Scenarios**:

1. **Given** checkpoint 1-1 của nhóm, **When** B khởi tạo lần chạy mới từ checkpoint đó trên màn khác, **Then**
   trọng số mạng lúc bắt đầu giống hệt checkpoint, số bước bằng 0, bộ tối ưu mới, tốc độ học bằng giá trị đầu
   của cấu hình.
2. **Given** lần chạy được khởi tạo như trên, **When** mở cấu hình đã lưu của lần chạy, **Then** thấy đường dẫn
   checkpoint nguồn (để báo cáo ghi "chuyển giao từ 1-1" và để tái lập).
3. **Given** người dùng khai báo cùng lúc khởi tạo và chạy tiếp, **When** bắt đầu huấn luyện, **Then** chương
   trình dừng ngay với thông báo rõ ràng, không huấn luyện.
4. **Given** checkpoint nguồn có kiến trúc mạng hoặc số hành động khác cấu hình hiện tại, **When** khởi tạo,
   **Then** chương trình dừng ngay với thông báo rõ ràng.
5. **Given** cấu hình không khai báo khởi tạo, **When** huấn luyện, **Then** hành vi giống hệt hiện tại.

---

### User Story 2 - Chọn màn thưởng bằng lần chạy thử (Priority: P1, người làm: cả nhóm chạy, B tổng hợp)

Mỗi máy chạy thử một màn ứng viên khoảng 1 triệu bước, khởi tạo từ checkpoint 1-1. B so sánh và chọn màn có tác
tử đi xa nhất so với độ dài màn.

**Why this priority**: đề cho chọn một màn trong 8 màn; chọn màn hợp với tác tử của nhóm là cách rẻ nhất để
tăng khả năng đạt 15 điểm.

**Independent Test**: sau khi 3 lần chạy thử xong, có bảng so sánh 3 màn (x trung bình, độ dài màn, tỉ lệ x /
độ dài, tỉ lệ chạm cờ) và một màn được chọn kèm lý do.

**Acceptance Scenarios**:

1. **Given** 3 màn ứng viên và 3 máy, **When** cả nhóm khởi chạy lần chạy thử, **Then** mỗi máy chạy một màn,
   cùng cấu hình (chỉ khác màn), cùng khởi tạo từ checkpoint 1-1, và có checkpoint ở 500 nghìn và 1 triệu bước.
2. **Given** 3 lần chạy thử đã tới 1 triệu bước, **When** B so sánh, **Then** chọn màn có tỉ lệ x trung bình
   (100 lượt gần nhất) / độ dài màn cao nhất; nếu chênh nhau dưới 0.02 thì chọn màn có tỉ lệ chạm cờ cao hơn.
3. **Given** màn đã chọn, **When** chạy tiếp, **Then** lần chạy thử của màn đó được chạy tiếp (không bắt đầu
   lại), nên 1 triệu bước chạy thử được tính vào lần chạy chính.

---

### User Story 3 - Lần chạy chính trên màn thưởng (Priority: P1, người làm: B)

B chạy tiếp lần chạy thử của màn đã chọn trên máy nhanh nhất tới tối đa 10 triệu bước, theo dõi ở mỗi mốc 500
nghìn bước, và chuyển sang phương án dự phòng nếu tác tử kẹt.

**Why this priority**: là đường tới 15 điểm hạng mục C.

**Independent Test**: lần chạy có checkpoint mỗi 500 nghìn bước tới khi xong; tiến trình liền mạch; đánh giá
được bằng US4.

**Acceptance Scenarios**:

1. **Given** checkpoint 1 triệu bước của màn thắng, **When** B chạy tiếp trên máy nhanh nhất, **Then** số bước,
   trọng số, bộ tối ưu và lịch tốc độ học được nối tiếp; tổng số bước không vượt 10 triệu.
2. **Given** lần chạy chính đã tới 4 triệu bước, **When** tỉ lệ chạm cờ của 100 lượt gần nhất dưới 0.05 và x
   trung bình không tăng ít nhất 5% trong 1 triệu bước cuối, **Then** B dừng và khởi chạy phương án dự phòng
   (FR-010).
3. **Given** máy bị tắt hoặc lần chạy bị ngắt, **When** chạy tiếp từ checkpoint gần nhất, **Then** không bắt đầu
   lại từ 0.

---

### User Story 4 - Đánh giá chính thức và chọn checkpoint nộp (Priority: P1, người làm: B)

Khi lần chạy xong, B chạy giao thức đánh giá của đề với màn thưởng trên các checkpoint cuối, chọn checkpoint tốt
nhất, lưu tệp kết quả và video.

**Why this priority**: điểm hạng mục C chỉ tính theo kết quả này.

**Independent Test**: chạy lệnh đánh giá của đề với `--level <màn>` trên một checkpoint, nhận tệp kết quả có tỉ
lệ chạm cờ và vị trí x cuối của 20 lượt.

**Acceptance Scenarios**:

1. **Given** các checkpoint của lần chạy chính (và của lần dự phòng nếu có), **When** B đánh giá ít nhất 3
   checkpoint cuối của mỗi lần chạy theo giao thức của đề, **Then** có bảng tỉ lệ chạm cờ và x trung bình.
2. **Given** bảng đó, **When** chọn checkpoint nộp, **Then** chọn tỉ lệ chạm cờ cao nhất; hòa thì x trung bình
   cao hơn.
3. **Given** checkpoint đã chọn, **When** chạy lại đúng lệnh của đề, **Then** ra cùng tỉ lệ chạm cờ, và có tệp
   `ket-qua-<màn>.json` cùng video `<màn>.mp4`.

---

### User Story 5 - Hồ sơ và phân tích thất bại (Priority: P2, người làm: A phân tích, B hồ sơ)

Có đủ hồ sơ để tái tạo checkpoint nộp và số liệu cho các mục báo cáo "Thiết lập huấn luyện", "Đường cong học",
"Phân tích thất bại" của màn thưởng.

**Why this priority**: đề bắt buộc (Mục 6, 7) và constitution V, nhưng không chặn việc đạt 15 điểm.

**Independent Test**: người khác trong nhóm, chỉ với hồ sơ đã lưu, biết màn nào, chuyển giao từ checkpoint nào,
cấu hình, phần cứng, số bước, thời gian, tốc độ, kết quả, và Mario thường chết ở đâu.

**Acceptance Scenarios**:

1. **Given** mỗi lần chạy (kể cả lần chạy thử), **When** mở bảng theo dõi của nhóm, **Then** có một dòng đủ
   mã, màn, thay đổi so với mặc định, khởi tạo từ đâu, seed, số bước, máy, bước/giây, tỉ lệ chạm cờ 20 lượt,
   ghi chú.
2. **Given** checkpoint nộp và một checkpoint giữa lần chạy, **When** A phân tích kết quả đánh giá 20 lượt và
   video, **Then** có phân bố vị trí x cuối lượt, các vùng Mario hay chết, chướng ngại tương ứng và mẹo đã thử
   hoặc đề xuất.

---

### Edge Cases

- Máy chậm nhất (khoảng 148 bước/giây) cần khoảng 2 giờ cho 1 triệu bước chạy thử: vẫn trong một buổi.
- Một lần chạy thử bị lỗi hoặc máy bận: chọn trong 2 màn còn lại, ghi lý do.
- Cả 3 màn ứng viên đều kém (tỉ lệ x / độ dài dưới 0.3): vẫn chọn màn tốt nhất; có thể chạy thử thêm một màn
  khác trong danh sách (ví dụ 1-2) nếu còn máy rảnh.
- Chuyển giao làm tác tử kém hơn huấn luyện từ đầu (ví dụ chỉ chạy sang phải rồi chết ở cùng một chỗ): ghi nhận
  trong phân tích thất bại; phương án dự phòng vẫn khởi tạo từ 1-1 nhưng bật mẹo.
- Màn có hố sâu hoặc địch dày làm tỉ lệ chạm cờ dao động mạnh giữa các checkpoint: chọn checkpoint bằng giao thức
  20 lượt, không dùng đánh giá nhanh 5 lượt.
- Hết 10 triệu bước mà chưa đạt 0.8: vẫn nộp checkpoint tốt nhất (điểm tính theo tỉ lệ).
- Lần chạy dự phòng khởi chạy muộn: ngân sách của nó vẫn tối đa 10 triệu bước tính từ checkpoint 1-1.

## Requirements *(mandatory)*

### Functional Requirements

**Khởi tạo từ checkpoint (B)**

- **FR-001**: Hệ thống MUST cho khởi tạo lần chạy mới từ một checkpoint của nhóm: chỉ nạp trọng số mạng; số bước
  bắt đầu từ 0, bộ tối ưu mới, lịch tốc độ học bắt đầu từ giá trị đầu. Đường dẫn checkpoint nguồn MUST được lưu
  trong cấu hình của lần chạy.
- **FR-002**: Khai báo cùng lúc khởi tạo và chạy tiếp MUST bị từ chối với thông báo rõ ràng trước khi huấn luyện.
- **FR-003**: Checkpoint nguồn không khớp kiến trúc mạng hoặc số hành động MUST bị từ chối với thông báo rõ ràng.
- **FR-004**: Tùy chọn khởi tạo MUST có test viết trước khi cài (constitution IV); các test có sẵn không đổi và
  toàn bộ test MUST qua trước khi chạy thử.

**Chọn màn (cả nhóm, B tổng hợp)**

- **FR-005**: Lần chạy thử MUST dùng 3 màn ứng viên trong danh sách của đề (mặc định 2-1, 3-1, 6-1), mỗi màn một
  máy, cùng cấu hình mặc định (chỉ khác màn), seed 1, khởi tạo từ checkpoint R01 5M, ngân sách khai báo 10 triệu
  bước, và dừng sau khi đã lưu checkpoint 1 triệu bước.
- **FR-006**: Màn thắng MUST là màn có tỉ lệ x trung bình (100 lượt gần nhất tại mốc 1 triệu bước) / độ dài màn
  cao nhất; chênh dưới 0.02 thì chọn tỉ lệ chạm cờ cao hơn. Bảng so sánh và quyết định MUST được ghi lại.

**Lần chạy chính (B)**

- **FR-007**: Lần chạy chính MUST là lần chạy thử của màn thắng được chạy tiếp (giữ mã lần chạy và thư mục), trên
  máy nhanh nhất nhóm, tới tối đa 10 triệu bước.
- **FR-008**: Mỗi lần chạy MUST lưu checkpoint, 5 lượt đánh giá nhanh và video ở mỗi mốc 500 nghìn bước.
- **FR-009**: Lần chạy bị ngắt MUST được chạy tiếp từ checkpoint gần nhất.
- **FR-010**: Tại 4 triệu bước của lần chạy chính, nếu tỉ lệ chạm cờ của 100 lượt gần nhất dưới 0.05 và x trung
  bình không tăng ít nhất 5% trong 1 triệu bước cuối, B MUST dừng và khởi chạy lần dự phòng: khởi tạo từ checkpoint
  R01 5M, cùng màn, bật hai mẹo của feature 002, mã lần chạy mới, ngân sách tối đa 10 triệu bước. Quyết định MUST
  được ghi trong bảng theo dõi.
- **FR-011**: Ngân sách 10 triệu bước MUST được tôn trọng cho chuỗi checkpoint dẫn tới checkpoint nộp (gồm cả 1
  triệu bước chạy thử; không tính 5 triệu bước của 1-1).
- **FR-012**: Mẹo huấn luyện chỉ được bật trong nhánh huấn luyện của hàm tạo môi trường (constitution I); đầu vào
  mạng chỉ là khung hình (constitution II).

**Đánh giá và chọn checkpoint (B)**

- **FR-013**: Đánh giá chính thức MUST dùng đúng lệnh ở Mục 4 của đề với `--level <màn thưởng>` (20 lượt, seed
  2026), trên ít nhất 3 checkpoint cuối của mỗi lần chạy tới cuối.
- **FR-014**: Checkpoint nộp MUST là checkpoint có tỉ lệ chạm cờ cao nhất; hòa thì x trung bình cao hơn.
- **FR-015**: MUST lưu `ket-qua-<màn>.json` và `<màn>.mp4` do script đánh giá sinh cho checkpoint nộp.

**Hồ sơ và phân tích (A, B)**

- **FR-016**: Mỗi lần chạy (kể cả chạy thử) MUST có một dòng trong bảng theo dõi của nhóm, ghi cả nguồn khởi tạo,
  phần cứng và thời gian chạy. Cấu hình, tiến trình, đánh giá nhanh và checkpoint tốt nhất của lần chạy nộp MUST
  được chép lên thư mục chung (không commit vào git).
- **FR-017**: A MUST viết phân tích thất bại màn thưởng từ kết quả đánh giá 20 lượt của checkpoint nộp và của ít
  nhất một checkpoint giữa lần chạy: phân bố vị trí x cuối lượt, vùng hay chết, chướng ngại (xem video), mẹo đã
  thử hoặc đề xuất.

**Ràng buộc chung**

- **FR-018**: KHÔNG sửa script đánh giá và nhánh đánh giá của hàm tạo môi trường (constitution I).

### Key Entities

- **Màn ứng viên**: tên màn, độ dài màn (vị trí x của cột cờ), máy chạy thử, kết quả ở 1 triệu bước.
- **Lần chạy**: mã, màn, nguồn khởi tạo (checkpoint 1-1 hoặc chạy tiếp), cấu hình, seed, máy, số bước, thời gian,
  bước/giây; sinh tệp tiến trình, đánh giá nhanh, checkpoint, video.
- **Kết quả đánh giá chính thức**: cho một checkpoint và một màn: tỉ lệ chạm cờ, vị trí x cuối, số bước NOOP đầu
  của 20 lượt.
- **Bảng theo dõi lần chạy**: dùng chung với feature 002, thêm cột hoặc ghi chú nguồn khởi tạo.

## Success Criteria *(mandatory)*

### Measurable Outcomes

- **SC-001**: Checkpoint nộp đạt tỉ lệ chạm cờ ≥ 0.8 (ít nhất 16/20 lượt) trên màn thưởng theo giao thức của đề,
  tương ứng 15/15 điểm hạng mục C.
- **SC-002**: Checkpoint nộp được huấn luyện trên màn thưởng không quá 10 triệu bước (FR-011).
- **SC-003**: Chạy lại lệnh đánh giá của đề trên checkpoint nộp ra đúng cùng tỉ lệ chạm cờ.
- **SC-004**: Màn thưởng được chọn trong vòng 1 ngày kể từ lúc khởi chạy lần chạy thử.
- **SC-005**: Có checkpoint màn thưởng và kết quả đánh giá 20 lượt trước 8/12/2026 (hết tuần 3).
- **SC-006**: Người khác trong nhóm tái tạo được lần chạy nộp chỉ từ hồ sơ đã lưu, gồm checkpoint 1-1 nguồn
  (cho phép sai khác do ngẫu nhiên).
- **SC-007**: Có đủ số liệu cho báo cáo: tên màn, "chuyển giao từ checkpoint 1-1", bảng cấu hình, phần cứng, số
  bước, thời gian, bước/giây, đường cong theo số bước, và phân bố vị trí x cuối lượt.

## Assumptions

- Feature 002 đã xong: checkpoint R01 `step_005001216.pt` (flag_rate 1.00 trên 1-1) có trên máy B và Drive; hai
  mẹo `NoProgressTruncation`, `FlagBonus` và `configs/1-1-tricks.yaml` đã merge.
- Học chuyển giao từ checkpoint của chính nhóm được đề cho phép (Mục 3.3, 3.4) và không vi phạm constitution III.
- Ngân sách 10 triệu bước của đề tính trên màn thưởng; 5 triệu bước của 1-1 không tính. Báo cáo ghi cả hai con số.
- Ba màn ứng viên mặc định lấy theo `docs/PLAN.md` (2-1, 3-1, 6-1); 1-2 là màn thay thế nếu một màn không chạy được.
- Độ dài màn (vị trí x của cột cờ) xác định được cho mỗi màn ứng viên; cách xác định quyết định ở bước plan.
- Máy nhanh nhất là máy C (khoảng 377 bước/giây khi chạy R01): 9 triệu bước còn lại khoảng 6–7 giờ. Ba máy chạy
  thử song song: B (148), A (171 khi chạy thử, 302 khi chạy R02), C.
- Cấu hình mặc định (γ 0.9, 16 môi trường, trọng số phần thưởng `[1, 1, 2, 0.05, 0.05]`) giữ nguyên cho chạy thử
  và lần chạy chính; chỉ đổi màn và nguồn khởi tạo.
- Màn ngoài danh sách (điểm thưởng +10) nằm ngoài feature này.
- Script vẽ đường cong và phân bố vị trí x thuộc feature 004 (C); feature này chỉ bảo đảm dữ liệu được ghi đủ.
