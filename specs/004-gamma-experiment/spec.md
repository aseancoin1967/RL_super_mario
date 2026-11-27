# Feature Specification: Thí nghiệm so sánh γ và script vẽ đồ thị

**Feature Branch**: `004-gamma-experiment` (làm trên nhánh cá nhân, theo quy ước nhóm)

**Created**: 2026-11-27

**Status**: Draft

**Input**: User description: "(feature 004) Thí nghiệm so sánh cho báo cáo mục 4: chỉ đổi một yếu tố, gợi ý γ = 0.9 (mặc định) so với 0.99 trên màn 1-1, 2 seed mỗi cấu hình, 2–3M bước mỗi lần, viết giả thuyết trước khi chạy (constitution VI). Kèm script vẽ đường cong học từ progress.csv (lợi tức, vị trí x, tỉ lệ chạm cờ, entropy, approxKL, tỉ lệ cắt) và phân bố vị trí x cuối lượt từ JSON của evaluate.py, dùng cho cả 1-1, màn thưởng và thí nghiệm. Người chính: C; A và B cho mượn máy khi rảnh. Phụ thuộc: feature 002 đã xong; tuần 3 máy ưu tiên cho màn thưởng (feature 003)."

## User Scenarios & Testing *(mandatory)*

Người dùng: C (người chính, viết giả thuyết, chạy và phân tích), A và B (cho mượn máy, dùng script vẽ đồ thị cho
mục báo cáo của mình), giảng viên (đọc mục "Thí nghiệm so sánh" và các hình trong báo cáo).

### User Story 1 - Giả thuyết và thiết kế trước khi chạy (Priority: P1, người làm: C)

C viết giả thuyết, yếu tố thay đổi, các yếu tố giữ nguyên, thước đo và cách kết luận trước khi khởi chạy lần nào.

**Why this priority**: đề (Mục 6.4) và constitution VI yêu cầu giả thuyết có trước; viết sau kết quả thì mục này
mất giá trị.

**Independent Test**: tài liệu thiết kế thí nghiệm có giả thuyết, được commit trước thời điểm bắt đầu của lần chạy
đầu tiên (so được bằng lịch sử git và giờ trong tệp tiến trình).

**Acceptance Scenarios**:

1. **Given** chưa có lần chạy nào của thí nghiệm, **When** C viết thiết kế, **Then** có: giả thuyết (dự đoán hướng
   khác biệt và lý do), yếu tố duy nhất thay đổi (γ 0.9 và 0.99), danh sách yếu tố giữ nguyên, số seed, ngân sách,
   thước đo chính và cách kết luận.
2. **Given** thiết kế đã commit, **When** so cấu hình đã lưu của 4 lần chạy, **Then** chúng chỉ khác nhau ở γ và
   seed.

---

### User Story 2 - Chạy 4 lần và đánh giá (Priority: P1, người làm: C; máy A, B khi rảnh)

Chạy 2 cấu hình × 2 seed trên màn 1-1 với cùng ngân sách, rồi đánh giá checkpoint cuối của mỗi lần bằng giao thức
của đề.

**Why this priority**: không có số liệu thì không có mục 4 của báo cáo.

**Independent Test**: có 4 thư mục lần chạy đủ tệp tiến trình, đánh giá nhanh, checkpoint cuối, và 4 tệp kết quả
đánh giá 20 lượt.

**Acceptance Scenarios**:

1. **Given** thiết kế đã commit, **When** khởi chạy 4 lần (γ 0.9 và 0.99, seed 1 và 2), **Then** mỗi lần dùng cấu
   hình mặc định trừ γ, cùng ngân sách bước, lưu checkpoint mỗi 500 nghìn bước.
2. **Given** 4 lần chạy xong, **When** đánh giá checkpoint cuối của mỗi lần theo giao thức của đề (màn 1-1, 20
   lượt, seed 2026), **Then** có bảng tỉ lệ chạm cờ và x trung bình theo cấu hình và seed.
3. **Given** một lần bị ngắt, **When** chạy tiếp từ checkpoint gần nhất, **Then** không bắt đầu lại từ 0.

---

### User Story 3 - Script vẽ đồ thị dùng chung (Priority: P1, người làm: C)

Một script vẽ đường cong học theo số bước từ một hoặc nhiều tệp tiến trình (có thể gộp nhiều seed), và vẽ phân bố
vị trí x cuối lượt từ tệp kết quả đánh giá.

**Why this priority**: mục 3 (Đường cong học) và mục 5 (Phân tích thất bại) của báo cáo, của 1-1 và màn thưởng,
đều cần hình; B và A dùng chung script này.

**Independent Test**: chạy script trên `progress.csv` của R01 và R02, nhận các hình 6 đại lượng; chạy trên tệp kết
quả đánh giá của R01, nhận hình phân bố vị trí x.

**Acceptance Scenarios**:

1. **Given** một hoặc nhiều tệp tiến trình, **When** chạy script, **Then** có hình theo số bước cho lợi tức, vị
   trí x, tỉ lệ chạm cờ, entropy, approxKL, tỉ lệ cắt, mỗi lần chạy một đường có chú thích.
2. **Given** nhiều tệp tiến trình cùng cấu hình khác seed, **When** chạy script với chế độ gộp, **Then** có đường
   trung bình và vùng giữa giá trị nhỏ nhất và lớn nhất của các seed.
3. **Given** một hoặc nhiều tệp kết quả đánh giá, **When** chạy script, **Then** có hình phân bố vị trí x cuối lượt,
   có vạch đánh dấu vị trí cột cờ nếu biết.
4. **Given** tệp đầu vào thiếu cột hoặc rỗng, **When** chạy script, **Then** báo lỗi rõ tệp nào, cột nào.

---

### User Story 4 - Phân tích và kết luận (Priority: P2, người làm: C)

C viết kết quả và kết luận cho mục 4 của báo cáo, so với giả thuyết đã viết trước.

**Why this priority**: là nội dung chấm điểm của mục 4, nhưng chỉ làm được sau US2, US3.

**Independent Test**: có đoạn kết quả, kết luận, kèm hình so sánh và bảng đánh giá; không kết luận vượt quá số liệu.

**Acceptance Scenarios**:

1. **Given** bảng đánh giá và hình gộp seed, **When** C viết kết luận, **Then** nêu giả thuyết đúng, sai hay chưa đủ
   bằng chứng, kèm số liệu cụ thể (tốc độ học tới ngưỡng, tỉ lệ chạm cờ cuối, độ dao động giữa seed).
2. **Given** chỉ có 2 seed, **When** khác biệt nhỏ hơn độ chênh giữa 2 seed của cùng cấu hình, **Then** kết luận là
   chưa đủ bằng chứng, không khẳng định cấu hình nào tốt hơn.

---

### Edge Cases

- Cả hai cấu hình đều đạt tỉ lệ chạm cờ 1.00 ở cuối: so tốc độ học (số bước tới khi tỉ lệ chạm cờ của 100 lượt gần
  nhất lần đầu đạt 0.5 và 0.9), không chỉ kết quả cuối.
- γ 0.99 không học được trong ngân sách: vẫn là kết quả hợp lệ; ghi lại và phân tích (giá trị, entropy).
- Máy bị dùng cho màn thưởng: lùi lịch thí nghiệm; màn thưởng ưu tiên (15 điểm).
- Tốc độ máy khác nhau: không ảnh hưởng kết quả theo số bước; thời gian chạy ghi riêng từng lần.
- Lần chạy bị ngắt rồi chạy tiếp: đường cong vẫn liền mạch theo số bước.

## Requirements *(mandatory)*

### Functional Requirements

**Thiết kế (C)**

- **FR-001**: Thiết kế thí nghiệm (giả thuyết, yếu tố đổi, yếu tố giữ nguyên, seed, ngân sách, thước đo, cách kết
  luận) MUST được commit trước khi khởi chạy lần chạy đầu tiên (constitution VI).
- **FR-002**: Thí nghiệm MUST chỉ đổi một yếu tố: γ = 0.9 (mặc định) so với γ = 0.99; mọi tham số khác giữ như
  cấu hình mặc định, không bật mẹo huấn luyện.

**Chạy và đánh giá (C)**

- **FR-003**: MUST có 4 lần chạy trên màn 1-1: mỗi cấu hình với seed 1 và seed 2, cùng ngân sách 3 triệu bước,
  khởi tạo từ đầu (không chuyển giao), mỗi lần một mã lần chạy và một dòng trong bảng theo dõi của nhóm.
- **FR-004**: Mỗi lần chạy MUST lưu checkpoint, 5 lượt đánh giá nhanh và video ở mỗi mốc 500 nghìn bước; bị ngắt
  thì chạy tiếp từ checkpoint gần nhất.
- **FR-005**: Checkpoint cuối của mỗi lần MUST được đánh giá bằng đúng lệnh ở Mục 4 của đề (màn 1-1, 20 lượt,
  seed 2026); tệp kết quả lưu cùng lần chạy.

**Script vẽ đồ thị (C)**

- **FR-006**: Script MUST vẽ theo số bước 6 đại lượng của báo cáo mục 3: lợi tức, vị trí x, tỉ lệ chạm cờ,
  entropy, approxKL, tỉ lệ cắt, từ một hoặc nhiều tệp tiến trình, mỗi lần chạy có nhãn.
- **FR-007**: Script MUST có chế độ gộp nhiều seed của cùng cấu hình: đường trung bình và vùng nhỏ nhất–lớn nhất.
- **FR-008**: Script MUST vẽ phân bố vị trí x cuối lượt từ một hoặc nhiều tệp kết quả đánh giá.
- **FR-009**: Script MUST lưu hình ra tệp ảnh dùng được trong báo cáo PDF và không cần giao diện đồ họa để chạy.
- **FR-010**: Script MUST báo lỗi rõ ràng khi tệp đầu vào thiếu, rỗng hoặc thiếu cột.
- **FR-011**: Script MUST có test cho phần đọc dữ liệu và gộp seed, dùng dữ liệu giả nhỏ; toàn bộ test có sẵn
  vẫn qua.

**Phân tích (C)**

- **FR-012**: Kết quả MUST gồm bảng đánh giá 20 lượt theo cấu hình và seed, số bước tới khi tỉ lệ chạm cờ (100
  lượt) lần đầu đạt 0.5 và 0.9, và hình gộp seed; kết luận MUST so với giả thuyết và không vượt quá số liệu.

**Ràng buộc chung**

- **FR-013**: KHÔNG sửa script đánh giá, nhánh đánh giá của hàm tạo môi trường, các test có sẵn và cấu hình mặc
  định (constitution I); γ 0.99 đặt bằng ghi đè trên dòng lệnh hoặc tệp cấu hình mới.

### Key Entities

- **Cấu hình thí nghiệm**: tên (γ 0.9, γ 0.99), giá trị yếu tố đổi, các yếu tố giữ nguyên.
- **Lần chạy thí nghiệm**: mã, cấu hình, seed, máy, số bước, thời gian, bước/giây, tệp tiến trình, checkpoint cuối.
- **Kết quả đánh giá**: tỉ lệ chạm cờ, vị trí x cuối 20 lượt của checkpoint cuối.
- **Hình**: đường cong 6 đại lượng (từng lần hoặc gộp seed), phân bố vị trí x.

## Success Criteria *(mandatory)*

### Measurable Outcomes

- **SC-001**: Thiết kế có giả thuyết được commit trước giờ bắt đầu của cả 4 lần chạy.
- **SC-002**: Cả 4 lần chạy đạt đủ 3 triệu bước và có kết quả đánh giá 20 lượt.
- **SC-003**: Cấu hình đã lưu của 4 lần chạy chỉ khác nhau ở γ và seed.
- **SC-004**: Script tạo đủ hình cho mục 3 và mục 5 của báo cáo cho R01, màn thưởng và thí nghiệm; B và A dùng được
  bằng một lệnh, không phải sửa code.
- **SC-005**: Mục 4 của báo cáo có giả thuyết, kết quả (bảng và hình), kết luận, trong khoảng 1 trang.
- **SC-006**: Có số liệu và hình trước 8/12/2026 (hết tuần 3).

## Assumptions

- Feature 002 đã xong; cấu hình mặc định của R01 (γ 0.9) là cấu hình gốc. Không dùng lại R01 làm một lần chạy của
  thí nghiệm vì R01 chạy 5 triệu bước: lịch tốc độ học giảm về 0 theo tổng số bước nên khác lần chạy 3 triệu bước.
- Ngân sách 3 triệu bước mỗi lần (`docs/PLAN.md` gợi ý 2–3 triệu): R01 đạt tỉ lệ chạm cờ 0.9 (100 lượt) ở khoảng 1.25
  triệu bước, nên 3 triệu đủ thấy khác biệt tốc độ học.
- 4 lần × 3 triệu bước: khoảng 2–3 giờ mỗi lần trên máy C hoặc A, khoảng 6 giờ trên máy B. Màn thưởng (feature
  003) được ưu tiên máy; lịch cụ thể quyết định ở bước plan.
- γ là yếu tố gợi ý trong `docs/PLAN.md` và đề (Mục 6.4); đổi yếu tố khác cần sửa spec này trước khi chạy.
- R02 của feature 002 đổi hai yếu tố cùng lúc nên không dùng làm thí nghiệm so sánh.
- Script vẽ dùng thư viện vẽ đồ thị phổ biến của Python; thêm phụ thuộc vào dự án nếu cần.
