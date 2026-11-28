# Feature Specification: Đóng gói và kiểm tra bài nộp

**Feature Branch**: `005-package-submission` (làm trên nhánh cá nhân, theo quy ước nhóm)

**Created**: 2026-11-27

**Status**: Draft

**Input**: User description: "(feature 005) Đóng gói bài nộp `nhom-<số>.zip` theo Mục 7 của đề: toàn bộ mã nguồn, config.yaml, progress.csv, evals.csv của các lần chạy nộp (1-1 và màn thưởng), checkpoint tốt nhất của 1-1 và màn thưởng, JSON và video do evaluate.py sinh, báo cáo PDF ≤ 8 trang và slide. Có bước kiểm tra tự động trước khi nộp: đủ tệp, evaluate.py và nhánh eval_mode của env.py không bị sửa, toàn bộ test qua, đánh giá lại checkpoint trong gói ra đúng flag_rate đã ghi, không lọt tệp riêng tư. Người chính: A; B cung cấp tệp lần chạy và kết quả đánh giá. Báo cáo và slide làm ngoài spec-kit, feature này chỉ kiểm tra và đưa vào gói. Phụ thuộc: feature 002 (1-1) đã xong, 003 (màn thưởng) và 004 (hình) xong trước khi đóng gói chính thức."

## User Scenarios & Testing *(mandatory)*

Người dùng: A (người chính, tạo và kiểm tra gói), B (cung cấp tệp lần chạy, checkpoint, kết quả đánh giá), cả nhóm
(duyệt danh sách trước khi nộp), giảng viên (giải nén, chạy lại `evaluate.py` trên checkpoint trong gói).

### User Story 1 - Tạo gói nộp bằng một lệnh (Priority: P1, người làm: A)

A tạo `nhom-<số>.zip` từ mã nguồn đã commit và danh sách tệp kết quả của các lần chạy nộp, bằng một lệnh, lặp lại
được khi có thay đổi.

**Why this priority**: thiếu một tệp bắt buộc có thể mất điểm cả hạng mục; làm tay dễ sót và dễ lọt tệp không nên nộp.

**Independent Test**: chạy lệnh tạo gói với tệp kết quả của 1-1 (đã có) và tệp giả cho màn thưởng; nhận một tệp
zip có cấu trúc thư mục đúng như đã định.

**Acceptance Scenarios**:

1. **Given** mã nguồn đã commit và danh sách tệp kết quả, **When** A chạy lệnh tạo gói với số nhóm, **Then** có
   `nhom-<số>.zip` gồm mã nguồn, thư mục kết quả của từng màn (cấu hình, tiến trình, đánh giá nhanh, checkpoint
   nộp, JSON và video của đề), báo cáo PDF và slide.
2. **Given** thư mục làm việc có tệp chưa commit hoặc tệp riêng tư (nhật ký cá nhân, cấu hình riêng, môi trường
   ảo, thư mục lần chạy khác), **When** tạo gói, **Then** các tệp đó không có trong gói.
3. **Given** gói đã tạo, **When** chạy lại lệnh với cùng đầu vào, **Then** nội dung gói giống lần trước.

---

### User Story 2 - Kiểm tra gói trước khi nộp (Priority: P1, người làm: A)

A chạy bước kiểm tra trên gói đã tạo (giải nén vào thư mục sạch) và nhận danh sách đạt/không đạt cho từng mục.

**Why this priority**: giảng viên chấm bằng cách chạy lại trên gói; lỗi chỉ lộ ra khi đã quá hạn thì không sửa được.

**Independent Test**: chạy kiểm tra trên một gói đúng (tất cả đạt) và trên một gói cố ý thiếu tệp hoặc có
`evaluate.py` bị sửa (báo không đạt đúng mục).

**Acceptance Scenarios**:

1. **Given** một gói, **When** chạy kiểm tra, **Then** báo đạt/không đạt cho từng mục bắt buộc ở Mục 7 của đề.
2. **Given** script đánh giá hoặc nhánh đánh giá của hàm tạo môi trường khác bản gốc của đề, **When** kiểm tra,
   **Then** báo không đạt và chỉ ra tệp.
3. **Given** checkpoint nộp của mỗi màn trong gói, **When** kiểm tra chạy lại đúng lệnh đánh giá của đề từ thư mục
   giải nén, **Then** tỉ lệ chạm cờ trùng với tệp JSON trong gói.
4. **Given** mã nguồn trong gói, **When** kiểm tra chạy toàn bộ test, **Then** tất cả qua.
5. **Given** báo cáo PDF trong gói, **When** kiểm tra, **Then** báo số trang và không đạt nếu quá 8 trang.

---

### User Story 3 - Danh sách duyệt cuối của nhóm (Priority: P2, người làm: A, cả nhóm duyệt)

Ngoài kiểm tra tự động, có danh sách duyệt tay cho những mục máy không kiểm được (báo cáo ghi rõ màn thưởng, chuyển
giao hay từ đầu, bảng pytest, phân công; slide; tên thành viên).

**Why this priority**: các mục này chấm trong hạng mục báo cáo và trình bày, không ảnh hưởng điểm chạy lại.

**Independent Test**: có danh sách duyệt với ô đánh dấu, mỗi mục ghi người kiểm và ngày.

**Acceptance Scenarios**:

1. **Given** gói đã qua kiểm tra tự động, **When** cả nhóm duyệt danh sách, **Then** mỗi mục có người đánh dấu đạt
   trước khi nộp.

---

### Edge Cases

- Màn thưởng chưa xong khi cần đóng gói thử: tạo gói thử với 1-1 và báo thiếu màn thưởng, không chặn.
- Checkpoint nộp chưa có trên máy đóng gói (chỉ có trên Drive): kiểm tra báo thiếu tệp nào và lấy ở đâu.
- Tên tệp kết quả không đúng mẫu của đề (`ket-qua-<màn>.json`, `<màn>.mp4`): báo không đạt.
- Gói quá lớn để nộp: báo tổng dung lượng và tệp lớn nhất; chỉ checkpoint nộp được đưa vào, không đưa mọi checkpoint.
- Đánh giá lại trên máy đóng gói chậm: kiểm tra vẫn chạy đủ 20 lượt mỗi màn (vài phút mỗi màn).
- Đường dẫn có dấu tiếng Việt hoặc khoảng trắng: gói và thư mục giải nén dùng tên ASCII.

## Requirements *(mandatory)*

### Functional Requirements

**Tạo gói (A)**

- **FR-001**: MUST tạo được `nhom-<số>.zip` bằng một lệnh, số nhóm là tham số.
- **FR-002**: Mã nguồn trong gói MUST lấy từ trạng thái đã commit của nhánh chính, không lấy tệp chưa commit.
- **FR-003**: Với mỗi màn nộp (1-1 và màn thưởng), gói MUST có: cấu hình của lần chạy, tệp tiến trình, tệp đánh giá
  nhanh, checkpoint nộp, `ket-qua-<màn>.json` và `<màn>.mp4` do script đánh giá sinh.
- **FR-004**: Gói MUST có báo cáo PDF và tệp trình chiếu.
- **FR-005**: Gói MUST KHÔNG chứa: tệp riêng tư của thành viên (nhật ký cá nhân, cấu hình trợ lý riêng), môi trường
  ảo, bộ nhớ đệm, thư mục lần chạy không nộp, checkpoint không nộp, thông tin đăng nhập.
- **FR-006**: Danh sách tệp kết quả đưa vào gói MUST nằm trong một tệp khai báo được commit, để cả nhóm duyệt và tạo
  lại gói giống nhau.

**Kiểm tra (A)**

- **FR-007**: Kiểm tra MUST chạy trên bản giải nén của gói trong thư mục sạch và báo đạt/không đạt cho từng mục.
- **FR-008**: Kiểm tra MUST xác nhận script đánh giá và nhánh đánh giá của hàm tạo môi trường giống bản gốc của đề
  (commit đầu `8840995`).
- **FR-009**: Kiểm tra MUST chạy lại đúng lệnh đánh giá của đề trên checkpoint nộp của mỗi màn và so tỉ lệ chạm cờ
  với tệp JSON trong gói.
- **FR-010**: Kiểm tra MUST chạy toàn bộ test của mã nguồn trong gói và báo số test qua/không qua.
- **FR-011**: Kiểm tra MUST báo số trang báo cáo PDF và không đạt nếu quá 8 trang.
- **FR-012**: Kiểm tra MUST báo tổng dung lượng gói và tìm tệp thuộc danh sách cấm của FR-005.

**Danh sách duyệt (A, cả nhóm)**

- **FR-013**: MUST có danh sách duyệt tay cho các mục báo cáo bắt buộc (6 mục của Mục 6 của đề, tên màn thưởng,
  chuyển giao hay từ đầu, bảng pytest, phân công) và slide, mỗi mục có người kiểm.

**Ràng buộc chung**

- **FR-014**: KHÔNG sửa script đánh giá, nhánh đánh giá của hàm tạo môi trường, test có sẵn (constitution I).
- **FR-015**: Kiểm tra không được làm thay đổi tệp trong thư mục làm việc của nhóm (chỉ đọc gói, ghi vào thư mục
  tạm).

### Key Entities

- **Gói nộp**: `nhom-<số>.zip`, cấu trúc thư mục, tổng dung lượng.
- **Tệp khai báo nội dung**: danh sách tệp kết quả của từng màn và đường dẫn trong gói.
- **Báo cáo kiểm tra**: từng mục, đạt/không đạt, chi tiết (tệp thiếu, tỉ lệ chạm cờ đo lại, số test qua, số trang).
- **Danh sách duyệt tay**: mục, người kiểm, ngày.

## Success Criteria *(mandatory)*

### Measurable Outcomes

- **SC-001**: Gói chính thức qua 100% mục kiểm tra tự động trước hạn nộp.
- **SC-002**: Tỉ lệ chạm cờ đo lại từ gói trùng tệp JSON trong gói cho cả 1-1 và màn thưởng.
- **SC-003**: Không có tệp riêng tư hoặc tệp cấm nào trong gói.
- **SC-004**: Tạo và kiểm tra lại gói sau một thay đổi mất dưới 15 phút (gồm đánh giá lại 2 màn).
- **SC-005**: Gói thử (chỉ 1-1) có trước 8/12/2026; gói chính thức trước 15/12/2026 (hết tuần 4, theo `docs/PLAN.md`).

## Assumptions

- Số nhóm chưa biết: là tham số, điền khi thầy công bố.
- Báo cáo PDF và slide do nhóm làm ngoài spec-kit; feature này chỉ kiểm tra và đưa vào gói.
- Bản gốc của đề để so script đánh giá là commit đầu `8840995` của kho mã.
- Lần chạy nộp của 1-1 là R01 (`step_005001216.pt`, flag_rate 1.00, feature 002). Lần chạy nộp của màn thưởng lấy
  từ feature 003.
- Mã nguồn gồm cả `specs/`, `docs/` và `configs/` đã commit; tệp riêng tư của thành viên vốn không được commit
  (git bỏ qua), nên lấy mã nguồn từ trạng thái đã commit là đủ loại chúng.
- Hình của báo cáo (feature 004) nằm trong báo cáo PDF; không bắt buộc đưa riêng tệp ảnh vào gói.
- Hạn nộp và cách nộp (nộp tệp hay link) theo thông báo của thầy; nếu khác `docs/PLAN.md` thì sửa SC-005.
