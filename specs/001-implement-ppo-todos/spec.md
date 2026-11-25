# Feature Specification: Cài đặt các hàm TODO của PPO

**Feature Branch**: `001-implement-ppo-todos` (làm trên nhánh cá nhân của từng người, theo quy ước nhóm)

**Created**: 2026-11-25

**Status**: Draft

**Input**: User description: "(feature 001) Cài đặt các hàm còn TODO trong mario_ppo/wrappers.py (FrameSkip, GrayResize, ScalarizeReward), mario_ppo/model.py (ActorCritic.__init__, forward) và mario_ppo/ppo.py (compute_gae, clipped_policy_loss, value_loss, approx_kl_and_clipfrac, ppo_loss, ppo_update) đúng theo docstring. Tiêu chí hoàn thành: pytest qua toàn bộ tests/test_wrappers.py, test_model.py, test_gae.py, test_ppo.py, test_pipeline.py. Ba người làm song song: A làm wrappers, B làm model, C làm ppo."

## User Scenarios & Testing *(mandatory)*

Người dùng của tính năng này là ba thành viên nhóm (A, B, C) và giảng viên chấm hạng mục A
(30 điểm, tính theo tỉ lệ bài kiểm tra công khai qua). Ba story đầu độc lập với nhau, làm song
song được; story 4 cần cả ba story đầu xong.

### User Story 1 - Biến trò chơi thành quan sát và phần thưởng dùng được (Priority: P1, người làm: A)

Thành viên A hoàn thiện ba bộ biến đổi môi trường: bỏ khung (lặp một hành động qua nhiều khung,
cộng dồn phần thưởng), chuyển ảnh màu thành ảnh xám nhỏ, và gộp phần thưởng 5 thành phần thành
một số thực theo bộ trọng số. Nhờ đó tác tử nhận quan sát gọn và một tín hiệu thưởng duy nhất.

**Why this priority**: không có phần này thì không tạo được môi trường để huấn luyện hay đánh giá.

**Independent Test**: chạy riêng bộ kiểm tra wrappers (7 bài); không cần mạng hay PPO.

**Acceptance Scenarios**:

1. **Given** một môi trường giả trả phần thưởng véc-tơ, **When** bỏ khung với hệ số 4 thực hiện
   một hành động, **Then** hành động được lặp 4 lần, phần thưởng trả về là tổng véc-tơ của 4 khung,
   quan sát là giá trị lớn nhất từng điểm ảnh của hai khung cuối.
2. **Given** lượt chơi kết thúc ở khung thứ 2, **When** bỏ khung chạy, **Then** dừng ngay ở khung
   đó và trả cờ kết thúc của khung đó.
3. **Given** một ảnh màu, **When** chuyển sang ảnh xám, **Then** ảnh ra có kích thước vuông yêu cầu,
   kiểu số nguyên 8 bit, độ sáng tính theo cảm nhận của mắt (không phải trung bình 3 kênh).
4. **Given** bộ trọng số đúng 5 phần tử, **When** gộp phần thưởng, **Then** kết quả là tích vô hướng
   của trọng số với véc-tơ thưởng, và véc-tơ gốc vẫn tra được trong thông tin bước.
5. **Given** bộ trọng số sai số phần tử, **When** khởi tạo bộ gộp, **Then** báo lỗi giá trị ngay.

---

### User Story 2 - Mạng actor-critic chọn hành động và ước lượng giá trị (Priority: P1, người làm: B)

Thành viên B hoàn thiện mạng nhận chồng 4 ảnh xám và trả về hai thứ: điểm số cho từng hành động
(chính sách) và một ước lượng giá trị của trạng thái (critic).

**Why this priority**: cả huấn luyện lẫn đánh giá đều chọn hành động qua mạng này.

**Independent Test**: chạy riêng bộ kiểm tra mạng (5 bài); dùng ảnh ngẫu nhiên, không cần trò chơi.

**Acceptance Scenarios**:

1. **Given** một lô B quan sát, **When** đưa qua mạng, **Then** nhận B hàng điểm số (mỗi hàng đúng
   bằng số hành động) và B giá trị (một số mỗi quan sát).
2. **Given** số hành động hoặc số kênh khác mặc định, **When** tạo mạng, **Then** mạng vẫn chạy và
   trả đúng kích thước.
3. **Given** mạng vừa khởi tạo, **When** tính phân phối hành động, **Then** phân phối gần đều
   (tác tử ban đầu chưa thiên vị hành động nào).
4. **Given** một hàm mất mát dùng cả hai đầu ra, **When** lan truyền ngược, **Then** mọi tham số của
   mạng đều nhận gradient.
5. **Given** mạng đã có, **When** gọi hàm lấy mẫu hành động có sẵn, **Then** hành động hợp lệ, xác
   suất log và giá trị khớp với đầu ra của mạng.

---

### User Story 3 - Thuật toán PPO: ước lượng lợi thế và cập nhật chính sách (Priority: P1, người làm: C)

Thành viên C hoàn thiện phần học: tính lợi thế bằng GAE từ một đoạn dữ liệu thu được, các thành
phần mất mát của PPO (chính sách có cắt, giá trị, entropy), hai chỉ số chẩn đoán (KL xấp xỉ, tỉ lệ
bị cắt) và vòng cập nhật nhiều epoch trên các mini-batch.

**Why this priority**: đây là phần lõi được chấm nhiều nhất (GAE 9 điểm, PPO 9 điểm).

**Independent Test**: chạy riêng bộ kiểm tra GAE (8 bài) và PPO (10 bài) trên dữ liệu tính tay.

**Acceptance Scenarios**:

1. **Given** một lượt kết thúc thật (chết hoặc chạm cờ), **When** tính GAE, **Then** giá trị tương lai
   sau bước kết thúc bằng 0.
2. **Given** một lượt bị cắt ngắn (hết giờ hoặc mẹo cắt lượt), **When** tính GAE, **Then** dùng giá trị
   của quan sát cuối thật để bù, và không lan lợi thế sang lượt sau.
3. **Given** đoạn thu kết thúc giữa chừng một lượt, **When** tính GAE, **Then** bù bằng giá trị của
   quan sát kế tiếp đoạn thu.
4. **Given** λ = 0, **When** tính GAE, **Then** lợi thế bằng sai số TD một bước; **Given** λ = 1 trên một
   lượt trọn vẹn, **Then** lợi tức bằng tổng chiết khấu Monte Carlo.
5. **Given** một lô tính tay, **When** tính các mất mát và chỉ số chẩn đoán, **Then** khớp giá trị
   mong đợi trong bài kiểm tra (kể cả bản có cắt giá trị và bản chuẩn hóa lợi thế).
6. **Given** một đoạn dữ liệu và ngưỡng KL mục tiêu, **When** chạy vòng cập nhật, **Then** mục tiêu
   thay thế tăng, thống kê trung bình được trả về, và vòng dừng sớm khi KL trung bình của một epoch
   vượt ngưỡng.

---

### User Story 4 - Ghép toàn bộ và chạy được đầu-cuối (Priority: P2, người làm: B, cả nhóm review)

Sau khi ba phần trên xong, thành viên B ghép code, chạy một lượt huấn luyện tí hon trên trình giả
lập thật và chạy script đánh giá trên checkpoint vừa sinh. Đây là mốc tuần 1 của đề: mọi bài kiểm
tra đều qua.

**Why this priority**: phụ thuộc cả ba story trên; là điều kiện để bắt đầu huấn luyện dài.

**Independent Test**: chạy bộ kiểm tra đầu-cuối (5 bài), rồi toàn bộ 35 bài.

**Acceptance Scenarios**:

1. **Given** môi trường màn 1-1, **When** đặt lại và đi một bước, **Then** quan sát là chồng 4 ảnh
   xám 84×84, có 7 hành động, phần thưởng là một số thực, thông tin bước có vị trí x và cờ chạm cờ.
2. **Given** chế độ đánh giá, **When** tạo môi trường, **Then** không chuẩn hóa phần thưởng và không
   có NOOP ngẫu nhiên.
3. **Given** cấu hình huấn luyện rất ngắn, **When** chạy huấn luyện, **Then** ghi được tệp tiến trình
   và checkpoint.
4. **Given** checkpoint vừa sinh, **When** chạy script đánh giá, **Then** báo được tỉ lệ chạm cờ.

---

### Edge Cases

- Bỏ khung khi lượt kết thúc ngay khung đầu tiên: chỉ có một khung, trả khung đó, không lấy max.
- Một bước vừa kết thúc thật vừa bị cắt: kết thúc thật được ưu tiên, tương lai bằng 0.
- Đoạn thu chứa nhiều môi trường song song: mỗi môi trường tính GAE độc lập, không trộn cột.
- Môi trường không khai báo không gian phần thưởng: bộ gộp coi số thành phần là 5.
- Lợi thế trong một mini-batch gần như bằng nhau: chuẩn hóa không được chia cho 0.
- Ngưỡng KL mục tiêu để trống: vòng cập nhật chạy đủ số epoch.

## Requirements *(mandatory)*

### Functional Requirements

**Wrappers (A)**

- **FR-001**: Bộ bỏ khung MUST lặp hành động tối đa `skip` lần, dừng sớm khi lượt kết thúc hoặc bị cắt,
  trả tổng phần thưởng véc-tơ (cùng kích thước, số thực 32 bit) và cờ, thông tin của khung cuối.
- **FR-002**: Quan sát của bộ bỏ khung MUST là max từng điểm ảnh của hai khung cuối; chỉ một khung thì
  trả khung đó.
- **FR-003**: Bộ chuyển ảnh xám MUST dùng độ sáng cảm nhận, đổi kích thước về `size × size`, kiểu 8 bit
  không dấu, và khai báo không gian quan sát tương ứng (0–255).
- **FR-004**: Bộ gộp phần thưởng MUST trả tích vô hướng trọng số với véc-tơ thưởng dưới dạng số thực,
  ghi véc-tơ gốc vào `info["vector_reward"]`, và báo lỗi giá trị khi số trọng số sai.

**Mạng (B)**

- **FR-005**: Mạng MUST nhận quan sát 8 bit kích thước `(B, C, 84, 84)`, chuẩn hóa về [0, 1], và trả
  điểm số chính sách `(B, n_actions)` cùng giá trị `(B,)`, cả hai số thực 32 bit.
- **FR-006**: Mạng MUST có thân dùng chung cho hai đầu ra, đầu chính sách tên `policy`, đầu giá trị
  tên `value`; đầu chính sách khởi tạo rất nhỏ để chính sách ban đầu gần đều.
- **FR-007**: Mạng MUST chạy được với số hành động và số kênh tùy ý, và giữ nguyên hàm `act` có sẵn.

**PPO (C)**

- **FR-008**: Hàm GAE MUST duyệt ngược theo thời gian, phân biệt kết thúc thật (không bù) với bị cắt
  (bù bằng giá trị quan sát cuối), coi bước cuối đoạn thu là bị cắt và bù bằng giá trị kế tiếp,
  và trả `returns = advantages + values`.
- **FR-009**: Mất mát chính sách MUST là âm trung bình của min giữa mục tiêu không cắt và mục tiêu cắt
  trong khoảng [1 − ε, 1 + ε].
- **FR-010**: Mất mát giá trị MUST là trung bình bình phương sai số (không có hệ số 1/2); có bản cắt
  giá trị theo docstring.
- **FR-011**: Chỉ số chẩn đoán MUST gồm KL xấp xỉ `mean((ratio − 1) − log ratio)` và tỉ lệ bị cắt
  `mean(|ratio − 1| > ε)`, trả về số thực Python.
- **FR-012**: Mất mát tổng MUST bằng mất mát chính sách + hệ số giá trị × mất mát giá trị − hệ số
  entropy × entropy trung bình, tùy chọn chuẩn hóa lợi thế theo mini-batch, và trả kèm thống kê.
- **FR-013**: Vòng cập nhật MUST chạy nhiều epoch, mỗi epoch xáo dữ liệu và chia mini-batch, cắt chuẩn
  gradient, dừng sớm khi KL trung bình của epoch vượt ngưỡng (nếu có), trả thống kê trung bình và số
  lần cập nhật mini-batch.

**Chung**

- **FR-014**: Mọi chữ ký hàm, tên lớp và tên thuộc tính trong docstring MUST giữ nguyên.
- **FR-015**: KHÔNG được sửa `mario_ppo/evaluate.py`, nhánh `eval_mode` của `mario_ppo/env.py`, hay
  bất kỳ tệp nào trong `tests/`.
- **FR-016**: Đầu vào mạng MUST chỉ là quan sát đã tiền xử lý; không dùng RAM, tọa độ hay `info`.

### Key Entities

- **Đoạn thu (rollout)**: dữ liệu T bước × N môi trường: quan sát, hành động, xác suất log cũ, giá trị
  cũ, phần thưởng, cờ kết thúc thật, cờ bị cắt, giá trị của quan sát cuối thật khi bị cắt, và giá trị
  của quan sát kế tiếp đoạn thu.
- **Lợi thế và lợi tức**: kết quả của GAE, cùng kích thước T × N, là đầu vào của vòng cập nhật.
- **Thống kê cập nhật**: mất mát chính sách, mất mát giá trị, entropy, KL xấp xỉ, tỉ lệ bị cắt, số lần
  cập nhật mini-batch; được ghi vào tệp tiến trình để chẩn đoán.

## Success Criteria *(mandatory)*

### Measurable Outcomes

- **SC-001**: 35/35 bài kiểm tra công khai qua (wrappers 7, mạng 5, GAE 8, PPO 10, đầu-cuối 5),
  tương ứng 30/30 điểm hạng mục A.
- **SC-002**: Mỗi thành viên chạy riêng được bộ kiểm tra phần mình và thấy toàn bộ qua mà không cần
  phần của người khác (trừ story 4).
- **SC-003**: Một lượt huấn luyện thử 200 nghìn bước chạy hết không lỗi trên máy của từng thành viên,
  và ghi lại được tốc độ (bước mỗi giây) của từng máy.
- **SC-004**: `mario_ppo/evaluate.py`, nhánh `eval_mode` của `env.py` và thư mục `tests/` không đổi so
  với kho mã khởi đầu (kiểm bằng diff rỗng).
- **SC-005**: Mỗi thành viên giải thích được bằng lời, không nhìn code: vì sao xếp chồng 4 khung, kết
  thúc thật khác bị cắt thế nào trong GAE, vì sao cắt tỉ số xác suất.

## Assumptions

- Docstring trong `mario_ppo/*.py` và `tests/` là hợp đồng chính thức; `docs/HUONG_DAN.md` mục 3 là
  diễn giải tham khảo.
- Kiến trúc mạng mặc định là CNN 3 lớp tích chập + 1 lớp ẩn (kiểu Nature-CNN); nhóm được đổi sau ở
  feature huấn luyện, miễn giữ giao diện.
- Vòng thu dữ liệu song song, chuỗi wrapper và script đánh giá đã có sẵn, không thuộc phạm vi.
- Mẹo huấn luyện (định hình thưởng, cắt lượt khi không tiến) không thuộc feature này; để feature 002.
- Môi trường đã cài theo `docs/HUONG_DAN.md` mục 1 (`uv sync`, Python 3.12, đường dẫn không dấu).
- Hạn mốc gốc của tuần 1 (24/11/2026) đã qua; mục tiêu mới là xong trước khi bắt đầu lần chạy 1-1.
