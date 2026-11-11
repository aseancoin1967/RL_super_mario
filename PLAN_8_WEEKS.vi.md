# Kế hoạch 8 tuần: agent phá đảo Super Mario Bros màn 1-1

## Mục tiêu và phạm vi

- Huấn luyện agent phá đảo màn 1-1 ổn định, rồi giảm **số frame game từ lúc bắt đầu đến khi lấy cờ**. Đây là thước đo tốc độ chơi; thời gian huấn luyện và tài nguyên tính toán được báo cáo riêng.
- Ba nhánh làm việc song song: **PPO**, **Q-learning dạng bảng → DQN → Double DQN nếu đủ thời gian**, và **SARSA dạng bảng → A2C**. Q-learning/SARSA là bước học và kiểm tra baseline đơn giản trong tuần 1, không chiếm toàn bộ 8 tuần. Sau tuần 3, nhóm có thể thay hướng kém triển vọng bằng một cải tiến có giả thuyết rõ ràng.
- Sản phẩm cuối: mã nguồn có thể chạy lại, cấu hình và checkpoint tốt nhất, bảng kết quả chung, biểu đồ quá trình học, video demo, báo cáo giải thích lựa chọn và hạn chế.
- Chưa đặt trước một tỷ lệ thắng hoặc thời gian cụ thể khi chưa có baseline và ngân sách máy. Cuối tuần 1, nhóm ghi mục tiêu định lượng sau khi biết tốc độ chạy thực tế.

## Hợp đồng chung trước khi tách hướng

Mọi hướng phải dùng cùng một bản môi trường màn 1-1, phiên bản thư viện, tập hành động, frame skip, giới hạn một episode và quy tắc kết thúc. PPO, DQN và A2C dùng cùng kích thước ảnh, grayscale/frame stack. Chốt những lựa chọn này trong `configs/common.yaml` hoặc tài liệu cấu hình tương đương; thay đổi sau đó phải có thí nghiệm đối chứng.

**Ngoại lệ Q-learning/SARSA dạng bảng:** Hai thuật toán không thể dùng trực tiếp toàn bộ ảnh làm khóa trạng thái một cách khả thi. B và C cùng định nghĩa một trạng thái rời rạc hóa nhỏ (ví dụ vị trí/độ cao/vận tốc và vật cản lân cận) trong tối đa 3–5 ngày làm việc; giữ cùng action set, epsilon-greedy, ngân sách và evaluator để so sánh hai quy tắc cập nhật. Ghi rõ đặc trưng lấy từ ảnh hay từ `info`/RAM: nếu dùng `info`/RAM, hai agent có thêm thông tin so với các mô hình học từ ảnh, nên chỉ báo cáo như baseline minh họa, không kết luận thuật toán tốt hơn từ phép so sánh trực tiếp. Nếu không vượt random baseline về tiến độ hoặc số trạng thái tăng quá nhanh, dừng thử nghiệm dạng bảng. Dù kết quả tốt, B chuyển sang DQN và C chuyển sang A2C từ tuần 2; Q-table không chuyển thẳng thành trọng số mạng ảnh của DQN.

**Double DQN là mốc tùy chọn:** chỉ bắt đầu sau khi DQN chuẩn đã chạy và được đánh giá ổn định. B phải kiểm tra thư viện có hỗ trợ hay phải viết phần cập nhật riêng, có kiểm chứng phép tính target trước khi train dài. Stable-Baselines3 DQN chuẩn không tích hợp Double DQN; không đổi nhãn một checkpoint DQN thành Double DQN.

Một lệnh đánh giá chung nhận đường dẫn checkpoint và cấu hình, xuất mỗi episode thành một hàng CSV: thuật toán, mã lần chạy, training seed, số frame train thực tế, cờ `flag_get`, số frame đến cờ nếu thắng, `x_pos` lớn nhất, lý do kết thúc, reward tổng và thời gian train. Không dùng reward train làm tiêu chí thắng.

**Thứ tự chọn mô hình:** (1) tỷ lệ lấy cờ, (2) median số frame đến cờ *trong các lượt thắng* khi tỷ lệ lấy cờ đã đủ tin cậy, (3) tài nguyên train. Luôn hiển thị cả số lần thất bại để một agent thắng hiếm hoi nhưng rất nhanh không đứng đầu sai lệch. Ghi kết quả theo từng checkpoint để thấy có thực sự cải thiện qua thời gian.

Đánh giá cùng một bộ điều kiện khởi đầu. Nếu môi trường và policy đều xác định, chạy lại cùng một khởi đầu chỉ cho cùng một quỹ đạo; dùng nhiều seed huấn luyện và/hoặc bộ khởi đầu khác nhau đã định trước, không coi các lượt lặp y hệt là mẫu độc lập. Vòng sàng lọc có thể ngắn; vòng so sánh cuối dùng ít nhất 3 seed train nếu tài nguyên cho phép và công bố rõ số lượt đánh giá.

## Chia việc

| Thành viên | Hướng nghiên cứu chính | Phần chung phụ trách | Bàn giao mỗi tuần |
| --- | --- | --- | --- |
| A | PPO: baseline, sau đó thử từng thay đổi về learning rate, rollout, entropy hoặc reward | Môi trường 1-1 và wrapper; tài liệu input/output | Script train PPO, cấu hình, checkpoint, log, giả thuyết và kết luận từng lần chạy |
| B | Q-learning dạng bảng trong 3–5 ngày đầu; DQN từ tuần 2; Double DQN nếu DQN chuẩn ổn định và còn thời gian | Script đánh giá, CSV kết quả và kiểm tra chỉ số; cùng C làm trạng thái rời rạc | Mã và kết luận Q-learning; script train DQN, cấu hình, checkpoint, log; phép kiểm chứng target và thí nghiệm Double DQN nếu triển khai |
| C | SARSA dạng bảng trong 3–5 ngày đầu, rồi A2C: baseline và thử rollout/parallel env | Tổng hợp thí nghiệm, biểu đồ, README chạy lại và video demo; cùng B làm trạng thái rời rạc | Mã và kết luận SARSA; từ tuần 2 là script train A2C, cấu hình, checkpoint, log, cập nhật bảng tiến độ |

Phần chung là trách nhiệm của cả nhóm: A/B/C lần lượt review code của người khác. Không chờ người phụ trách phần chung mới kiểm tra lỗi ảnh hưởng cả ba hướng.

Mỗi nhánh thuật toán có cùng giao diện `train --config ...` và `evaluate --checkpoint ... --config ...`; cấu hình và log lưu riêng, không sửa trực tiếp pipeline đánh giá để làm đẹp kết quả. Checkpoint lớn và log train lưu ngoài Git; trong repo lưu mã, cấu hình, bảng kết quả gọn và cách lấy checkpoint dùng cho demo.

## Mốc theo tuần

| Tuần | Việc chính | Điều kiện hoàn thành |
| --- | --- | --- |
| 1 | Cả nhóm chạy màn 1-1 và random baseline; A bắt đầu PPO; B/C cùng làm trạng thái rời rạc rồi thử Q-learning/SARSA trong tối đa 3–5 ngày | Lệnh đánh giá hoạt động; CSV có `flag_get`, frame, `x_pos`; có so sánh Q-learning/SARSA và quyết định giữ làm đối chứng phụ hay dừng |
| 2 | B triển khai DQN, C triển khai A2C, A train PPO; sửa lỗi pipeline chung và chốt ngân sách thí nghiệm | Có checkpoint PPO/DQN/A2C cùng định dạng; người khác chạy lại được mỗi hướng; ghi rõ đặc trưng riêng của Q-learning/SARSA |
| 3 | Lặp baseline với seed khác; phân tích các đoạn chết hoặc mắc kẹt; quyết định giữ hay thay hướng A2C ở vòng sau và có thử Double DQN không | Báo cáo giữa kỳ chỉ ra hướng nào có tiến bộ và lý do giữ/đổi hướng |
| 4–5 | Tối ưu từng hướng bằng thí nghiệm một thay đổi mỗi lần; nếu DQN ổn định và đủ nguồn lực, thử Double DQN với phép tính target đã kiểm chứng | Mỗi thay đổi có cấu hình gốc, cấu hình mới, kết quả và chi phí train |
| 6 | Chọn 1–2 hướng tốt nhất; chạy xác nhận với ngân sách và điều kiện đánh giá đã khóa | Bảng so sánh cuối có tỷ lệ lấy cờ, median frame thắng, số lần thất bại, tiến độ và chi phí |
| 7 | Tích hợp lệnh demo một lần chạy; biểu đồ, video, báo cáo; chạy lại từ máy/thư mục sạch nếu có thể | Người không viết hướng đó vẫn chạy được checkpoint cuối theo README |
| 8 | Đóng băng phiên bản nộp; mỗi người tự trình bày và chạy demo toàn bộ hệ thống | Cả ba trả lời được câu hỏi về môi trường, 3 thuật toán, reward, chỉ số và giới hạn kết quả |

## Quy tắc thí nghiệm và điểm quyết định

- Ghi **số frame môi trường thực tế** thay vì chỉ `total_timesteps`: frame skip hoặc số môi trường song song có thể làm các con số khó so sánh. Đồng thời ghi thời gian train để thấy chi phí thực dụng.
- Mỗi lần chạy ghi seed, commit, cấu hình, phần cứng, thời điểm bắt đầu/kết thúc và checkpoint được chọn. Không chọn checkpoint bằng bộ đánh giá cuối rồi lại báo kết quả trên chính bộ đó như kiểm tra độc lập.
- Nếu đến cuối tuần 3 cả ba hướng đều chưa tiến gần cờ, ưu tiên sửa môi trường, reward, tập hành động và quan sát qua video rollout. Không tăng số thuật toán khi nền tảng chung chưa học được.
- Nếu một hướng đã thắng nhưng chậm, thử cải thiện riêng tốc độ và giữ đối chứng với checkpoint thắng ổn định. Một thay đổi giảm frame nhưng làm tỷ lệ thắng giảm mạnh chưa được coi là tiến bộ.
- Nếu tài nguyên chỉ đủ chạy một job nặng, vẫn phát triển ba hướng song song về mã và phân tích; chia lịch GPU theo các lượt train đã thống nhất, tránh ba người cùng chiếm máy.

## Bảo đảm mọi thành viên hiểu dự án

- Họp kỹ thuật ngắn mỗi tuần: mỗi người trình bày một thí nghiệm gồm giả thuyết, cấu hình, đồ thị, video thất bại và bước tiếp theo.
- Mỗi thay đổi quan trọng cần một người khác review; đổi cặp review qua các tuần. Tuần 5, mỗi người chạy và giải thích ít nhất một hướng không do mình viết.
- Trước kiểm tra, cả ba lần lượt tự chạy demo và trả lời: trạng thái/hành động/reward là gì; SARSA và Q-learning khác nhau ở target cập nhật nào; vì sao dạng bảng cần trạng thái nhỏ; DQN thêm mạng, replay buffer và target network để làm gì; PPO/A2C cập nhật mô hình ra sao; Double DQN khác DQN chỗ nào nếu đã triển khai; vì sao chọn agent cuối; tỷ lệ phá đảo và thời gian được đo thế nào; agent còn thua ở đâu.
- Báo cáo cuối ghi rõ đóng góp của từng người **và** quyết định chung. Không dùng việc chia ba thuật toán để biến kiến thức thành ba phần tách biệt.
