# Super Mario Bros - Reinforcement Learning Project

Dự án nghiên cứu và huấn luyện tác tử (Agent) chơi game **Super Mario Bros** sử dụng các thuật toán Học tăng cường (Reinforcement Learning - RL) như PPO, DQN với **Stable-Baselines3** và **Gymnasium**.

---

## Cấu trúc thư mục dự án

```text
rl-project/
├── .gitignore             # Khai báo các file/thư mục không commit lên Git (.venv, runs, v.v.)
├── .python-version        # Khóa phiên bản Python chuẩn (Python 3.13)
├── pyproject.toml         # Cấu hình dự án và dependencies cho `uv`
├── uv.lock                # File khóa chính xác 100% phiên bản gói cho mọi nền tảng (uv)
├── requirements.txt       # Danh sách dependencies cho người dùng pip tiêu chuẩn
├── test_mario.py          # Script kiểm tra môi trường và render game
└── README.md              # Tài liệu hướng dẫn dự án
```

---

## Yêu cầu tiên quyết (Prerequisites)

- **Python**: Phiên bản khuyến nghị là **Python 3.13** (hoặc 3.11).  
  *(Lưu ý: Tránh dùng Python 3.14 vì các thư viện C++ như Pygame/PyTorch chưa có pre-built binary wheel trên Windows).*
- **Phần cứng**: Khuyến nghị có GPU NVIDIA (CUDA 12+) để tăng tốc độ huấn luyện mô hình mạng nơ-ron (CNN).

---

## Hướng dẫn thiết lập môi trường

Chọn **một trong hai cách** thiết lập dưới đây:

### Cách 1: Sử dụng `uv` 

`uv` tự động quản lý phiên bản Python, đồng bộ đúng 100% phiên bản dependencies thông qua file `uv.lock`.

1. **Cài đặt `uv`** (nếu máy chưa có):
   - **Windows (PowerShell)**:
     ```powershell
     powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
     ```
   - **macOS / Linux**:
     ```bash
     curl -LsSf https://astral.sh/uv/install.sh | sh
     ```

2. **Khởi tạo và đồng bộ môi trường ảo:**
   Tại thư mục gốc của dự án, chạy:
   ```powershell
   uv sync
   ```
   *(Lệnh này sẽ tự động tải Python 3.13 nếu máy chưa có, tạo `.venv` và cài đặt toàn bộ thư viện).*

3. **Chạy thử chương trình:**
   ```powershell
   uv run test_mario.py
   ```

---

### Cách 2: Sử dụng `venv` & `pip` 

1. **Tạo môi trường ảo với Python 3.13:**
   - **Windows (PowerShell)**:
     ```powershell
     py -3.13 -m venv .venv
     ```
   - **macOS / Linux**:
     ```bash
     python3.13 -m venv .venv
     ```

2. **Kích hoạt môi trường ảo:**
   - **Windows (PowerShell)**:
     ```powershell
     .\.venv\Scripts\Activate.ps1
     ```
     *(Nếu gặp lỗi script execution policy, mở PowerShell quyền Admin và chạy: `Set-ExecutionPolicy RemoteSigned -Scope CurrentUser`)*
   - **macOS / Linux**:
     ```bash
     source .venv/bin/activate
     ```

3. **Cài đặt các thư viện từ `requirements.txt`:**
   ```powershell
   pip install -r requirements.txt
   ```

4. *(Tùy chọn cho GPU NVIDIA)*: Cài PyTorch hỗ trợ CUDA để tận dụng GPU:
   ```powershell
   pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
   ```

5. **Chạy thử chương trình:**
   ```powershell
   python test_mario.py
   ```

---

## Kiểm tra môi trường hoạt động

Chạy script kiểm tra để đảm bảo giao diện game Mario và các phím điều khiển hoạt động trơn tru:

```powershell
python test_mario.py
```

Nếu một cửa sổ game NES Mario xuất hiện và Mario thực hiện các bước nhảy/chạy ngẫu nhiên, bạn đã thiết lập môi trường thành công!

---

## Theo dõi quá trình huấn luyện với TensorBoard

Sau khi bắt đầu train mô hình RL, khởi động TensorBoard để theo dõi reward curve và episode length:

```powershell
tensorboard --logdir runs
```
Mở trình duyệt tại: [http://localhost:6006](http://localhost:6006)

---

## Quy định làm việc nhóm trên Git

1. **Tuyệt đối không commit**:
   - Thư mục môi trường ảo `.venv/`
   - File logs huấn luyện `runs/`, `logs/`
   - File model checkpoint dung lượng lớn `*.pth`, `*.pt`, `*.zip`
   *(Các thư mục này đã được khai báo trong `.gitignore`).*
2. **Khi thêm thư viện mới**:
   - Nếu dùng `uv`: Chạy `uv add <ten_thu_vien>` rồi commit cả `pyproject.toml` và `uv.lock`.
   - Cập nhật lại `requirements.txt` bằng `pip freeze > requirements.txt` hoặc bổ sung thủ công.
