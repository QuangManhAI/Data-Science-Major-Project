# Antigravity (Gemini) · hoi-ve-slide-vuong

- **Thời gian:** 2026-12-24 15:41 → 2026-12-24 16:15 (+07:00)
- **Phiên:** `fd65875c` · 2 tin nhắn của Mạnh
- Trích nguyên văn; đã lược lệnh và kết quả công cụ.

---

## Mạnh · 2026-12-24 15:41

trong slide vuong_slide.html và: Một bước    0,2 s (5 Hz) thì cái này nghĩa là gì ?

## Gemini · 2026-12-24 15:42

Trong [vuong_slide.html](file:///Users/quangmanh/Project/Data-Science-Major-Project-latest/presentation/vuong_slide.html#L644), dòng **“Một bước: 0,2 s (5 Hz)”** là **chu kỳ (và tần số) ra quyết định** của vòng lặp Reinforcement Learning (RL):

### 1. Ý nghĩa của con số
* **0,2 s (200 ms / bước):** Thời gian của 1 bước quyết định (*timestep* $t \to t+1$).
* **5 Hz (5 lần / giây):** Tần số điều khiển của robot, vì $1\text{ giây} / 0,2\text{ giây} = 5\text{ bước mỗi giây}$.

### 2. Điều gì diễn ra trong mỗi bước 0,2 s?
Theo sơ đồ vòng lặp ở [vuong_slide.html](file:///Users/quangmanh/Project/Data-Science-Major-Project-latest/presentation/vuong_slide.html#L625-L648) và phần định nghĩa Policy ở [vuong_slide.html](file:///Users/quangmanh/Project/Data-Science-Major-Project-latest/presentation/vuong_slide.html#L766-L771), cứ **mỗi 0,2 giây** robot lặp lại đúng 1 chu trình:
1. Nhận **State $s_t$** (vector 59 chiều: vật cản, vị trí người, trạng thái nhiệm vụ…).
2. Mạng Policy $\pi_\theta(a \mid s)$ suy luận (`< 1 ms`) và xuất ra **Action $a_t$** gồm 4 lệnh: tốc độ đi ($v$), tốc độ xoay ($\omega$), góc đầu camera (`pitch`), và có lên tiếng hay không (`ask`).
3. Môi trường mô phỏng thực thi lệnh đó trong 0,2 s, rồi trả về trạng thái kế tiếp ($s_{t+1}$) và điểm thưởng/phạt (**Reward $r_{t+1}$**).

### 3. Liên hệ với các thông số khác trên slide (dùng khi giải thích/trả lời hỏi đáp)
* **Một episode = 480–700 s** ([vuong_slide.html](file:///Users/quangmanh/Project/Data-Science-Major-Project-latest/presentation/vuong_slide.html#L645)): Với 5 bước/giây, một ca trực kéo dài khoảng **2.400 – 3.500 bước** ra quyết định.
* **Các mức thưởng/phạt theo bước** ([vuong_slide.html](file:///Users/quangmanh/Project/Data-Science-Major-Project-latest/presentation/vuong_slide.html#L705)): Ví dụ phạt *“Đẩy vào người, mỗi bước −0,2”* nghĩa là cứ đẩy vào người 1 giây (5 bước) thì bị trừ $5 \times (-0,2) = -1$ điểm.
* **Vì sao 5 Hz hợp lý:** Với robot dẫn đường đi tốc độ người đi bộ (~0,5–1 m/s), cập nhật hành động 5 lần/giây là đủ mượt để né người và điều chỉnh hướng, trong khi thời gian suy luận của mạng chỉ `< 1 ms` ([vuong_slide.html](file:///Users/quangmanh/Project/Data-Science-Major-Project-latest/presentation/vuong_slide.html#L563)) nên chạy hoàn toàn theo thời gian thực (*real-time*).

## Mạnh · 2026-12-24 16:15

Vật cản    12    Depth 5 vùng phía trước; nhớ vật cản 8 s, gợi ý thoát kẹt 

giải thích cái này giúp tôi

## Gemini · 2026-12-24 16:15

Trong vector trạng thái **State 59 chiều** của robot ([vuong_slide.html](file:///Users/quangmanh/Project/Data-Science-Major-Project-latest/presentation/vuong_slide.html#L663)), nhóm **Vật cản** chiếm **12 chiều**, gồm 3 phần ghép lại (`5 + 6 + 1 = 12`):

### 1. Depth 5 vùng phía trước (5 chiều)
* Lấy từ [hospital_env_pure_vision_v2.py](file:///Users/quangmanh/Project/Data-Science-Major-Project-latest/src/training/hospital_env_pure_vision_v2.py#L14-L53): camera độ sâu phía trước có góc nhìn ngang khoảng **86,4°**, tầm đo **4 m** (15 tia chia thành **5 vùng** từ trái sang phải, mỗi vùng 3 tia).
* Mỗi chiều là một số trong `[0, 1]` biểu thị mức độ sát vật cản (tường, đồ đạc, người): **`0`** = trống hoàn toàn trong 4 m, **`1`** = đang chạm sát.

### 2. Nhớ vật cản 8 s (6 chiều)
* Lấy từ [local_memory.py](file:///Users/quangmanh/Project/Data-Science-Major-Project-latest/src/training/local_memory.py#L1-L35) và [hospital_env_engage_v3.py](file:///Users/quangmanh/Project/Data-Science-Major-Project-latest/src/training/hospital_env_engage_v3.py#L24-L25):
* **Vấn đề:** Camera chỉ thấy ~86° phía trước; khi robot quay đầu đi (ví dụ vừa dẫn bệnh nhân vào phòng xong rồi quay ra cửa), người hoặc đồ vật vừa thấy sẽ rơi vào điểm mù và robot dễ đâm phải.
* **Cách xử lý:** Robot kết hợp dữ liệu depth trước đó với odometry để **nhớ vị trí vật cản trong 8 giây gần nhất** (sau 8 s thì quên vì người có thể đã di chuyển), rồi quy về độ gần `[0, 1]` trong phạm vi 2 m ở **6 vùng ngoài tầm camera** *(bên trái, sau trái, lưng trái, lưng phải, sau phải, bên phải)*.

### 3. Gợi ý thoát kẹt (1 chiều)
* Lấy từ [local_memory.py](file:///Users/quangmanh/Project/Data-Science-Major-Project-latest/src/training/local_memory.py#L25-L29) và [hospital_env_engage_v3.py](file:///Users/quangmanh/Project/Data-Science-Major-Project-latest/src/training/hospital_env_engage_v3.py#L26-L27):
* Nếu robot ra lệnh đi tới (`> 0,15 m/s`) nhưng thực tế gần như không nhúc nhích (`< 0,05 m/s`) trong **0,4 s**, hệ thống nhận biết robot đang bị kẹt.
* Khi đó chiều này bật tín hiệu trong **2,2 s** (bình thường bằng `0`), mang dấu **`+` hoặc `−`** để gợi ý hướng nên xoay (`+` quay trái, `−` quay phải), giúp policy chủ động xoay thoát kẹt thay vì đâm mãi vào góc tường hay người đứng chắn.

> **Tóm gọn khi thuyết trình:** Thay vì dùng LiDAR 360°, robot chỉ dùng camera độ sâu phía trước (5 chiều), bù điểm mù bằng bộ nhớ vật cản ngắn hạn 8 giây cho 6 hướng xung quanh (6 chiều), và thêm 1 tín hiệu báo kẹt kèm hướng xoay (1 chiều) → tổng cộng **12 chiều** để tránh va chạm.
