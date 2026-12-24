# Hướng dẫn đọc & giải thích toàn bộ hình ảnh, sơ đồ và biểu đồ trong slide

Tài liệu này đi theo đúng thứ tự **23 slide** của [slides_10p_standalone.html](./slides_10p_standalone.html), tập trung vào các slide có ảnh minh họa, sơ đồ kiến trúc (SVG), biểu đồ thanh (CSS), biểu đồ matplotlib và 4 bộ biểu đồ chi tiết 3 góc nhìn (mở từ các nút xem chi tiết trên slide 8, 13, 17).

Mỗi mục đều trả lời ba câu hỏi chính:
1. **Hình/biểu đồ thể hiện gì** (trục, đơn vị, màu sắc, thành phần).
2. **Con số trọng tâm cần nhìn** (điểm nổi bật đọc nhanh trong 5 giây).
3. **Ý nghĩa phân tích & gợi ý giải thích khi báo cáo** (vì sao có kết quả đó, đánh đổi thiết kế là gì).

---

## Slide 1 — Trang bìa: Robot trợ lý dẫn đường bệnh viện

- **Ảnh chính:** Ảnh chụp trực tiếp trong môi trường mô phỏng `Godot 4.7.2` khi robot đang dẫn một bệnh nhân về phía thang máy.
- **Ý nghĩa:** Cho người xem thấy ngay bối cảnh thật của hệ thống: hành lang bệnh viện 3D, robot có bánh xe/màn hình và nhân vật bệnh nhân di chuyển phía sau.

*(Slide 2 "Nhóm thực hiện" và Slide 3 "Lý do chọn đề tài" chỉ gồm văn bản/bố cục trình bày, không có biểu đồ hay ảnh kỹ thuật.)*

---

## Slide 4 — Bài toán và kiến trúc hệ thống (Sơ đồ SVG)

- **Sơ đồ thể hiện gì:** Kiến trúc vòng kín gồm 4 cột nối tiếp từ trái sang phải:
  1. **Cảm biến (Godot):** Camera trước `640×480` (FOV `70°`), camera sau bám bệnh nhân, LiDAR 2D / depth vật cản `≤ 4 m`, micro giọng nói (VAD + hướng giọng).
  2. **Nhận thức (Perception):** `Vision (:8765)` gồm YOLO26 + YuNet + OSNet; `ASR (:8766)` chạy Gipformer-1.5 INT8 trên CPU (`~62 ms`, `0 MB VRAM`); `NLU` chạy PhoBERT v3.1 ONNX kèm luật cấp cứu ưu tiên trước.
  3. **Quyết định (Decision):** `RL Policy (:8768)` là mạng PPO Actor-Critic (`State 59D → Action 4D`, chạy `5 Hz`, suy luận `< 1 ms`); `Dialogue Policy` chọn 1 trong 8 hành động từ 83 câu mẫu đã duyệt (không dùng LLM sinh tự do để tránh bịa thông tin phòng/khoa).
  4. **Hành động (Godot):** Bánh xe (`v ≤ 0,8 m/s`, `ω ∈ ±1,2 rad/s`), góc ngẩng/cúi đầu camera (`−15° … +30°`) và `TTS (:8767)` bằng VieNeu-TTS có cache SHA-1.
- **Ý nghĩa phân tích:** Tách riêng các dịch vụ AI qua WebSocket/cổng độc lập giúp dễ thay thế từng mô-đun (ví dụ đổi `v6 ↔ M2 ↔ T2b` hoặc `PhoASR ↔ Gipformer`) mà không phải viết lại toàn bộ hệ thống. Việc đưa ASR + NLU về CPU (`0 MB VRAM`) chừa toàn bộ VRAM cho Godot và YOLO26.

---

## Slide 5 — Bài toán RL: State và Action (Sơ đồ SVG)

- **Sơ đồ thể hiện gì:** Vòng lặp chuẩn Agent–Environment của học tăng cường:
  - Mỗi bước `0,2 s` (`5 Hz`), môi trường trả về trạng thái `s_t` và phần thưởng `r_t`; Policy `π_θ(a | s)` xuất hành động `a_t`.
  - Một episode tương ứng một ca trực dài `480–700 s`, hệ số chiết khấu `γ = 0,995` (coi trọng kết quả dài hạn của cả ca).
- **Ý nghĩa cấu trúc State 59 chiều:** Không đưa ảnh thô vào mạng RL mà nén thành vector ngữ nghĩa gồm 5 nhóm: Vật cản (`12`), Con người (`25`), Nhiệm vụ (`10`), Giọng nói (`6`), Bản thân robot (`6`). Nhờ vậy mạng Actor-Critic rất nhẹ (~49k tham số), suy luận `< 1 ms` và dễ chuyển giữa simulator Python 2D và Godot 3D.

---

## Slide 6 — Reward và mạng nơ-ron (Sơ đồ SVG)

- **Sơ đồ thể hiện gì:** Kiến trúc **Actor-Critic** gồm 2 nhánh MLP tách biệt, mỗi nhánh 2 lớp ẩn `128` nơ-ron dùng hàm kích hoạt `tanh`:
  - **Actor (Policy):** nhận `State 59D` → xuất trung bình `μ` (`4` chiều) và độ lệch chuẩn `σ` học được. Khi huấn luyện, hành động lấy mẫu từ `𝒩(μ, σ)` để khám phá; khi chạy thật, lấy tất định `a = tanh(μ)`.
  - **Critic (Value):** nhận `State 59D` → xuất 1 số vô hướng `V(s)` để tính advantage qua GAE (chỉ dùng lúc huấn luyện, không chạy lúc suy luận).
- **Ý nghĩa phân tích về Reward:** Biểu đồ/bảng thưởng phạt đi kèm giải thích vì sao phải sửa hàm thưởng (ban đầu thưởng theo từng bước khi dẫn khiến robot đi chậm `0,27 m/s` để "câu điểm" — hiện tượng *reward hacking*). Sau khi chuyển trọng tâm sang phần thưởng kết quả (`+10` dẫn xong / gọi nhân viên, phạt đứng yên `−2`, bỏ cuộc `−3`), robot đạt `6/6` người ở `50` ca với `0` va chạm trong Python.

---

## Slide 7 — Policy đang dùng và cách huấn luyện (Ảnh kép Python 2D & Godot 3D)

- **Ảnh minh họa thể hiện gì:** Đặt cạnh nhau 2 môi trường huấn luyện trong quy trình 2 giai đoạn:
  - **Python 2D:** Môi trường mô phỏng phẳng giúp chạy nhanh gấp `10–50×` so với Godot 3D, phù hợp luyện các nhiệm vụ dài (chờ bệnh nhân, đi qua cửa hẹp, quay lại hỏi).
  - **Godot 3D:** Môi trường có phối cảnh camera thật, vật lý va chạm 3D, độ trễ YOLO/Re-ID và luồng giọng nói thật.
- **Con số trọng tâm:** Policy tốt nhất từ Python khi đưa thẳng vào Godot chỉ đạt `0,4` điểm `score`, nhưng sau `52` lần cập nhật tinh chỉnh trực tiếp trong Godot (~`6` giờ, `340k` bước) tăng vọt lên **`25,9`**.
- **Ý nghĩa phân tích:** Khẳng định chiến lược "pretrain nhanh ở 2D, fine-tune ở 3D" tiết kiệm thời gian huấn luyện nhưng vẫn bù được khoảng cách vật lý/cảm biến (sim-to-real trong nội bộ mô phỏng).

---

## Slide 8 — Dữ liệu huấn luyện RL: 3 góc nhìn

### A. Biểu đồ hiển thị trực tiếp trên slide (`Mutual Information → Score`)
- **Biểu đồ thể hiện gì:** Biểu đồ cột ngang xếp hạng 6 biến thống kê theo **Mutual Information (MI, đơn vị nats)** với điểm tổng hợp `score` trên `n = 59` ca đánh giá Godot hợp lệ (`EXP-01` + `EXP-02`). Cột màu vàng đậm là nhóm ảnh hưởng mạnh nhất (`≥ 0,55`).
- **Vì sao dùng Mutual Information thay vì chỉ nhìn tương quan tuyến tính?** MI đo được cả quan hệ tuyến tính lẫn phi tuyến (ví dụ ca kẹt góc làm `score` tụt đột ngột).
- **Con số trọng tâm:**
  - `Helped` (số người giúp được): **`0,807`** (Spearman `score` vs `helped` = **`+0,77`**)
  - `Return` (tổng reward): **`0,793`**
  - `Stagnation` (đứng yên/kẹt): **`0,596`** (Spearman `score` vs kẹt = **`−0,83`**)
  - `Task started` (nhận ca): `0,452`
  - `Steps` (số bước): `0,373`
  - `Collisions` (va chạm đơn lẻ): `0,142`
- **Ý nghĩa phân tích:** `score` thực sự bị chi phối bởi 3 mục tiêu cốt lõi là giúp được bệnh nhân, tổng reward và tránh đứng yên kẹt góc — tức công thức đánh giá khớp chặt với mục tiêu điều khiển.

### B. 4 biểu đồ chi tiết khi mở nút *"Xem chi tiết phân tích RL (4 biểu đồ)"* (`rl_3lens_data_overview.png`)
1. **Top-left — Phân phối `Score` mỗi ca (Histogram + KDE, `n = 59`):** Đường đỏ nét đứt là trung bình (`Mean = −0,95`), đường xanh nét chấm là trung vị (`Med = 3,00`). Đuôi dài bên trái kéo xuống tới `−119` (`skew = −2,26`, `kurt = +6,08`) do một số ít ca kẹt hoặc hỏi thừa liên tục ở bản đồ lạ.
2. **Top-right — Phân phối `Step Reward` (`N = 4.096` bước rollout ngẫu nhiên):** Hai cụm chính quanh `−0,1` (bước di chuyển/phạt thời gian nhẹ) và `−1,0` (bước va chạm/phạt), có đuôi âm tới `−3,13` (`Mean = −0,39`, `Med = −0,10`, `skew = −1,26`).
3. **Bottom-left — Ma trận tương quan Spearman giữa 7 chỉ số ca trực:** Màu đỏ đậm là tương quan thuận mạnh, xanh đậm là tương quan nghịch mạnh. Điểm cần nhấn mạnh: `Score` tương quan nghịch rất mạnh với `Kẹt` (`−0,83`) và `Số bước` (`−0,67`), thuận mạnh với `Return` (`+0,86`) và `Helped` (`+0,77`), trong khi `Va chạm` đơn lẻ chỉ ở mức `−0,27`.
4. **Bottom-right — Biểu đồ MI dự báo `Score`:** Chính là biểu đồ đã trích lên slide chính.
- **Chú thích dưới đáy hình (độ phủ tín hiệu 59 chiều):** Trên rollout ngẫu nhiên `4.096` bước (`float32`, `944,0 KB`, `0 NaN`), các nhóm không gian hoạt động bình thường (`Vật cản 50%`, `Con người 36%`, `Nhiệm vụ 20%` khác 0). Hai nhóm `Giọng nói` và `Robot` bằng `0%` vì bài lấy mẫu chạy ngẫu nhiên không bật lượt thoại — đây là hiện tượng bình thường ở chế độ không đầu não, không phải lỗi mất dữ liệu.

---

## Slide 9 — Thả policy vào bệnh viện chưa từng thấy

- **Ảnh mặt bằng:** Bản đồ tầng một bệnh viện kiểm tra `T4` (`26 × 22 m`), có hành lang chữ L, ngã ba chữ T và vị trí thang máy khác hoàn toàn bản đồ huấn luyện `T0`.
- **Ý nghĩa phân tích đi kèm bảng:** Khi đưa thẳng (*zero-shot*) sang `T4`, số người giúp được giảm `57%` (`score = −5,00`). Sau `30` ca *few-shot* (`~65.500` bước) trên `T4`, `score` trên `T4` lên `+4,62`, và bất ngờ hơn là khi quay lại `T0`, `score` tăng từ `−37,67` lên **`+14,17`** (giảm hỏi thừa từ `27,67` xuống `3,00` lần/ca). Điều này cho thấy fine-tune trên bản đồ đa dạng hơn giúp policy bỏ thói quen hỏi lặp máy móc chứ không bị "quên kiến thức cũ" (*catastrophic forgetting*).

---

## Slide 10 — Digital Twin: đưa người Việt thật vào bệnh viện ảo

- **3 ảnh quy trình A / B / C:**
  - **A (Dựng đầu — Video 1):** Object Capture tạo mesh + texture 4K, sau đó khớp lưới chuẩn qua `68` landmark (sai số `≤ 0,2 mm`).
  - **B (Dựng thân & gắn xương — Video 2):** Tách mask người từng khung, cắt khối *Visual Hull* (`≤ 5 px`), ghép đầu bằng ICP (`≤ 5 mm`) và gắn `20` xương cơ bản.
  - **C (Vào Godot):** Chuẩn hóa lên `81` xương để dùng chung toàn bộ animation đi/đứng/vẫy tay trong Godot.
- **Ý nghĩa phân tích:** Việc tạo 8 Digital Twin của thành viên Việt Nam giúp kiểm tra trực tiếp Sim2Real bằng đúng người thật, thay vì chỉ dựa vào mô hình 3D có ngoại hình và trang phục phương Tây.

---

## Slide 11 — Twin đo được điều trước đây không thấy

- **Ảnh lưới đối chiếu trên cùng (Lạc, 2 m, 6 hướng):** Hàng trên là ảnh chụp thật, hàng dưới là ảnh Digital Twin trong Godot ở đúng cùng khoảng cách `2 m` và 6 góc quay (`−90°, −45°, 0°, 45°, 90°, 180°`).
- **3 ảnh nhân vật phía dưới (Hà, Nhật, Thuần):** Minh họa sự đa dạng ngoại hình, trang phục và giới tính của các Twin khác nhau.
- **Ý nghĩa phân tích:**
  - Cho phép **chứng minh Re-ID chuyển giao sang người thật**: đăng ký bằng ảnh Twin trong Godot vẫn nhận đúng người thật (OSNet `100%` với Hà và Lạc; `Rank-1 = 86,4%` trên 5 người chỉ với 3 khung Godot).
  - Làm lộ ra lỗi nghiêm trọng mà trước đây không thấy: YOLO fine-tune chỉ trên Godot chỉ bắt được Hà ở **`3,3%`** số ảnh thật, trong khi bản gốc COCO bắt gần `100%`.

---

## Slide 12 — Vision: phát hiện người và bám đúng bệnh nhân

- **Ảnh HUD camera trước trong Godot:** Cho thấy góc nhìn của robot tại sảnh kèm bounding box phân biệt rõ `patient` và `doctor`.
- **Ý nghĩa phân tích:** Kết hợp YOLO26n (`92,6%` mAP@50 trên 884 ảnh test Godot, `5,4 ms/ảnh` trên RTX 3050, bỏ được bước NMS) với Re-ID toàn thân `OSNet` để giải quyết hai giới hạn của nhận diện khuôn mặt: ở xa `4–6 m` mặt quá nhỏ (`10–20 px`) và khi dẫn đường bệnh nhân hay quay lưng (nhận mặt tụt xuống `0–1%`, còn OSNet đạt **`99%`** Rank-1).

---

## Slide 13 — Dữ liệu Vision (YOLO26): 3 góc nhìn

### A. Biểu đồ hiển thị trực tiếp trên slide (`Khoảng cách × Detector`)
- **Biểu đồ thể hiện gì:** Bản đồ nhiệt (*heatmap*) thể hiện tỉ lệ phát hiện người (`%`) của 3 mô hình trên lưới `683` ảnh thật của `11` người:
  - Hàng 1: `v6 (Sim)` — chỉ học ảnh mô phỏng Godot.
  - Hàng 2: `M2 (Lai)` — học kết hợp mô phỏng + ảnh thật.
  - Hàng 3: `T2b (Thật)` — chỉ học ảnh thật.
  - Cột: 7 cự ly từ **`1,0 m`** tới **`6,0 m`**. Màu xanh càng đậm = tỉ lệ phát hiện càng cao.
- **Con số trọng tâm:**
  - Ở `1,0–2,0 m`: `v6` chỉ đạt `69,2% / 91,7% / 69,5%`, trong khi `T2b` đạt **`100,0%`**.
  - Ở `6,0 m` (khoảng cách khó nhất): `v6` tụt xuống `56,9%`, `M2` còn `69,2%`, nhưng `T2b` vẫn giữ **`95,4%`**.
  - Spearman giữa khoảng cách và tỉ lệ phát hiện là **`ρ = −0,53`** (`MI = 0,01`): càng xa càng khó bắt, nhưng mức giảm của `T2b` rất nhỏ.
- **Ý nghĩa phân tích:** Chứng minh khoảng cách là yếu tố làm suy giảm detector mạnh hơn nhiều so với góc quay người, và cho thấy lý do chọn `T2b` khi chạy môi trường thật lẫn ngoài hành lang xa.

### B. 4 biểu đồ chi tiết khi mở nút *"Xem chi tiết phân tích Vision (4 biểu đồ)"* (`vision_3lens_data_overview.png`)
1. **Top-left — Phân bố lớp và split của `bushle v4`:** `train = 2.363`, `val = 500`, `test = 700` ảnh (`3.563` ảnh tổng). Tổng `2.962` box `patient` và `2.061` box `doctor` (`P/D = 1,44×` — mất cân bằng nhẹ nhưng chấp nhận được). Có `550` ảnh rỗng (*negative*) giúp mô hình không báo giả vào tường/xe lăn và `102` ảnh dọc.
2. **Top-right — Boxplot tỉ lệ phát hiện trên `11` người thật:** Mỗi chấm là 1 người. `v6` phân tán rất rộng (`μ = 62,2%`, `Med = 73,3%`, người thấp nhất chỉ `8,3%`), `M2` gom gọn hơn (`μ = 88,8%`, `Med = 100,0%`, `skew = −1,49`), còn `T2b` gần như dồn sát `100%` (`μ = 97,9%`, `Med = 100,0%`, `skew = −2,85`, duy nhất 1 ngoại lệ ở `77,2%` là ảnh đêm ngược sáng).
3. **Bottom-left — Heatmap khoảng cách × detector:** Chính là biểu đồ trên slide 13.
4. **Bottom-right — Heatmap góc nhìn (`−90°` đến `180°`) × detector:** Cho thấy góc quay lưng (`180°`) là góc khó nhất đối với `v6` (`44,8%`) và `M2` (`84,5%`), trong khi `T2b` vẫn giữ `94,8%` (`ρ` của `|angle|` = `−0,27`, `MI = 0,00`, yếu hơn nhiều so với yếu tố khoảng cách).

---

## Slide 14 — Sim2Real: ba detector cho ba trường hợp

- **Biểu đồ thanh (CSS bar chart):** So sánh 3 màu (`xám = v6 sim`, `xanh ngọc = M2 lai`, `vàng cam = T2b thật`) trên 4 thước đo:
  - **Ảnh thật Hale485 (`139` ảnh, mAP@50):** `v6` sụp hoàn toàn (`5,8`), `M2` lên `88,7`, `T2b` cao nhất **`93,4`**.
  - **`bushle v4` (`663` ảnh, mAP@50):** `v6` chỉ `19,8`, `M2` `74,2`, `T2b` **`82,7`**.
  - **Mô phỏng Godot (`884` ảnh, mAP@50):** `v6` (`93,9`) và `M2` (`94,3`) cao nhất vì biết rõ miền sim, còn `T2b` chỉ `52,0` trên nhân vật đồ họa cũ.
  - **Ảnh thật nhóm ở `6 m`:** `T2b` **`95,4%`** vs `M2` `69,2%` vs `v6` `56,9%`.
- **Ảnh gallery (bên phải):** Ví dụ thực tế chụp ở `5 m` buổi tối — chỉ có `T2b` bắt được người.
- **Ý nghĩa phân tích:** Không có một mô hình tốt nhất cho *ảnh đồ họa cũ* lẫn *ảnh thật* cùng lúc; nhưng khi nhân vật mô phỏng là Digital Twin (Slide 15), `T2b` lại thắng tuyệt đối ở cả vòng lặp kín lẫn ảnh thật.

*(Slide 15 "Kiểm chứng vòng kín" là bảng kiểm định hoán vị, Slide 16 "Giọng nói tiếng Việt: chuỗi xử lý" là sơ đồ pipeline dạng thẻ.)*

---

## Slide 17 — Dữ liệu Giọng nói (ASR & NLU): 3 góc nhìn

Slide này ghép 2 thẻ song song: **ASR** bên trái, **NLU** bên phải.

### A. Thẻ trái — ASR (`Gold Speaker-Disjoint`)
- **Biểu đồ trực tiếp (`duration_s` Histogram + KDE, `n = 1.466`):**
  - Cột mờ + đường cong mượt màu xanh ngọc thể hiện mật độ phân bố thời lượng clip WAV sau cắt lặng và chuẩn hóa.
  - Đường đỏ nét đứt là **Mean (`3,03 s`)**, đường xanh dương nét chấm là **Median (`2,88 s`)**.
  - Phân bố hơi lệch phải (`skew = +0,85`, `kurt = +1,01`, `std = 1,09 s`), phù hợp với câu hỏi chỉ đường ngắn thường gặp trong bệnh viện (~2–4 s, vài câu mô tả triệu chứng dài tới ~9 s).
- **4 biểu đồ chi tiết khi mở nút *"Xem chi tiết ASR (4 biểu đồ)"* (`asr_3lens_data_overview.png`):**
  1. **Top-left — Thời lượng clip (`duration_s`):** Biểu đồ trên slide 17.
  2. **Top-right — Tốc độ nói (`speaking_rate`, từ/giây):** Rất gần phân phối chuẩn đối xứng (`Mean = 2,92`, `Med = 2,89`, `skew = +0,23`, `kurt = +0,26`), cho thấy dữ liệu từ 23 người nói không bị thiên lệch quá nhanh hoặc quá chậm.
  3. **Bottom-left — Ma trận tương quan Spearman:** `Số từ` và `Số ký tự` tương quan rất cao (`+0,96`), `Thời lượng` tương quan vừa với `Số từ` (`+0,67`) và nghịch với `Tốc độ nói` (`−0,37`). `RMS dBFS` giữ khá ổn định nhờ bước chuẩn hóa âm lượng `−23 dBFS`.
  4. **Bottom-right — Mutual Information phân biệt câu tự nhiên vs câu đọc kịch bản:** Toàn bộ đặc trưng âm học/độ dài đều có MI cực thấp (cao nhất là `Tuổi = 0,025`, `Tốc độ nói = 0,021`, `Số từ = 0,021`). Ý nghĩa: mô hình không thể "ăn gian" phân biệt hai chế độ chỉ bằng độ dài hay âm lượng — sự khác biệt chủ yếu nằm ở từ vựng và cách diễn đạt.

### B. Thẻ phải — NLU (`Gold ASR v2 + Seed`)
- **Biểu đồ trực tiếp (`Mất cân bằng 19 intent`, `clean_1m`, `N = 1.466`):**
  - Biểu đồ cột ngang xếp theo số mẫu từ nhiều nhất xuống ít nhất: cột đỏ là lớp đông nhất (**`hoi_phong = 254`**), cột vàng cam là lớp ít nhất (**`ho_tro_di_chuyen = 23`**), tỉ lệ lệch **`max/min = 11,0×`** (`Mean = 77,2`, `Med = 74,0`, `skew = +1,86`).
  - **Ý nghĩa phân tích:** Lý giải trực tiếp vì sao khi huấn luyện PhoBERT phải dùng **class weights** và đánh giá bằng **Macro-F1** thay vì chỉ nhìn accuracy (nếu chỉ nhìn accuracy, mô hình dễ bỏ quên các lớp ít mẫu như `cap_cuu` hay `ho_tro_di_chuyen`).
- **4 biểu đồ chi tiết khi mở nút *"Xem chi tiết NLU (4 biểu đồ)"* (`nlu_3lens_data_overview.png`):**
  1. **Top-left — Mất cân bằng 19 intent:** Biểu đồ trên slide 17.
  2. **Top-right — Độ dài câu ground-truth (`gt_words`, `clean_1m`):** Trung bình `8,51` từ, trung vị `8,00`, `skew = +0,60`, `kurt = +0,55` — đa số câu nằm trong vùng `5–14` từ, hoàn toàn vừa khít với giới hạn `MAX_SEQ_LEN = 64` của PhoBERT.
  3. **Bottom-left — Ma trận Spearman đặc trưng NLU & nhiễu ASR:** `Số từ GT`, `Ký tự GT` và `Số từ ASR` tương quan rất mạnh (`0,92–0,96`). `Mức ồn` tương quan thuận rõ với `ASR WER` (`+0,47`), phản ánh đúng quy luật SNR giảm thì tỉ lệ lỗi từ tăng.
  4. **Bottom-right — Mutual Information dự báo nhãn `intent`:** `Ký tự GT` đạt **`1,561`**, `Số từ GT` đạt `0,761`, giảm còn `0,648` khi chuyển sang `Số từ ASR` bị nhiễu. Tức các intent khác nhau có khuôn độ dài/cấu trúc đặc trưng rõ rệt, và nhiễu ASR làm mòn một phần tín hiệu này.

---

## Slide 18 — Kết quả giọng nói: Gipformer-1.5 INT8 + PhoBERT v3.1

- **Biểu đồ thanh (CSS bar chart — WER trên Gold test `N = 265`, 5 người chưa từng gặp):**
  - **Sạch, 1 m:** PhoASR Base `8,81%`, PhoASR LoRA v2 GPU **`1,87%`**, Gipformer INT8 CPU **`2,05%`**.
  - **Babble 20 dB, 1 m:** `11,05%` vs **`2,28%`** vs **`2,42%`**.
  - **Babble 10 dB, 2 m (sảnh ồn thực tế):** PhoASR Base vỡ lên `40,78%`, PhoASR LoRA v2 `11,05%`, còn **Gipformer INT8 chỉ `6,07%`** (giảm lỗi gần **2×** so với bản GPU).
- **Ý nghĩa phân tích:** Kết hợp cùng bảng NLU bên phải, stack mới trên CPU đạt **`97,74%`** ở `10 dB` (cấp cứu **`100%`**) và đẩy khả năng từ chối câu ngoài miền (OOD) từ `52,38%` lên **`71,43%`**.

---

## Slide 19 — Trực quan hóa: biên Pareto CPU/GPU và đối chiếu 4 chiều

Slide gồm 2 biểu đồ matplotlib đặt cạnh nhau:

### 1. Biểu đồ trái — Biên Pareto & so sánh tài nguyên CPU vs RTX 4060 GPU
- **Thể hiện gì:** Đối chiếu **tốc độ/độ trễ suy luận**, **VRAM/RAM tiêu thụ** và **độ chính xác (WER)** giữa `PhoASR LoRA v2 (GPU)` và `Gipformer-1.5 v2 INT8 (CPU)`.
- **Con số trọng tâm:** Gipformer INT8 chạy CPU đạt **`~62 ms`** và **`0 MB VRAM`** (`71,8 MB`), vượt hoàn toàn về hiệu quả tài nguyên so với PhoASR LoRA v2 GPU (**`292 ms`**, **`1.080 MB VRAM`**). Tổng stack STT + NLU chỉ **`201,3 MB`, `0 MB VRAM`**.
- **Ý nghĩa phân tích:** Trên một robot/máy tính nhỏ phải gánh đồng thời Godot + YOLO26 + Re-ID, mô hình nằm ở **biên Pareto** (nhanh hơn ~4,7×, giải phóng hoàn toàn GPU) là lựa chọn triển khai tối ưu.

### 2. Biểu đồ phải — Đối chiếu 4 chiều STT + NLU trên Held-Out Gold Test (`N = 265`)
- **Thể hiện gì:** So sánh đồng thời 4 khía cạnh (câu sạch, sảnh ồn `10 dB`, cực nhiễu `5 dB`, cấp cứu / OOD) giữa các tổ hợp mô hình.
- **Con số trọng tâm:** Tổ hợp `Gipformer INT8 + PhoBERT v3.1` dẫn đầu cả ở **`10 dB` (`97,74%`, `100%` cấp cứu)** lẫn **`5 dB` (`46,04%`)**, và đạt **`240/240 (100%)`** không lỗi trên cả 4 người lớn ở mức sạch và `10 dB` (lỗi còn lại tập trung ở giọng trẻ em 10 tuổi).

---

## Slide 20 — Robot chạy đầu cuối trong bệnh viện ảo

- **Ảnh minh họa:** Ảnh chụp trong Godot khi robot ở trạng thái `ESCORT` đang dẫn bệnh nhân đi về phía thang máy, đồng thời hiển thị khung camera sau phục vụ Re-ID bám người.
- **Con số trọng tâm:** **`9/9`** bệnh nhân dẫn đúng phòng (trung vị **`77,8 s`** kể cả đi thang máy), khoảng cách bám trung bình **`0,96 m`**, **`38/40`** lượt hội thoại hoàn thành, **`3/3`** câu cấp cứu nhận đúng, **`6`** dịch vụ chạy đồng bộ qua `SimClock`.
- **Ý nghĩa:** Minh chứng trực quan toàn bộ các mô-đun RL, Vision, Re-ID, ASR, NLU và TTS phối hợp thành một vòng lặp kín hoàn chỉnh trong mô phỏng.

*(Slide 21 "Demo đầu cuối" là 3 thẻ video `.mp4` so sánh `T0`, `T4 zero-shot`, và `T4 30-shot`; Slide 22 "Kết luận" và Slide 23 "Cảm ơn" không có biểu đồ hay ảnh kỹ thuật.)*
