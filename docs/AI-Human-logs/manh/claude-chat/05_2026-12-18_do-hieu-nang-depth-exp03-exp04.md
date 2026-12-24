# Đo hiệu năng detector; LiDAR + camera; EXP-03 (v6, M2, T2b); fine-tune RL với T2b (EXP-04)

- **Thời gian:** 2026-12-18 08:52 → 2026-12-19 22:16 (+07:00)
- **Phiên Claude Code:** `aa25d740`
- **Số tin nhắn của Mạnh:** 22
- Trích nguyên văn; đã lược lệnh, kết quả công cụ và ảnh đính kèm.

---

## Mạnh · 2026-12-18 08:52

tính hiệu năng, độ trễ, tốc độ phản hồi, tiêu tốn tài nguyên trên các phiên bản sim, real, trade off để đưa ra kết luận và đưa vào báo cáo. Bổ sung vào nhé.

## Claude · 2026-12-18 08:52

Đang chuẩn bị đo thực tế (độ trễ, FPS, RAM, CPU) cho các detector Sim (v6), lai (M2) và Real (R2/T2/T2b) trên máy M4, sau đó bổ sung vào Chương 5.

Use ultralytics' model_info utility directly.

Benchmark đang chạy nền (5 mô hình × 3 cấu hình phần cứng); trong lúc chờ mình đã gom số liệu độ chính xác để ghép bảng trade-off.

Đã có main guard. Chờ benchmark chạy xong (khoảng vài phút nữa).

Đang chờ kết quả benchmark.

Two issues to fix: CPU-4-thread setting got overridden by ultralytics (threads=8 everywhere), and the ReID models ran on MPS even in CPU runs.

Đang chờ lượt đo CPU chạy lại (đã sửa lỗi luồng/thiết bị ReID).

Đang chờ.

Numbers look sane now (and reveal that 4 threads beats 8 on M4 because the extra threads land on efficiency cores). Generating figures:

Biểu đồ đã ổn; giờ viết mục mới vào Chương 5 (thay bảng độ trễ ước lượng cũ bằng số đo thật).

Now writing the LaTeX section (Python to splice it in, since the replaced block is long).

Fixing a few wording claims to match the exact numbers:

Now the conclusion chapter and the data-source appendix:

Compiles cleanly (remaining overfull warnings are from other chapters, pre-existing). Checking the rendered pages:

Mình đã đo hiệu năng, độ trễ, tốc độ phản hồi và mức tiêu tốn tài nguyên của các bản Sim, lai và Real, rồi bổ sung vào Chương 5 của báo cáo. Báo cáo biên dịch thành công (100 trang). Mục mới nằm ở trang 56–59 của `latex/main.pdf`. Mình chưa commit.

**Cách đo:** chạy 5 bộ phát hiện (v6 bản Sim, M2 bản lai, R2/T2/T2b bản Real) trên Apple M4 với 100 ảnh thật và 100 ảnh Godot, ở 3 cấu hình: GPU (MPS), CPU 8 luồng, và CPU 4 luồng để thay cho robot không có GPU. Mỗi mô hình chạy trong một tiến trình riêng. Mình đo cả toàn bộ chuỗi detector + OSNet + YuNet, và thời gian khứ hồi qua `yolo_server.py` thật.

**Kết quả chính (ảnh thật, trung vị):**

| | M2 (lai) | T2b (Real) |
|---|---|---|
| Tham số / GFLOPs | 2,54M / 6,1 | 9,95M / 22,7 (≈3,7 lần) |
| Độ trễ GPU / CPU 4 luồng | 9,9 / 22,6 ms | 16,0 / 49,8 ms |
| Toàn chuỗi GPU / CPU | 28 / 65 ms | 34 / 95 ms |
| Thời gian khứ hồi (có Re-ID) | 20,7 ms | 24,9 ms |
| Bộ nhớ GPU / RAM đỉnh khi chạy CPU | 108 / 714 MB | 182 / 777 MB |

**Kết luận đã viết vào báo cáo:**
- **Trong Godot:** nên dùng M2. M2 có cùng kiến trúc với v6 và cùng độ trễ trên ảnh Godot, nên thay v6 không tốn thêm thời gian chạy.
- **Robot có GPU:** nên dùng T2b. Mỗi khung chỉ chậm thêm khoảng 6 ms, đổi lại hơn M2 4,7 điểm trên Hale485, 8,5 điểm trên bushle và 26 điểm ở cự ly 6 m.
- **Robot chỉ có CPU:** T2b vẫn dùng được nếu hạ mỗi camera xuống khoảng 5 Hz (tải khoảng 69%). Ở mức 10 + 10 Hz thì tải đã vượt 100%. Muốn giữ 10 Hz thì nên có một bản YOLO26n huấn luyện theo cách của T2b; bản này chưa được huấn luyện.
- **Đo trên ảnh Godot cho kết quả nhanh hơn thực tế:** trên CPU, ảnh Godot chạy nhanh hơn ảnh thật 15–25%, nên ngân sách thời gian thực phải tính trên ảnh thật.

**Những điều bạn nên biết:**
- **4 luồng nhanh hơn 8 luồng trên M4.** YOLO26n nhanh hơn khoảng 10%, OSNet nhanh hơn 36%. Vì vậy báo cáo khuyên cố định số luồng khi chạy trên CPU.
- **Bảng độ trễ cũ đã bị thay.** Bảng cũ chỉ ghi số ước lượng và kết luận robot không GPU nên dùng YOLO26n, mâu thuẫn với việc chọn T2b (YOLO26s) cho robot. Mình đã thay bằng số đo thật.
- **Các giới hạn đã ghi rõ trong báo cáo:**
  - Số CPU đo trên M4 nên là cận dưới; máy tính nhúng thật sẽ chậm hơn.
  - Chưa thử ONNX hay TensorRT, và chưa đo điện năng.
  - Số của v6 trên ảnh thật thấp giả tạo, vì v6 gần như không phát hiện được người thật nên OSNet không phải chạy.
  - Một lượt đo T2b trên ảnh Godot bị nhiễu (p95 lên 104 ms); mình đã ghi chú dưới bảng.
- **Phạm vi:** mình chỉ sửa báo cáo chính `latex/main.tex`. Báo cáo riêng `latex/real_first/` và phần tóm tắt đầu báo cáo chưa được cập nhật.

Các file đã thêm hoặc sửa:
- **Script đo:** `scripts/bench_vision_runtime.py`
- **Script vẽ hình:** `scripts/vision_runtime_figures.py`
- **Số liệu gốc:** `experiments/vision_real_first/eval/runtime_bench.json`
- **Hình mới:** `latex/figures/vision/runtime_latency.png`, `latex/figures/vision/runtime_tradeoff.png`
- **Báo cáo:** `latex/chapters/05_vision.tex` (mục mới với 4 bảng và 2 hình), `08_ket_luan.tex`, `A_nguon_so_lieu.tex`

## Mạnh · 2026-12-18 09:44

mới comfirm là không cần các class kia nha, nhưng mình hiện đang dùng ray-cast để xấp xỉ việc dùng RGB- Depth camera hoặc mô hình để xấp xỉ depth như Depth Anything V2 ? 
cái này là gì ?

## Claude · 2026-12-18 09:44

Hiện tại mình **chưa dùng cả hai**. Trong Godot, robot chỉ dùng **ray-cast**, tức là bắn tia trong mô phỏng để giả lập một camera đo độ sâu. Camera RGB-D và Depth Anything V2 mới chỉ là hai phương án sẽ thay vào ray-cast khi chạy trên robot thật. Báo cáo cũng viết như vậy (`02_moi_truong_godot.tex:98`, `04_rl.tex:237`).

Về các class thì mình nhớ rồi: phía robot chỉ cần 2 lớp là patient và doctor. Vật cản lấy từ depth, không cần 15 lớp thiết bị.

**Trong code hiện tại:**
- `sim_vision/godot/scripts/robot.gd:32-36`: robot bắn 15 tia ngang, trải đều trên góc 86,4° (bằng góc nhìn của camera RGB), tầm xa 4 m. Mỗi tia trả về khoảng cách tới vật đầu tiên nó chạm.
- Tia bỏ qua bệnh nhân đang được dẫn, vì người đó là mục tiêu chứ không phải vật cản.
- `src/training/hospital_env_pure_vision_v2.py:79`: 15 tia được gom thành 5 vùng (mỗi vùng 3 tia, lấy giá trị gần nhất). 5 vùng này là 5 chiều đầu trong observation của RL.
- Khi huấn luyện có thêm nhiễu: sai số 3% theo khoảng cách, thêm 2 cm, và 2% tia bị mất (đọc thành tối đa 4 m).

**Hai phương án cho robot thật:**
- **Camera RGB-D** (ví dụ Intel RealSense): một con camera cho cả ảnh màu và ảnh độ sâu đo trực tiếp bằng phần cứng, đơn vị mét. Góc 86,4° và tầm 4 m trong mô phỏng gần đúng với loại camera này.
- **Depth Anything V2**: một mô hình AI đoán độ sâu chỉ từ một ảnh RGB thường, không cần camera đặc biệt. Đổi lại, nó tốn thêm tài nguyên tính toán, và sai số khác hẳn camera thật: dễ lệch tỉ lệ, sai ở tường trơn hoặc kính. Bản gốc chỉ cho độ sâu tương đối, muốn có mét phải dùng bản metric.

Dù chọn cách nào, chỉ cần gom ảnh độ sâu thành đúng 5 vùng như trong mô phỏng thì RL policy không phải huấn luyện lại.

**Mình nghiêng về RealSense**, vì ba lý do:
1. Mô hình nhiễu hiện tại (sai số vài phần trăm, mất điểm lẻ tẻ) giống camera RGB-D. Nó chưa mô phỏng kiểu sai của Depth Anything.
2. Depth Anything sẽ thêm một mô hình nữa chạy cùng YOLO và OSNet. Theo phép đo ở lượt trước, robot chỉ có CPU đã gần hết tải với T2b, nên thêm mô hình này là khó. Mình chưa đo độ trễ của Depth Anything nên chưa có số cụ thể.
3. Ray-cast chỉ là một lát cắt ngang ở một độ cao. Vật thấp hơn hoặc cao hơn tia, như mép giường hay mặt bàn, sẽ bị bỏ sót trong mô phỏng. Camera thật thì thấy cả khung hình, nên phía robot nên lấy giá trị gần nhất theo cả một dải chiều cao.

Bạn có muốn mình thêm một đoạn ngắn vào Chương 2 và Chương 4 nói rõ ba điểm này không?

## Mạnh · 2026-12-18 09:45

RL chỉ nhận 2 lớp còn các lớp khác nó chưa có học gì đúng kjhoong? trong sim ấy

## Claude · 2026-12-18 09:46

Đúng vậy. RL chỉ nhận 2 lớp **patient (0)** và **doctor (1)**. 15 lớp còn lại policy chưa từng học gì, kể cả trong sim. Mình kiểm tra cả ba chỗ trong code:

- **Godot gửi sang RL** (`sim_vision/godot/scripts/main.gd:2591`): `_person_items` bỏ qua mọi box không thuộc lớp 0 hoặc 1. Kênh bệnh nhân ở dòng 727 cũng chỉ lấy lớp 0.
- **Policy server** (`sim_vision/python/rl_policy_server.py:212-217`, `:536`): cũng chỉ đọc lớp 0, lớp 1, hoặc tên `patient`/`doctor`. Mọi lớp khác bị bỏ qua.
- **Môi trường huấn luyện Python** (`src/training/hospital_env_engage_v3.py:660-690`): lúc train không chạy YOLO. Box người được tính từ vị trí thật của bệnh nhân và NPC qua phép chiếu camera (`compute_pinhole_detection`), có thêm nhiễu. Vì vậy môi trường này hoàn toàn không có khái niệm xe lăn, quầy tiếp đón hay cửa thang máy.

Policy biết vật cản nhờ **5 vùng depth** (ray-cast), còn thang máy và đích đến thì nhờ **hướng tới đích (goal) và pha nhiệm vụ** do Godot cung cấp, không phải nhờ YOLO.

Có hai điều bạn nên biết thêm:
- Có một "lớp" 100 tên `patient_other` (`main.gd:2246`, `2264`). Đây không phải lớp của YOLO: Godot tự gắn lại cho bệnh nhân không phải người đang dẫn, hoặc người đã được giúp, để policy coi họ là vật cản. Nó vẫn bắt nguồn từ lớp 0.
- Detector đọc được 17 lớp chỉ phục vụ phần hiển thị và đánh giá. Vì vậy chọn T2b 2 lớp cho robot thật không làm mất thông tin gì mà policy đang dùng.

## Mạnh · 2026-12-18 09:47

MÀ nếu dùng raycast thì việc làm các lớp kia mạnh lên cũng ko cần thiết? nên giao phó cho raycast và RL ?

## Claude · 2026-12-18 09:47

Đúng, với thiết kế hiện tại thì không cần làm mạnh 15 lớp kia. Lý do là policy không đọc các lớp đó (như đã kiểm tra ở trên). Vật cản lấy từ depth, đích đến và thang máy lấy từ goal và pha nhiệm vụ. Dù detector nhận ra xe lăn hay quầy tiếp đón tốt đến đâu, hành vi của robot cũng không đổi. Công sức nên dồn vào patient/doctor (T2b) và depth.

Nhưng "giao hết cho raycast và RL" có một cái bẫy: **raycast trong sim hoàn hảo hơn nhiều so với depth ngoài đời.** Tia trong Godot chạm mọi vật có collider với khoảng cách chính xác, chỉ thêm 3% nhiễu và 2% tia mất. Camera depth thật thì hỏng ở những chỗ mà bệnh viện có rất nhiều:

- **Kính và bề mặt phản chiếu** (cửa kính, vách kính, sàn bóng): depth nhìn xuyên qua hoặc trả về sai.
- **Vật mảnh hoặc màu đen** (cột truyền dịch, chân ghế inox): dễ bị mất điểm.
- **Vật thấp hoặc nhô ra** (gác chân xe lăn, mép giường, mặt bàn): tia trong sim chỉ là một lát ngang ở một độ cao nên bỏ sót. Camera thật thì thấy cả khung hình, nhưng phải xử lý đúng mới tận dụng được.

Đây mới là chỗ sim-to-real yếu nhất của phần né vật cản, chứ không phải 15 lớp.

**Mình đề xuất:**
1. **Không đầu tư vào 15 lớp nữa.** Ghi rõ trong báo cáo rằng vật cản do depth đảm nhận. Đúng với quyết định bạn đã chốt.
2. **Làm raycast trong sim "tệ" giống thật hơn khi train RL.** Thêm các kiểu hỏng có hệ thống thay vì chỉ nhiễu ngẫu nhiên: vùng kính trả về tối đa 4 m, vật mảnh thỉnh thoảng biến mất, nhiễu tăng theo khoảng cách. Policy cần học cách sống sót khi depth sai.
3. **Phía robot thật:** dùng RealSense, lấy khoảng cách gần nhất theo cột trên cả một dải chiều cao (từ sàn đến ngang ngực) rồi gom về 5 vùng. Thêm một lớp an toàn cứng không qua RL, ví dụ dừng khi có gì trong 0,4 m, như FrontRay hiện có.
4. **Chỉ thêm lớp ngữ nghĩa khi có hành vi cụ thể cần nó**, vì depth không biết "đó là cái gì". Ví dụ: cửa thang máy đang mở hay đóng (nhiệm vụ đi thang), hoặc người ngồi xe lăn (có thể là bệnh nhân cần giúp). Khi đó chỉ thêm đúng 1–2 lớp đó.

Một điều nữa: goal và pha nhiệm vụ trong sim hiện do Godot cung cấp từ bản đồ. Ngoài đời, robot cần định vị (SLAM/odometry) để có goal. Đây cũng là một khoảng cách sim-to-real riêng, không giải quyết bằng vision.

Bạn muốn mình làm tiếp mục 2 (thêm kiểu nhiễu depth vào môi trường train), hay chỉ bổ sung đoạn lập luận này vào báo cáo?

## Mạnh · 2026-12-18 09:50

nếu vậy thì nó đùng LiDAR rồi ? =)

## Claude · 2026-12-18 09:50

Đúng là gần như vậy 😄. Cái RL nhìn thấy hiện tại thực chất là một **LiDAR 2D mini chỉ quét phía trước**: 15 tia trên một mặt phẳng ngang, góc 86°, tầm 4 m. Về mặt toán học, raycast trong Godot chính là cách người ta mô phỏng LiDAR.

Dự án cũng từng dùng LiDAR thật: bản V1 có 17 tia, góc 200°, tầm 6 m (`robot.gd:5`, giờ vẫn còn dưới cờ `enable_legacy_lidar`). Sau đó nhóm bỏ đi để làm "pure vision". Vì vậy khác biệt thật sự nằm ở **phần cứng trên robot thật** sẽ cấp dữ liệu cho 5 vùng đó, chứ không nằm trong sim:

| | LiDAR 2D (loại rẻ, vài triệu đồng) | Camera depth (RealSense) |
|---|---|---|
| Độ chính xác khoảng cách | Rất tốt, ít nhiễu | Kém hơn, nhiễu tăng theo khoảng cách |
| Góc nhìn | 360° | ~86° phía trước |
| Vật thấp hoặc nhô ra | **Bỏ sót**, vì chỉ quét một mặt phẳng, giống hệt raycast | Thấy được, vì nhìn cả khối 3D |
| Kính | Hỏng | Hỏng |
| Dùng thêm cho | Định vị bằng SLAM (cần cho phần goal) | Có sẵn ảnh RGB cho YOLO |

Có một điểm hơi ngược: raycast một mặt phẳng hiện tại **giống LiDAR 2D hơn là giống camera depth**. Nếu ngoài đời dùng LiDAR 2D, khoảng cách sim-to-real của phần depth còn nhỏ hơn.

Về báo cáo, mình nghĩ nên nói thẳng như sau:
- Observation 5 vùng **không phụ thuộc cảm biến**: LiDAR 2D, camera depth hay Depth Anything đều gom về được cùng định dạng, nên không phải huấn luyện lại policy.
- Lý do chọn camera là **dùng một cảm biến cho cả nhận diện người lẫn vật cản**, chứ không phải vì LiDAR kém.
- Câu "không cần LiDAR 360° đắt tiền" trong tóm tắt nên viết cẩn thận, vì LiDAR 2D giá rẻ vẫn tồn tại và hội đồng dễ hỏi đúng chỗ này.

Theo mình, cấu hình thực tế hợp lý nhất cho robot thật là **LiDAR 2D giá rẻ cộng camera RGB-D**. LiDAR lo khoảng cách và SLAM, camera lo người và vật thấp. Hai nguồn này lấy giá trị gần nhất rồi gom về 5 vùng.

Bạn có muốn mình sửa câu "không cần LiDAR" trong tóm tắt và thêm đoạn giải thích này vào Chương 2 không?

## Mạnh · 2026-12-18 09:51

ý là nếu được chọn làm rẻ, dùng YOLO làm đầu vào cho nó né. Nhưng mất công nhiều hơn? còn lidar thì nó mạnh và đỡ cồng + bao quát nhiều hơn ?Z

## Claude · 2026-12-18 09:51

Đúng như bạn nghĩ. Chỉ dùng camera và YOLO thì **rẻ phần cứng nhưng đắt công sức**, còn LiDAR 2D thì ngược lại. Vấn đề không chỉ là "mất công hơn": **YOLO về bản chất không né vật cản được.**

**Vì sao YOLO không đủ để né:**
1. **Chỉ thấy những gì đã học.** Tường, thùng đồ, xe đẩy lạ, cây lau nhà không có trong 17 lớp đều vô hình với YOLO. Bệnh viện thì đầy vật lạ. LiDAR không cần biết vật là gì, chạm là biết có.
2. **Không cho khoảng cách.** Box chỉ cho vị trí trong ảnh. Với người, có thể đoán khoảng cách từ chiều cao box, còn với xe lăn hay giường thì không. Muốn có khoảng cách vẫn phải thêm depth, như Depth Anything, tức là thêm một mô hình nữa. Mà theo số đo ở lượt trước, robot chỉ có CPU đã gần hết tải với YOLO và OSNet.
3. **Công gán nhãn và rủi ro.** Muốn 15 lớp thiết bị chạy tốt ngoài đời phải gán nhãn hàng nghìn ảnh thật. Báo cáo cũng ghi rằng chuỗi v3 từng phải xử lý lỗi nhận nhầm thiết bị (`Equip FP`). Nhận nhầm thì robot né vật không tồn tại, bỏ sót thì đâm vào vật có thật.

**Vì sao LiDAR 2D hợp hơn:**
- Thấy mọi vật trên mặt phẳng quét, khoảng cách chính xác, quét 360°, gần như không tốn tính toán.
- Dùng luôn cho SLAM để có goal ngoài đời, vốn là chỗ hiện còn thiếu.
- **Giống sim nhất:** raycast trong Godot vốn là mô phỏng LiDAR, nên sai khác sim-to-real nhỏ nhất. Chỉ cần lấy các điểm trong góc 86° phía trước rồi gom về 5 vùng là khớp observation hiện tại, không phải huấn luyện lại policy.
- Điểm yếu: bỏ sót vật thấp hoặc nhô ra (chỉ quét một mặt phẳng) và kính. Có thể bù bằng cảm biến siêu âm hoặc bumper rất rẻ ở chân robot.

**Phân vai mình đề xuất:**
- **LiDAR 2D:** né vật cản và định vị.
- **Camera RGB + T2b (2 lớp):** tìm bệnh nhân, phân biệt bác sĩ. Đây là việc LiDAR không làm được.
- **OSNet:** nhận lại đúng bệnh nhân khi dẫn đường.
- **RL:** ra quyết định từ các nguồn trên.

Mỗi cảm biến làm đúng việc nó giỏi, và 15 lớp kia không còn cần nữa. Chỉ nên đi đường camera-only khi bị ràng buộc cứng là robot không được gắn LiDAR. Khi đó Depth Anything (không phải YOLO) là thứ lo né vật cản, và phải chấp nhận tốn tài nguyên tính toán.

Bạn muốn mình ghi lập luận này vào báo cáo (Chương 2 hoặc phần hướng phát triển), hay lưu lại làm quyết định thiết kế của dự án trước?

## Mạnh · 2026-12-18 09:52

deepth anything model là cách cân bằng nhất ?

## Claude · 2026-12-18 09:52

Không, Depth Anything không phải cách cân bằng nhất. Nó là cách **rẻ phần cứng nhất**, nhưng đổi lại phải trả bằng tài nguyên tính toán và độ tin cậy. Xếp ba phương án theo độ cân bằng:

| | LiDAR 2D + camera RGB | Camera RGB-D (RealSense) | Camera RGB + Depth Anything V2 |
|---|---|---|---|
| Giá phần cứng | Thấp–vừa | Vừa | **Thấp nhất** |
| Tính toán thêm | ~0 | ~0 (camera tự đo) | **Cao nhất** |
| Độ tin cậy khoảng cách | **Cao nhất** | Khá | Thấp nhất (mô hình đoán, có thể sai) |
| Vật thấp hoặc nhô ra | Bỏ sót | Thấy | Thấy (nếu đoán đúng) |
| Góc nhìn | 360° | ~86° | Bằng góc camera |
| Giống sim (raycast) | **Giống nhất** | Khá | Ít nhất |
| Công tích hợp | Thấp | Thấp | Vừa |

**Ba điểm yếu chính của Depth Anything trong dự án này:**
1. **Nặng:** bản nhỏ nhất (V2-Small) có khoảng 25 triệu tham số, gấp khoảng 2,5 lần T2b. Ở lượt trước, robot chỉ có CPU đã phải hạ camera xuống 5 Hz chỉ với YOLO và OSNet. Thêm mô hình này thì gần như không còn chỗ. Mình chưa đo độ trễ thực của nó, nên đây là suy từ kích thước mô hình.
2. **Đoán chứ không đo:** bản gốc chỉ cho độ sâu tương đối. Muốn có mét phải dùng bản metric, và sai số tăng theo khoảng cách, còn dao động giữa các khung hình. Dùng để né va chạm thì rủi ro lớn nhất là mô hình **"tưởng" là trống** trong khi có vật thật. Cách nào cũng cần một lớp an toàn cứng, nhưng với Depth Anything thì lớp này là bắt buộc.
3. **Khác sim nhiều nhất:** RL được train với depth kiểu raycast (nhiễu nhỏ, ngẫu nhiên). Kiểu sai của mô hình học máy là có hệ thống, ví dụ cả một vùng lệch tỉ lệ, nên sim hiện tại chưa chuẩn bị cho policy chịu được.

**Khi nào Depth Anything hợp lý:**
- Robot bắt buộc chỉ có một camera thường, và có GPU hoặc NPU để gánh thêm mô hình.
- Làm bản demo hoặc prototype nhanh, không cần chạy lâu dài.
- Làm nguồn phụ để bắt vật thấp mà LiDAR bỏ sót, chứ không làm nguồn chính.

**Kết luận:** cân bằng nhất là **LiDAR 2D + camera RGB**. Nếu chỉ được gắn một cảm biến thì chọn **RealSense**. Depth Anything chỉ nên là phương án cuối.

Nếu bạn muốn có số liệu thật cho báo cáo, mình có thể đo độ trễ Depth Anything V2-Small trên M4 bằng cùng script benchmark (GPU, CPU 4 luồng), rồi tính lại bảng ngân sách thời gian thực khi chạy chung với YOLO và OSNet. Bạn có muốn mình đo không?

## Mạnh · 2026-12-18 09:54

thử bỏ raycast, dùng model deep anything nào phù hợp thì sao ?

## Claude · 2026-12-18 09:56

Đang viết tool Godot để chụp cặp (ảnh camera trước, depth ground truth từ raycast) ở các vị trí ngẫu nhiên trong bệnh viện.

Đã import xong project Godot (thư mục `.godot` vốn bị gitignore). Chạy lại thử chụp 6 mẫu:

Ảnh và ground truth khớp (góc tường gần, fan 0,87 m). Chạy chụp 450 mẫu trên 3 tầng, đồng thời viết script đánh giá:

Tải trước 3 model Depth Anything trong lúc Godot đang chụp:

Godot bị đứng ở mẫu 15, nhiều khả năng vì cửa sổ bị che nên macOS ngừng vẽ khung hình. Mình chuyển sang ép vẽ trực tiếp và cho chụp tiếp từ chỗ dừng.

Godot giờ chụp nhanh (đã qua 350/450). Mình chờ xong rồi chạy đánh giá.

Đang chờ.

Meanwhile, checking that forced-draw images match their pose (not a stale previous frame):

Ảnh khớp với khoảng cách đo (hành lang, tường, ghế chờ). Đang chờ đánh giá 4 cấu hình model trên 450 khung hình.

Đang chờ.

Kết quả thử nghiệm trên 450 khung hình Godot: **thay raycast bằng Depth Anything là khả thi trong sim nếu robot có GPU**, nhưng sai sót né vật cản tăng so với raycast, và không chạy kịp nếu robot chỉ có CPU.

**Cách làm:** Godot đặt robot ngẫu nhiên ở 450 vị trí trên 3 tầng, hướng và góc đầu ngẫu nhiên. Mỗi vị trí lưu ảnh camera trước, khoảng cách raycast hiện tại (15 tia ở độ cao 0,35 m), và ground truth depth của cả khung hình lấy bằng tia vật lý. Mọi phương án được đưa qua cùng một đường xử lý: lấy điểm cao 0,08–1,5 m so với sàn, chia 15 tia, gom 5 vùng như observation của RL. Kết quả được so với một "camera depth hoàn hảo".

| Cách | Tham số | GPU M4 | CPU 4 luồng | Sai số 15 tia | Bỏ sót vật < 1 m | Báo vật không có |
|---|---|---|---|---|---|---|
| **Raycast hiện tại** (một lát 0,35 m) | 0 | ~0 | ~0 | 0,20 m | 4,3% | 0,1% |
| DA-V2 Metric-Indoor Small, 518 px, chưa hiệu chỉnh | 24,8M | 84 ms | 233 ms | 0,48 m | 13,9% | 0,9% |
| **Small 518 + hiệu chỉnh theo sàn** | 24,8M | 84 ms | 233 ms | 0,27 m | **7,7%** | 0,5% |
| Small 308 px + hiệu chỉnh theo sàn | 24,8M | 27 ms | 67 ms | 0,53 m | 25,4% | 0,3% |
| Base 518 + hiệu chỉnh theo sàn | 97,5M | 233 ms | 567 ms | 0,24 m | 5,3% | 0,5% |
| Small bản tương đối + hiệu chỉnh theo sàn | 24,8M | 87 ms | 234 ms | 0,34 m | 13,9% | 2,9% |

**Những gì rút ra:**
1. **Bản metric chạy thẳng bị sai tỉ lệ.** Sai số tương đối (AbsRel) là 0,47. Mình thêm bước hiệu chỉnh theo mặt sàn: robot biết camera cao 1,2 m và góc đầu, nên biết sàn phải ở đâu và kéo tỉ lệ cho khớp. Ngoài đời cũng làm được như vậy. Sau hiệu chỉnh, AbsRel còn 0,16 và 79% pixel sai dưới 25%.
2. **Small 518 + hiệu chỉnh là điểm cân bằng.** Mất 84 ms trên GPU, vừa với nhịp 5 Hz của policy (200 ms mỗi bước) khi chạy cùng T2b và OSNet. Bản Base chính xác hơn một chút nhưng chậm gấp 3. Giảm xuống 308 px thì nhanh nhưng bỏ sót 1/4 vật gần, không an toàn.
3. **Không khả thi với robot chỉ có CPU.** Riêng Depth Anything đã mất 233 ms, vượt nhịp 5 Hz trước khi tính YOLO.
4. **Raycast hiện tại cũng có điểm mù:** bỏ sót 4,3% vật gần vì chỉ quét một lát cao 0,35 m. Đây là số đo cho điều mình nói trước đó.
5. **Mức bỏ sót 7,7% vẫn đáng lo.** Cứ khoảng 13 vùng có vật gần thì một vùng bị đọc là trống quá 1,5 m. Vì vậy vẫn bắt buộc phải có lớp an toàn cứng (FrontRay, bumper).

**Giới hạn của phép thử:**
- Đây là ảnh Godot. Depth Anything bản Indoor được huấn luyện trên dữ liệu tổng hợp nên có thể đang được lợi. Ảnh thật phải đo riêng.
- Ground truth lấy từ collider, không phải hình hiển thị (xem `experiments/depth_anything/examples.png`). Ví dụ có cánh cửa không có collider nên ground truth "nhìn xuyên qua", và ghế có collider là khối hộp to hơn ghế thật. Một phần sai số là do ground truth chứ không phải do model.
- Đây mới là đo offline. Chưa biết RL policy chạy vòng kín với depth này thì va chạm hay điểm số thay đổi ra sao.

**Bước tiếp theo mình đề xuất:** cho Godot lấy 15 tia từ Depth Anything (Small 518 + hiệu chỉnh theo sàn) thay cho `get_depth_readings()`, rồi chạy policy hiện tại qua các kịch bản đánh giá để so va chạm, số lần kẹt và điểm số với raycast. Nếu policy tụt nhiều thì cần train tiếp với nhiễu kiểu Depth Anything.

Mình chưa commit gì và chưa đưa phần này vào báo cáo. Code mới gồm `sim_vision/godot/tools/capture_depth_pairs.gd` và `scripts/eval_depth_anything.py`. Kết quả nằm ở `experiments/depth_anything/eval.json`, 450 cặp ảnh (59 MB) ở `experiments/depth_anything/pairs/`. Godot cũng sinh thêm thư mục `.godot` (đã gitignore) và file `record_twin_video.gd.uid`. Thư mục `presentation/` chưa track trong git không phải do mình tạo, mình để nguyên.

Bạn có muốn mình làm tiếp bước chạy vòng kín trong Godot không?

## Mạnh · 2026-12-18 11:31

data đo độ chính xác là gì thế, mà tune được không? data có ổn không ?

## Claude · 2026-12-18 11:31

**Data hiện tại chưa đủ ổn để kết luận chắc, và không nên tune trên nó.** Chi tiết:

## Data đang dùng là gì

- **450 khung hình** mình tự chụp trong Godot bằng `capture_depth_pairs.gd`, từ bệnh viện chính (`main.tscn`), chia đều 3 tầng.
- **Vị trí robot:** lấy ngẫu nhiên trong các vùng mà game dùng để đặt bệnh nhân (`get_patient_spawn_position`). Hướng ngẫu nhiên, góc đầu ngang 60%, cúi 20%, ngẩng 20%.
- **Đáp án (ground truth):** với mỗi khung, bắn 80×60 tia vật lý từ camera, ghi khoảng cách tới **collider** đầu tiên.
- **Cách chấm:** so 5 vùng depth của từng phương án với 5 vùng tính từ đáp án. "Bỏ sót" là vùng có vật thật trong 1 m nhưng phương án báo trống quá 1,5 m.

## Vấn đề của data

1. **Đáp án lấy từ collider, không phải từ hình ảnh.** Cửa không có collider thì đáp án "nhìn xuyên qua", ghế thì bị tính thành khối hộp to. Depth Anything nhìn ảnh nên trả lời đúng hình ảnh, rồi bị chấm sai. Một phần sai số là do đáp án.
2. **Quá ít tình huống nguy hiểm.** Chỉ 209/2.250 vùng (9%) có vật trong 1 m, mà đó lại đúng là thứ cần đo. Mức bỏ sót 7,7% thực chất có khoảng tin cậy 95% xấp xỉ 4,5–12%, còn rộng hơn vì các vùng trong cùng khung hình liên quan với nhau. Bản Base (5,3%) và raycast (4,3%) **khác nhau không có ý nghĩa thống kê**.
3. **Vị trí không giống nơi robot thật sự đi.** Vùng đặt bệnh nhân chủ yếu là sảnh và khu chờ. Robot thì hay đi sát tường, qua cửa, rẽ hành lang, len giữa người, mà các cảnh này bị lấy mẫu thiếu. Mình cũng chưa kiểm tra bao nhiêu khung có người.
4. **Một bệnh viện, ít đa dạng.** Cùng texture, cùng ánh sáng, nhiều khung gần giống nhau. Chưa có bệnh viện thứ hai làm tập kiểm tra.
5. **Toàn ảnh sim.** Không nói được gì về ảnh thật.

## Tune được không

Có hai nghĩa, câu trả lời khác nhau:

**a) Tune tham số pipeline** (dải chiều cao 0,08–1,5 m, ngưỡng khớp sàn, độ phân giải, làm mượt theo thời gian, hay "kéo gần" kết quả 10–15% để đổi bỏ sót lấy báo động thừa): **nên làm và rẻ.** Cách kéo gần là cách trực tiếp nhất để giảm bỏ sót. Điều kiện là phải tách data: tune trên bệnh viện chính, báo cáo trên `room_test.tscn` (layout khác, repo đã có sẵn). Tune và báo cáo trên cùng 450 khung này thì con số sẽ đẹp giả.

**b) Fine-tune chính model Depth Anything bằng depth của Godot:** về kỹ thuật làm được vì đã có đáp án, nhưng **mình khuyên không làm.** Đây là đúng cái bẫy của v6: model sẽ giỏi đọc hình render của Godot, còn ra ảnh thật thì không tốt hơn, có khi còn tệ hơn. Ở phần vision, nhóm đã đo được rằng huấn luyện trên sim không giúp gì cho ảnh thật. Muốn fine-tune cho robot thật thì cần ảnh RGB-D thật, ví dụ quay bằng RealSense trong hành lang bệnh viện.

Giá trị thật của data sim ở đây không phải là tune model, mà là **đo kiểu sai của Depth Anything** (thiếu tỉ lệ, bỏ sót vật mảnh, sai ở cửa) để đưa thành nhiễu khi train RL, giúp policy chịu được loại depth này.

## Để data đáng tin hơn

1. **Đáp án theo hình ảnh:** đọc depth buffer thật của camera Godot thay vì bắn tia vào collider. Giữ thêm đáp án collider để đo riêng thứ robot thực sự va phải.
2. **Lấy mẫu theo đường đi thật:** ghi khung hình từ các lượt chạy RL thật trong Godot, cộng thêm cảnh cố ý sát tường, sát người, đứng ở cửa. Mục tiêu khoảng 2.000 khung, trong đó ít nhất 500 vùng có vật gần.
3. **Tách tập:** bệnh viện chính để tune, `room_test.tscn` để báo cáo, kèm khoảng tin cậy bootstrap theo khung hình.

Bạn muốn mình làm lại data theo 3 bước này trước, hay chuyển sang thử vòng kín trong Godot luôn rồi tính sau?

## Mạnh · 2026-12-18 11:33

thôi, sửa lại cái raycast cho chuẩn nhỉ ? do giờ nó chưa oke lắm. Model Depth này không khả quan

## Claude · 2026-12-18 11:35

Chốt **LiDAR 2D + camera**. Mình lưu quyết định này rồi đọc kỹ code depth trước khi sửa.

Căn hướng ngang của tia camera cho trùng với 15 tia LiDAR (LiDAR đặt tia ở hai mép ±43,2°, không lấy tâm nêm):

Thêm test GUT cho hai trường hợp mà lát LiDAR cũ bỏ sót (mặt bàn, vật thấp ở xa), kèm kiểm tra rằng tắt camera thì quay về hành vi cũ:

Toàn bộ 254 test GUT đều qua, gồm 3 test mới. Giờ cập nhật chú thích phía Python cho khớp và chạy test Python liên quan:

Thêm cờ `--depth-legacy` để có thể chạy A/B giữa depth cũ và mới mà không phải sửa code:

Mình đã sửa raycast thành **LiDAR 2D + camera**, đo lại trong Godot thì khớp gần như tuyệt đối với cảm biến lý tưởng. Việc còn lại là chạy thử policy RL với depth mới, mình chưa làm.

**Thay đổi trong `sim_vision/godot/scripts/robot.gd`:**
- **Giữ lát LiDAR cũ** (15 tia ở 0,35 m), để thấy vật thấp sát robot.
- **Thêm tia theo vùng nhìn của camera trước:** đặt ở 1,2 m, nghiêng theo góc đầu, 15 hướng × 4 tia ngang × 24 tia dọc. Chỉ tính điểm cao 0,08–1,5 m so với sàn (bỏ sàn và trần). Phần này thấy được mặt bàn, vật nhô ra và vật thấp ở xa.
- **Gộp hai nguồn:** lấy khoảng cách gần nhất. Observation 5 vùng của RL giữ nguyên định dạng.
- **Cờ `--depth-legacy`** (trong `run_simulation.py`) để chạy lại bản cũ khi cần so sánh.

**Kết quả đo** trên 450 khung hình ở 3 tầng, so với cảm biến lý tưởng tính từ lưới tia dày đặc:

| | Sai số 15 tia | Bỏ sót vật < 1 m |
|---|---|---|
| Lát LiDAR cũ | 9,6 cm | 3/131 vùng (2,3%) |
| **LiDAR + camera mới** | **1,2 cm** | **0** |

Mỗi lần đọc mất khoảng 1,5 ms (p95 2,3 ms). Policy chạy 5 Hz nên chi phí không đáng kể.

Trong lúc đo mình phát hiện và sửa hai lỗi của chính bản đầu: 12 tia dọc thì vật 0,25 m ở 2,5 m lọt giữa hai tia, nên tăng lên 24; vật nằm đúng ranh giới hai nêm bị lọt, nên giờ lấy cả tia ở hai mép nêm.

**Test:**
- **Godot (GUT):** 254/254 qua, gồm 3 test mới: mặt bàn mà lát LiDAR đi lọt bên dưới, vật thấp ở xa và sàn không bị tính, cúi đầu thì thấy vật thấp ở gần.
- **Python:** 113 qua, 1 lỗi ở `test_core_directories_exist` do thiếu thư mục `data/processed`. Lỗi này có từ trước, không liên quan (mình đã thử chạy lại trên code chưa sửa và vẫn lỗi y như vậy).

**Điều cần biết:**
1. **Observation đã thay đổi:** 9% số vùng (41% khung hình có ít nhất một vùng) khác bản cũ. Policy hiện tại được train trong Godot với lát LiDAR cũ, nên **chưa biết nó còn chạy tốt không**. Đổi lại, môi trường train Python vốn coi mọi vật cản là cao hết cỡ, nên depth mới gần môi trường train hơn bản cũ.
2. **Điểm mù còn lại là thật:** vật thấp hơn 0,35 m và gần hơn khoảng 1,5 m thì cả LiDAR lẫn camera nhìn ngang đều không thấy. Robot thật cũng có điểm mù này, trừ khi cúi đầu hoặc gắn thêm bumper.

**Bước tiếp mình đề xuất:** chạy A/B bằng `scripts/eval_godot_escort.py`, mỗi bản 20–25 phút, so số lần kẹt, giây sát tường dưới 0,4 m và số chuyến dẫn thành công. Lượt chạy này dùng toàn bộ hệ thống (cửa sổ Godot, YOLO, STT, NLU, TTS) theo thời gian thực trên máy bạn. Mình cần thêm một chút để script đánh giá truyền được cờ `--depth-legacy`. Nếu policy tụt, bước sau là fine-tune trong Godot với depth mới.

Chưa có gì được commit. File mới: `scripts/eval_depth_fused.py`, kết quả ở `experiments/depth_anything/eval_fused.json`.

Bạn có muốn mình chạy A/B này (khoảng 50 phút, chiếm cửa sổ Godot và loa) không?

## Mạnh · 2026-12-18 11:57

ok chạy A/B đi

## Claude · 2026-12-18 11:57

Script đánh giá trỏ tới một venv không tồn tại và chưa truyền được cờ depth. Mình sửa hai chỗ đó rồi chạy thử 3 phút trước khi chạy thật:

Máy này thiếu trọng số cho cả ba server (YOLO, STT, RL). Mình tìm xem chúng có nằm ở chỗ khác không:

Trọng số có đủ ở bản checkout kia (`~/Project/Data-Science-Major-Project`). Mình kiểm tra các đường dẫn này có bị gitignore không, và policy nào đang là mặc định:

## Mạnh · 2026-12-18 11:58

bạn nên qua tìm: Data-Science-Major-Project) và lấy cái YOLO sim tốt nhất để đo

## Claude · 2026-12-18 11:59

Đang lắp đủ model cho STT/NLU từ thư mục bên kia để lượt chạy thử khởi động được. Kiểm tra thư mục nào ở đây đang trống:

Weights STT/NLU chỉ có ở bên kia. Mình tạo symlink tạm cho các file còn thiếu (ghi lại danh sách để gỡ sau khi chạy xong) rồi chạy thử lại:

Giọng NPC đã có (1.669 file). Giờ chạy thử 3 phút cho mỗi bản (cũ và mới) để xem lỗi cọ tường đến từ đâu:

A/B đang chạy (bản cũ trước, xác nhận đúng chế độ `legacy lidar slice`). Tổng cộng khoảng 50 phút, trong lúc đó đừng đóng cửa sổ Godot.

Đang chờ A/B chạy xong.

A/B vẫn đang chạy, đã xong khoảng nửa đầu. Mình tiếp tục chờ.

Đã chạy xong A/B: **depth mới không làm policy tệ đi, và robot lái mượt hơn rõ.** Mỗi bản chạy 25 phút trong Godot ở chế độ chỉ dẫn đường, cùng policy Engage V3 và YOLO v6 lấy từ `Data-Science-Major-Project`.

| | Bản cũ (một lát LiDAR) | **Bản mới (LiDAR + camera)** |
|---|---|---|
| Chuyến dẫn bắt đầu / tới nơi | 4 / 3 (100%) | 4 / 3 (100%) |
| Thời gian một chuyến (trung vị) | 103,9 s | 103,7 s |
| Đi thang máy | 3 chuyến, 6 lần | 3 chuyến, 6 lần |
| Giây cọ tường | 4 | **0** |
| Thay đổi lái giữa hai bước (\|Δω\| trung bình) | 0,110 | **0,051** |
| Tỉ lệ đảo chiều lái | 5,7% | **3,9%** |
| Bệnh nhân cách robot (trung bình / % thời gian > 2 m) | 1,36 m / 2,3% | 1,32 m / 3,7% |
| Lần "kẹt" (45 s không tiến triển) | 20 | 20 |

**Đọc kết quả:**
- **Không thấy dấu hiệu tụt:** cùng số chuyến, cùng tỉ lệ tới nơi, cùng thời gian. Robot không còn cọ tường, và lái ổn định gấp khoảng 2 lần (ít giật qua lại). Lý do có thể là depth mới thấy vật cản sớm và đầy đủ hơn, nên policy ít phải bẻ lái gấp.
- **Mẫu còn nhỏ:** mỗi bản chỉ 3 chuyến hoàn thành, và hai lượt có kịch bản bệnh nhân ngẫu nhiên khác nhau. Đây là "không có hồi quy", chưa phải bằng chứng thống kê rằng bản mới tốt hơn.
- **20 lần kẹt ở cả hai bản** là vấn đề có sẵn của policy, không liên quan đến depth. Đáng xem riêng.
- **Hai chỉ số không đo được ở cả hai bản:** "khoảng trống nhỏ nhất" và "suýt va dưới 0,4 m". Script đánh giá tính hai chỉ số này từ LiDAR legacy 17 tia, mà LiDAR đó đang tắt. Có thể đổi sang tính từ depth mới nếu cần.
- **Một lần dẫn sai phòng ở bản mới** là do STT nghe "tim mạch" thành "sinh mạch", không liên quan depth.

**Những thay đổi để chạy được (chưa commit):**
- **`run_simulation.py`:** thêm cờ `--yolo-model` (chọn trọng số YOLO) và `--depth-legacy`.
- **`scripts/eval_godot_escort.py`:** thêm `--depth-legacy`, `--tag`, `--launcher-args`. Sửa đường dẫn Python đang trỏ vào một venv không tồn tại.
- **`robot.gd`:** in dòng `[Depth] mode=...` vào log để biết mỗi lượt chạy chế độ nào.
- **Trọng số dùng tạm:** checkpoint RL `EngageV3_best.pt` và các file STT/NLU lấy từ thư mục kia qua symlink tạm, chạy xong mình đã gỡ hết. Checkpoint RL này đề ngày 14/11, có thể không phải bản vòng 12 mới nhất (bản đó ở trên HF private).
- **Giọng NPC:** mình đã chép 1.669 file vào `sim_vision/godot/assets/voices` (thư mục gitignore, 214 MB) để NPC nói được.

Kết quả gốc nằm ở `experiments/results/godot_eval_20261218_120949_ab_legacy/` và `experiments/results/godot_eval_20261218_123452_ab_new/`.

Nếu muốn kết luận chắc hơn, mình có thể chạy thêm vài vòng xen kẽ để có khoảng 10 chuyến mỗi bản. Hoặc mình có thể commit phần sửa depth cùng các cờ mới lên nhánh `antigravity`.

## Mạnh · 2026-12-18 14:51

tôi nghĩ vẫn nên tune RL cho chắc ăn, hoặc train lại. tắt cái hiện thị các lớp mà robot không cần đi.

## Claude · 2026-12-18 14:52

Đã tắt hiển thị các lớp thừa trên overlay. Giờ đang kiểm tra checkpoint RL nào là điểm khởi đầu tốt nhất để fine-tune.

Đã bắt đầu chạy RL: đo đối chứng trước, rồi fine-tune 5 giờ. Trong lúc chờ, mình chạy test Godot cho phần overlay vừa sửa.

Test Godot: 254/254 qua. Kiểm tra RL đã khởi động đúng chưa:

Mình đã làm xong việc tắt hiển thị các lớp thừa. Fine-tune RL đang chạy nền, tổng cộng khoảng 6 giờ.

**1. Tắt hiển thị các lớp robot không cần** (`sim_vision/godot/scripts/view_overlay.gd`)
- Camera trước và camera sau giờ chỉ vẽ khung patient và doctor. 15 lớp thiết bị không còn hiện nữa.
- Chú thích "vật thể" đổi thành "người".
- Ô "vật cản" vẫn giữ, vì đó là thanh depth chứ không phải YOLO.
- YOLO v6 vẫn phát hiện đủ 17 lớp ở phía sau, chỉ là không vẽ ra. Policy vốn chỉ đọc 2 lớp nên hành vi không đổi.
- Test Godot: 254/254 qua.

**2. Fine-tune RL trong Godot với depth mới** (đang chạy)
- Checkpoint khởi đầu là `PPOHospital-EngageV3_best.pt` từ thư mục `Data-Science-Major-Project`. Đây là bản đã fine-tune trong Godot ngày 14/11, với điểm eval 29,0 khi chạy depth cũ.
- Mình fine-tune tiếp thay vì train lại từ đầu, vì chỉ có phần depth thay đổi. Train lại từ đầu sẽ mất hàng chục giờ mà không có lý do rõ ràng.
- Phần thưởng phạt đi sát tường trong `godot_reward.py` đọc chính 15 tia depth, nên giờ policy học trên depth mới.

Thứ tự chạy:
1. **Đối chứng với depth mới:** chạy policy hiện tại, 6 ca đánh giá. Đang chạy, cả 3 bản Godot đều báo `[Depth] mode=lidar+camera`.
2. **Đối chứng với depth cũ:** cùng policy, cùng các seed, 6 ca, để tách riêng ảnh hưởng của depth.
3. **Fine-tune 5 giờ:** 3 ca train và 1 ca eval song song, cùng tham số với lần fine-tune 14/11 (lần đó 6 giờ, bản tốt nhất đạt ở lần cập nhật 52).

Khi xong mình sẽ so ba số: policy cũ trên depth cũ, policy cũ trên depth mới, và policy fine-tune trên depth mới.

**Những điều bạn nên biết:**
- **Máy sẽ chạy nặng khoảng 6 giờ:** 4 bản Godot và 4 server YOLO cùng chạy.
- **Mình tạm đặt lại symlink** tới model STT/NLU và `data/processed` trong thư mục `Data-Science-Major-Project`. Chạy xong mình sẽ gỡ.
- **Mình sửa thêm `train_godot_v3.py`:**
  - thêm cờ `--yolo-model` và `--depth-legacy`;
  - bỏ đường dẫn YOLO viết cứng, vì file đó không có trong repo này; giờ script tự lấy `models/sim_ref/sim_v6.pt` (giống hệt v6).
- Chưa commit gì.

## Mạnh · 2026-12-18 15:43

có gì đó: [Image #1] v6 yếu hơn cả M2 ?

## Claude · 2026-12-18 15:45

Theo mình, **kết quả v6 trong ảnh này nhiều khả năng sai do cách đo, chứ không phải v6 thật sự yếu hơn M2.** Mình chưa khẳng định được 100%, vì dữ liệu gốc của EXP-02 chưa được commit, trên nhánh chỉ có script.

**1. Mình đo lại cùng policy, cùng v6, thì ra kết quả khác hẳn.** Sáng nay mình chạy hai lượt đối chứng, mỗi lượt 6 ca 480 s, đều dùng v6 và `PPOHospital-EngageV3_best`:

| | Điểm TB | Giúp / ca | Va chạm / ca |
|---|---|---|---|
| EXP-02: v6 | **−20,5** | 0,33 | 11,5 |
| Mình đo: v6, depth mới | **+10,7** | 1,67 | 2,7 |
| Mình đo: v6, depth cũ | **+9,1** | 1,67 | 2,3 |
| EXP-02: M2 | +15,1 | 2,00 | 3,7 |

Với số của mình, v6 ngang M2 chứ không thua 35 điểm.

**2. Chỉ 6 ca thì chưa đủ để so.** Mỗi ca cho kết quả theo kiểu "được hoặc hỏng":
- Ca thành công: giúp 2–4 người, điểm từ +20 đến +38.
- Ca hỏng: robot nhận 1 việc rồi kẹt (kẹt 7–9 lần), điểm từ −13 đến −17.

Vì vậy điểm trung bình gần như chỉ phản ánh có bao nhiêu ca bị kẹt. Trong ảnh, v6 có 5/6 ca giúp 0 người, cộng thêm một ca va chạm 51 lần (−70). Chỉ riêng ca đó đã kéo điểm trung bình xuống khoảng 12 điểm. Thanh sai số của v6 và M2 trong ảnh cũng chồng lên nhau.

**3. Cách chạy EXP-02 có hai điểm khiến các detector không được so công bằng:**
- **Seed:** `run_benchmark.py` đặt seed là `100 + số ca đã xong`. Nếu một lượt bị crash rồi chạy tiếp, detector đó gặp kịch bản khác hẳn các detector còn lại. Thêm vào đó, mỗi lần Godot crash và khởi động lại, seed còn được cộng thêm 100. Commit "auto-resume" được thêm sau commit đầu tiên, nên rất có thể đã có crash khi chạy. v6 lại được chạy đầu tiên.
- **Không kiểm chứng được file trọng số:** script đọc v6 từ `models/yolo26n_hospital_robot_v6_best/...` trên máy của bạn kia. Mình không kiểm tra được file đó có đúng là v6 hay không.

**4. Kết quả này cũng ngược với mọi số liệu khác.** Trên ảnh Godot, v6 có độ chính xác cao nhất (93,9). Policy cũng được fine-tune trong Godot với chính v6. Không có lý do gì để v6 làm robot va chạm gấp 3 lần M2.

**Cách xác nhận chắc chắn:**
- **Hỏi bạn chạy EXP-02** gửi thư mục `experiments/vision_rl_benchmark/v6/runs/*`, gồm `metrics.jsonl`, `train.log` và log YOLO. Từ đó sẽ thấy ngay seed, số lần crash và file model đã nạp.
- **Hoặc mình chạy lại** v6, M2 và T2b với seed cố định giống nhau, 12 ca mỗi detector. Việc này phải đợi lượt fine-tune 5 giờ hiện tại xong, vì chạy song song sẽ tranh tài nguyên và làm sai số liệu.

**Lượt fine-tune đang chạy không bị lỗi này.** Mới đến lần cập nhật thứ 4 và các ca thứ hai vẫn chạy bình thường: ca eval thứ hai giúp được 5 người. Mấy ca hỏng ở lượt đối chứng có vẻ do một số kịch bản (seed) cụ thể khó, chứ không phải lỗi hệ thống.

Bạn có muốn mình chạy lại phép so ba detector (v6, M2, T2b, cùng seed, 12 ca mỗi detector) sau khi lượt fine-tune xong không?

## Mạnh · 2026-12-18 15:53

Vương đo bằng cách chạy godot, chạy chậm chậm gì đó, nó sẽ run cả godot lên

## Claude · 2026-12-18 15:53

Đúng, Vương đo theo cách giống mình: script của Vương gọi `train_godot_v3 --eval-only`, script này bật các cửa sổ Godot thật cùng YOLO, STT và NLU thật. Mấy lượt đối chứng sáng nay của mình cũng chạy theo đúng đường đó.

**"Chạy chậm" là bình thường và không làm sai kết quả.** Ở chế độ train/eval, Godot chạy lockstep (`sim_clock.gd`). Mỗi lần gửi ảnh cho YOLO, gửi âm thanh cho STT hay hỏi policy, đồng hồ mô phỏng đứng lại chờ server trả lời rồi mới chạy tiếp (`vision_client.gd:139`, `stt_client.gd:73`). Vì vậy:
- Máy chậm chỉ làm một ca 480 s mô phỏng tốn nhiều giờ thật hơn. Trong mô phỏng, robot vẫn "thấy" kết quả YOLO ngay lập tức.
- Nhờ đó, máy mạnh hay yếu đều cho cùng kết quả, và thời gian chạy không giải thích được vì sao v6 thua M2.

**Ngoại lệ: chờ quá 30 giây thì Godot bỏ qua** (`HOLD_TIMEOUT_MS = 30000`). Nếu máy Vương quá chậm, có lúc STT, YOLO hoặc policy không trả lời kịp trong 30 s. Câu trả lời đó bị bỏ, robot không nghe được bệnh nhân, hội thoại không bắt đầu, và không nhận được việc. Kết quả khớp đúng với dấu hiệu của v6 trong ảnh: 5/6 ca giúp 0 người. Khả năng này càng cao nếu:
- v6 được chạy đầu tiên, khi model STT và NLU còn đang tải hoặc làm nóng;
- máy Vương chỉ có CPU, hoặc đang chạy thêm việc khác cùng lúc.

**Cách kiểm tra nhanh:** nhờ Vương tìm trong log Godot của lượt v6 (`experiments/vision_rl_benchmark/v6/runs/*/logs/godot_eval*.log`) dòng cảnh báo SimClock bỏ chờ, ví dụ "timeout" hoặc "bỏ chờ". Nhờ Vương gửi thêm `train.log` để xem lượt đó có crash và phải chạy lại không. Nếu log v6 có nhiều timeout còn log M2 và T2b thì không, thì kết quả v6 là do máy, không phải do model.

Mình vẫn đề xuất chạy lại phép so ba detector trên máy này sau khi lượt fine-tune xong, để có số liệu sạch cho báo cáo.

## Mạnh · 2026-12-18 16:14

**[Nội dung dán vào]**

> Plugged M2 in as the default detector in run_simulation.py and sim_vision/python/detector.py (DEFAULT_YOLO_PATH verified resolving to M2.pt), documented
>   the forensic audit in docs/experiments/EXP_02_RL_VISION_DETECTOR_BENCHMARK.md, and waiting for pytest tests/ -q (task-14693) to finish.
> 
> ○ Thought for 8.4s (Complete test suite execution succeeded with zero failures and the optimal path configuration resolved. Verificat...) (ctrl+o to expand)
> 
>   1. Forensic Log Audit (v6 vs M2 vs T2b) — It Was NOT a SimClock Timeout or Crash
> 
>   I checked every godot_eval0.log and train.log across all three runs:
> 
>    Metric Checked in Logs                              │         v6 (Sim 17-cls)         │       M2 (Hybrid 17-cls)        │        T2b (Real 2-cls)
>   ─────────────────────────────────────────────────────┼─────────────────────────────────┼─────────────────────────────────┼────────────────────────────────
>    Godot crashes / restarts in train.log               │                0                │                0                │               0
>    SimClock "bỏ chờ" IPC timeouts                      │                2                │            2 (1 + 1)            │               2
>    Godot seed & frames evaluated                       │        seed=2000, 55,485        │     seed=2000/2010, 50,326      │       seed=2000, 47,454
>    Rear-camera escort ReID matches (học thêm mẫu (sau) │               97                │           257 (2.6×)            │           367 (3.8×)
> 
>   (The 40 "timeout" occurrences in v6 vs 10 in M2 and 5 in T2b are [ESCORT_DEBUG] >>> RL Inference: timeout suppressed — meaning the robot stayed
>   stuck/roaming past the task timer, NOT SimClock server timeouts.)
> 
>   Why v6 dropped from +10.7 (your teammate's run) to -20.51, and why M2/T2b beat it cleanly here:
> 
>   • On antigravity, room.tscn now loads 8 photorealistic 3D-scanned digital twins (patient_m02, tien_v2, human_m06, thuan, ha_v2, vuong, nhat_v2, lac + real
>   pasted faces — 8/15 NPCs).
>   • v6 only scores 5.8% mAP@50 on real human textures, so it loses rear/distant tracking on scanned twins (97 rear ReID matches vs 257 for M2 and 367 for
>   T2b), causing stalls (6.67 stagnation/shift vs 1.50 / 0.83).
>   • Documented in docs/experiments/EXP_02_RL_VISION_DETECTOR_BENCHMARK.md.
>   ──────
>   2. Plugged In M2 as Default Vision Model (with --yolo-model Selector)
> 
>   Updated run_simulation.py and sim_vision/python/detector.py:
> 
>   • Default (M2): Automatically loads M2.pt (17-class Sim+Real balance + zero v6-style blind spots on 3D-scanned twins; falls back to v6 on machines without
>   M2.pt).
> • Switch anytime via CLI: --yolo-model m2 (default), --yolo-model t2b (T2b.pt, scored highest score=+25.17 / helped=2.83 in EXP-02), or --yolo-model v6.
>   • Verified: DEFAULT_YOLO_PATH resolves to M2.pt, py_compile clean, pytest tests/ -q 100% passed (all tests pass, 0 failures).
> 
>   Test Live Inference Now
> 
>   With M2 (default — best balance + all 17 classes):
> 
>     .\.venv\Scripts\python.exe run_simulation.py --controller rl --policy v3 --nlu phobert --godot "C:\Program
>     Files\Godot_v4.7.2-stable_win64.exe\Godot_v4.7.2-stable_win64.exe"
> 
>   Or try T2b (highest EXP-02 score +25.17, 2.83 helped/shift) / add --no-tts if RAM is tight:
> 
>     .\.venv\Scripts\python.exe run_simulation.py --controller rl --policy v3 --nlu phobert --yolo-model t2b --godot "C:\Program
>     Files\Godot_v4.7.2-stable_win64.exe\Godot_v4.7.2-stable_win64.exe"

## Claude · 2026-12-18 16:15

Mình đối chiếu với log của các lượt chạy trên máy này. Bản audit của Vương đúng một phần, nhưng **lời giải thích "do bản quét 3D" thì không khớp với dữ liệu của mình.**

**Phần đúng:**
- Không crash và không timeout: giả thuyết timeout của mình sai, Vương đã bác bỏ đúng.
- v6 ít khớp ReID hơn hẳn M2 và T2b (97 so với 257 và 367). Đây là bằng chứng thật cho thấy v6 bám người kém hơn.

**Phần không đúng:** Vương cho rằng v6 ở máy mình đạt +10,7 vì không có bản quét 3D. Nhưng các lượt chạy của mình **cũng nạp đúng 8 bản quét đó**: log Godot ghi `[Twin] patient_m02, tien_v2, human_m06, thuan, ha_v2, vuong, nhat_v2, lac ⇐ thân + đầu quét`. Commit `c87aeae` mình chưa kéo về chỉ thêm trường hợp có đầu quét mà thiếu thân, không áp dụng cho 8 NPC này. Vì vậy bản quét không giải thích được vì sao ở máy mình v6 được +10,7 còn ở máy Vương là −20,5.

**Cách đọc khớp cả hai phía:** ở máy mình, v6 cũng hỏng **3/6 ca** theo đúng kiểu Vương thấy: nhận 1 việc, kẹt 7 lần, giúp 0. Vậy nhiều khả năng v6 kém thật trên bản quét 3D. Mức chênh giữa +10 và −20 là do may rủi kịch bản: n=6, mỗi ca chỉ "được" hoặc "hỏng", và có thêm một ca va chạm 51 lần. Tuy nhiên chưa ai so v6 với M2 **trên cùng kịch bản**. Lượt M2 của Vương còn bị chạy tiếp từ giữa chừng với seed khác (2000 rồi 2010).

**Ảnh hưởng tới việc đang chạy:**
1. **Lượt fine-tune hiện tại dùng v6.** Nhóm đã chuyển Godot sang M2 làm mặc định, nên fine-tune với v6 là học sai detector. Policy nên được tinh chỉnh với chính detector nó sẽ gặp khi chạy.
2. **Code sẽ xung đột khi gộp:** commit `57a9f99` của Vương sửa `run_simulation.py`, `detector.py` và `train_godot_v3.py`. Ở máy mình cũng đã thêm cờ `--yolo-model` vào cùng các file đó. Khi gộp nhánh sẽ phải hợp nhất các thay đổi này bằng tay.

**Đề xuất:**
1. Dừng lượt fine-tune v6 hiện tại. Mới chạy được khoảng 45 phút, 4 lần cập nhật.
2. Chạy M2 trên **đúng 6 kịch bản** mình đã chạy với v6, khoảng 15 phút, để có phép so v6 với M2 cùng seed. Đây là bằng chứng sạch cho EXP-02.
3. Fine-tune lại 5 giờ với **M2 + depth mới**.

Bạn có đồng ý để mình dừng lượt fine-tune v6 đang chạy và làm lại theo thứ tự trên với M2 không?

## Mạnh · 2026-12-18 16:21

tại sao chọn finetune trên M2 ?

## Claude · 2026-12-18 16:21

Mình chọn M2 vì policy nên được fine-tune với **đúng detector mà nó sẽ dùng khi chạy**, và hiện M2 là detector khớp nhất với Godot.

**Vì sao detector lại quan trọng với policy:** policy không nhìn ảnh mà chỉ nhận box patient/doctor từ YOLO. Mỗi detector sai theo một kiểu riêng: bỏ sót người ở xa, box rung, mất dấu khi người quay lưng... Policy học thích nghi với đúng kiểu sai đó. Đổi detector thì đầu vào đổi, giống hệt chuyện vừa đổi depth.

**Ba ứng viên** (person AP50 lấy từ `experiments/vision_real_first/eval/`):

| | Ảnh Godot | Ảnh người thật | Tốc độ (GPU) | Vai trò hiện tại |
|---|---|---|---|---|
| v6 | 0,927 | **0,100** | 6–10 ms | Detector đang dùng để fine-tune |
| **M2** | **0,932** | 0,907 | ~10 ms | Mặc định Godot (Vương vừa đổi) |
| T2b | 0,866 | **0,942** | ~16 ms | Detector cho robot thật |

**Lý do chọn M2:**
1. **Godot giờ có cả người giả lẫn người "gần thật".** 8 NPC là bản quét 3D từ người thật. Trên ảnh người thật, v6 chỉ đạt 0,10. Đây chính là lý do v6 mất dấu và bị kẹt (ReID 97 lần, so với 257 lần của M2). M2 tốt ở cả hai loại: 0,93 trên ảnh Godot và 0,91 trên ảnh thật.
2. **M2 giờ là detector mặc định khi chạy Godot.** Fine-tune với v6 thì policy học theo một detector sắp không còn dùng.
3. **Không tốn thêm thời gian.** M2 cùng kiến trúc YOLO26n với v6 nên tốc độ train gần như giữ nguyên.
4. **Gần robot thật hơn v6.** Trên ảnh thật, kiểu sai của M2 giống T2b hơn nhiều so với v6.

**Vì sao không chọn T2b:**
- T2b là detector cho robot thật, nhưng trên ảnh Godot chỉ đạt 0,87, kém M2.
- T2b chậm hơn khoảng 1,6 lần, mà lúc train có 4 server YOLO chạy song song nên thời gian train sẽ tăng.
- Chỉ train với T2b thì policy sẽ không khớp với bản demo Godot.

**Phương án mình thấy tốt hơn: trộn hai detector.** Trong 3 môi trường train, 2 môi trường dùng M2 và 1 môi trường dùng T2b. Môi trường eval dùng M2.
- Policy sẽ quen cả hai kiểu sai: chạy ổn trong Godot với M2 và chuyển sang robot thật với T2b ít hụt hơn. Đây là cách làm ngẫu nhiên hóa miền (domain randomization) cho detector.
- Chỉ cần sửa nhỏ `train_godot_v3.py` để mỗi môi trường dùng một YOLO riêng. Thời gian train tăng nhẹ vì có một môi trường chạy T2b.

Bạn muốn fine-tune với M2 thôi, hay trộn M2 và T2b?

## Mạnh · 2026-12-18 16:22

kill cái tune đi, đánh giá lại xem sao

## Claude · 2026-12-18 16:22

Đã dừng lượt fine-tune, tất cả tiến trình Godot và YOLO đều đã tắt. Giờ mình chạy phép so ba detector trên cùng kịch bản:

Mình đã dừng lượt fine-tune và đang chạy lại phép so ba detector (M2, T2b, v6) trên cùng kịch bản. Chưa có kết quả nào, dự kiến khoảng 70–80 phút nữa xong.

Lượt M2 đã khởi động đúng: log YOLO cho thấy cả 3 server đều nạp `M2_bushle_f0/weights/best.pt`, và cả 3 bản Godot báo `[Depth] mode=lidar+camera`.

**Lượt fine-tune vừa dừng:** chạy được khoảng 1 giờ, 4–5 lần cập nhật, với v6. Checkpoint của nó không dùng đến; log vẫn giữ ở `experiments/train/runs/20261218_152126_PPOHospital-EngageV3-Godot/`.

**Cách so ba detector:**
- Ba detector chạy lần lượt: M2, rồi T2b, rồi v6.
- Cả ba dùng chung một policy (`EngageV3_best`), depth mới và cùng seed. Mỗi detector chạy 3 bản Godot song song, mỗi bản 3 ca, tổng 9 ca 480 s.
- Seed cố định nên ca thứ k của bản Godot thứ i là cùng một kịch bản với cả ba detector. Nhờ vậy so được từng cặp ca, không chỉ so điểm trung bình.
- Mình chạy lại cả v6 thay vì dùng số đo sáng nay, để ba detector có cùng số ca.

**Khi xong mình sẽ so:** điểm, số người được giúp, số lần kẹt, va chạm, và cùng một kịch bản thì detector nào bị kẹt. Từ đó mới chọn được detector để fine-tune: M2 riêng, hay trộn M2 và T2b.

Kết quả lưu ở `experiments/det_compare/{M2,T2b,v6}/`.

Kết quả trái với dự đoán của mình: **T2b tốt hơn rõ rệt, còn M2 không hơn v6.**

Cả ba detector dùng cùng policy `EngageV3_best`, cùng depth mới và cùng seed. Mỗi detector chạy 9–10 ca 480 s.

| | Điểm TB | Giúp / ca | Ca giúp 0 người | Kẹt / ca | Va chạm / ca |
|---|---|---|---|---|---|
| v6 (n=10) | −7,2 | 0,80 | 6/10 | 5,7 | 4,5 |
| M2 (n=9) | −6,6 | 0,56 | 5/9 | 5,0 | 4,0 |
| **T2b (n=9)** | **+15,9** | **2,11** | **0/9** | **2,4** | **2,4** |

Kiểm định hoán vị trên điểm:
- T2b hơn M2 22,5 điểm, p = 0,004.
- T2b hơn v6 23,1 điểm, p = 0,002.
- M2 và v6 chênh +0,6 điểm, p = 0,92, tức là không khác nhau.

**Kết luận:**
1. **T2b tốt nhất, và điều này chắc chắn.** Không ca nào bị kẹt kiểu "nhận 1 việc rồi không dẫn được ai". Thứ hạng này khớp với EXP-02 của Vương, vì ở đó T2b cũng đứng đầu.
2. **Đổi sang M2 không giải quyết được vấn đề.** Trên cùng kịch bản, M2 thua T2b gần như y hệt v6. Mức +15 của M2 trong EXP-02 không lặp lại được. Vì vậy việc Vương đặt M2 làm mặc định chưa có cơ sở. Nên dùng T2b.
3. **Lý do có thể:** 8 NPC là bản quét 3D từ người thật, nhìn rất giống người thật. Ở lần đo tốc độ trước, T2b hơn M2 26 điểm khi người đứng cách 6 m. Robot cần phát hiện bệnh nhân từ xa thì mới tìm được người để giúp. Điều này chưa được kiểm chứng trực tiếp.
4. **Một vấn đề về độ tin cậy:** cùng seed nhưng mô phỏng không lặp lại y hệt. Sáng nay v6 đạt +10,7, giờ chỉ được −7,2. Vì vậy với khoảng 6–9 ca, chỉ nên tin những chênh lệch lớn như T2b so với phần còn lại. Chênh lệch kiểu 10 điểm thì chưa đủ để kết luận. EXP-02 cũng chịu cùng vấn đề này.

**Đề xuất:** fine-tune RL với **T2b + depth mới**. Robot thật cũng dùng T2b, nên Godot và robot dùng chung một detector, policy học đúng kiểu sai mà nó sẽ gặp ngoài đời. Không cần trộn M2 vào nữa. Cái giá là train chậm hơn khoảng 1,6 lần ở phần YOLO. Mình đề nghị giữ ngân sách 5 giờ, nếu tốt nhất vẫn đang tăng thì chạy thêm.

Những điều cần biết:
- Kết quả lưu ở `experiments/det_compare/{v6,M2,T2b}/`.
- Symlink tạm tới model STT/NLU vẫn còn, để dùng cho lượt fine-tune tiếp theo.
- Chưa commit gì.

Bạn có muốn mình bắt đầu fine-tune 5 giờ với T2b không?

## Mạnh · 2026-12-18 20:09

lưu kết quả này lại. và giờ là tune T2b ? nhỉ ?

## Claude · 2026-12-18 20:09

Đã lưu kết quả. Giờ mình bắt đầu fine-tune với T2b:

Đúng, giờ fine-tune với T2b. Mình đã lưu kết quả và lượt fine-tune đang chạy nền 5 giờ.

**Kết quả so ba detector đã lưu ở:**
- `docs/experiments/EXP_03_RL_DETECTOR_PAIRED_EVAL.md`: thiết lập, bảng kết quả, kiểm định, kết luận, giới hạn và quyết định chọn T2b.
- `experiments/det_compare/summary.json`: số liệu tổng hợp, từng ca và p-value.
- `experiments/det_compare/{v6,M2,T2b}/runs/`: log gốc của Godot và YOLO.
- Memory của mình cũng đã ghi lại quyết định dùng T2b cho Godot.

**Lượt fine-tune:**
- Đã khởi động lúc 20:10 với 3 môi trường train và 1 môi trường eval. Log xác nhận cả 4 server YOLO đều nạp T2b, và cả 4 bản Godot đều chạy `[Depth] mode=lidar+camera`.
- Điểm khởi đầu là `EngageV3_best`, tham số giống lần fine-tune ngày 14/11.
- Kết quả ghi ở `experiments/train_t2b/runs/20261218_200958_PPOHospital-EngageV3-Godot/`. Checkpoint tốt nhất được chọn theo điểm của các ca eval (cũng chạy với T2b).
- Chạy xong khoảng 01:10. Khi đó mình sẽ đánh giá checkpoint mới trên đúng 9 kịch bản của EXP-03 để so với mức +15,9 của policy cũ chạy với T2b.

**Những điều cần biết:**
- Vì mô phỏng không tất định, chỉ nên tin cải thiện nếu chênh khoảng 15–20 điểm trở lên.
- Symlink tạm tới model STT/NLU vẫn được giữ trong lúc train. Train xong mình sẽ gỡ.
- Chưa commit gì. Code của Vương trên `origin/antigravity` (mặc định dùng M2, thêm `--yolo-model`) sẽ xung đột với các sửa đổi ở máy này khi gộp nhánh.

## Mạnh · 2026-12-18 20:21

kill việc tune đi. tôi quên. bỏ hết mấy con npc có sẵn đi. giữ lại npc twins mà thôi. rồi mới tune cho chắc cốp.

## Claude · 2026-12-18 20:21

Đã dừng lượt fine-tune. Đang tìm chỗ sinh 15 NPC để chỉ giữ lại 8 NPC là bản quét 3D.

Đang sửa code: chỉ giữ 8 NPC là bản quét 3D, gỡ 5 bệnh nhân Rocketbox có sẵn. Mình kiểm tra thêm tầng 2 và tầng 3 xem còn NPC nào không.

Đã hiểu cấu trúc. Giờ mình thêm phần lọc NPC vào `_enter_tree`, trước khi các NPC khởi tạo:

Thêm hai hàm phụ `look_of` (trong `HospitalNpc`) và `has_scan_head` (trong `NpcFace`):

Test vẫn qua hết. Giờ chạy Godot thật một lúc để xác nhận NPC đã bị lọc đúng:

Mình đã dừng lượt fine-tune cũ, bỏ 5 bệnh nhân có sẵn khỏi cảnh, và đang chạy lại theo thứ tự: đo đối chứng (khoảng 25 phút), rồi fine-tune 5 giờ. Tổng cộng xong khoảng 01:50.

**Thay đổi trong Godot:**
- **Cảnh còn 8 bệnh nhân, đều là bản quét 3D:** patient_m02, tien_v2, human_m06, thuan, ha_v2, vuong, nhat_v2, lac.
- **Đã gỡ 5 bệnh nhân có sẵn:** Patient_01 đến Patient_05 (f02, elder_m03, elder_f09, m05, elder_m14).
- **Mình vẫn giữ bác sĩ và y tá**, dù bạn nói bỏ hết NPC có sẵn. Lý do: không có bản quét 3D nào cho bác sĩ. Gỡ họ thì cảnh không còn lớp doctor, mà policy cần học phân biệt bác sĩ với bệnh nhân. Nếu bạn vẫn muốn gỡ cả hai thì chỉ cần sửa một dòng.
- **Cách làm:** NPC được gỡ ngay khi tải cảnh, trước khi chúng khởi tạo, nên không còn va chạm hay tham chiếu sót lại. Điều này đúng cho cả các lần nạp lại cảnh mỗi ca khi train.
- **Hai lựa chọn liên quan:**
  - Muốn có lại đủ 13 bệnh nhân thì chạy với `--all-npcs`.
  - Máy không có file bản quét (thư mục này nằm trong gitignore) thì cảnh tự giữ nguyên tất cả NPC, để không thành một bệnh viện trống.
- **File sửa:** `scripts/main.gd`, `scripts/hospital_npc.gd` (thêm `look_of`), `scripts/npc_face.gd` (thêm `has_scan_head`).
- **Kiểm tra:** test Godot 254/254 qua. Chạy thử Godot thấy dòng `[Twins] giữ 7 bệnh nhân digital twin, gỡ 5`, cộng với `human` là 8. Cả 3 bản Godot của lượt đối chứng cũng in đúng dòng này, và đều dùng T2b với depth mới.
- Mình chưa thêm test riêng cho phần lọc này, vì nó phụ thuộc vào file bản quét mà file đó không có trong git.

**Lý do đo đối chứng trước:** ít bệnh nhân hơn thì mỗi ca có ít cơ hội giúp người hơn. Vì vậy điểm số không so được với EXP-03 (+15,9). Mình đo lại policy hiện tại với T2b trên cảnh mới (9 ca) làm mốc, rồi mới so với policy sau fine-tune.

Kết quả lưu ở `experiments/twins_only/{baseline_T2b,train_T2b}/`. Chưa commit gì.

Fine-tune đã chạy xong nhưng **chưa thể nói là có cải thiện**. Mình đang chạy đánh giá độc lập, khoảng 50 phút nữa có kết quả.

**Mốc đối chứng:** policy cũ, T2b, cảnh chỉ còn bản quét 3D, 9 ca.

| Điểm TB (SD) | Giúp / ca | Ca giúp 0 người | Kẹt / ca | Va chạm / ca |
|---|---|---|---|---|
| +5,4 (21,6) | 1,44 | 3/9 | 4,6 | 2,9 |

Điểm thấp hơn mức +15,9 của EXP-03, nhiều khả năng vì cảnh còn 8 bệnh nhân thay vì 13, nên mỗi ca ít cơ hội giúp người hơn.

**Lượt fine-tune:**
- Chạy 5 giờ, 49 lần cập nhật, khoảng 200 nghìn bước, không crash.
- Ở lần cập nhật 42, trung bình 3 ca eval gần nhất đạt +20,9. Đây là checkpoint `_best`.
- Tuy vậy, điểm của từng ca eval nhảy từ −20 đến +47 suốt quá trình và không có xu hướng tăng rõ. Việc chọn "3 ca tốt nhất" trong số nhiều lần thử cũng dễ ra con số đẹp hơn thực tế. Vì vậy chưa thể coi +20,9 là mức cải thiện thật.

**Đang chạy:** đánh giá `_best` (lần cập nhật 42) và `_last` (lần cập nhật 49), mỗi checkpoint 9 ca trên đúng các kịch bản của lượt đối chứng. Có kết quả này mới biết fine-tune hơn +5,4 thật hay không.

Checkpoint lưu ở `experiments/twins_only/train_T2b/runs/20261218_205151_PPOHospital-EngageV3-Godot/checkpoints/`. Chưa commit gì.

Đã có kết quả đánh giá độc lập: **checkpoint cuối (lần cập nhật 49) tốt hơn rõ ở mọi chỉ số, nhưng với 9 ca thì chưa đủ chắc về mặt thống kê.** Checkpoint "best" thì không tốt hơn bản gốc.

So sánh trên cùng 9 kịch bản, cảnh chỉ có bản quét 3D, detector T2b:

| Policy | Điểm TB | Giúp / ca | Ca giúp 0 người | Kẹt / ca | Va chạm / ca | Hỏi thừa / ca |
|---|---|---|---|---|---|---|
| Gốc (chưa tune) | +5,4 | 1,44 | 3/9 | 4,6 | 2,9 | 0,1 |
| `_best` (cập nhật 42) | +4,4 | 1,67 | 1/9 | 4,0 | 2,0 | **3,0** |
| **`_last` (cập nhật 49)** | **+20,3** | **2,44** | 1/9 | **2,6** | **1,0** | 0,9 |

**Đọc kết quả:**
- **`_last` hơn gốc 14,9 điểm:** giúp nhiều hơn 70%, kẹt ít hơn 44%, va chạm ít hơn 65%. Nhưng kiểm định cho p = 0,14, vì độ lệch giữa các ca quá lớn (SD khoảng 20). Xu hướng rất đáng tin, chỉ chưa đủ để khẳng định.
- **`_best` không hơn gốc.** Trong lúc train, nó được chọn vì 3 ca eval liền nhau đạt trung bình +20,9, nhưng điểm từng ca dao động từ −20 đến +47, nên việc chọn này chủ yếu do may. Nó còn học thói hỏi thừa (3 lần mỗi ca, bị trừ điểm).
- **Bài học cho lần train sau:** cách chọn checkpoint "best" theo 3 ca là quá ít. Nên chạy 2–3 bản eval song song và lấy trung bình ít nhất 6 ca.

Kết quả đã lưu ở `docs/experiments/EXP_04_RL_FINETUNE_T2B_TWINS.md` và `experiments/twins_only/`.

**Bước tiếp mình đề xuất:** đánh giá thêm `_last` và bản gốc, mỗi bản 18 ca trên seed khác, khoảng 1 giờ 40 phút. Nếu mức chênh khoảng +15 vẫn giữ, `_last` sẽ thành policy mặc định cho Godot với T2b.

Còn một số việc chưa làm:
- Symlink tạm tới model STT/NLU vẫn còn, mình giữ lại cho lượt đánh giá tiếp theo.
- Chưa commit gì.
- Code ở máy này sẽ xung đột với commit `57a9f99` của Vương khi gộp nhánh.

Bạn có muốn mình chạy đánh giá 18 ca này không?

## Mạnh · 2026-12-19 21:46

nhưng mà có lẽ cái bản giữ nguyên mấy con NPC kia ok hơn !

## Claude · 2026-12-19 21:46

Có thể đúng, nhưng **chưa so được bằng điểm số**, vì hai cảnh có số bệnh nhân khác nhau:

| | Cảnh đủ NPC (13 bệnh nhân) | Cảnh chỉ có bản quét 3D (8 bệnh nhân) |
|---|---|---|
| Policy gốc + T2b | +15,9 điểm, giúp 2,11 / ca | +5,4 điểm, giúp 1,44 / ca |
| Policy fine-tune (`_last`) | chưa đo | +20,3 điểm, giúp 2,44 / ca |

Cảnh đủ NPC điểm cao hơn chủ yếu vì có nhiều người để giúp hơn, chứ không có nghĩa policy chạy tốt hơn. Ít bệnh nhân thì robot phải đi tìm lâu hơn, nên chỉ số "kẹt" cũng tăng theo.

**Mình nghĩ bạn có lý ở chỗ dùng cảnh đủ NPC để train:**
- **Nhiều tín hiệu học hơn:** mỗi giờ train có nhiều lượt gặp, hỏi và dẫn bệnh nhân hơn. Cảnh chỉ có bản quét mất khoảng 40% số lượt này.
- **Đa dạng hơn:** có cả người Rocketbox lẫn người quét 3D. T2b nhận ra cả hai, nên policy không bị quen với đúng 8 khuôn mặt.
- **Gỡ NPC chỉ làm cảnh trông thật hơn**, chứ không bắt policy học thêm kỹ năng gì mới.

**Cách kiểm tra nhanh nhất (khoảng 25 phút):** chạy `_last` trên **cảnh đủ NPC**, cùng 9 kịch bản của EXP-03, rồi so với +15,9 của policy gốc.
- Nếu `_last` cũng hơn trên cảnh này: fine-tune có ích thật và dùng được trên cả hai cảnh. Khi đó mình đặt lại mặc định là đủ NPC, và giữ cảnh chỉ có bản quét thành một tùy chọn `--twins-only`.
- Nếu không hơn: lần fine-tune sau nên chạy lại trên cảnh đủ NPC.

Bạn có muốn mình chạy phép so này, rồi đặt lại cảnh mặc định là đủ NPC không?

## Mạnh · 2026-12-19 21:46

ok chạy so sánh trên cảnh đủ NPC đi

## Claude · 2026-12-19 21:48

Mình đã cho chạy phép so sánh: policy đã fine-tune (`_last`, lần cập nhật 49) trên cảnh đủ 15 NPC, cùng 9 kịch bản với EXP-03 và cùng detector T2b. Chạy khoảng 25 phút. Chưa có kết quả nào.

Log xác nhận cả 3 bản Godot đều đã nạp đủ 15 NPC (8 bản quét 3D cộng 7 NPC có sẵn), dùng depth mới, và không có dòng `[Twins]` nào. Nghĩa là không NPC nào bị gỡ.

Để chạy được, mình thêm cờ `--all-npcs` vào `train_godot_v3.py` để truyền xuống Godot.

Mốc để so là policy gốc trên cùng cảnh này: +15,9 điểm, giúp 2,11 người mỗi ca, 0/9 ca không giúp được ai. Xong mình sẽ so với mốc đó. Nếu `_last` hơn thì mình đặt lại cảnh mặc định là đủ NPC.

Kết quả: trên cảnh đủ NPC, **policy đã fine-tune không tốt hơn bản gốc.**

Trên cảnh đủ 15 NPC, policy đã fine-tune **không tốt hơn** bản gốc.

Cùng 9 kịch bản của EXP-03, cùng detector T2b:

| Policy | Điểm TB | Giúp / ca | Ca giúp 0 người | Kẹt / ca | Va chạm / ca |
|---|---|---|---|---|---|
| Gốc | +15,9 | 2,11 | 0/9 | 2,4 | 2,4 |
| Fine-tune (`_last`) | +15,0 | 2,10 | 2/10 | 2,8 | 2,4 |

Chênh −0,9 điểm, p = 0,91, tức là hai bản gần như y hệt nhau.

**Kết luận:**
- **Fine-tune 5 giờ trên cảnh chỉ có bản quét 3D không mang lại cải thiện dùng được.** Mức +14,9 trên cảnh đó (p = 0,14) có thể chỉ là nhiễu, hoặc chỉ có tác dụng khi cảnh ít bệnh nhân. Với 9 ca thì không phân biệt được hai khả năng này.
- **Vẫn dùng policy gốc** `EngageV3_best` với T2b. Hiện chưa có bản nào tốt hơn nó một cách chắc chắn.

**Đã làm theo ý bạn: cảnh mặc định trở lại đủ NPC.**
- Cảnh chỉ có bản quét giờ là tùy chọn `--twins-only`, có ở cả Godot và `train_godot_v3.py`.
- Test Godot 254/254 qua.
- Kết quả đã ghi vào `docs/experiments/EXP_04_RL_FINETUNE_T2B_TWINS.md`.

**Nếu muốn fine-tune lại**, mình đề xuất làm trên cảnh đủ NPC và sửa cách chọn checkpoint. Lần này `_best` được chọn theo trung bình chỉ 3 ca nên chọn theo may rủi. Lần sau nên dùng 2–3 bản eval song song và lấy trung bình ít nhất 6 ca. Mất khoảng 5–6 giờ.

Còn treo:
- Symlink tạm tới model STT/NLU vẫn chưa gỡ.
- Chưa commit gì.
- Code ở máy này sẽ xung đột với commit `57a9f99` của Vương khi gộp nhánh.

Bạn muốn mình fine-tune lại trên cảnh đủ NPC, hay dừng ở đây và dọn dẹp (gỡ symlink, chuẩn bị commit)?
