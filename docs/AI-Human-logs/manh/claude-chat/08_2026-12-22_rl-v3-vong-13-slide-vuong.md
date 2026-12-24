# RL V2 và V3, train nhiều bản đồ (vòng 13), slide của Vương, đối chiếu EXP-02 và EXP-03

- **Thời gian:** 2026-12-22 13:51 → 2026-12-24 19:25 (+07:00)
- **Phiên Claude Code:** `b3d94f4f`
- **Số tin nhắn của Mạnh:** 11
- Trích nguyên văn; đã lược lệnh, kết quả công cụ và ảnh đính kèm.

---

## Mạnh · 2026-12-22 13:51

ở RL, V2 khác V3 thế nào ?

## Claude · 2026-12-22 13:51

**V2 chỉ học lái, còn V3 học cả lái lẫn tương tác với người.** Ở V2, việc quay mặt về người nói, ngẩng đầu và hỏi han là luật viết tay hoặc chưa có. V3 đưa các việc đó vào PPO để robot tự học.

| | Pure-Vision V2 | Engage V3 (bản hiện tại) |
|---|---|---|
| **Observation** | 21-D: depth 5 hướng, box bệnh nhân, pha nhiệm vụ, đích, vận tốc, tether | 59-D: 21 ô của V2 và 38 ô mới |
| **Action** | 2-D: `v`, `ω` | 4-D: `v`, `ω`, `head_pitch`, `ask` |
| **Nghe và nhìn mặt** | Không có | Có tiếng nói và hướng giọng (VAD/DOA), box mặt YuNet, cờ "đã gặp" |
| **Trí nhớ** | Chỉ có tether: lần cuối thấy bệnh nhân | Thêm vật cản ngoài tầm nhìn, hướng giọng nói, 3 người gần nhất, vị trí bệnh nhân đang dẫn |
| **Reward** | Đến nơi, tiến gần đích, va chạm, bỏ xa bệnh nhân | Thêm thưởng nhớ mặt và quay lại hỏi bệnh nhân; phạt hỏi thừa, cắt ngang, đẩy người |
| **Huấn luyện** | Python 2D | Khởi tạo từ trọng số V2, train Python 2D, rồi fine-tune trong Godot (vòng 12) |
| **Chạy** | `--policy v2` | `--policy v3` |

**Kỹ năng V3 có thêm**
- Quay về phía người gọi, ngẩng đầu để thấy và nhớ mặt.
- Tự quyết định khi nào hỏi "Cần tôi giúp gì không ạ?".
- Xin đường khi bị chắn, chờ bệnh nhân tụt lại hoặc quay lại hỏi họ.

**Kết quả**
- **V2:** trong Python, phục vụ đủ 6/6 bệnh nhân ở cả 50 ca, không va chạm. Trong Godot, dẫn đúng 9/9.
- **V3 đời đầu:** trong Python giúp 5,20 người/ca, so với 3,17 của bộ luật viết tay.
- **V3 vòng 12:** trong Godot, score tăng từ 0,4 lên 25,9 và giúp 2,83 người/ca 480 giây.

**Nếu bị hỏi khi thuyết trình:** đừng so 6/6 của V2 với 5,20 hay 2,83 của V3 rồi kết luận V3 kém hơn. Môi trường của V2 tự chuyển sang dẫn đường khi robot tới đủ gần. V3 phải tự đối mặt, hỏi và hội thoại, có cả người không cần giúp, nên bài toán khó hơn. Trong các tài liệu tôi đọc, chưa thấy phép đo V2 và V3 trên cùng một bộ ca.

V3 cũng còn hạn chế: khi chạy zero-shot ở bệnh viện mới, nó chỉ giữ được 43% số người giúp được, tức là overfit bản đồ đã train.

Nguồn: `latex/chapters/04_rl.tex`, `docs/RL_V3_DESIGN.md`, `src/training/hospital_env_pure_vision_v2.py`.

## Mạnh · 2026-12-22 13:52

có người bảo V2 nó code hard sẵn cho trường hợp đặc biệt. và RL học chưa có hết ! nên V3 bị yếu hơn và chưa đủ mạnh

## Claude · 2026-12-22 13:52

Để tôi kiểm tra trong code xem phần nào còn là luật viết tay ở mỗi bản.

**Người đó đúng một nửa.** V2 đúng là có luật viết sẵn, và V3 đúng là chưa học hết. Nhưng kết luận "V3 yếu hơn V2" thì chưa có số liệu nào trong repo chứng minh.

**Chỗ đúng**
- **V2 dùng luật cho phần tương tác:** quay về người nói (`_face_speaker`, `main.gd:368`), bắt đầu hội thoại khi đủ gần (`main.gd:794`) và giữ robot chờ bệnh nhân (`main.gd:1794`).
- **V3 phải tự học phần lớn việc này, và có lúc học chưa tốt:** ở vòng 9, khi tắt luật chờ, model chỉ chờ đúng 22%; train thêm ở vòng 10 thì lên 88%. Tài liệu ghi thẳng là "luật đang che lỗi của model".
- **V3 hiện vẫn còn yếu:** trong EXP-03 (Godot, đủ NPC), mỗi ca giúp 2,11 người, kẹt 2,4 lần và va chạm 2,4 lần. Sang bệnh viện mới thì chỉ giữ được 43% số người giúp được.

**Chỗ chưa đúng**
- **Phần lái của V2 cũng là RL.** Thao tác thoát kẹt "lùi + xoay" viết cứng đã bị bỏ từ V2 (`robot.gd:294`).
- **Luật không mạnh hơn khi đo cùng điều kiện.** Đây là V3 đời đầu so với bộ luật viết tay, cùng 30 ca trong Python:

| | Luật | V3 |
|---|---|---|
| Giúp được / ca | 3,17 | **5,20** |
| Giúp đủ 6 người | 30% | **83%** |
| Va chạm / ca | 12,53 | **0** |
| Hỏi thừa / ca | **0** | 2,77 |

Luật chỉ hơn ở vài điểm như không hỏi thừa. Lưu ý "luật" ở đây là controller viết tay, **không phải policy V2**, nên bảng này cũng không chứng minh V3 hơn V2.

**Câu trả lời gợi ý khi bị hỏi:**
> "Đúng là V2 dùng luật cho phần tương tác, nên ổn định trong các tình huống đã lường trước. V3 chuyển phần lớn quyết định đó sang RL nên bài toán khó hơn, và hiện vẫn còn kẹt, hỏi thừa và overfit bản đồ. Trong mô phỏng Python, V3 vượt bộ luật viết tay, nhưng chúng em chưa so trực tiếp V2 với V3 trong Godot nên chưa kết luận bản nào mạnh hơn."

Về hướng phát triển, tôi khuyên dùng **hybrid**: RL lo lái và tương tác, còn luật giữ các giới hạn an toàn như dừng khẩn cấp và chặn hỏi lặp. Song song đó, train V3 trên nhiều bản đồ.

Muốn chốt tranh luận này thì cần chạy V2 và V3 trong Godot với cùng seed, cùng detector và cùng số ca. Bạn có muốn tôi chuẩn bị phép đo đó không?

## Mạnh · 2026-12-22 13:53

tại V3 học chưa hết ?

## Claude · 2026-12-22 13:53

**Đúng một phần, nhưng "học chưa hết" không có nghĩa là cứ train thêm sẽ hết.** Đã thử train thêm mà gần như không khá hơn:

- **Vòng 12:** score đạt 25,9 ở update 52, train tiếp tới update 83 thì còn 20,0. Mỗi mốc chỉ đo 6 ca, nên mức giảm này có thể là nhiễu.
- **EXP-04:** train thêm khoảng 200 nghìn bước, nhưng trên cảnh đủ NPC score là 15,0 so với 15,9 của bản gốc (p = 0,91), tức là không cải thiện.

**Nguyên nhân có khả năng hơn là cách train:**

1. **Ít đa dạng:** phần train trong Godot chỉ dùng một bệnh viện, nên robot quen bản đồ đó. Đây là nguyên nhân có bằng chứng rõ nhất: sang bệnh viện mới, số người giúp được chỉ còn 43%.
2. **Thiếu tình huống hiếm:** RL chỉ học được cái nó từng gặp. Ví dụ, trước vòng 9, V3 chưa từng gặp cảnh bệnh nhân đứng chắn giữa robot và cửa nên bị kẹt. Khi đưa cảnh đó vào bài tập, tỉ lệ ra khỏi phòng tăng từ 35% lên 100%.
3. **Python khác Godot:** policy học trong Python chỉ đạt score 0,4 khi sang Godot, vì Godot có va chạm 3D, độ trễ và lỗi nhận diện.
4. **Ít dữ liệu trong Godot:** vòng 12 chỉ có khoảng 340 nghìn bước (6 giờ), trong khi V3 phải học 4 action.
5. **Chọn checkpoint còn may rủi:** EXP-04 chọn bản "best" theo trung bình 3 ca, trong khi điểm từng ca dao động từ −20 đến +47.

**Nên làm tiếp:** train trên nhiều bản đồ, thêm bài tập cho các tình huống còn kẹt, và chọn checkpoint theo ít nhất 6 ca.

**Câu trả lời ngắn khi thuyết trình:**
> "Dạ đúng là V3 chưa học hết các tình huống. Nguyên nhân chính theo chúng em là môi trường train chưa đủ đa dạng, vì train thêm trên cùng bản đồ gần như không cải thiện. Hướng tiếp theo là train trên nhiều bệnh viện và bổ sung các tình huống hiếm."

## Mạnh · 2026-12-22 13:54

không cần phép đo v2 với v3. giờ là đẩy V3 lên 1 một tầm mới, khác phục cái học chưa hết kia.

## Claude · 2026-12-22 13:54

Tôi xem hạ tầng train hiện có trước, để biết sửa ở đâu là đáng nhất.

Thư mục `experiments/checkpoints` trên máy này đang trống. Tôi tìm weights, rồi xem kỹ layout và trainer.

Nguyên nhân đã rõ. Còn một chỗ cần xem: robot xuất hiện ở đâu sau khi đi thang máy, và định dạng NPC của bản đồ test.

## Mạnh · 2026-12-22 13:58

thiếu gì tìm trong: Data-Science-Major-Project ấy bản latest có thể thiếu

## Claude · 2026-12-22 13:58

Rõ, thiếu gì tôi sẽ lấy từ `Data-Science-Major-Project`. Lệnh vừa rồi bị dừng giữa chừng, nên tôi kiểm tra nó đã ghi những gì trước, rồi so hai repo.

Tòa nhà nhỏ gặp cửa sảnh rộng thì phòng không đủ chỗ. Tôi giới hạn bề rộng cửa theo bề rộng phòng rồi chạy lại.

V3 đang được train lại trên 256 bản đồ bệnh viện sinh ngẫu nhiên, thay vì một bản đồ như trước. Bản train này và bản đối chứng đang chạy nền, ước chừng 30–45 phút. **Chưa có kết quả cuối**, xong tôi sẽ báo.

**Vì sao trước đây V3 "học chưa hết"**

Môi trường Python có 3 lỗi khiến nó không dùng được bản đồ nào khác bản gốc:
1. Giới hạn di chuyển viết cứng theo tòa nhà gốc, nên trên bản đồ test robot đứng im và giúp được 0 người.
2. Khi đổi bản đồ lúc đang chạy, vị trí dock, NPC và cửa vẫn là của bản đồ cũ.
3. Thang máy được coi là ở cùng một chỗ trên mọi tầng.

Tôi đã sửa cả ba. Kết quả của policy trên bản đồ gốc giữ nguyên từng ca, còn trên bản đồ test V3 giờ giúp được 3,83 người/ca. Các test liên quan đều pass.

**Đã thêm**
- `src/training/layout_gen.py`: sinh bệnh viện 3 tầng ngẫu nhiên, bản nào cũng được kiểm tra là đi tới được mọi phòng.
- `train_engage_v3_skills.py`: train trên nhiều bản đồ, và chọn checkpoint theo cả bản đồ gốc lẫn 32 bản đồ không dùng để train.
- `tests/test_layout_gen.py`: 5 test mới.

**Tín hiệu ban đầu:** chỉ sau 80 ca train thử, số người giúp được trên bản đồ lạ tăng từ 3,31 lên 3,75. Lần thử này quá ngắn nên chưa kết luận được gì.

**Khi train xong**, tôi sẽ so ba bản: V3 hiện tại, V3 train nhiều bản đồ, và bản đối chứng train cùng số ca nhưng chỉ trên bản đồ gốc. Mỗi bản chạy 48 ca trên từng loại: bản đồ gốc, bệnh viện test và 48 bản đồ hoàn toàn mới.

Kết quả này mới là trong Python. Muốn thay policy chính thì còn phải kiểm tra trong Godot, nên tôi chưa động vào `PPOHospital-EngageV3_best.pt`. Weights cũng đã được copy từ repo cũ sang, và chưa có gì được commit.

Bản đối chứng đã train xong, bản nhiều bản đồ còn khoảng 2–3 phút. Tín hiệu giữa chừng: trên 32 bản đồ không dùng để train, số người giúp được tăng từ 3,31 lên 4,25 mỗi ca. Khi bản kia xong, tôi chạy bài so sánh cuối trên bản đồ hoàn toàn mới.

**V3 mới (vòng 13) giúp được nhiều người hơn V3 cũ trên cả ba loại bản đồ, trong môi trường Python.** Bài đo trong Godot đang chạy nền, nên tôi chưa thay policy chính.

Số người giúp được mỗi ca (48 ca mỗi loại, cùng seed cho cả ba bản):

| Bản đồ | V3 cũ | Đối chứng: train thêm, 1 bản đồ | **V3 mới: nhiều bản đồ** |
|---|---|---|---|
| Gốc | 4,69 | 5,25 | **5,29** |
| Bệnh viện test, không dùng để train | 3,71 | 3,94 | **4,46** |
| 48 bản đồ hoàn toàn mới | 3,27 | 4,06 | **4,38** |

**Điều kết luận được**
- **V3 mới hơn V3 cũ rõ ràng:** khoảng tin cậy 95% của mức tăng đều nằm trên 0 ở cả ba loại bản đồ.
- **Hết tật hỏi lung tung khi ra chỗ lạ:** trên bản đồ mới, V3 mới hỏi thừa 1,2 lần/ca, còn bản đối chứng tới 11,2 lần.

**Điều chưa được**
- **Một phần tiến bộ chỉ là do train thêm.** So với bản đối chứng, V3 mới hơn sát ngưỡng ở bệnh viện test (+0,52). Trên bản đồ mới (+0,31) thì chưa đủ chắc chắn về thống kê.
- **Va chạm và đẩy người chưa tốt lên.** Trên bản đồ gốc, va chạm tăng từ 0,83 lên 1,62 lần/ca. Ở bệnh viện test, thời gian đẩy người tăng từ 5,6 lên 7,0 giây/ca. Đây là việc cần xử lý ở vòng sau.
- Mỗi bản mới train một seed.

**Đang chạy trong Godot:** V3 mới trên bệnh viện gốc, rồi V3 mới và V3 cũ trên bệnh viện test, 9 ca mỗi lượt. Ước chừng 1,5–2 giờ; trong lúc đó máy sẽ nặng và có cửa sổ Godot, bạn đừng tắt chúng. Nếu V3 mới thắng cả ở đây thì mới nên đưa lên làm bản chính.

Policy mới nằm ở `experiments/checkpoints/PPOHospital-EngageV3_round13_maps.pt`. Tôi đã ghi vòng 13 vào `docs/RL_V3_DESIGN.md`. Toàn bộ test đều pass, và chưa có gì được commit.

Thông báo nói đã xong, nhưng hệ thống vẫn liệt kê tác vụ này là đang chạy, nên tôi kiểm tra log và kết quả thật trước.

Ba lượt đều đã chạy xong (kết thúc lúc 16:22, exit 0). Giờ tôi tính thống kê trên các ca đủ 480 giây, bỏ những ca bị ngắt giữa chừng.

Kết quả Godot không tăng. Trước khi kết luận, cần làm rõ 44 lỗi "RL server disconnected" ở lượt `r13_room`: nếu chúng xảy ra giữa ca thì phép đo đó hỏng.

**Trong Godot, V3 mới (vòng 13) không hơn V3 cũ, nên tôi không thay bản chính.** Mức tăng đo được trong Python không chuyển sang Godot.

Mỗi ô là trung bình 9 ca, mỗi ca 480 giây:

| Bệnh viện | Policy | Điểm | Giúp được | Hỏi thừa | Kẹt | Va chạm |
|---|---|---|---|---|---|---|
| Gốc | V3 cũ (đo ngày 18/12) | **15,9** | 2,11 | 0,89 | 2,44 | 2,44 |
| Gốc | V3 mới | 9,3 | 2,00 | 2,00 | 3,44 | 2,89 |
| Test | V3 cũ | 1,2 | 2,22 | 7,11 | 2,56 | 4,67 |
| Test | V3 mới | −1,5 | 2,22 | 9,67 | 2,22 | 4,00 |

Chênh lệch điểm nằm trong mức nhiễu (p = 0,35 và 0,79). Vì chỉ có 9 ca mỗi ô, tôi cũng không kết luận V3 mới kém hơn. V3 cũ từng được fine-tune trong Godot, còn V3 mới thì chưa.

**Phát hiện quan trọng hơn: robot đứng yên quá lâu khi đang dẫn bệnh nhân**
- Trên bệnh viện gốc, cả hai bản mất **khoảng 1/3 thời gian** như vậy; trên bệnh viện test là 12–19%. Đoạn dài nhất là 368 giây trong ca 480 giây.
- Lúc đó bệnh nhân thường chỉ cách 0,5–1,5 m, nhưng policy tự ra lệnh tốc độ gần bằng 0.
- Đây có thể là lý do chính khiến robot chỉ giúp được khoảng 2 người mỗi ca. Train thêm bản đồ không chữa được lỗi này.

Tôi chưa xác định được nguyên nhân, nhưng có hai nghi vấn:
1. Robot nhận nhầm hoặc mất dấu bệnh nhân nên tưởng họ còn ở xa. Log có nhiều dòng "NHẦM người" ở một đoạn như vậy.
2. Robot và bệnh nhân chờ lẫn nhau.

**Bước tiếp theo tôi đề xuất**
1. Ghi lại những gì policy "nhìn thấy" trong các đoạn đứng yên để chốt nguyên nhân.
2. Nếu do nhận diện thì sửa phần nhận diện. Nếu do policy thì đưa đúng tình huống đó vào bài tập train.
3. Fine-tune vòng 13 trong Godot, rồi đo lại với nhiều ca hơn.

Kết quả đã ghi vào `docs/RL_V3_DESIGN.md`, chưa có gì được commit.

Bạn có muốn tôi bắt đầu bước 1, tức là thêm phần ghi log quan sát của policy và chạy lại một lượt Godot (khoảng 25–30 phút) không?

## Mạnh · 2026-12-22 21:31

train bị ngắt rồi à ?

## Claude · 2026-12-22 21:31

Không, train không bị ngắt mà **đã chạy xong**. Cả bản nhiều bản đồ lẫn bản đối chứng đều train đủ 5.000 ca trong Python. Ba lượt đo trong Godot sau đó cũng xong lúc 16:22, không lỗi.

Chữ "ngắt" trong log chỉ là các ca đang chạy dở khi đã đo đủ 9 ca, nên chương trình dừng chúng lại. Tôi đã loại những ca này khỏi kết quả.

Tôi không còn lượt train hay đo nào đang chạy. Tôi chưa train tiếp vì train thêm kiểu cũ khó chữa được lỗi robot đứng yên khi dẫn bệnh nhân, nên cần tìm nguyên nhân trước.

Bạn có muốn tôi thêm phần ghi log quan sát của policy và chạy một lượt Godot khoảng 25–30 phút để tìm nguyên nhân đó không?

## Mạnh · 2026-12-24 15:26

/Users/quangmanh/Project/Data-Science-Major-Project-latest/presentation/vuong_slide.html cái này thêm các slide màu tôi thể hiện các phần ở đầu phần nữa.

## Claude · 2026-12-24 15:26

"Màu tối" ở đây chắc là kiểu slide `.opener`: CSS đã có sẵn và `index.html` có thể đang dùng. Tôi xem cách nó được viết ở đó và phần JS điều hướng.

Kiểu slide tối đầu phần đã có sẵn trong `index.html` cho đúng 5 phần này, nên tôi mang sang và nhúng ảnh thẳng vào file để vẫn chạy độc lập.

Ảnh chụp rơi vào lúc hiệu ứng xuất hiện chưa chạy xong. Tôi chụp lại ở chế độ tắt chuyển động.

Đã thêm **5 slide nền tối mở đầu phần** vào `vuong_slide.html`, nên bài tăng từ 23 lên 28 slide. Tôi hiểu "màu tôi" là "màu tối".

| Slide | Phần | Tiêu đề |
|---|---|---|
| 5 | 1 / 5 | Reinforcement Learning |
| 11 | 2 / 5 | Digital Twin |
| 14 | 3 / 5 | Vision & Sim-to-Real |
| 19 | 4 / 5 | Giọng nói tiếng Việt |
| 24 | 5 / 5 | Đánh giá robot trong mô phỏng |

- **Nội dung:** mỗi slide có tên phần, một đoạn dẫn ngắn và một ảnh minh họa. Tôi lấy từ bản đầy đủ `index.html` nên cùng phong cách với slide "Cảm ơn thầy".
- **Chỉnh nhỏ:** ở slide Digital Twin, tôi đưa chú thích xuống dưới ảnh để không che mặt. Ở slide Giọng nói, tôi sửa chú thích cho đúng với ảnh log-mel.
- **Phần mở đầu:** tôi không thêm slide tối vì đã có trang bìa.
- **Slide cũ:** nội dung giữ nguyên, chỉ số trang thay đổi. Ảnh mới được nhúng thẳng vào file, nên file tăng từ 6,3 lên 8,7 MB.

Tôi đã mở cả 5 slide mới bằng trình duyệt để kiểm tra, chữ và ảnh hiển thị đúng. Nếu trang đang mở sẵn thì bạn tải lại để thấy bản mới.

Bài này ghi là bản 10 phút, nên mỗi slide tối chỉ nên lướt qua khoảng 5 giây.

## Mạnh · 2026-12-24 15:31

at ∈ [−1, 1]4 
4 thì là đúng rồi nhưng mà -1 tới 1 hơi lạ khi tốc độ góc này kia nó thay đổi theo slide là -1.2 tới 1.2

## Claude · 2026-12-24 15:31

**Slide không sai: hai khoảng đó là hai đại lượng khác nhau.** Tuy vậy, cách ghi hiện tại dễ gây hiểu nhầm.

- **[−1, 1]** là số mạng nơ-ron xuất ra, đã chuẩn hóa vì hàm `tanh` luôn cho giá trị trong khoảng này.
- **±1,2 rad/s** là lệnh thật gửi cho robot, sau khi nhân số đó với tốc độ tối đa.

Cả 4 action đều đi từ [−1, 1] rồi mới đổi sang đơn vị riêng:

| Action | Công thức trong code | Lệnh thật |
|---|---|---|
| **v** | (a₁ + 1) / 2 × 0,8 | 0 … 0,8 m/s |
| **ω** | a₂ × 1,2 | −1,2 … +1,2 rad/s |
| **pitch** | a₃ × 30° nếu dương, a₃ × 15° nếu âm | cúi 15° … ngẩng 30° |
| **ask** | a₄ > 0,5 thì nói | nói hoặc im lặng |

Ví dụ, mạng ra a₂ = 0,5 thì robot quay 0,5 × 1,2 = **0,6 rad/s**. Riêng khi đang dẫn bệnh nhân, tốc độ tiến tối đa giảm từ 0,8 còn 0,52 m/s.

**Vì sao phải chuẩn hóa:** 4 action có đơn vị khác nhau (m/s, rad/s, độ, có/không). Đưa về cùng một thang thì mạng dễ học hơn, và không action nào lấn át chỉ vì có con số lớn.

**Nếu thầy hỏi:**
> "Dạ [−1, 1] là đầu ra đã chuẩn hóa của mạng. Sau đó hệ thống nhân với giới hạn vật lý, ví dụ tốc độ quay nhân 1,2 nên thành ±1,2 rad/s."

Để người xem khỏi thắc mắc, tôi đề xuất sửa tiêu đề bảng thành "đầu ra mạng a<sub>t</sub> ∈ [−1, 1]⁴ → đổi ra lệnh thật", và thêm công thức vào từng dòng, ví dụ "ω = 1,2 · a₂ → −1,2 … +1,2 rad/s".

Bạn có muốn tôi sửa bảng ACTION trong `vuong_slide.html` như vậy không?

## Mạnh · 2026-12-24 16:54

detector - Vương bảo T2b tốt cả sim và Real, trong khi nó chỉ dùng trên real. mà tôi nhớ t2b là có trộn trộng cái gì đó ! M2 V6 thì sao ?

## Claude · 2026-12-24 16:54

**Cả hai đều đúng một nửa.** T2b chỉ *học* trên ảnh thật, nhưng từ 18/12 nó cũng được *dùng* trong Godot. Cái bạn nhớ là "có trộn" thì đúng, nhưng T2b trộn hai bộ ảnh thật với nhau. Bản trộn sim với thật là **M2**.

Tôi đã đếm lại trong danh sách ảnh train:

| | v6 | M2 | T2b |
|---|---|---|---|
| **Học từ** | 3.715 ảnh Godot | 3.068 ảnh thật + 3.068 ảnh Godot | 744 ảnh Hale485 + 2.324 ảnh bushle v4, **0 ảnh Godot** |
| **Mạng** | YOLO26n, 17 lớp | YOLO26n, 17 lớp | YOLO26s, 2 lớp (bệnh nhân, bác sĩ) |
| **Khởi tạo** | COCO | v6 → N1 → M2 | COCO |
| **Ảnh thật Hale485** (mAP@50) | 5,8 | 88,7 | **93,4** |
| **Ảnh thật bushle v4** (mAP@50) | 19,8 | 74,2 | **82,7** |
| **Ảnh Godot** (mAP@50) | 93,9 | **94,3** | 52,0 |
| **Điểm RL trong Godot** | −7,2 | −6,6 | **+15,9** |

**Vương nói "T2b tốt cả sim và real" có đúng không?**
- **Real:** đúng, T2b tốt nhất trong ba bản.
- **Sim, đo từng ảnh:** không đúng, chỉ 52,0. Bản tốt cả hai miền theo mAP là M2.
- **Sim, robot chạy cả ca với 8 Digital Twin:** đúng, T2b giúp 2,11 người/ca, còn M2 là 0,56 và v6 là 0,80.

**Vì sao mAP sim thấp mà robot vẫn chạy tốt?** Có thể vì các Digital Twin trông giống người thật, và T2b nhìn xa tốt hơn: ở 6 m ngoài đời, nó bắt được 95,4% số người, M2 chỉ 69,2%. Đây mới là giả thuyết. Phép đo RL cũng chỉ có 9–10 ca mỗi bản, trên một bệnh viện.

**Vai trò từng bản**
- **v6:** mốc so sánh chỉ học sim, gần như không dùng được ngoài đời.
- **M2:** bản lai cân bằng nhất theo mAP, nhưng khi chạy với RL thì không hơn v6 (p = 0,92).
- **T2b:** dùng cho robot thật, và hiện dùng cả khi fine-tune, đánh giá RL trong Godot.

**Câu nên nói khi thuyết trình:**
> "T2b chỉ học ảnh thật và tốt nhất trên ảnh thật. Trên ảnh Godot, mAP của nó chỉ 52%, nhưng khi robot chạy trọn ca với bệnh nhân Digital Twin thì T2b lại cho kết quả tốt nhất."

Các con số trên slide hiện tại đã khớp, không cần sửa.

## Mạnh · 2026-12-24 16:56

tôi có kiểm chứng lại rồi - và kết qủa của tôi có giống Vương. tìm lịch sử lại xem !

## Claude · 2026-12-24 16:56

**Bạn nhớ đúng.** Ngày 18/12 bạn đã chạy lại phép đo này trên máy của mình (EXP-03), và kết luận về T2b **giống Vương**: T2b tốt nhất khi robot chạy trong Godot. Câu trước tôi đã đưa số của bạn nhưng quên nói rằng Vương đo riêng cũng ra như vậy.

| Điểm RL / ca (số người giúp được) | Vương, EXP-02 | Bạn, EXP-03 |
|---|---|---|
| **T2b** | **+25,2** (2,83) | **+15,9** (2,11) |
| **M2** | +15,1 (2,00) | −6,6 (0,56) |
| **v6** | −20,5 (0,33) | −7,2 (0,80) |
| Số ca mỗi bản | 6 | 9–10 |
| Máy | RTX 4060, Windows | Apple M4 |

**Giống nhau**
- T2b đứng đầu ở cả hai lần, và không có ca nào giúp 0 người.
- Hai lần đo dùng cùng policy, trên hai máy khác nhau, nên kết luận về T2b đáng tin hơn một lần đo.

**Khác nhau: vị trí của M2**
- Vương thấy M2 hơn hẳn v6. Bạn đo lại thì M2 ngang v6 (p = 0,92).
- Phép đo của bạn chặt hơn: cả ba bản dùng cùng seed và nhiều ca hơn. Trong EXP-02, 5 trên 6 ca của M2 chạy khác seed với hai bản kia.
- Bản của bạn cũng dùng depth mới (LiDAR + camera), nên không so trực tiếp từng con số giữa hai lần đo được.

**Vậy "T2b tốt cả sim và real" là đúng** nếu hiểu là robot chạy trọn ca trong Godot. Chỉ cần tránh nói T2b *nhận diện ảnh Godot* tốt nhất, vì mAP ở đó là 52,0, còn M2 là 94,3. Sau hai lần đo này, cả bạn và Vương đều chuyển sang dùng T2b trong Godot ngay trong ngày 18/12.

**Câu nên nói khi thuyết trình:**
> "Hai thành viên đo độc lập trên hai máy, và cả hai lần T2b đều cho kết quả tốt nhất khi robot chạy trọn ca, dù T2b chưa từng học ảnh Godot nào."

Nguồn: `docs/experiments/EXP_03_RL_DETECTOR_PAIRED_EVAL.md`. Báo cáo EXP-02 của Vương nằm trên nhánh `origin/antigravity`, bản local của bạn chưa có.

## Mạnh · 2026-12-24 19:24

/Users/quangmanh/Project/Data-Science-Major-Project-latest/docs/AI-Human-logs có log chat các kiểu, tìm trong claude đưa vào đây giúp toi !

## Claude · 2026-12-24 19:25

Log của Claude không có khóa hay mật khẩu nào bị lộ. Tôi xuất mỗi phiên thành một file, kèm trang mục lục.
