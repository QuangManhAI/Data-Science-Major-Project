# VISION_REAL_FIRST_PLAN.md — Kế hoạch Vision ưu tiên ảnh thật

- **Motivation/Background**: Nhánh `feat/yolo26-sim-real-merged` của Tuấn đang cố train một model YOLO26n giỏi cả Sim lẫn Real. Bản E4 (v2) bị 15 lỗi ghi trong BUG-03. Bản E5 (v3) quên kiến thức COCO: trên tập CCTV `giam_sat`, kết quả tụt từ 63,0% xuống 8,4%. Bản E6 (v3.1) đổi 6 thứ cùng lúc và chưa có số. Ngày 13/12/2026, Mạnh và Claude thống nhất đổi mục tiêu: ưu tiên model giỏi Real, không ép một model cân bằng hai miền.
- **Purpose**: Ghi lại quyết định, lý do và các bước làm, để đọc lại được sau khi hội thoại bị nén.
- **Overview Pipeline**: Godot giữ nguyên model Sim hiện có. Ngoài đời dùng COCO để phát hiện người, sau đó một bước riêng xác định vai trò. Thiết bị y tế thử zero-shot. Mọi phương án được chấm trên một tập test Real mới, đủ lớn.
- **Detailed Plan**: §1 Quyết định; §2 Lý do; §3 Kiến trúc đề xuất; §4 Các bước làm; §5 Cách chấm và so sánh; §6 Câu hỏi còn mở; §7 Ảnh hưởng đến báo cáo.
- **References**: [VISION_UPGRADE_PLAN.md](VISION_UPGRADE_PLAN.md), nhánh `origin/feat/yolo26-sim-real-merged` (EXP_01_YOLO26_SIM_REAL_MERGED.md, EXP_02_YOLO26_V3_CLEAN_FROM_BASE.md, BUG_03_YOLO26_V2_DATA_TRAINING_EVAL_DEFECTS.md), [sim_vision/python/detector.py](../sim_vision/python/detector.py), [sim_vision/python/identity/](../sim_vision/python/identity/), báo cáo LaTeX `latex/chapters/05_vision.tex`.
- **Created**: 2026-12-13T23:30:00+07:00
- **Last Updated**: 2026-12-14T17:00:00+07:00

---

`[STATUS: DRAFT]`

## 1. Quyết định

Ưu tiên model giỏi trên ảnh thật. Không theo đuổi một model duy nhất vừa giỏi Sim vừa giỏi Real.

- Godot tiếp tục dùng model Sim sẵn có (v6 hoặc v7-Boost, khoảng 92% mAP 17 lớp trên Sim) để train và demo RL.
- Model cho robot ngoài đời được thiết kế, chọn checkpoint và chấm điểm chỉ trên dữ liệu Real.
- Sim chỉ được dùng nếu nó giúp Real tốt lên, ví dụ để pretrain. Kết quả trên Sim không phải mục tiêu.

## 2. Lý do

1. Robot phục vụ người thật, nên Real là thứ được chấm cuối cùng. Một model đạt 90% trên Sim mà chỉ 60% trên Real vẫn là model hỏng.
2. Sim chiếm khoảng 90% dữ liệu train (3.715 ảnh Sim so với 414 ảnh thật trong v3), nên khi trộn, model bị kéo về phía Sim. E5 là bằng chứng.
3. Để chống lại việc đó, pipeline merged phải dùng mask domain, loss nhiều tầng, composite score 50/50 và khóa backbone. Mỗi thành phần là một chỗ có thể sinh lỗi, đúng như 15 lỗi trong BUG-03 và 6 nguyên nhân của E5.
4. Chỉ có một mục tiêu và một con số thì dễ giải thích trước hội đồng.

Trường hợp ngoại lệ cần xem lại: chính sách RL train trong Godot bắt buộc dùng đúng detector đó khi chạy ngoài đời, và đầu ra trên hai miền phải giống nhau. Kể cả khi đó, vẫn chọn checkpoint theo Real, còn Sim chỉ cần đạt mức đủ dùng.

## 3. Kiến trúc đề xuất cho Real

| Thành phần | Cách làm | Ghi chú |
| :-- | :-- | :-- |
| Phát hiện người | COCO `yolo26n.pt` gốc, hoặc fine-tune nhẹ với backbone khóa | COCO gốc đã đạt 76,41% mAP50 cho người thật mà không cần train |
| Phân vai bệnh nhân hay nhân viên | Classifier nhỏ chạy trên ảnh cắt từng người, dựa vào trang phục; hoặc dùng module nhận diện bệnh nhân 3 tầng sẵn có (YuNet, OSNet) | Tách bài toán khó nhất khỏi detector, đo riêng được |
| Thiết bị y tế | Thử zero-shot bằng model open-vocabulary (YOLO-World, YOLOE hoặc Grounding DINO) | Hiện chưa có ảnh thật nào gắn nhãn thiết bị; nếu robot không cần thì bỏ |
| Model Sim | Giữ nguyên v6 hoặc v7-Boost trong Godot | Không đụng tới |

## 4. Các bước làm

1. Thu tập test Real (ưu tiên số một)
   - Quay tại `room_test` hoặc nơi robot sẽ chạy, đúng độ cao và góc camera của robot.
   - Gắn nhãn khoảng 300 đến 500 ảnh: hộp người kèm vai trò, và thiết bị nếu cần.
   - Tách theo cụm cảnh hoặc theo video để tránh ảnh gần giống nhau nằm ở cả train và test. Có thể tái dùng code tách cụm của Tuấn (Union-Find, dHash).
   - Chia một phần nhỏ làm val Real. Phần test chỉ chấm khi đã chốt phương án.
2. Đo mốc ban đầu: COCO gốc trên tập mới, chỉ đo lớp người.
3. Làm bước phân vai
   - Cắt ảnh người từ tập train Real và các bộ public sạch (`hospital2`, `patient_doctor`).
   - Train một classifier nhỏ, hoặc thử nối với module nhận diện bệnh nhân hiện có.
4. So sánh các phương án (xem §5).
5. Thử zero-shot thiết bị, nếu §6 xác nhận robot cần.
6. Đóng gói model Real thắng cuộc, cập nhật `detector.py` để chọn model theo chế độ Sim hoặc Real.

## 5. Cách chấm và so sánh

Các phương án cần so trên cùng tập test Real:

| Mã | Phương án |
| :-- | :-- |
| R0 | COCO gốc, chỉ phát hiện người (mốc ban đầu) |
| R1 | COCO gốc cộng classifier phân vai |
| R2 | COCO fine-tune trên Real, backbone khóa, hai lớp patient và doctor |
| R3 | Pretrain trên Sim, sau đó fine-tune trên Real, chọn checkpoint theo val Real |
| R4 | Model merged tốt nhất của Tuấn (E4 hoặc E6) để đối chiếu |

Chỉ số chính:
- mAP50 cho người, độ chính xác phân vai, recall bệnh nhân.
- Tốc độ (FPS) trên máy chạy robot.
- Báo kèm cỡ mẫu và khoảng tin cậy, ví dụ bootstrap theo ảnh.

Quy tắc:
- Checkpoint được chọn theo val Real.
- Test chỉ chạy sau khi đã chốt. Mỗi lần nhìn test rồi sửa công thức phải được ghi lại.
- Mỗi lần chạy chỉ đổi một thứ, để biết thay đổi nào có tác dụng.

## 6. Câu hỏi còn mở

- [ ] Robot ngoài đời có thực sự cần nhận 15 lớp thiết bị không?
- [ ] Observation của RL hoặc logic HRI có dùng trực tiếp lớp patient và doctor từ detector không? Nếu có, đầu ra vẫn phải có hai lớp này, nhưng có thể sinh ra từ bước phân vai.
- [ ] Ai quay và gắn nhãn tập test Real, và vào lúc nào?
- [ ] Trao đổi với Tuấn: dừng E6 hay chạy nốt để làm phương án R4.
- [ ] Nhờ Tuấn chấm lại checkpoint E5 bằng evaluator đã sửa, và gửi file `v3_coco_clean_test_640.json` (đang ở repo HF riêng tư `bushle/yolo26n-hospital-merged-v3`).

## 7. Ảnh hưởng đến báo cáo

- Chương 5 hiện dùng E4 làm kết quả trộn ảnh thật. Cần ghi rõ:
  - Tập test chỉ có 42 ảnh thật và 127 box; tập `test_patient_cctv` chỉ có 27 ảnh và 41 box.
  - E4 được train trên nhãn mâu thuẫn, theo BUG-03.
- Thêm một đoạn ngắn về BUG-03 và E5, coi như bài học kiểm chứng.
- Khi có kết quả theo kế hoạch này, viết lại phần thị giác ngoài đời: R0 đến R3 trên tập test Real mới, và nêu rõ quyết định ưu tiên Real.

## 8. Nhật ký kết quả

### 2026-12-14: R0, COCO gốc phát hiện người

- Dữ liệu: HF `Hale485/hospital-doctor-nurse-yolo26`, tải về `data/external/hospital-doctor-nurse-yolo26/` (gitignore). Dùng phần valid và test của 5 bộ con, gộp patient và doctor thành một lớp người. Vai trò chưa được chấm ở bước này.
- Script: `scripts/vision/eval_r0_coco_person.py`. Kết quả: `experiments/vision_real_first/r0_coco_person.json`. Trọng số COCO ở `models/coco/`.
- Thiết lập: imgsz 640, conf 0.001 cho AP, P và R lấy ở conf 0.25, khoảng tin cậy 95% bootstrap 1000 lần theo ảnh, chạy MPS trên Mac.

| Model | Ảnh | Box | AP50 | AP50-95 | P@0.25 | R@0.25 | CI95 AP50 |
| :-- | --: | --: | --: | --: | --: | --: | :-- |
| yolo26n COCO | 146 | 420 | 85.9 | 56.0 | 83.5 | 83.3 | 82.4 đến 89.4 |
| yolo26s COCO | 146 | 420 | 87.2 | 58.9 | 82.4 | 88.3 | 83.8 đến 90.8 |

- Bộ `doctor_v2` bị loại khỏi số gộp: kiểm tra bằng mắt cho thấy mỗi ảnh chỉ gán nhãn một người dù trong ảnh có nhiều người, nên AP trên bộ này (khoảng 35 đến 40) phản ánh nhãn thiếu chứ không phải lỗi model.
- Theo từng bộ (yolo26n, AP50): hospital_person 92.7, patient_doctor 89.9, hospital2 85.4, giam_sat 85.4. Bộ CCTV `giam_sat` có AP50-95 thấp (31.4) do người nhỏ, góc cao.
- Nhận xét: COCO gốc đã tìm người khá tốt trên ảnh bệnh viện thật mà không cần train. Số này không so trực tiếp với 72.92% của E4 vì E4 chấm 2 lớp có phân vai trò. Phần còn thiếu là bước phân vai trò (R1) và tập test quay đúng góc camera robot.

### 2026-12-14: R1, COCO phát hiện người cộng classifier vai trò

- Script: `scripts/vision/r1_role_classifier.py` (các bước crops, train, eval). Kết quả: `experiments/vision_real_first/r1_*.json`, run train ở `experiments/vision_real_first/r1_runs/`.
- Crop lấy từ box nhãn, nới 10% mỗi cạnh. Nguồn: hospital2 và patient_doctor (đủ hai vai trò), cộng doctor_v2 chỉ cho train và val (box có nhãn là bác sĩ thật). Loại hospital_person và giam_sat vì gán mọi người là patient.
- Số crop: train 537 patient và 1554 doctor, val 38 và 187, test 37 và 74 (35 ảnh test). Không có ảnh gốc nào trùng giữa train, val và test.
- Chấm end-to-end: yolo26n COCO tìm người, classifier gán vai trò, điểm tin cậy bằng tích của hai xác suất, chấm như detector 2 lớp.

| Run | Thay đổi so với run trước | mAP50 | CI95 | mAP50-95 | AP50 patient | AP50 doctor | Recall crop patient | Recall crop doctor |
| :-- | :-- | --: | :-- | --: | --: | --: | --: | --: |
| yolo26n_cls | gốc | 60.4 | 51.0 đến 71.7 | 42.4 | 43.5 | 77.2 | 54.1 | 93.2 |
| yolo26n_cls_bal | nhân 3 crop patient trong train | 65.1 | 54.9 đến 75.1 | 43.7 | 52.2 | 78.0 | 67.6 | 93.2 |
| yolo26s_cls_bal | classifier lớn hơn | 64.2 | 54.6 đến 76.8 | 43.1 | 48.2 | 80.2 | 70.3 | 93.2 |

- Mức trần nếu vai trò đúng hoàn toàn: AP50 phát hiện người trên cùng 35 ảnh là 85.4 (CI95 78.9 đến 91.7). Khoảng 20 điểm bị mất ở bước phân vai trò, chủ yếu ở lớp patient.
- Chọn `yolo26n_cls_bal` (3.2 MB). Bản s không tốt hơn, khoảng tin cậy chồng nhau hoàn toàn.
- Lỗi chính khi xem bằng mắt: bệnh nhân mặc áo xanh nhạt giống đồng phục điều dưỡng; người nhà mặc áo khoác bị dataset gán là patient, tức lớp patient ở đây thực chất là "không phải nhân viên"; crop có nới viền nên dính người bên cạnh.
- Giới hạn: test chỉ 35 ảnh và 111 người, CI rộng khoảng 20 điểm; val có 38 patient nên early stopping chọn checkpoint rất sớm (epoch 2 đến 12), nhiễu.
- Hướng tiếp theo cho R1: định nghĩa lại vai trò cho robot (nhân viên y tế và người khác), giảm nới viền hoặc dùng mask người, và quan trọng nhất là tập test quay đúng góc robot.

### 2026-12-14: R2, fine-tune COCO yolo26n thành detector 2 lớp (patient, doctor)

- Lý do làm: R1 bắt patient yếu (AP50 52) và chưa có detector nào tự xuất lớp doctor.
- Script: `scripts/vision/r2_finetune_detector.py` (build, train, eval). Dataset `data/external/r2_two_class/` (symlink, gitignore): hospital2 cộng patient_doctor, train 612 ảnh, val 55, test 35 (đúng 35 ảnh test của R1).
- Thiết lập: khởi tạo từ `models/coco/yolo26n.pt`, freeze 10 lớp backbone, 60 epoch, imgsz 640, batch 16, seed 0, MPS, 17 phút. Không chép trọng số lớp person sang hai lớp mới.

| Phương án | mAP50 | CI95 | mAP50-95 | AP50 patient | AP50 doctor |
| :-- | --: | :-- | --: | --: | --: |
| R1 yolo26n_cls_bal | 65.1 | 54.9 đến 75.1 | 43.7 | 52.2 | 78.0 |
| R2 yolo26n_f10 | 85.4 | 77.5 đến 93.2 | 58.1 | 82.0 | 88.8 |

- R2 hơn R1 khoảng 20 điểm, hai khoảng tin cậy gần như không chồng nhau. Patient tăng từ 52 lên 82: detector thấy cả bối cảnh (giường, xe lăn, áo bệnh nhân trong toàn khung), còn crop thì không.
- Kiểm tra rò rỉ bằng dHash: 1 trên 35 ảnh test là khung hình liền kề với một ảnh train (cùng video), ảnh hưởng không đáng kể.
- Quyết định tạm: R2 là ứng viên chính cho model Real. Còn cần: chấm trên tập test quay đúng góc robot, thử R3 (pretrain Sim rồi fine-tune Real) để xem Sim có giúp thêm không.

### 2026-12-14 chiều: chạy lại toàn bộ trên split mới 80/20, báo cáo LaTeX

- Dữ liệu: HF bản mới `be89e91` (bỏ doctor_v2, giam_sat gán nhãn lại bằng máy), tải ở `data/external/hospital-doctor-nurse-yolo26_be89e91/`. 1.031 tệp nhưng chỉ 623 ảnh gốc.
- Split không rò rỉ `scripts/vision/real_split.py`, gom nhóm theo tên gốc Roboflow và dHash ≤ 20: train 744, val 68, test 139 ảnh (184 patient, 209 doctor). Test giam_sat là trọn camera 9.
- Chấm chung `scripts/vision/real_eval.py`, huấn luyện `scripts/vision/real_train.py`, hàng đợi `experiments/vision_real_first/run_queue.sh`, kết quả `experiments/vision_real_first/eval/*.json`.
- E4 đã thấy 69/139 ảnh test (danh sách `experiments/vision_real_first/e4_leak_test_files.txt`), so sánh công bằng trên 70 ảnh còn lại.
- Ảnh lưới của nhóm (9 người, 683 ảnh, 1 đến 6 m, 6 góc) ở repo cũ, đo bằng `scripts/vision/grid_detect_rate.py`.

| Model | Real mAP50 vai trò | Sim mAP50 vai trò | Lưới nhóm bắt được |
| :-- | --: | --: | --: |
| Sim v6 | 5.8 | 93.9 | 66.2% |
| E4 trộn (rò rỉ) | 78.4 | 93.0 | 90.5% |
| R1 COCO + classifier | 80.3 | 67.7 | không đo |
| R2 COCO fine-tune, 3 seed | 93.3 ± 0.7 | 39.4 | 96.9% |
| R3 Sim v6 fine-tune, 3 seed | 83.1 ± 1.4 | 78.5 ± 2.3 | 93.9% |
| COCO gốc (chỉ người) | AP người 86.0 | | 99.7% |

- Đường cong dữ liệu R2 và R3: 62 ảnh gốc 80.6 và 59.3; 115 ảnh 87.8 và 67.2; 223 ảnh 90.7 và 78.1; 442 ảnh 92.6 và 83.9. Thời gian 4, 7, 11, 21 phút trên MacBook. Khởi tạo từ Sim không tiết kiệm ảnh thật.
- E4 trên 32 ảnh người gán chưa thấy: 84.0 so với R2 85.0, ngang nhau. Chênh lớn ở camera 9 (31.4 so với 98.4) chủ yếu do quy ước nhãn giam_sat đổi giữa hai phiên bản, không dùng để kết luận.
- Freeze: R2 khóa 10 lớp 92.6, không khóa 91.4. R3 không khóa 88.2 real nhưng sim tụt 56.5.
- Quyết định: Godot dùng v6, robot thật dùng R2 (`experiments/vision_real_first/runs/R2_coco_f10_s0/weights/best.pt`), cùng mã lớp 0 và 1 nên chính sách RL không đổi. Twin có giá trị ở tầng nhận lại người (OSNet), không ở tầng detector.
- Báo cáo: `latex/real_first/main.pdf`, 24 trang, biên dịch bằng xelatex.

### 2026-12-14 tối: chứng minh tác dụng của digital twin (tầng nhận lại người)

- Script `scripts/vision/twin_identity_eval.py`, kết quả `experiments/vision_real_first/eval/twin_identity.json`, mục 4.6 của `latex/real_first/main.pdf`.
- 5 người có twin và ảnh lưới thật: ha_v2, Lạc, Nhật (`thu-video-3d/Nhật/nhat_3a`), Thuận, Huy (twin tên `patient_m02`, ảnh `cap_huy_ss4_hi` render 2560x1920 nên phải nhân tọa độ tâm theo chiều rộng/640). Người lạ không twin: Nhật_Sgod (người khác với Nhật, đã xác nhận với Mạnh), Mạnh, Tiên, Lâm, Thanh.
- Ghi nhớ bằng 3 khung hình twin ở 2 m (0, ±45 độ), Sim v6 cắt người trong Godot, R2 cắt người ngoài đời, OSNet x0.25 + SFace có sẵn, không train gì.
- Hạng 1 trong 5 người: twin 86.4%, ảnh thật 97.7%, không twin 20%. Thêm 8 NPC Godot gây nhiễu: 86.0%. Mặt trước rồi toàn thân: 87.9%. AUC 0.895 so với 0.960, chấp nhận đúng ở nhận nhầm 5%: 61.5% so với 88.7%.
- Điểm yếu: 1 m chỉ 62% (mất chân), Nhật 57.5% (ảnh tối ngược sáng), từ chối người lạ còn kém nên cần xác nhận thêm bằng lời nói hoặc mã bệnh nhân. Toàn thân phụ thuộc quần áo lúc quét.
- Thử cải thiện (`scripts/vision/twin_identity_improve.py`, `eval/twin_identity_improve.json`): ghi nhớ theo khoảng cách 79.8 (giảm), chuẩn hóa S-norm 80.2 (TAR@5 lên 68.9 nhưng TAR@1 sập 16.0), z-norm phía probe 86.4 (TAR@5 65.0, TAR@1 12.8), augment 3 seed 84.4 đến 87.9 (1 m tốt hơn, Nhật kém đi), gộp cả ba 77.4. Không cách nào thắng rõ, giữ cách gốc. Phần chênh còn lại nằm ở chất lượng twin, không ở cách ghi nhớ.

### 2026-12-14: chốt phạm vi lớp của R2

- R2 chỉ cần 2 lớp patient (0) và doctor (1). Policy V2 21-D và V3 59-D không đọc lớp thiết bị 2–16: vật cản lấy từ 15 tia camera độ sâu (`rl_policy_server.py`, `_to_v2`). Chỉ policy V1 29-D cũ dùng box thiết bị.
- Robot thật cần camera độ sâu thay cho các lớp thiết bị. Nếu cần gọi tên thiết bị thì làm module riêng (open-vocabulary), không thêm lớp vào R2.
- Lỗi cũ chưa sửa: nhánh V1 coi `cid == 5` là cửa, nhưng lớp 5 là `sanitizer_stand`, cửa thang máy là lớp 10.

### 2026-12-14 tối: tinh chỉnh R2 hai lớp (`run_tune.sh`, `real_val_select.py`, `eval/r2_tune_val.json`)

- Chọn trên val 68 ảnh: R2 85.0, T1 ảnh 960 85.3, **T2 yolo26s 89.2**, T3 độ sáng 0.7 86.6, T4 mở khóa train thêm 85.6.
- T2 trên test 139 ảnh: 94.5 (CI 91.4–97.2) so với R2 92.6; patient hospital2 85.4 so với 73.4; patient_doctor không tăng (~80). Ảnh lưới 99.3% so với 96.9%, 6 m 98.5%, Nhật ngược sáng 93.0%.
- Tốc độ: T2 16 ms GPU MacBook, 51 ms CPU; R2 10 ms và 26 ms. T2 20.3 MB.
- Chọn T2 (`experiments/vision_real_first/runs/T2_yolo26s/weights/best.pt`) làm model Real nếu robot có GPU.

### 2026-12-14 đêm: thêm dữ liệu Roboflow (đang train)

- Tải 10 bộ Roboflow Universe, đều CC BY 4.0, key ở `~/.roboflow_key` (ngoài repo), ảnh ở `data/external/roboflow/` (gitignored).
- `scripts/vision/real_extra_build.py`: đổi lớp (doctor, nurse, staff về 1; patient, family, relatives, visitor, civilian, other về 0; bỏ ảnh có lớp `person`), lọc trùng dHash ≤ 20 với val và test (0 ảnh trùng), loại ảnh có người COCO yolo26s không được gán nhãn. Bỏ agarval (box "staff interacting with customer" trùm cả quầy) và people_tracking (trùng y hệt med_staff). Giữ một bản mỗi ảnh gốc.
- Còn 3.869 ảnh thêm, 3.294 box patient, 5.543 box doctor; phần lớn từ icu_dataset (2.946 ảnh ICU). doc_nurse mất 77% ảnh vì thiếu nhãn.
- Train gộp 4.613 ảnh (`data_plus_extra.yaml`), val và test giữ nguyên. Chạy `run_extra.sh`: T5 yolo26s và yolo26n, freeze 10, 40 epoch.
- Kết quả (val / test / ảnh lưới / 6 m / Nhật ngược sáng): T5s 88.5 / 93.4 / 99.4% / 100% / 94.7%; T5n 87.8 / 92.5 / 98.8% / 96.9% / 94.7%. So với T2 89.2 / 94.5 / 99.3% / 98.5% / 93.0% và R2 85.0 / 92.6 / 96.9% / 90.8% / 78.9%.
- Kết luận: dữ liệu thêm không tăng mAP test (trong CI), nhưng giúp yolo26n chắc hơn trên ảnh lưới góc robot. Chọn T2 nếu có GPU, T5n (`runs/T5_yolo26n_extra/weights/best.pt`) nếu chỉ có CPU.

### 2026-12-15: fine-tune Sim v6 sang Real mà không quên Sim (N1–N4)

- Khởi tạo v6 (yolo26n, 17 lớp), freeze 10, 30 epoch, trộn ảnh Sim vào train để ôn lại. Val = 68 ảnh Real + 200 ảnh Sim. Script: `scripts/vision/sim_retain_build.py`, `scripts/vision/sim_retain_select.py`, `experiments/vision_real_first/run_simretain.sh`. Lượt yolo26s pretrain Sim bị hủy theo yêu cầu.
- Val (mAP50 lớp 0/1, Real / Sim / Sim 17 lớp): v6 6.0/96.9/94.7; R3 71.8/85.2/54.7; N1 (1:1) 70.9/96.3/95.0; N3 (1:1, AdamW 5e-4) 70.4/96.2/95.0; N2 (1:2.5) 70.8/97.0/95.5; N4 (1:2.5, lr thấp) 70.3/96.3/95.6.
- Chọn N1 theo luật đặt trước (Sim val trong 3 điểm, Real val cao nhất). Test một lần: Real 81.8 (77.6–86.1), Sim 91.4 (88.9–93.6, v6 93.9, tụt 2.5). Lưới ảnh nhóm 93.1%, 6 m 70.8%, Nhật ngược sáng 45.6%.
- Kết luận: ôn Sim giữ được Sim (cả 17 lớp) nhưng phần Real vẫn kẹt ở mức R3 (khoảng 82–84), kém T2 94.5 / R2 92.6. Hai model vẫn tốt hơn.

### 2026-12-15: benchmark trên lưới ảnh Godot của nhân vật (twin + NPC)

- 1.252 khung (14 nhân vật, 1–6 m, mọi góc, idle/walk), script `scripts/vision/twin_grid_detect.py`, kết quả `eval/twin_grid_detect.json`. Vai trò chấm trên 1.008 khung có vai trò biết trước (medical_* = doctor, patient_* = patient).
- Bắt được người: mọi model 100%, riêng v6 99.6% (thuan 90%). Bộ này quá dễ cho việc phát hiện.
- Đúng vai trò: N1 99.6, E4 97.8, v6 97.5, R3 96.0, T2 82.6, R2 79.9, T5n 79.5.

### 2026-12-15: soát bộ bushle/hospital-real-patient-doctor-v4

- Tải bản phát hành (sha 438b37a, checksum khớp) vào `data/external/bushle_v4/`. 3.563 ảnh (train 2.363 / val 500 / test 700), 2.962 patient + 2.061 doctor, 550 ảnh nền rỗng. Giấy phép: chỉ nghiên cứu học thuật. Nhãn do máy (YOLO26x + SigLIP + Qwen2.5-VL), không phải người.
- Script `scripts/vision/bushle_v4_audit.py`, kết quả `eval/bushle_v4_audit.json`. Không có dòng nhãn hỏng. Không trùng giữa các split của chính nó.
- Trùng với dữ liệu của mình (dHash <= 20): 35/26/37 ảnh nguồn `hf_hale` là bản sao ảnh Hale485, trong đó 2+4 ảnh train trùng test/val của mình, 7 ảnh test trùng test của mình. Đã bỏ toàn bộ `hf_hale` và mọi ảnh trùng: còn 2.324 / 474 / 663 (`data/external/bushle_v4_clean/*.txt`).
- Thiếu nhãn người (COCO yolo26s): 3,9–5,0% số ảnh, tốt hơn hospital2 (7,5%).
- So vai trò với T2 trên val+test: trùng 78% box khớp. Soi mắt 40 ca lệch: nhãn doctor mà T2 gọi patient gần như đều đúng là nhân viên mặc scrubs (T2 sai); nhãn patient mà T2 gọi doctor phần lớn đúng là bệnh nhân áo choàng, vài box là mảnh tay/chân hoặc người mặc scrubs bị gán patient.
- Chấm trên test sạch 663 ảnh (mAP50 0/1): v6 19.8, N1 44.7, R3 47.7, R2 62.5, T5n 64.6, T2 66.5. Bộ này khó hơn hẳn test 139 ảnh, đặc biệt patient (30–55).

### 2026-12-16: N1 + bushle v4 (M1, M2)

- Khởi tạo N1, train = 744 thật cũ + 2.324 bushle sạch + 3.068 Sim (1:1), 30 epoch. Val = 68 + 474 bushle + 200 Sim. Script `experiments/vision_real_first/run_bushle.sh`.
- Val (Real cũ / bushle / Sim 0-1 / Sim 17 lớp): N1 70.9/51.9/96.3/95.0; M1 (freeze 10) 66.5/72.3/96.1/95.4; M2 (freeze 0) 77.2/79.7/96.1/95.6. Chọn M2.
- Test một lần M2: Real 139 ảnh 88.7 (85.0–92.4), P 90.1 D 87.4; bushle 663 ảnh 74.2 (P 63.1 D 85.4); Sim 884 ảnh 94.3 (v6 93.9). Lưới ảnh nhóm 91.8% (N1 93.1, T2 99.3), 6 m 69.2%, Lạc 50%, Nhật lần 2 43.9%.
- So sánh: T2 test 139 = 94.5, bushle = 66.5 (T2 chưa học bushle nên chưa công bằng).

### 2026-12-16: T2b = công thức T2 (yolo26s COCO, 2 lớp, freeze 10, 40 epoch) + bushle v4 sạch

- Train 744 + 2.324, val 68 + 474. Script `experiments/vision_real_first/run_t2b.sh`.
- Val Real cũ / bushle: T2b 87.3/86.1, T2 89.2/65.0, M2 77.2/79.7.
- Test: Real 139 ảnh 93.4 (90.5–96.0), P 92.0 D 94.9 (T2 94.5, M2 88.7); bushle 663 ảnh 82.7 (P 75.3 D 90.0) (T2 66.5, M2 74.2). Lưới ảnh nhóm 98.1% (T2 99.3, M2 91.8), 6 m 95.4% (T2 98.5), Nhật lần 2 77.2% (T2 93.0).
- Hướng chốt (người dùng, 2026-12-16): Godot/RL dùng v6 hoặc M2; robot dùng dòng T. T2b là ứng viên chính cho robot.
