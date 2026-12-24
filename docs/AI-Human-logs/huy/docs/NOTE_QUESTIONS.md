# Ghi chú Hỏi–Đáp nhanh Digital Twin 3D & Chương 3 (`NOTE_QUESTIONS.md`)

- **Motivation/Background**: Chuẩn bị bảo vệ/báo cáo môn học từ tài liệu báo cáo chính [main.pdf](../../../../latex/main.pdf) (trọng tâm **Chương 3 — Dựng Digital Twin từ video người thật**, tr. 14–29, liên kết với §2.5.2, Chương 4, 5, 6, 7). Phiên `2026-12-23` chốt cách nắm sâu Chương 3 & khoanh phạm vi lý thuyết NPC; phiên `2026-12-24` đào sâu bộ ba Vision (**YOLO26 + YuNet + OSNet**), chuỗi giọng nói (**ASR → NLU → Dialogue → TTS**) và lý do tách **RL Policy vs Dialogue Policy**.
- **Purpose**: Chắt lọc các câu hỏi–đáp thực tế thành ghi chú ngắn gọn, chống wall of text, gắn đúng dẫn chứng từ `main.pdf`, mã nguồn `sim_vision/` và mục bẫy dễ nhầm khi bảo vệ môn học.
- **Overview Pipeline**: Đọc [03_digital_twin.tex](../../../../latex/chapters/03_digital_twin.tex) & [main.pdf](../../../../latex/main.pdf) (tr. 28–44) → đối chiếu [02_moi_truong_godot.tex](../../../../latex/chapters/02_moi_truong_godot.tex), [04_rl.tex](../../../../latex/chapters/04_rl.tex), [05_vision.tex](../../../../latex/chapters/05_vision.tex), [06_stt.tex](../../../../latex/chapters/06_stt.tex), [07_nlu.tex](../../../../latex/chapters/07_nlu.tex), [identity_eval.md](../../../../sim_vision/reports/identity_eval.md), [05_DIGITAL_TWIN_3D_SIM.md](../../../reports/domains/05_DIGITAL_TWIN_3D_SIM.md) và mã nguồn `sim_vision/` → gom thành Q&A đúng khung [note-question/SKILL.md](../rules/note-question/SKILL.md) → chốt bảng lưu ý dễ nhầm.
- **Detailed Plan**: Q1 (Cách nắm chắc Chương 3 vượt mức thuộc quy trình + bản đồ nút thắt A/B/C → Chương 5); Q2 (Có cần nhét/học lý thuyết NPC vào report không & đúng 6 khái niệm cần nắm trong phạm vi môn); Q3 (6 câu hỏi xoáy "tủ" của giảng viên về Chương 3); Q4 (`YuNet` và `OSNet` là gì — What/Why/When/Which); Q5 (Phân vai sâu `YOLO26 + YuNet + OSNet`, lý do chọn & nguồn Pretrain vs Fine-tune); Q6 (`ASR`, `NLU`, `Dialogue`, `TTS` là gì — chuỗi giao tiếp giọng nói tiếng Việt); Q7 (Vì sao slide kiến trúc có tận 2 Policy: `RL Policy` vs `Dialogue Policy`); Lưu ý nhanh dễ nhầm khi vấn đáp.
- **References**: [main.pdf](../../../../latex/main.pdf), [03_digital_twin.tex](../../../../latex/chapters/03_digital_twin.tex), [02_moi_truong_godot.tex](../../../../latex/chapters/02_moi_truong_godot.tex), [04_rl.tex](../../../../latex/chapters/04_rl.tex), [05_vision.tex](../../../../latex/chapters/05_vision.tex), [06_stt.tex](../../../../latex/chapters/06_stt.tex), [07_nlu.tex](../../../../latex/chapters/07_nlu.tex), [identity_eval.md](../../../../sim_vision/reports/identity_eval.md), [05_DIGITAL_TWIN_3D_SIM.md](../../../reports/domains/05_DIGITAL_TWIN_3D_SIM.md), [FLOW.md](../feat/render-3d/docs/FLOW.md), [EVALUATION.md](../feat/render-3d/docs/EVALUATION.md), [extract_frames.py](../../../../sim_vision/python/identity/scan/extract_frames.py), [scan_to_tu.py](../../../../sim_vision/python/identity/scan/scan_to_tu.py), [fix_eyes.py](../../../../sim_vision/python/identity/scan/fix_eyes.py), [project_frames.py](../../../../sim_vision/python/identity/scan/project_frames.py), [make_npc_heads_tu.py](../../../../sim_vision/python/identity/make_npc_heads_tu.py), [carve_body.py](../../../../sim_vision/python/identity/scan/carve_body.py), [reconstruct_gaps.py](../../../../sim_vision/python/identity/scan/reconstruct_gaps.py), [scan_body.py](../../../../sim_vision/python/identity/scan/scan_body.py), [models.py](../../../../sim_vision/python/identity/models.py), [osnet.py](../../../../sim_vision/python/identity/osnet.py), [reid_service.py](../../../../sim_vision/python/identity/reid_service.py), [rl_policy_server.py](../../../../sim_vision/python/rl_policy_server.py), [gipformer_transcriber.py](../../../../sim_vision/python/voice/gipformer_transcriber.py), [transcriber.py](../../../../sim_vision/python/voice/transcriber.py), [phobert_intent.py](../../../../sim_vision/python/nlu/phobert_intent.py), [policy.py](../../../../sim_vision/python/nlu/policy.py), [tts_engine.py](../../../../sim_vision/python/tts/tts_engine.py), [tts_server.py](../../../../sim_vision/python/tts/tts_server.py), [npc_face.gd](../../../../sim_vision/godot/scripts/npc_face.gd), [main.gd](../../../../sim_vision/godot/scripts/main.gd), [SKILL.md](../rules/note-question/SKILL.md).
- **Created**: 2026-12-23T20:19:00+07:00
- **Last Updated**: 2026-12-24T17:29:00+07:00

`[STATUS: ACTIVE]`

---

## Table of Contents

- [Q1. `main.pdf` Chương 3 tập trung vào gì và làm sao để nắm chắc "Dựng Digital Twin từ video người thật" thay vì chỉ thuộc quy trình?](#q1-mainpdf-chương-3-tập-trung-vào-gì-và-làm-sao-để-nắm-chắc-dựng-digital-twin-từ-video-người-thật-thay-vì-chỉ-thuộc-quy-trình)
- [Q2. Có cần hiểu hay trình bày lý thuyết NPC vào report không? Trong phạm vi môn này cần hiểu đúng những lý thuyết nào?](#q2-có-cần-hiểu-hay-trình-bày-lý-thuyết-npc-vào-report-không-trong-phạm-vi-môn-này-cần-hiểu-đúng-những-lý-thuyết-nào)
- [Q3. Những câu hỏi xoáy dễ gặp nhất khi bảo vệ Chương 3 là gì?](#q3-những-câu-hỏi-xoáy-dễ-gặp-nhất-khi-bảo-vệ-chương-3-là-gì)
- [Q4. `YuNet` và `OSNet` là gì? (What / Why / When / Which)](#q4-yunet-và-osnet-là-gì-what--why--when--which)
- [Q5. Phân vai chính xác `YOLO26 + YuNet + OSNet`, tại sao chọn đúng 3 model này và nguồn Pretrain / Fine-tune?](#q5-phân-vai-chính-xác-yolo26--yunet--osnet-tại-sao-chọn-đúng-3-model-này-và-nguồn-pretrain--fine-tune)
- [Q6. `ASR`, `NLU`, `Dialogue`, `TTS` là gì? (Chuỗi giao tiếp giọng nói của robot)](#q6-asr-nlu-dialogue-tts-là-gì-chuỗi-giao-tiếp-giọng-nói-của-robot)
- [Q7. Sao trên slide kiến trúc có tận 2 policy (`RL Policy` và `Dialogue Policy`)?](#q7-sao-trên-slide-kiến-trúc-có-tận-2-policy-rl-policy-và-dialogue-policy)
- [Lưu ý nhanh dễ nhầm khi vấn đáp](#lưu-ý-nhanh-dễ-nhầm-khi-vấn-đáp)

---

## Q1. `main.pdf` Chương 3 tập trung vào gì và làm sao để nắm chắc "Dựng Digital Twin từ video người thật" thay vì chỉ thuộc quy trình?

**Chốt thẳng:** Chương 3 ([03_digital_twin.tex](../../../../latex/chapters/03_digital_twin.tex), `main.pdf` tr. 14–29) **không kiểm tra khả năng nhớ thuộc lòng lệnh/code**, mà xoay quanh **4 trụ cột**: *(1) Lý do phải dựng Digital Twin*, *(2) Nút thắt lỗi & cách xử lý ở 3 chặng A–B–C*, *(3) Cách đo Sim2Real 2 tầng & phát hiện ở Bảng 3.1*, và *(4) Vòng lặp sửa lỗi có ngưỡng đo*. Để vượt mức "chỉ biết quy trình", ở **mỗi bước bạn chỉ cần thuộc 3 thứ: Lỗi gì hay xảy ra → Giải bằng kỹ thuật gì → Ngưỡng đạt là bao nhiêu**.

### 1. Bản đồ 4 trụ cột của Chương 3 trong `main.pdf`
1. **Bài toán & đầu vào (§3.1–§3.3):** Nhân vật Rocketbox sẵn mang dáng/đồ phương Tây → không đo được khoảng cách Sim2Real trên cùng 1 danh tính. Dùng 2 video điện thoại 4K 30fps (`<tên>_1.mp4` đầu, `<tên>_2.mp4` toàn thân) + 1 bộ ảnh thật 30 góc `<tên>_3a`, chạy trên Mac mini M4 16 GB qua Tailscale + RealVNC.
2. **Pipeline 3 chặng A → B → C (§3.4–§3.7):** Chặng A dựng đầu chuẩn lưới TU 4K; Chặng B dựng thân + cắt màng dính + ghép đầu & rig 20 xương Rocketbox; Chặng C nạp vào Godot (`npc_face.gd`), render preview 10 khung & video 15s (`450` khung).
3. **Đo Sim2Real 2 tầng & kết quả (§3.8–§3.9):** Tầng 1 = Hard Gate hình học; Tầng 2 = đo bằng chính 4 model AI của robot (`YOLO26n`, `YuNet`, `SFace`, `OSNet` trên gallery 11 người, 30 ảnh thật vs 330 ảnh sim).
4. **Vòng lặp sửa lỗi & hạn chế (§3.10–§3.12):** Chứng minh sửa lỗi dựa trên số liệu qua ví dụ **Thuần v1 → v7** (10 lỗi cứng → sạch lỗi) và nhìn thẳng hạn chế (phụ thuộc Mac, còn chỉnh tay ở cổ/tay/gấu áo).

### 2. Bảng nắm sâu từng bước theo tư duy *"Lỗi gì → Cách giải → Ngưỡng đạt"*

| Chặng / Bước | Nút thắt lỗi hay hỏng nhất | Cách xử lý trong repo (File & Hàm) | Ngưỡng đạt (`main.pdf`) |
| :--- | :--- | :--- | :--- |
| **Quay video (§3.3)** | Ảnh mờ, sai màu HDR, bóng đổ dính chết vào da/áo, hói đỉnh đầu | 4K 30fps, tắt HDR, khóa AE/AF, đứng chữ A yên, đi 3 vòng + 1 vòng trên đỉnh đầu | Tối thiểu **`150` frame** nét (`≥ 35%` trung vị Laplace, [extract_frames.py#L16](../../../../sim_vision/python/identity/scan/extract_frames.py#L16)) |
| **A2–A3: Đầu → TU (§3.5)** | Mesh Object Capture mỗi lần ra topology/số đỉnh khác nhau → không gắn mắt/cổ chung được | Object Capture → `usdz_to_obj.py` → 68 landmarks + NICP khớp lưới chuẩn **FaceScape TU** ([scan_to_tu.py#L174](../../../../sim_vision/python/identity/scan/scan_to_tu.py#L174)) | `≥ 70%` pose; sai số mặt **`≤ 0.2 mm`** (med), **`≤ 0.8 mm`** (p95), `0/68` thiếu depth |
| **A4–A5: Mắt & Texture (§3.5.4)** | Mắt bóng/chớp bị hỏng; đỉnh tóc bị lóa trắng | Vá hốc mắt ([fix_eyes.py#L124](../../../../sim_vision/python/identity/scan/fix_eyes.py#L124)), lọc chớp mắt (`EAR`) chiếu ảnh gốc 4K ([project_frames.py](../../../../sim_vision/python/identity/scan/project_frames.py)), xuất `npc_heads_scan/` ([make_npc_heads_tu.py#L231](../../../../sim_vision/python/identity/make_npc_heads_tu.py#L231)) | Phủ UV **`≥ 75%`**, sai số chiếu **`≤ 10 px`**, lóa tóc **`≤ 1%`** |
| **B1–B4: Cắt màng dính (§3.6.1–4)** | Màng lưới lấp kín nách, hông, kẽ đùi; remesh 7 mm cũ làm mờ hết cổ áo/logo | Apple Vision mask → **Visual Hull** + Nelder-Mead ([carve_body.py](../../../../sim_vision/python/identity/scan/carve_body.py)) → giao **SDF 4,5 mm** ([reconstruct_gaps.py#L28](../../../../sim_vision/python/identity/scan/reconstruct_gaps.py#L28), [#L229](../../../../sim_vision/python/identity/scan/reconstruct_gaps.py#L229)) | `≥ 75%` pose; sai số viền VH **`≤ 5 px`**; giữ **`~95%`** đỉnh & UV gốc |
| **B5: Ghép đầu & Rig (§3.6.5)** | Lệch cổ, tay gãy khi đi, gấu áo bị đùi kéo rách | ICP ghép đầu–cổ ([scan_body.py#L178](../../../../sim_vision/python/identity/scan/scan_body.py#L178)) + xoay xương & gán weight **20 xương** ([reconstruct_gaps.py#L702](../../../../sim_vision/python/identity/scan/reconstruct_gaps.py#L702)); gấu áo gán `Pelvis` | ICP **`≤ 5 mm`**, `0` đỉnh weight=0, đối xứng tay **`≥ 0.70`**, chân **`≥ 0.80`**, chạm sàn |
| **C: Godot & Video (§3.7)** | Đóng VNC sớm mất frame (143/450); sai tốc độ khung hình | `attach_body_scan` ([npc_face.gd#L552](../../../../sim_vision/godot/scripts/npc_face.gd#L552)), `attach_3d` ([npc_face.gd#L317](../../../../sim_vision/godot/scripts/npc_face.gd#L317)), `_attach_twin` ([main.gd#L2396](../../../../sim_vision/godot/scripts/main.gd#L2396)), cờ `--fixed-fps 30` | Đủ **`450/450`** khung (15s, `1280×720`, 30fps) |

### 3. Ý "ăn điểm" nhất cần nhớ khi thuyết trình: Cầu nối Chương 3 → Chương 5
- Bảng 3.1 (`main.pdf` tr. 25) không chỉ để khoe nhân vật đẹp, mà để **phát hiện 2 kết luận khoa học trực tiếp cho robot**:
  1. **OSNet Re-ID vượt được miền Sim→Real:** Đạt **`100%`** Rank-1 có điều kiện trên `ha_v2` (2/58 khung `v6` thấy) và `lac` (16/30 khung), gần như `0%` nhận nhầm → quần áo/dáng Digital Twin đủ trung thực.
  2. **Phát hiện lỗ hổng lớn của `YOLO26n v6`:** Fine-tune thuần trên sim chỉ thấy **`3.3%`** ảnh thật ngoài trời của `ha_v2` và **`21.7%`** của `nhat_v2`, trong khi `YOLO26n` COCO gốc đạt **`96.7%–100%`** → chứng minh detector bị **overfit nền tường gạch Godot**, chính là động lực trực tiếp để nhóm trộn dữ liệu Real+Sim tạo ra `M2` và `T2b` ở [Chương 5](../../../../latex/chapters/05_vision.tex#L171).

---

## Q2. Có cần hiểu hay trình bày lý thuyết NPC vào report không? Trong phạm vi môn này cần hiểu đúng những lý thuyết nào?

Cần tách rõ **2 tầng**:

1. **Trình bày vào report / slide:** **KHÔNG viết lý thuyết đồ họa/3D kiểu sách giáo khoa.** Bản thân `main.pdf` (§2.5 & Chương 3) viết rất thực dụng: không có công thức toán ma trận chiếu, không chứng minh SDF/ICP/Skinning — chỉ nêu **tên phương pháp + vai trò + lý do chọn + con số đo**.
2. **Hiểu để bảo vệ trước hội đồng:** **CÓ — nhưng chỉ cần hiểu ở mức trực giác kỹ thuật** cho đúng **6 khái niệm** xuất hiện trực tiếp trong Chương 2 & Chương 3.

### Đúng 6 khái niệm NPC/3D cần hiểu (What / Why / Which)

1. **Tiến hóa NPC 4 bước & Rocketbox 81 xương (`§2.5.2`):**
   - **What:** 4 cấp: dán ảnh mặt phẳng → mặt 3D FaceScape → đầu TU gắn thân Rocketbox → toàn thân Digital Twin. Mọi bản đều bám chung bộ khung xương **Microsoft Rocketbox 81 xương (`Bip01 *`, chuẩn `human_m06`)**.
   - **Why:** Để kế thừa 100% animation sẵn có (đi, đứng, ngồi chờ, nhường đường) mà không phải làm animation mới cho từng người.
   - **Which:** [02_moi_truong_godot.tex](../../../../latex/chapters/02_moi_truong_godot.tex) §2.5.2, [npc_face.gd#L552](../../../../sim_vision/godot/scripts/npc_face.gd#L552).

2. **Photogrammetry (Apple Object Capture) (`§3.3`, `§3.5.2`):**
   - **What:** Kỹ thuật dựng lại lưới 3D + ảnh trải phẳng bề mặt (**UV texture map**) từ nhiều ảnh 2D chụp xung quanh một vật thể đứng yên bằng cách đối sánh điểm đặc trưng giữa các góc nhìn.
   - **Why:** Đây là lý do **người phải đứng yên, camera phải đi vòng quanh** (nếu xoay ghế, nền đứng yên làm hỏng phép tính vị trí camera) và tránh vải đen/bóng trơn (ít điểm đặc trưng).
   - **Which:** `photogrammetry.swift`, `usdz_to_obj.py`.

3. **Topology chuẩn TU (FaceScape) & 68 Facial Landmarks (`§3.5.3`):**
   - **What:** **Topology** là cấu trúc nối các đỉnh/tam giác của lưới 3D; **TU** là lưới đầu mẫu cố định của FaceScape nơi mọi vị trí mắt, mũi, miệng, cổ luôn có cùng mã đỉnh (`vertex index`).
   - **Why:** Quét 3D trực tiếp mỗi lần ra lưới lộn xộn khác nhau → khớp về lưới chuẩn TU bằng 68 điểm mốc mặt mới chạy tự động được 1 bộ code gắn nhãn cầu 3D, vá mắt và ghép cổ cho tất cả thành viên.
   - **Which:** [scan_to_tu.py#L98](../../../../sim_vision/python/identity/scan/scan_to_tu.py#L98) (`scan_landmarks`), [#L174](../../../../sim_vision/python/identity/scan/scan_to_tu.py#L174) (`nicp`).

4. **Visual Hull & SDF 4,5 mm vs Voxel Remesh 7 mm (`§3.6.3–3.6.4`):**
   - **What:** **Visual Hull** là phép chiếu 3D ngược lại lên `person mask` 2D ở mọi góc: chỗ nào nằm ngoài hình bóng người thì gọt bỏ. **SDF (Signed Distance Field)** biểu diễn bề mặt bằng khoảng cách có dấu (âm = trong cơ thể, dương = ngoài).
   - **Why:** Bản quét toàn thân hay bị "màng vịt" lấp khe nách/đùi. Remesh toàn thân 7 mm mở được khe nhưng xóa mờ cổ áo/logo; giao **SDF ∩ Visual Hull ở 4,5 mm** chỉ đục đúng vùng khe hở và giữ nguyên **`~95%`** đỉnh + texture 4K cho Re-ID.
   - **Which:** [carve_body.py](../../../../sim_vision/python/identity/scan/carve_body.py), [reconstruct_gaps.py#L28](../../../../sim_vision/python/identity/scan/reconstruct_gaps.py#L28), [#L229](../../../../sim_vision/python/identity/scan/reconstruct_gaps.py#L229).

5. **ICP ghép đầu–cổ & Rigging / Skinning Weight (`§3.6.5`):**
   - **What:** **ICP (Iterative Closest Point)** là thuật toán tịnh tiến/xoay đầu lặp dần sao cho khoảng cách điểm cổ khớp sát thân (`≤ 5 mm`). **Skinning Weight** là trọng số (tổng = 1) quyết định mỗi đỉnh lưới đi theo xương nào khi animation chạy.
   - **Why:** Nếu gấu áo dưới hông ăn weight xương đùi (`Thigh`), khi bước đi áo sẽ bị kéo rách; gán về xương chậu (`Pelvis`) thì áo rủ tự nhiên.
   - **Which:** [scan_body.py#L178](../../../../sim_vision/python/identity/scan/scan_body.py#L178), [reconstruct_gaps.py#L702](../../../../sim_vision/python/identity/scan/reconstruct_gaps.py#L702).

6. **Đo Sim2Real (Gallery 11 người, Rank-1, False Match Rate) (`§3.8–3.9`):**
   - **What:** **Rank-1 Sim→Real** là đăng ký bằng ảnh Godot (2 m nhìn thẳng), rồi hỏi mô hình có xếp đúng ảnh thật của người đó lên hạng #1 trong tập 11 người (1 twin + 10 Rocketbox nhiễu) không; **Real→Sim** là chiều ngược lại.
   - **Why:** Chứng minh định lượng Digital Twin có đủ giống người thật *dưới con mắt của AI robot* hay không, chứ không chỉ nhìn "đẹp bằng mắt người".
   - **Which:** [03_digital_twin.tex](../../../../latex/chapters/03_digital_twin.tex) §3.8–§3.9, [EVALUATION.md](../feat/render-3d/docs/EVALUATION.md).

### Chốt ranh giới phạm vi môn học

| NÊN nắm để trả lời vấn đáp | KHÔNG cần học sâu / KHÔNG nhét vào report |
| :--- | :--- |
| Bản chất trực giác 6 khái niệm trên + **tại sao chọn** (SDF 4,5 mm thay 7 mm, TU thay raw mesh, Pelvis thay Thigh) | Công thức toán học của Bundle Adjustment, Linear Blend Skinning (LBS), Marching Cubes, tối ưu Nelder-Mead |
| Ý nghĩa các chỉ số chính (ICP `≤ 5 mm`, VH `≤ 5 px`, `450/450` frame, `Rank-1`, `FAR`) và 3 kết luận từ Bảng 3.1 | Chi tiết cấu trúc file nhị phân USDZ/GLB, shader đồ họa Forward+ / PBR cấp GPU |
| Cách gắn NPC vào Godot (`twin_id`, `npc_face.gd`, `--no-twin`) & ví dụ sửa lỗi Thuần v1→v7 | Tự viết thuật toán rigging/photogrammetry từ đầu bằng C++/CUDA |

---

## Q3. Những câu hỏi xoáy dễ gặp nhất khi bảo vệ Chương 3 là gì?

1. **"Sao không dùng luôn NPC Rocketbox có sẵn cho nhanh?"**
   - Rocketbox mang mặt/đồ phương Tây nên **không có cặp ảnh thật cùng danh tính** để đo Sim2Real gap. Digital Twin của chính thành viên vừa không vướng bản quyền/quyền riêng tư, vừa giúp phát hiện ra lỗi `YOLO26n v6` overfit nền Godot (`3.3%` trên `ha_v2`) trước khi triển khai thật.
2. **"Tại sao phải dùng SDF 4,5 mm thay vì voxel remesh 7 mm?"**
   - Voxel remesh toàn thân ở 7 mm làm mịn bay mất chi tiết cổ áo, túi, sọc và chữ trên áo — đúng những đặc trưng **OSNet Re-ID** cần. Giao `SDF ∩ Visual Hull` ở `4,5 mm` giữ nguyên **`~95%`** đỉnh & UV 4K gốc, chỉ cắt sạch phần màng thừa ở nách/hông/đùi.
3. **"Pipeline phụ thuộc máy Mac (Object Capture + Apple Vision) — không có Mac thì hệ thống chết à?"**
   - **Không.** Chỉ khâu dựng asset *offline* dùng Mac mini M4; khi đã xuất ra 4 file `.json/.png`, toàn bộ mô phỏng **Godot 4.7.2** chạy đa nền tảng Windows/Linux/macOS. Nếu muốn bỏ Mac hoàn toàn, có thể thay Object Capture bằng **COLMAP/OpenMVS** và Apple Vision bằng **SAM2** mà **không phải đổi định dạng đầu ra cho Godot** (`main.pdf` §3.12).
4. **"Vì sao trong Bảng 3.1, `nhat_v2` đạt `OSNet Real→Sim = 0%` còn `lac` đạt `100%`?"**
   - Do **ánh sáng ảnh thật khi đăng ký**: bộ ảnh của Nhật chụp buổi tối bị đèn chiếu ngược tạo tương phản gắt, còn hành lang Godot sáng đều → lấy ảnh tối làm mẫu đăng ký tìm trong ảnh sáng bị lệch phân phối mạnh. Đây chính là bằng chứng thực nghiệm giải thích quy tắc quay dưới ánh sáng đều ở §3.3.
5. **"Làm sao chứng minh nhóm sửa lỗi nhân vật có phương pháp chứ không chỉnh tay cảm tính?"**
   - Nhóm áp dụng **vòng lặp 5 bước + Hard Gate tầng 1** (§3.10): lưu số liệu trước sửa → khoanh đúng chặng hỏng → chạy lại chặng đó → đo lại toàn bộ để chống hồi quy (*regression*) → đối chiếu trước/sau. Ví dụ **Thuần**: từ `v1` hỏng 10 ngưỡng cứng (lơ lửng `2.68 cm`, cụt chân, xẹp tay, kính đâm vào mặt, video thiếu còn `143/450`) → `v7` đạt hở cổ p95 **`0.402 mm`**, kính cách mặt **`12 mm`**, đối xứng tay **`0.85`**, chân **`0.97`**, đủ `450/450` khung.
6. **"Chạy Godot qua SSH trên Mac mini có được không?"**
   - **Không chạy thuần SSH cho 2 bước đồ họa:** Object Capture sẽ báo lỗi thiếu dung lượng và Godot không mở được cửa sổ render; phải chạy trong phiên đăng nhập có màn hình (RealVNC Viewer) kết hợp `--fixed-fps 30` để không mất khung hình.

---

## Q4. `YuNet` và `OSNet` là gì? (What / Why / When / Which)

**Chốt thẳng:** Cả hai đều là mô hình **pretrained nhẹ (không train lại)** trong tầng nhận diện bệnh nhân ([05_vision.tex#L118-L125](../../../../latex/chapters/05_vision.tex#L118-L125)), nhưng làm **2 việc hoàn toàn khác nhau**: **`YuNet` chỉ tìm "mặt nằm ở đâu"** (*Face Detection*), còn **`OSNet` trích xuất vân đặc trưng toàn thân để nhận đúng "có phải người lúc nãy không"** (*Person Re-ID*).

### 1. `YuNet` — Phát hiện khuôn mặt (Face Detector)
- **What:** Mạng phát hiện khuôn mặt siêu nhẹ của OpenCV Zoo (**`0,23 MB` ONNX**, `~4 ms`), trả về khung chữ nhật khuôn mặt + `5` điểm mốc mắt/mũi/miệng + điểm tin cậy (ngưỡng `0.6`). **Không** phân biệt người A với người B.
- **Why:** Xác nhận bệnh nhân **đang quay mặt nhìn robot** khi đăng ký (`enroll`) để tránh ghi nhầm người đi ngang quay lưng, đồng thời đưa tọa độ mặt (4 chỉ số `24–27`) cho RL Engage V3 điều chỉnh góc ngẩng đầu camera (`head pitch`).
- **When:** Chạy trong chế độ `enroll` (lúc bệnh nhân nói chuyện) và trong benchmark Digital Twin (kiểm tra mô hình có tìm ra mặt không, kèm cắt mặt cho `SFace` offline).
- **Which:** `FaceModel` ([models.py#L40](../../../../sim_vision/python/identity/models.py#L40)) và `detect_faces` ([reid_service.py#L72](../../../../sim_vision/python/identity/reid_service.py#L72)).

### 2. `OSNet` (`OSNet x0.25`) — Tái nhận diện cơ thể (Body Re-ID)
- **What:** Mạng **Omni-Scale Network** học đặc trưng đa tỉ lệ (từ màu áo, dáng người lớn đến chi tiết nhỏ như cổ áo, logo, giày). Bản `x0.25` pretrained trên tập **MSMT17** cực nhẹ (**`~0,20M` tham số**, `9,34 MB`, `~9 ms` cho 1–3 người trên MPS): nhận ảnh cắt người `128×256` → xuất vector **embedding `512` chiều** chuẩn hóa L2, rồi so khớp bằng độ tương đồng cosine.
- **Why:** Không dùng nhận diện mặt (`SFace`) để bám đường vì khi bệnh nhân **quay ngang/quay lưng** (`|view| ≥ 135°`) hoặc đứng xa `3–6 m` (mặt chỉ còn `10–22 px`), `SFace` rớt xuống **`0–1%`**, trong khi `OSNet` vẫn đạt **`94–95%`** nhờ nhận theo quần áo & dáng toàn thân ([05_vision.tex#L128-L133](../../../../latex/chapters/05_vision.tex#L128-L133)).
- **When:** Chạy liên tục trên **cả camera trước và camera sau** ở chế độ `enroll` (lưu tối đa 3 mẫu gốc trong RAM) và `track` (bám đúng bệnh nhân đang dẫn với ngưỡng cosine `≥ 0,75`, margin `≥ 0,05`), đồng thời dùng đo Sim2Real ở Chương 3 (Bảng 3.1).
- **Which:** `ReidModel` ([models.py#L86](../../../../sim_vision/python/identity/models.py#L86)), kiến trúc gốc [osnet.py#L1](../../../../sim_vision/python/identity/osnet.py#L1) và `ReidAugmenter.augment` ([reid_service.py#L84](../../../../sim_vision/python/identity/reid_service.py#L84)).

- **Kết luận 1 câu:** Trong đồ án này, **`YOLO26` khoanh "có người ở đâu" → `YuNet` xác nhận "người đó đang quay mặt lại" → `OSNet` chụp lại "vân quần áo/dáng người 512 số" để đi trước dẫn đường vẫn nhận ra đúng bệnh nhân khi nhìn từ phía sau.**

---

## Q5. Phân vai chính xác `YOLO26 + YuNet + OSNet`, tại sao chọn đúng 3 model này và nguồn Pretrain / Fine-tune?

### 1. Chỉnh chuẩn lại vai trò từng model (tránh nói lệch khi vấn đáp)
- **`YOLO26` không chỉ xuất box người:** Bản `v6`/`M2` phát hiện **`17` lớp bệnh viện** (tách `patient` vs `doctor` + `15` đạo cụ như `wheelchair`, `elevator_doors`, `queue_kiosk`...), còn `T2b` phát hiện **`2` lớp người (`patient`/`doctor`)**. Sau đó code Python ([reid_service.py#L88-L99](../../../../sim_vision/python/identity/reid_service.py#L88-L99)) **lọc riêng các box `patient`** (cao $\ge 8\%$ ảnh) rồi cắt ảnh thân người gửi sang `OSNet`.
- **`YuNet` = vị trí mặt + 5 điểm mốc (`2 mắt, mũi, 2 khóe miệng`) + `conf`:** **Đúng.** Nhưng lúc robot chạy thật chỉ dùng **box mặt** (xác nhận bệnh nhân quay mặt lại khi `enroll` & gửi 4 tọa độ mặt cho RL chỉnh góc đầu camera); còn **5 điểm mốc** chỉ dùng khi chạy `SFace` *offline* để căn thẳng mặt (`alignCrop`, [models.py#L82](../../../../sim_vision/python/identity/models.py#L82)).
- **`OSNet` chuyên trích xuất embedding thân người (KHÔNG tự tìm hay cắt người):** Nó là mạng **CNN encoder** nhận miếng ảnh cắt thân người (`128×256`) từ box của `YOLO26`, qua các nhánh tích chập **đa tỉ lệ (Omni-Scale)** để nén thành **vector `512` số thực chuẩn hóa L2** đại diện cho quần áo & dáng toàn thân.

### 2. Tại sao chọn đúng 3 model này & nguồn Pretrain / Fine-tune?

| Model | Pretrain gốc | Có Fine-tune không? | Lý do chọn (thay vì ứng viên bị loại) |
| :--- | :--- | :--- | :--- |
| **`YOLO26` (`n` / `s`)** | **COCO (80 lớp)** (`26n`: `2.41M`, `26s`: `9.50M` params) | **CÓ — Fine-tune 3 bản:** `v6` (`26n`, 17 lớp sim), `M2` (`26n`, 17 lớp lai Real+Sim), `T2b` (`26s`, 2 lớp Real) ([05_vision.tex#L367-L388](../../../../latex/chapters/05_vision.tex#L367-L388)) | Đối chuẩn 4 model trên 600 khung Godot ([05_vision.tex#L45-L67](../../../../latex/chapters/05_vision.tex#L45-L67)): loại `MobileNetV2-SSD` vì **6,6% FPR** (nhận xe lăn trống thành người); chọn `YOLO26n` thay `YOLOv8n`/`YOLO11n` vì thiết kế **end-to-end NMS-free** (tách đám đông mượt), gọn nhất (`2.4M`), **sai góc lái nhỏ nhất (`0.33°`)**, `0%` FPR, `3.5–5.4 ms` trên RTX 3050. |
| **`YuNet`** | **WIDER FACE** (OpenCV Zoo `2023mar.onnx`, MIT) | **KHÔNG — Dùng nguyên pretrained** ([models.py#L3-L5](../../../../sim_vision/python/identity/models.py#L3-L5)) | Siêu nhẹ (**`0.23 MB`**, `~4 ms` chạy thẳng CPU bằng `cv2`, **0 MB VRAM**), bắt `100%` mặt ở `2–3 m` trên `640×480` ([identity_eval.md#L7-L16](../../../../sim_vision/reports/identity_eval.md#L7-L16)), nhẹ hơn hẳn RetinaFace/MTCNN. |
| **`OSNet x0.25`** | **MSMT17** (126k ảnh, 4.101 người đa camera/ánh sáng, MIT) | **KHÔNG — Dùng nguyên pretrained** ([models.py#L4-L5](../../../../sim_vision/python/identity/models.py#L4-L5)) | **Thay `SFace` khi bám đường:** quay lưng/xa `3–6 m` thì mặt chỉ còn `10–22 px` (`SFace` rớt `0–1%`), còn `OSNet` giữ **`94–99%`** ([identity_eval.md#L100-L108](../../../../sim_vision/reports/identity_eval.md#L100-L108)). **Chọn `x0.25` thay `x1.0`:** chỉ `~0.20M` params (`9.34 MB`, `~9 ms` MPS), `x1.0` nặng hơn nhiều nhưng không chính xác hơn. |

### 3. Bản chất sâu nhất để chốt với thầy: *Vì sao `YOLO26` PHẢI fine-tune, còn `YuNet` & `OSNet` lại KHÔNG?*
- **`YOLO26` bắt buộc fine-tune** vì COCO gốc chỉ có 1 nhãn chung `person` — **không tách được `patient` (người cần giúp) với `doctor` (nhân viên cần tránh)** và không có 15 lớp đồ bệnh viện.
- **`YuNet` & `OSNet` làm bài toán tổng quát theo ngoại hình** (*"chỗ nào là mặt"* và *"2 ảnh cắt có giống dáng/đồ nhau không"*). Tập pretrain gốc (`WIDER FACE`, `MSMT17`) đã cực đa dạng nên chạy **zero-shot** trên cả Godot lẫn người thật vẫn đạt `98–99%` Rank-1 (Godot) và `100%` Sim→Real (`ha_v2`, `lac`) — không cần tốn dữ liệu train lại.

---

## Q6. `ASR`, `NLU`, `Dialogue`, `TTS` là gì? (Chuỗi giao tiếp giọng nói của robot)

**Chốt thẳng:** Đây là **4 mắt xích nối tiếp** giúp robot nghe–hiểu–quyết định–nói lại bằng tiếng Việt (*lưu ý: mắt xích cuối viết đúng là **`TTS`** — Text-to-Speech, không phải `TSS`*). Toàn bộ chuỗi **`ASR + NLU`** mặc định chạy **trên CPU (`0 MB VRAM`, `~201 MiB`)** để nhường sạch GPU cho `YOLO26` và Godot.

### 1. `ASR` (Automatic Speech Recognition — hay `STT`, nhận dạng tiếng nói)
- **What:** Chuyển âm thanh `16 kHz mono` người bệnh nói thành **văn bản (transcript)**.
- **Why / Cấu hình trong đồ án (cổng `:8766`):** Là nút thắt lớn nhất về độ trễ và chống ồn đám đông (`babble noise`). Mặc định dùng **`Gipformer-1.5-Hospital v2 INT8`** (Zipformer RNN-T `68M` params fine-tune từ bản gốc tiếng Việt, chạy `sherpa-onnx` CPU): **`71,77 MB`**, **`0 MB VRAM`**, **`~62 ms`** ở `10 dB / 2 m` (nhanh hơn `4,7×` so với `PhoASR LoRA v2` trên GPU), WER còn **`2,05%`** (clean) và **`6,07%`** (`10 dB / 2 m`). Có fallback sang **`PhoASR LoRA v2`** (`Whisper-small 242M`, GPU FP16) ([06_stt.tex#L256-L315](../../../../latex/chapters/06_stt.tex#L256-L315)).
- **Which:** `GipformerTranscriber` ([gipformer_transcriber.py#L108](../../../../sim_vision/python/voice/gipformer_transcriber.py#L108)), `PhoWhisperTranscriber` ([transcriber.py#L50](../../../../sim_vision/python/voice/transcriber.py#L50)).

### 2. `NLU` (Natural Language Understanding — hiểu ý định & rút trích thông tin)
- **What:** Đọc văn bản từ `ASR` → phân loại vào **`20` intent** (vd: `dan_duong`, `hoi_phong`, `cap_cuu`, `unknown`...) và rút trích **slots** (số phòng `302`, tên khoa...).
- **Why / Cấu hình trong đồ án (cùng cổng `:8766`):** Mặc định dùng **`PhoBERT NLU v3.1` ONNX INT8** (`129,56 MiB`, **`0 MB VRAM`**, fine-tune từ `PhoBERT-base-v2` khớp đúng phân bố lỗi Gipformer, tách từ bằng `underthesea`, ngưỡng `0,50`) đạt **`97,74%`** Acc ở `10 dB / 2 m`, **`100%` recall `cap_cuu`**, từ chối OOD `71,43%`. Trước model luôn có **luật cứng cấp cứu (`emergency rule`)** bắt từ khóa (*"khó thở"*, *"gọi bác sĩ"*, *"khoa cấp cứu"*) để kích hoạt ngay với độ tin cậy 100% ([07_nlu.tex#L18-L20](../../../../latex/chapters/07_nlu.tex#L18-L20), [#L199-L250](../../../../latex/chapters/07_nlu.tex#L199-L250)).
- **Which:** `PhoBertIntent` ([phobert_intent.py#L39](../../../../sim_vision/python/nlu/phobert_intent.py#L39)).

### 3. `Dialogue` (`Dialogue Policy` — bộ quyết định hội thoại)
- **What:** Nhận `(intent, confidence, slots)` từ `NLU` + số lần hỏi lại → chọn **1 trong `8` action** (`answer`, `guide`, `clarify`, `call_staff`, `emergency`, `refuse`, `repeat`, `adjust`) và lấy đúng câu trả lời trong **`83` câu mẫu (template) đã kiểm duyệt** + bản đồ `33` địa điểm bệnh viện cố định.
- **Why:** **Cố ý KHÔNG dùng LLM sinh câu tự do** để tuyệt đối tránh việc robot bịa (*hallucinate*) sai số phòng, sai khoa hay chỉ sai đường trong bệnh viện.
- **Which:** `ACTIONS` ([policy.py#L17](../../../../sim_vision/python/nlu/policy.py#L17)), `decide` ([policy.py#L55](../../../../sim_vision/python/nlu/policy.py#L55)).

### 4. `TTS` (Text-to-Speech — tổng hợp giọng nói)
- **What:** Nhận câu văn bản từ `Dialogue Policy` → tổng hợp thành **âm thanh tiếng Việt `24 kHz`** phát ra loa (hoặc hẹn giờ lockstep theo `SimClock`).
- **Why / Cấu hình trong đồ án (cổng `:8767`):** Dùng **`VieNeu-TTS v3 Turbo` ONNX** kèm **cache đĩa theo SHA-1** vì 83 câu mẫu lặp lại thường xuyên → khi cache hit độ trễ chỉ còn **`1–3 ms`**.
- **Which:** `VieneuEngine` ([tts_engine.py#L87](../../../../sim_vision/python/tts/tts_engine.py#L87)), `TtsCache` ([tts_engine.py#L146](../../../../sim_vision/python/tts/tts_engine.py#L146)), `TtsServer` ([tts_server.py#L109](../../../../sim_vision/python/tts/tts_server.py#L109)).

- **Kết luận 1 câu:** Bệnh nhân nói *"giúp tôi đến phòng 302"* → **`ASR`** (`Gipformer INT8`) nghe ra chữ → **`NLU`** (`PhoBERT v3.1` + luật cấp cứu) hiểu ra `dan_duong + phòng 302` → **`Dialogue`** chọn `action = guide` & câu mẫu an toàn → **`TTS`** (`VieNeu-TTS` + cache) đọc câu trả lời ra loa.

---

## Q7. Sao trên slide kiến trúc có tận 2 policy (`RL Policy` và `Dialogue Policy`)?

**Chốt thẳng:** Tuy cùng gọi là *"policy"* (hàm ra quyết định), nhưng đây là **2 bộ não tách biệt lo 2 tầng việc khác nhau hoàn toàn**: **`RL Policy`** là **bộ não vận động** (học bằng PPO, chạy liên tục `5 Hz`), còn **`Dialogue Policy`** là **bộ não hội thoại an toàn** (luật tất định, chạy theo từng lượt bệnh nhân nói xong).

| Tiêu chí | `RL Policy` ([04_rl.tex#L6-L8](../../../../latex/chapters/04_rl.tex#L6-L8), [rl_policy_server.py#L1](../../../../sim_vision/python/rl_policy_server.py#L1)) | `Dialogue Policy` ([07_nlu.tex#L6](../../../../latex/chapters/07_nlu.tex#L6), [policy.py#L17-L55](../../../../sim_vision/python/nlu/policy.py#L17-L55)) |
| :--- | :--- | :--- |
| **Bản chất** | **Mạng neural học tăng cường (PPO Actor-Critic, MLP `128×128`)** | **Bộ luật tất định (rule-based), KHÔNG dùng RL, KHÔNG dùng LLM** |
| **Nhịp chạy** | Liên tục **`5 Hz`** (`0,2 s/bước`, `< 1 ms`, cổng `:8768`) | Theo sự kiện (chỉ chạy khi bệnh nhân nói xong 1 câu, cùng cổng `:8766`) |
| **Đầu vào** | Vector trạng thái không gian **`59` chiều** (depth 5 vùng, box người, mặt YuNet, tether bám, hướng giọng VAD/DOA) | `(intent, confidence, slots)` từ `NLU` + số lần hỏi lại (`clarify_count`) |
| **Đầu ra** | **`4` lệnh điều khiển thân:** vận tốc tiến `v`, quay `ω`, ngẩng camera `head_pitch`, và cờ **`ask`** (*lúc nào nên mở lời*) | **`1/8` hành động hội thoại** (`guide`, `answer`, `clarify`, `call_staff`, `emergency`, `refuse`, `repeat`, `adjust`) + chọn câu trong **`83` template duyệt sẵn** |
| **Vì sao tách riêng?** | Tránh vật cản, cân tốc độ dẫn người già, xoay đầu nhìn mặt là bài toán **liên tục theo không gian** → cần học RL | Chỉ đường, đọc tên khoa/phòng, kích hoạt cấp cứu cần **chính xác & an toàn 100%, không bao giờ bịa phòng** → phải dùng luật cứng |

- **Cách 2 policy bắt tay nhau (ví dụ nói với thầy):**
  1. Robot đi tuần → **`RL Policy`** thấy bệnh nhân ở gần (`~2,5 m`), tự lái tới, ngẩng đầu nhìn mặt và bật cờ **`ask = 1`** để mở lời *"Cần tôi giúp gì không ạ?"* (`RL` chỉ quyết định **thời điểm hỏi**, không hiểu chữ).
  2. Bệnh nhân đáp *"giúp tôi đến phòng 302"* → `ASR + NLU` hiểu ý → **`Dialogue Policy`** chọn `action = guide`, trả câu mẫu cho `TTS` đọc, đồng thời **giao đích phòng 302** (`GUIDE_ESCORT`) ngược lại cho **`RL Policy`** lái robot dẫn bệnh nhân đi.

---

## Lưu ý nhanh dễ nhầm khi vấn đáp

1. **Đừng nhầm nhân vật ví dụ trong Chương 3:** `main.pdf` lấy **Lạc (`lac`)** làm ví dụ xuyên suốt quy trình dựng (§3.3–§3.9), lấy **Thuần (`thuan v1→v7`)** làm ví dụ vòng lặp sửa lỗi (§3.10), và **Bảng 3.1** chỉ gồm 4 nhân vật có đủ `metrics.json` (`ha_v2`, `thuan v7`, `lac`, `nhat_v2`).
2. **Đừng nói `lam v8` đã có đủ benchmark Sim2Real trong `main.pdf`:** §3.12 ghi rõ `tien_v2`, `patient_m02` (Huy), **`lam v8`** và `manh ref` hiện **chưa có bộ `metrics.json` Sim2Real độc lập đầy đủ** — `lam v8` mới hoàn thiện phần dựng hình, video & lưới đối chiếu bằng mắt.
3. **Đừng đọc nhầm `OSNet Rank-1 = 100%` của `ha_v2` là nhận đúng 100% tổng ảnh:** Con số `100%` là **có điều kiện** trên các khung mà `YOLO26n v6` phát hiện được (`2/58` khung ngoài enroll), nên nếu tính đầu-cuối (E2E) chỉ là **`3.4%`** (`main.pdf` Bảng 3.1 tr. 25).
4. **Đừng nhầm `SFace` chạy online trên robot thật:** Theo [05_vision.tex#L124](../../../../latex/chapters/05_vision.tex#L124), `SFace` **không chạy trực tuyến** mà chỉ chạy **ngoại tuyến (offline)** để đo độ giống khuôn mặt Digital Twin; lúc robot chạy thật dùng `YOLO26` + `YuNet` + `OSNet`.
5. **Đừng nhầm cách quay 360°:** Phải là **người đứng yên, camera đi vòng quanh** — tuyệt đối không cho người đứng trên bàn xoay/ghế xoay, vì phông nền đứng yên sẽ làm Object Capture ước lượng sai camera pose.
6. **Đừng nói 4 file `.json/.png` của Digital Twin được commit thẳng lên Git:** Mỗi nhân vật nặng `~30 MB` (riêng bản 4K/8K như `lam v8` tới `~85 MB`), nên `npc_heads_scan/` và `npc_bodies_scan/` được đưa vào `.gitignore` và lưu trên Hugging Face private (`TDV/robo-helper-hospital-npc-twins`, gồm 8 nhân vật trong `main.pdf` §3.6.5).
7. **Đừng nhầm "rời bỏ Rocketbox hoàn toàn":** Digital Twin **chỉ ẩn mesh vỏ ngoài** của Rocketbox đi và **vẫn mượn nguyên khung xương 81 xương + animation** của Rocketbox (`human_m06`); nếu gắn lên model `.glb` khác bộ xương (như `VALID` hay `HSRD-100`) sẽ không khớp tên xương.
8. **Đừng nhầm `YuNet` là nhận diện mặt và nhầm `OSNet` có nhận mặt:** `YuNet` chỉ phát hiện **vị trí mặt** (không biết ai với ai), còn `OSNet` so khớp **toàn thân/quần áo** (`512`-D embedding) để bám được cả lúc bệnh nhân quay lưng — không phải face recognition.
9. **Đừng nói `OSNet` tự tìm người hoặc cả 3 model đều được nhóm train lại:** `YOLO26` mới là model tìm & phân vai (`17` lớp/`2` lớp) và **duy nhất `YOLO26` được fine-tune** từ COCO; còn `YuNet` (WIDER FACE) và `OSNet x0.25` (MSMT17) chạy **pretrained zero-shot**, nhận miếng ảnh cắt từ box `patient` của `YOLO26`.
10. **Đừng nhầm `TTS` thành `TSS` và đừng nói Dialogue dùng LLM:** `TTS` = *Text-to-Speech* (`VieNeu-TTS` + cache `1–3 ms`); còn `Dialogue Policy` dùng **8 action + 83 câu mẫu kiểm duyệt** (tuyệt đối **không dùng LLM sinh tự do** để tránh bịa sai phòng/khoa), và chuỗi `Gipformer INT8 + PhoBERT v3.1 ONNX` chạy **CPU `0 MB VRAM`**.
11. **Đừng tưởng `Dialogue Policy` cũng là một mạng RL thứ hai:** Trong đồ án chỉ có **1 mạng RL duy nhất** là `RL Policy` (`PPO Engage V3`, lái xe/đầu camera/thời điểm `ask`); còn `Dialogue Policy` là **bộ luật quyết định tất định** ([policy.py](../../../../sim_vision/python/nlu/policy.py#L55)) chọn `1/8` hành động & `83` câu mẫu để bảo đảm an toàn bệnh viện.
