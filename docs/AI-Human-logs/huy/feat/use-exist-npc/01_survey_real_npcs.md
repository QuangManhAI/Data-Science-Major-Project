# Báo cáo Khảo sát & Thu thập Nguồn NPC Người Thật (Real-Human 3D Scans)

- **Ngày lập:** 2026-12-03
- **Nhánh / Thư mục log:** `feat/custom-npc` — Prompt log [0001_find-real-human-npcs](../../docs/prompts/0001_find-real-human-npcs/raw_prompt.md) (theo [RULES.md](../custom-npc/RULES.md))
- **Mục tiêu:** Tìm kiếm, kiểm chứng và chọn lọc **10–15 NPC người thật** (người có thật ngoài đời được 3D-scan chuyên nghiệp, giữ tối đa đường nét khuôn mặt/tỷ lệ/trang phục tự nhiên) để đưa vào **Godot**, giảm khoảng cách **Sim-to-Real** khi fine-tune và deploy mô hình nhận diện cho robot đồng hành bệnh viện.
- **Yêu cầu bằng chứng:** Mỗi NPC đạt chuẩn chính thức phải có **tối thiểu 5 ảnh chụp thật của người được NPC hóa**; mọi nguồn thiếu ảnh thật hoặc vướng cổng đăng nhập/CAPTCHA/EULA được liệt kê minh bạch ở mục **Ngoại lệ (Exceptions)** cuối báo cáo.
- **Báo cáo tiếp nối (Benchmark Godot & Điểm chọn lọc):** Xem [02_godot_benchmark_and_selection.md](./02_godot_benchmark_and_selection.md).

---

## 1. Tổng hợp khảo sát 13 nguồn asset người thật 3D

| # | Nguồn dữ liệu | Người thật? | Số cá nhân / mẫu khả dụng | Có ≥ 5 ảnh người thật (DSLR/RGB)? | Bản quyền | Tải tự động trực tiếp? | Kết luận |
|---|---|---:|---:|---|---|---|---|
| 1 | **[digitalrealitylab/HSRD-100](https://huggingface.co/datasets/digitalrealitylab/HSRD-100)** | Có (112-cam photogrammetry rig) | **10 cá nhân thật / 100 pose** | **Có — 112 ảnh DSLR/pose** (đã trích xuất 6 góc chính diện & 3/4) | **CC BY 4.0** (cho phép nghiên cứu, chỉnh sửa, phân phối, thương mại; có ghi công) | **Có** (HuggingFace HTTP/Range ZIP) | **CHỌN CHÍNH — lấy 14 mẫu bao phủ 10/10 cá nhân thật** |
| 2 | [Renderpeople Free 3D People](https://renderpeople.com/free-3d-people/) | Có (studio 3D scan) | ~9 mẫu miễn phí (Mei, Dennis, Eric, Nathan, Sophia...) | **Không** (chỉ có ảnh render 3D) | Renderpeople Free License (phi thương mại / đánh giá) | **Không** (chặn **Cloudflare Turnstile CAPTCHA**: `rp-turnstile-downloads.js`) | Đưa vào **Ngoại lệ** (tải thủ công nếu cần bản đã rigged sẵn) |
| 3 | [3DPEOPLE Free](https://3dpeople.com/en/shop/free/) | Có | ~5–8 mẫu miễn phí | **Không** (chỉ ảnh render 3D) | Free Demo License | **Không** (yêu cầu tạo tài khoản & đăng nhập) | Đưa vào **Ngoại lệ** |
| 4 | [HumanAlloy HF (`humanalloy/human-scan-dataset`)](https://huggingface.co/datasets/humanalloy/human-scan-dataset) | Có | 25 ảnh preview JPG | **Không** (chỉ preview render 3D) | Commercial / Demo | **Không** (`samples/meshes` chỉ là file text 70B chứa link WeTransfer hết hạn) | Đưa vào **Ngoại lệ** |
| 5 | [Ten24 Sample Scan](https://ten24.info/sample-scan/) | Có (3D scan siêu chi tiết) | 1 mẫu nam | **Không** (chỉ OBJ 1.97 GB + RAW 380 MB) | Sample non-commercial | Có nhưng **không mặc trang phục bệnh viện** (scan giải phẫu cởi trần, quá nặng) | Đưa vào **Ngoại lệ** |
| 6 | [Texel BodyScan Dataset](https://github.com/texel-inc/Texel-BodyScan-Dataset) | Có (depth scan) | ~100+ scan | **Không** (không có bộ ảnh màu DSLR) | Research only | Có nhưng trang phục bó/đồ lót, mesh độ phân giải thấp | Đưa vào **Ngoại lệ** |
| 7 | [THuman2.1](https://github.com/ytrock/THuman2.0-Dataset) | Có | ~2,445 scans | Có (multi-view render/capture) | Academic non-commercial | **Không** (yêu cầu form xin cấp quyền email trường học) | Đưa vào **Ngoại lệ** |
| 8 | [DNA-Rendering](https://dna-rendering.github.io/) | Có | 500+ người | Có (60 camera RGB) | Academic EULA | **Không** (duyệt đơn thủ công) | Đưa vào **Ngoại lệ** |
| 9 | [ActorsHQ](https://www.actors-hq.com/) | Có | 8 diễn viên (4D) | Có (160 camera RGB) | Non-commercial research | **Không** (đăng ký form + dung lượng hàng TB) | Đưa vào **Ngoại lệ** |
| 10 | [HUMBI](https://humbi-data.net/) | Có | 772 người | Có (107 camera) | Academic EULA | **Không** (yêu cầu đơn duyệt) | Đưa vào **Ngoại lệ** |
| 11 | [4D-DRESS](https://eth-ait.github.io/4d-dress/) | Có | 32 người | Có (multi-view) | Academic EULA | **Không** (yêu cầu đơn duyệt ETH Zurich) | Đưa vào **Ngoại lệ** |
| 12 | [X-Humans](https://skype-line.github.io/projects/X-Avatar/) | Có | 20 người | Có (RGB-D / multi-view) | Academic EULA | **Không** (yêu cầu đơn duyệt) | Đưa vào **Ngoại lệ** |
| 13 | [MVHumanNet](https://gaplab.cuhk.edu.cn/projects/MVHumanNet/) | Có | 4,500 người | Có (48 camera) | Academic EULA | **Không** (duyệt đơn + tải Baidu/OpenDataLab) | Đưa vào **Ngoại lệ** |

> **Kết luận khảo sát:** **`digitalrealitylab/HSRD-100` (CC BY 4.0)** là nguồn mở **duy nhất** thỏa đồng thời toàn bộ 5 tiêu chí khắt khe nhất của dự án: (1) người thật scan bằng hệ thống 112 máy ảnh DSLR RealityCapture, (2) trang phục đời thường phù hợp bệnh viện/khách thăm, (3) có đủ **112 ảnh DSLR người thật gốc** (ta trích xuất 6 ảnh rõ mặt chính diện & 3/4 cho mỗi ứng viên), (4) có bản `LOD1` ~100k tam giác + texture 8K (nén sạch 4K JPEG còn ~8–10 MB/GLB chạy mượt 60 FPS trong Godot), và (5) bản quyền mở **CC BY 4.0** tải trực tiếp không vướng tường đăng nhập/CAPTCHA.

---

## 2. Danh sách 14 ứng viên NPC người thật đã chọn lọc & tải về (10/10 cá nhân thật)

Từ toàn bộ **100 mẫu** của `HSRD-100` (đã duyệt trực quan 100/100 ảnh bìa Studio Cover tại `experiments/results/real_npc_bench/cover_sheets/`), ta chọn ra **14 ứng viên đứng thẳng, trang phục đời thường sạch, phù hợp môi trường bệnh viện**, bao phủ **đủ 10/10 cá nhân thật** (4 nhóm sắc tộc: Asian, Hispanic, Caucasian, African; độ tuổi từ **21 đến 64 tuổi**) kèm **4 biến thể trang phục thứ hai** trên các nhóm tuổi/giới ưu tiên (châu Á trẻ, trung niên, cao tuổi) để tăng đa dạng domain randomization khi fine-tune:

| STT | Pose ID | Cá nhân | Sắc tộc | Tuổi | Giới tính (metadata / thực tế) | Cao thật / Nặng | Chiều cao GLB Godot | Trang phục & Tư thế | Ảnh DSLR thật (YuNet đạt) | Dung lượng GLB (`LOD1`, 4K) |
|---:|---|---|---|---:|---|---:|---:|---|---:|---:|
| 1 | `HSR0028-Body-028` | `HSR0028` | Asian | 21 | Female / Nữ | 163 cm / 48 kg | 1.634 m | Áo sơ mi trắng chấm họa tiết + quần đen (nhìn điện thoại) | 6 ảnh (6/6) | 8.55 MB (100,014 tris) |
| 2 | `HSR0028-Body-058` | `HSR0028` | Asian | 21 | Female / Nữ | 163 cm / 48 kg | 1.648 m | Áo sơ mi sọc dọc + quần jeans (đứng/bước thẳng nhìn trực diện) | 6 ảnh (6/6) | 9.45 MB (99,920 tris) |
| 3 | `HSR0081-Body-020` | `HSR0081` | Asian (Nam Á) | 25 | *Male*\* / **Nữ** | 175 cm / 55 kg | 1.748 m | Áo hoa văn xanh-trắng + quần jeans | 6 ảnh (5/6) | 10.21 MB (100,008 tris) |
| 4 | `HSR0015-Body-023` | `HSR0015` | Hispanic | 23 | Female / Nữ | 163 cm / 50 kg | 1.715 m | Áo len sọc xanh rêu + quần jeans | 6 ảnh (6/6) | 9.67 MB (99,906 tris) |
| 5 | `HSR0023-Body-029` | `HSR0023` | Hispanic | 62 | Male / Nam cao tuổi | 167 cm / 90 kg | 1.671 m | Áo len xanh navy + quần jeans | 6 ảnh (6/6) | 9.63 MB (99,982 tris) |
| 6 | `HSR0023-Body-042` | `HSR0023` | Hispanic | 62 | Male / Nam cao tuổi | 167 cm / 90 kg | 1.667 m | Áo polo sọc sáng + quần kaki be | 6 ảnh (6/6) | 7.90 MB (100,002 tris) |
| 7 | `HSR0027-Body-025` | `HSR0027` | Caucasian | 41 | Female / Nữ trung niên | 164 cm / 78 kg | 1.640 m | Áo khoác sọc xanh + áo thun + quần jeans | 6 ảnh (6/6) | 9.56 MB (100,012 tris) |
| 8 | `HSR0040-Body-037` | `HSR0040` | Caucasian | 50 | Male / Nam trung niên | 180 cm / 92 kg | 1.866 m | Áo len dài tay xám đậm + quần jeans | 6 ảnh (6/6) | 10.18 MB (99,980 tris) |
| 9 | `HSR0040-Body-074` | `HSR0040` | Caucasian | 50 | Male / Nam trung niên | 180 cm / 92 kg | 1.865 m | Áo thun xanh navy + quần short | 6 ảnh (6/6) | 9.23 MB (99,994 tris) |
| 10 | `HSR0042-Body-018` | `HSR0042` | African | 24 | Male / Nam trẻ | 179 cm / 112 kg | 1.859 m | Áo dài tay đen + quần đen | 6 ảnh (6/6) | 7.88 MB (99,964 tris) |
| 11 | `HSR0102-Body-043` | `HSR0102` | African | 22 | Female / Nữ trẻ | 166 cm / 63 kg | 1.710 m | Áo thun tím có hình in + quần jeans + băng đô | 6 ảnh (4/6) | 9.17 MB (100,014 tris) |
| 12 | `HSR0112-Body-018` | `HSR0112` | Caucasian | 60 | Female / Nữ cao tuổi | 165 cm / 60 kg | 1.698 m | Áo len xanh ô-liu + quần tối | 6 ảnh (5/6) | 8.77 MB (100,006 tris) |
| 13 | `HSR0112-Body-036` | `HSR0112` | Caucasian | 60 | Female / Nữ cao tuổi | 165 cm / 60 kg | 1.672 m | Áo cardigan xám + áo hoa + quần tối | 6 ảnh (6/6) | 8.64 MB (99,986 tris) |
| 14 | `HSR0161-Body-006` | `HSR0161` | African | 64 | Male / Nam cao tuổi | 172 cm / 72 kg | 1.789 m | Áo khoác hoodie đen có khóa + mũ vành tối + quần đen | 6 ảnh (3/6)\*\* | 6.41 MB (100,004 tris) |

> **Ghi chú trung thực về dữ liệu nguồn:**
> 1. \* **Lỗi nhãn giới tính trong metadata gốc HSRD-100:** File `manifest/persons.jsonl` gốc gắn `sex: "Male"` cho cá nhân `HSR0081`, tuy nhiên ảnh DSLR gốc xác nhận rõ đây là **nữ giới Nam Á tóc dài**. Báo cáo ghi nhận trung thực để tránh sai lệch khi phân tầng nhân khẩu học.
> 2. \*\* **Góc xoay đầu trong buổi chụp DSLR gốc:** Với `HSR0161-Body-006` (đội mũ và quay mặt sang phải ~30°) và `HSR0102-Body-043` (quay mặt sang trái ~25°), camera `FA02` ở góc 45° phải bị che/nghiêng mặt nên YuNet trên 6 ảnh gốc đạt 3/6 và 4/6 — cả hai vẫn có đủ **6 ảnh DSLR thật góc mặt/thân trên rõ nét** (xem minh chứng ảnh bên dưới).
> 3. **Chênh lệch chiều cao đo trên GLB (`+1` đến `+8 cm`):** Chiều cao trong `persons.jsonl` là chiều cao đi chân trần, còn scan 3D bao gồm đế giày, tóc dày hoặc mũ (`HSR0161`, `HSR0040`, `HSR0015`).
> 4. **Lưu ý đạo đức & phạm vi sử dụng (`HSRD-100` README):** Giấy phép **CC BY 4.0** cho phép dùng cho Computer Vision, ML, đồ họa 3D và mô phỏng; mục *Out-of-Scope* của tác giả khuyến cáo **không dùng cho nhận dạng sinh trắc học thương mại, chẩn đoán y khoa hay giám sát cá nhân**. Trong dự án này ta chỉ sử dụng để giảm Sim-to-Real gap cho bài toán **phát hiện người/bệnh nhân & bám theo đồng hành trong mô phỏng nghiên cứu**.

---

## 3. Minh chứng hình ảnh người thật (≥ 5 ảnh DSLR gốc / ứng viên)

Toàn bộ 14 ứng viên đều được trích xuất **6 ảnh DSLR gốc** từ 112 camera của rig chụp thật (`A05` chính diện, `A04` trước trái, `A06` trước phải, `A03` cận mặt 3/4, `FA02` góc 45° phải, `AB02` góc 45° trái) lưu tại `data/external/hsrd100/real_photos_frontal/<pose_id>/`. Dưới đây là bảng trực quan **5 ảnh DSLR gốc** cho từng ứng viên (sắp xếp theo điểm chọn lọc giảm dần):

### Phần 1/2 — Ứng viên #1 đến #7
![Minh chứng 5 ảnh DSLR người thật Phần 1](./images/01_real_5photos_part1.jpg)

### Phần 2/2 — Ứng viên #8 đến #14
![Minh chứng 5 ảnh DSLR người thật Phần 2](./images/01_real_5photos_part2.jpg)

---

## 4. Ngoại lệ (Exceptions) — Các nguồn không đạt tiêu chí ≥ 5 ảnh thật hoặc bị chặn truy cập tự động

Theo yêu cầu báo cáo trung thực mọi ngoại lệ ở cuối tài liệu:

### 4.1. Renderpeople Free 3D People (9 mẫu người thật — có sẵn bản Rigged/Animated)
- **URL:** `https://renderpeople.com/free-3d-people/`
- **Lý do xếp vào Ngoại lệ (2 lý do):**
  1. **Bị chặn CAPTCHA:** Nút tải file ZIP được bảo vệ bởi **Cloudflare Turnstile** (`renderpeople-turnstile/assets/rp-turnstile-downloads.js?ver=2.0.0`, xác nhận `has_captcha: true` trong `experiments/results/real_npc_bench/renderpeople_inspect.json`). Hệ thống tuyệt đối không vượt CAPTCHA tự động.
  2. **Thiếu ≥ 5 ảnh người thật gốc:** Renderpeople chỉ phát hành mesh 3D + ảnh render giới thiệu (`0/5` ảnh chụp thật người mẫu DSLR), không cung cấp bộ ảnh gốc để đo `SFace Real→Sim`.
- **Giá trị bổ sung & cách tải thủ công (nếu nhóm cần NPC người thật đi bộ có xương sẵn):**
  - Renderpeople Free có **3 mẫu đã rig/animation sẵn** (ví dụ *Mei* nữ châu Á, *Dennis*, *Eric* — định dạng FBX/OBJ 100K/30K + texture 4K–8K).
  - *Cách bổ sung thủ công (1 phút):* Mở trình duyệt tới `https://renderpeople.com/free-3d-people/`, chọn các mẫu `Free Rigged` (*Mei*, *Dennis*, *Eric*), xác nhận Turnstile bằng tay, giải nén FBX vào `data/external/renderpeople_free/`, rồi chuyển sang `.glb` tương thích `HospitalNpc`.

### 4.2. 3DPEOPLE Free
- **URL:** `https://3dpeople.com/en/shop/free/`
- **Lý do Ngoại lệ:** Yêu cầu đăng ký tài khoản & đăng nhập (login wall) để checkout 0€; không kèm ≥ 5 ảnh người thật DSLR gốc.

### 4.3. HumanAlloy (`humanalloy/human-scan-dataset` trên HuggingFace)
- **URL:** `https://huggingface.co/datasets/humanalloy/human-scan-dataset`
- **Lý do Ngoại lệ:** Repo HuggingFace chỉ chứa 25 ảnh render preview JPG; mục `samples/meshes` thực tế là file text 70 byte trỏ sang link WeTransfer bên ngoài đã hết hạn; giấy phép thương mại hạn chế và không có ảnh chụp thật gốc.

### 4.4. Ten24 Sample Scan & Texel BodyScan Dataset
- **Ten24 (`https://ten24.info/sample-scan/`):** Chỉ 1 mẫu đơn lẻ dung lượng cực lớn (1.97 GB OBJ + 380 MB RAW), ở trạng thái cởi trần phục vụ điêu khắc giải phẫu — không phù hợp bệnh viện và không có bộ ảnh chụp đa góc.
- **Texel (`https://github.com/texel-inc/Texel-BodyScan-Dataset`):** Chủ yếu trang phục bó sát/đồ lót phục vụ đo nhân trắc học, không cung cấp ảnh DSLR màu độ phân giải cao.

### 4.5. Nhóm dataset học thuật đa góc có cổng xét duyệt (THuman2.1, DNA-Rendering, ActorsHQ, HUMBI, 4D-DRESS, X-Humans, MVHumanNet)
- **Lý do Ngoại lệ:** Đều có người thật + ảnh đa góc nhưng yêu cầu **đơn đăng ký EULA thủ công bằng email viện/trường**, thời gian duyệt từ nhiều ngày đến nhiều tuần, giấy phép **Non-Commercial Research Only** (khó chuyển sang sản phẩm thương mại sau này), và dung lượng dữ liệu thô từ vài trăm GB đến nhiều TB. Có thể mở rộng làm nguồn thứ cấp ở giai đoạn sau nếu cần thêm 50–100 cá nhân thật cho bài báo khoa học.
