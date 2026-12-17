# Giải pháp Thay thế: Sử dụng NPC Có sẵn — Phương pháp, Danh mục Artifact & Quy chuẩn Gom/Lưu Asset Nặng

- **Ngày lập:** 2026-12-17
- **Nhánh Git:** `feat/custom-npc`
- **Tài liệu liên quan:**
  - [01_survey_real_npcs.md](./01_survey_real_npcs.md) — Khảo sát 13 nguồn NPC người thật & hồ sơ 14 ứng viên HSRD-100
  - [02_godot_benchmark_and_selection.md](./02_godot_benchmark_and_selection.md) — Bộ 6 chỉ số chọn lọc & benchmark 270 frame trên Godot
  - [valid_gate_v1/report.md](../../../../../../experiments/results/valid_gate_v1/report.md) — Báo cáo chuẩn hóa 5 avatar VALID (Cổng 1 → Cổng 2)
  - [SETUP_FROM_HF.md](../../../../../../SETUP_FROM_HF.md) — Chuẩn tải asset nặng từ Hugging Face private của dự án

---

## 1. Bối cảnh & Mục tiêu Giải pháp Thay thế

Song song với hướng **tự quét Digital Twin 3D từng người thật (`render-3d`, Apple Object Capture trên Mac mini)** — vốn đòi hỏi quay video 360° riêng cho từng cá nhân và tinh chỉnh mesh/skinning thủ công nhiều vòng — nhánh `feat/custom-npc` xây dựng và kiểm chứng **giải pháp thay thế bằng NPC có sẵn (off-the-shelf / public dataset NPCs)** nhằm:

1. **Nhanh chóng mở rộng đa dạng nhân khẩu học & trang phục** (tuổi 21–64, 4 nhóm sắc tộc, vai trò bác sĩ/điều dưỡng/bệnh nhân/khách thăm) để fine-tune YOLO & kiểm thử RL mà không phụ thuộc lịch quay người thật.
2. **Đo định lượng mức độ giảm Sim-to-Real gap** giữa 3 giải pháp NPC có sẵn so với baseline Rocketbox cũ (`human_m06`) và làm đối chứng với Digital Twin tự quét 3D (`thuan v7`).

---

## 2. Phương pháp Kỹ thuật (3 Nhánh Triển khai & Kiểm chứng)

### Nhánh A — Dán mặt 2D phẳng lên NPC Rocketbox (`dan-face-ao`)
- **Commit:** `9749805`, `3583f21`
- **Ý tưởng:** Giữ nguyên thân & skeleton 81 xương Microsoft Rocketbox (`Bip01 *`), gắn thêm tấm ảnh mặt người thật 2D phẳng trước/sau thân (`sim_vision/godot/scripts/npc_face.gd`) để kiểm tra nhanh phản ứng nhận diện mặt mà không bị biến dạng đường áo cắt qua mặt (xem lỗi ghi nhận tại [dan-face-ao/error/0001/README.md](../custom-npc/dan-face-ao/error/0001/README.md)).
- **Hạn chế:** Mặt phẳng 2D chỉ tốt ở góc trực diện `0°`, giảm mạnh độ chân thực khi nhìn nghiêng `±45°..±90°` hoặc di chuyển tự nhiên.

### Nhánh B — Chuẩn hóa Thư viện Avatar Châu Á Có sẵn (`VALID`, MIT License)
- **Commit:** `5347f4d`, `6dd3c3c`, `2bcc095`
- **Nguồn:** `xrtlab/Validated-Avatar-Library-for-Inclusion-and-Diversity---VALID` (MIT License) — lọc **5/6 avatar châu Á** (`Asian_M_1_Casual`, `Asian_M_2_Casual`, `Asian_M_2_Medi`, `Asian_F_1_Medi`, `Asian_F_3_Casual`).
- **Quy trình chuẩn hóa (`src/experiments/valid_gate/`):**
  1. `inspect_fbx.py`: kiểm tra cấu trúc FBX gốc (node thừa `Lights`/`spotLight*`, wrapper `master` scale `0.01`, rig Unity Humanoid 84/114 xương thay vì `Bip01 *`).
  2. `normalize_valid_avatar.py` + `batch_normalize.py` (Blender `bpy`): gỡ đèn thừa, apply transform sạch (`z_min = 0.000`), chuẩn hóa chiều cao `1.72 m` (nam) / `1.65 m` (nữ), chuyển vật liệu `_Body`/`Hair` sang `OPAQUE` (`doubleSided` cho tóc dài `h_wig`, `roughness = 0.72/0.58`), retarget clip `idle` & `walk` in-place vào NLA tracks và xuất `.glb`.
  3. **Cổng 1 (Godot rỗng độc lập):** `evaluate_gate1_compare.py` kiểm tra 6 tiêu chí (scale, hướng `+Z`, texture, tóc/alpha, rig `idle`/`walk`, màu khớp Blender `Δab ≤ 1.0`).
  4. **Cổng 2 (`sim_vision/godot` + YOLO26s):** `valid_gate2_capture.gd` + `evaluate_gate2_yolo.py` trên lưới 20 ảnh/avatar (`2..5 m × 0°..180°`).
  5. **Tích hợp scene:** Cập nhật `NpcFace` hỗ trợ tên xương torso VALID (`6dd3c3c`) và gắn 5 avatar vào 5 slot chính trong `room.tscn` (`MedicalStaffDoctor`, `MedicalStaffNurse`, `Patient_01`, `Patient_04`, `Human`).

### Nhánh C — Tuyển chọn NPC Người thật Quét 3D Có sẵn (`HSRD-100`, CC BY 4.0) + Auto-Rig Mocap Rocketbox
- **Commit:** `866d585`, `e4f954e`, `2bcc095`
- **Nguồn:** `digitalrealitylab/HSRD-100` (CC BY 4.0) — nguồn mở duy nhất trong 13 nguồn khảo sát đáp ứng đồng thời 5 tiêu chí (scan 112-camera DSLR người thật, trang phục đời thường, ≥ 5 ảnh DSLR gốc/người, `LOD1` ~100k tam giác + texture 4K, tải tự động không vướng CAPTCHA/EULA).
- **Quy trình 2 giai đoạn (`src/experiments/real_npc_bench/`):**
  1. **Giai đoạn 1 — Khảo sát, Chuẩn hóa & Benchmark chọn lọc (14 ứng viên / 10 cá nhân thật):**
     - `fetch_manifests.py` → `survey_hsrd100.py` → `fetch_hsrd_covers.py` (duyệt 100/100 cover) → `download_real_npcs.py` + `fetch_frontal_real_photos.py` (trích 6 ảnh DSLR gốc/người: `A05, A04, A06, A03, FA02, AB02`).
     - `prep_4k_textures.py` (nén 8K PNG → 4K JPEG) → `convert_hsrd_batch_glb.py` (Blender chuẩn hóa `z_min = 0.000`, `roughness = 0.78`, `6.41–10.21 MB/GLB`).
     - `sim_vision/godot/tools/real_npc_benchmark_capture.gd` (chụp 270 frame trong `room.tscn`: `2–5 m × 0/45/90/180°` + `0.9 m` portrait) → `evaluate_real_npcs.py` chấm **6 trụ cột Selection Score (0–100)** bằng 5 model production (`SFace`, `OSNet x0.25`, `YuNet`, `YOLO26s COCO`, `Hospital YOLO v6`).
  2. **Giai đoạn 2 — Auto-Rig 22 xương & Standing-Neutral Mocap Retargeting cho 3 NPC tích hợp (`rig_hsrd_walk.py`):**
     - Chọn 3 đại diện ưu tiên đưa vào `room.tscn` (`RealVisitor_01..03`: `HSR0028-Body-058`, `HSR0081-Body-020`, `HSR0023-Body-029`).
     - Dùng **Hybrid Proxy Geodesic Bone Heat** (`ARMATURE_AUTO` trên proxy 12k tam giác hàn kín → `DATA_TRANSFER` sang mesh gốc 50k đỉnh) + **lọc bảo vệ topo BFS dưới háng** (tách tuyệt đối 2 chân/giày không dính chéo) + **khóa cứng đầu/cổ** (giữ 0 biến dạng khuôn mặt thật cho `SFace`/`YuNet`), khôi phục tay vung tự nhiên (`arm_verts = 10,561 / 12,545 / 11,458`).
     - **Standing-Neutral Relative World Delta Retargeting:** Đọc trực tiếp mocap Rocketbox (`m_walk_neutral.fbx`: `33f @ 30fps = 1.10s`, `idle`: `120f @ 30fps = 4.00s`), tính xoay tương đối so với khung đứng thả lỏng (`dR_world = R_rbx(fr) @ R_rbx_stand^(-1)`), triệt trôi XZ, khóa bàn chân chạm sàn `min_z = 0.000` từng frame.
     - Kiểm thử tự động bằng GUT (`sim_vision/godot/tests/test_room.gd::test_real_visitors_are_rigged_and_walk_in_hospital`): **257/257 tests passed**, `0` failures.

---

## 3. So sánh Định lượng các Phương pháp NPC Có sẵn

| Phương pháp / Tập NPC | Giấy phép | Số lượng tích hợp | YOLO26s COCO Recall / Conf | Hospital YOLO v6 Recall / Conf | SFace Real→Sim | OSNet Real→Sim | Selection Score | Animation `walk`/`idle` |
|---|---|---:|---:|---:|---:|---:|---:|---|
| Baseline Rocketbox (`human_m06`) | Microsoft Rocketbox | Mặc định | `100.0% / 0.910` | `100.0% / 0.83` | `0.000` *(không có người thật)* | `0.000` | `58.2 / 100` | Có sẵn (81 xương) |
| **VALID Asian (`valid_gate_v1`)** | **MIT** | **5 avatar** (`room.tscn`) | **`100.0% / 0.879–0.904`** *(ΔConf `-0.006..-0.032`)* | Đạt Cổng 2 | N/A *(avatar tổng hợp)* | N/A | Đạt 5/5 Cổng 1+2 | Có (69 xương Humanoid, retarget Rocketbox) |
| **HSRD-100 Bench (14 mẫu / 10 người thật)** | **CC BY 4.0** | **14 bench → 3 trong `room.tscn`** | **`100.0% / 0.906`** | **`98.7% / 0.762`** *(lộ 3 hard-case quý cho fine-tune)* | **`0.709`** *(trần Real↔Real `0.711`)* | **`0.796`** | **`91.8 / 100`** | **Có trên 3 mẫu tích hợp** (`22 xương`, `walk 1.10s`, `idle 4.00s`) |

---

## 4. Danh mục Artifact đã Lưu trong Git (nhánh `feat/custom-npc`)

| Nhóm | Đường dẫn trong repo | Nội dung chính |
|---|---|---|
| **Báo cáo khảo sát & chọn lọc** | `docs/AI-Human-logs/huy/feat/use-exist-npc/{01_survey_real_npcs,02_godot_benchmark_and_selection,03_existing_npc_methodology_and_storage}.md` | Khảo sát 13 nguồn, bộ 6 trụ cột, kết quả 270 frame, phương pháp & hướng dẫn lưu asset nặng |
| **Bảng ảnh đối chiếu HSRD-100** | `docs/AI-Human-logs/huy/feat/use-exist-npc/images/` (`7` ảnh) | 5 ảnh DSLR gốc, đối chiếu góc `0°..180°`, khoảng cách `2–5m`, biểu đồ điểm chọn lọc |
| **Kết quả số & kiểm chứng Rig HSRD-100** | `experiments/results/real_npc_bench/` (`evaluation_results.json`, `evaluation_summary.csv`, `glb_meta.json`, `selected_14_candidates.json`, `cover_sheets/`, `cam_probe/probe_sheet.jpg`, `rig_verify/{rig_report.json, HSR*/*.png}`) | Toàn bộ số liệu benchmark 5 model, ảnh bìa 100 mẫu, hiệu chuẩn góc camera DSLR, 15 ảnh kiểm chứng dáng đi mocap |
| **Báo cáo & ảnh đối chiếu VALID** | `experiments/results/valid_gate_v1/` (`report.md`, `*.json`, `gate1_renders/{gate1_*_grid,compare_*_blender_godot}.png`, `gate2_renders/gate2_*.png`, `{hsrd_*_covers,real_vs_online_*,valid_vs_godot_*}.png`) | Đủ kết quả Cổng 1 & Cổng 2, so sánh Blender vs Godot, đối chiếu đa góc VALID & HSRD |
| **Script tái lập Python & Godot** | `src/experiments/valid_gate/*.py`, `src/experiments/real_npc_bench/*.py`, `sim_vision/godot/tools/{valid_gate2_capture,preview_valid_angles,preview_hsrd_angles,real_npc_benchmark_capture}.gd` | Pipeline tự động đầu-cuối (tải → chuẩn hóa → rig mocap → chụp Godot → chấm điểm) |
| **Asset tích hợp vào `room.tscn`** | `sim_vision/godot/assets/models/valid/` (`5` `.glb`), `sim_vision/godot/assets/models/hsrd100_samples/` (`3` `.glb` đã rig), `sim_vision/godot/scenes/props/npc_real_hsr*.tscn` | Chạy trực tiếp trong Godot không cần tải thêm asset nặng |
| **Prompt logs AI-Human** | `docs/AI-Human-logs/huy/docs/prompts/{0001..0005, v0006..v0027}` | Lịch sử đầy đủ nguyên nhân lỗi, số liệu baseline/after và các bước kiểm chứng |

---

## 5. Hướng dẫn Gom & Lưu trữ Hợp lý cho các Asset Nặng (Ngoài Git)

Tổng dung lượng dữ liệu/asset nặng còn giữ cục bộ trên máy Windows là **`~5.9 GB`**. **Không nên commit các thành phần này vào Git** (gây phình lịch sử clone, vượt ngưỡng 50–100 MB/file của GitHub, hoặc vi phạm giấy phép/quyền riêng tư).

### 5.1. Phân loại 4 Tầng Lưu trữ theo Giấy phép & Tính tái tạo

| Tầng | Thành phần cụ thể (dung lượng đo thực tế trên đĩa) | Tổng | Chỗ lưu hợp lý & Quy tắc truy cập |
|---|---|---:|---|
| **Tầng 1 — Dataset & Benchmark NPC Có sẵn (CC BY 4.0 / MIT)** | • `data/external/hsrd100/` (`2,823.8 MB` — tải tự động từ HF gốc `digitalrealitylab/HSRD-100`)<br>• `data/external/valid/` (`39.2 MB` — FBX gốc VALID)<br>• `sim_vision/godot/assets/models/hsrd100_bench/` (`172.6 MB` — 14 GLB bench)<br>• `experiments/results/valid_gate_v1/blend/*.blend` (`58.3 MB` — đã bỏ `*.blend1`)<br>• `experiments/results/real_npc_bench/godot_renders/` (`104.1 MB` — 271 ảnh)<br>• `docs/AI-Human-logs/huy/feat/use-exist-npc/error/bad_walk_animation.mp4` (`20.2 MB`) | **`381.65 MB`** *(chưa gồm 2.82 GB raw HSRD)* | **Đã upload lên HF Dataset Private [`notworLe/hospital-npc-existing-assets`](https://huggingface.co/datasets/notworLe/hospital-npc-existing-assets)** (`private=True`, commit `744166a`, `347` file + `manifest_sha256.json` + `README.md`). Cây thư mục khớp 1:1 với repo để máy mới tải thẳng bằng `hf download ... --local-dir .`. |
| **Tầng 2 — Digital Twin 3D Quét Người thật & Dữ liệu Sinh trắc học (Riêng tư nhóm)** | • `exports/npc_bundles/{thuan_v7,lam_v8}` (`207.85 MB` — bundle runtime + `.zip` + `manifest.json` SHA-256)<br>• `sim_vision/godot/assets/textures/npc_faces_3d/` (`20.1 MB`) & `npc_heads_tu/` (`84.1 MB` — giữ cục bộ, đã `.gitignore`) | **`312.0 MB`** | **Đã upload `exports/npc_bundles/` lên HF Dataset Private riêng [`notworLe/hospital-npc-twins-private`](https://huggingface.co/datasets/notworLe/hospital-npc-twins-private)** (`private=True`, commit `bffcd7b`, `20` file trong `bundles/`). **Không đẩy vào `notworLe/thu-video-3d`** vì kiểm tra thực tế cho thấy `notworLe/thu-video-3d` đang đặt `private=False` (Public). |
| **Tầng 3 — Tài sản Giấy phép Non-Commercial Cấm Phân phối lại** | • `models/facescape/` (`770.8 MB` — `facescape_bm_v1.6_*.npz` `721.5 MB` + `TU-Model/` + `License_Agreement.pdf`) | **`~0.77 GB`** | **Chỉ giữ cục bộ hoặc kho lưu trữ nội bộ có kiểm soát truy cập trong nhóm nghiên cứu** (KHÔNG đưa lên Git, KHÔNG đưa lên HF public). Thành viên mới tải từ nguồn chính thức FaceScape sau khi đồng ý `License_Agreement.pdf`. |
| **Tầng 4 — Cache & File Trung gian KHÔNG cần sao lưu** | • `experiments/results/valid_gate_v1/godot_empty_gate1/` (`262.7 MB`, chứa `.godot/imported/*.scn` `150 MB`)<br>• `experiments/results/valid_gate_v1/{angle_previews,extracted_textures,hsrd_*,gate1_renders raw,gate2_renders raw}` (`~76 MB`)<br>• `thu-video-3d/.cache/huggingface/` (cache HF)<br>• `experiments/results/valid_gate_v1/blend/*.blend1` (backup Blender)<br>• `docs/AI-Human-logs/huy/feat/render-3d/` (`428.2 MB` — bản chốt `thuan/v7`, `lam/v8`, `docs/` **đã commit trên `origin/antigravity`**) | **`~0.77 GB`** | **Bỏ qua khi gom backup** (tái tạo 100% từ script hoặc đã có trên nhánh `origin/antigravity`). Có thể xóa `.godot/` và `.cache/huggingface/` bất cứ lúc nào để giải phóng ổ cứng. |

### 5.2. Quy trình Gom & Upload 3 Bước (Chuẩn Khớp `SETUP_FROM_HF.md`)

#### Bước 1 — Gom vào thư mục staging khớp 1:1 đường dẫn repo + sinh `manifest_sha256.json`
Chạy từ thư mục gốc `Data-Science-Major-Project` trên PowerShell (chỉ gom **Tầng 1 — NPC có sẵn** vào `exports\hf_existing_npc_stage\`, KHÔNG lẫn dữ liệu riêng tư hay FaceScape):

```powershell
$stage = "exports\hf_existing_npc_stage"
$includeDirs = @(
  "data\external\valid",
  "sim_vision\godot\assets\models\hsrd100_bench",
  "experiments\results\real_npc_bench\godot_renders"
)
foreach ($d in $includeDirs) {
  $dst = Join-Path $stage $d
  New-Item -ItemType Directory -Force -Path $dst | Out-Null
  robocopy $d $dst /E /XD ".godot" ".cache" /XF "*.blend1" "*.tmp" | Out-Null
}
# Copy riêng file .blend chính (bỏ .blend1) và video lỗi walk
New-Item -ItemType Directory -Force -Path "$stage\experiments\results\valid_gate_v1\blend" | Out-Null
Copy-Item "experiments\results\valid_gate_v1\blend\*.blend" "$stage\experiments\results\valid_gate_v1\blend\" -Force
New-Item -ItemType Directory -Force -Path "$stage\docs\AI-Human-logs\huy\feat\use-exist-npc\error" | Out-Null
Copy-Item "docs\AI-Human-logs\huy\feat\use-exist-npc\error\bad_walk_animation.mp4" "$stage\docs\AI-Human-logs\huy\feat\use-exist-npc\error\" -Force
# (Tuỳ chọn) Nếu muốn lưu cả 2.82 GB raw HSRD-100 để không cần tải lại từ digitalrealitylab/HSRD-100:
# robocopy "data\external\hsrd100" "$stage\data\external\hsrd100" /E /XD ".cache" | Out-Null

# Tạo manifest SHA-256 kiểm tra toàn vẹn
Get-ChildItem -Recurse -File $stage | ForEach-Object {
  $h = Get-FileHash $_.FullName -Algorithm SHA256
  [PSCustomObject]@{
    path = $_.FullName.Substring((Resolve-Path $stage).Path.Length + 1).Replace('\','/')
    size_bytes = $_.Length
    sha256 = $h.Hash.ToLower()
  }
} | ConvertTo-Json -Depth 3 | Set-Content -Encoding UTF8 "$stage\manifest_sha256.json"
```

#### Bước 2 — Đẩy lên Hugging Face Dataset **Private** (giữ nguyên cấu trúc repo)
```powershell
# Đăng nhập HF (token có quyền Write, không lưu token vào repo)
sim_vision\python\.venv\Scripts\hf.exe auth login

# Tạo repo private 1 lần (ví dụ dưới tài khoản cá nhân hoặc org nhóm)
sim_vision\python\.venv\Scripts\hf.exe repo create notworLe/hospital-npc-existing-assets --repo-type dataset --private

# Upload toàn bộ thư mục staging (hỗ trợ resume, tự chia chunk cho file lớn)
sim_vision\python\.venv\Scripts\hf.exe upload notworLe/hospital-npc-existing-assets exports\hf_existing_npc_stage . --repo-type dataset --commit-message "Upload existing-NPC benchmark assets (HSRD-100 bench, VALID raw/blend, renders)"

# Với Digital Twin bundles (Tầng 2 — riêng tư): đẩy tách riêng vào repo private hospital-npc-twins-private
hf repo create notworLe/hospital-npc-twins-private --repo-type dataset --private
hf upload notworLe/hospital-npc-twins-private exports\npc_bundles bundles --repo-type dataset --commit-message "Upload thuan_v7 and lam_v8 Godot import bundles (private)"
```

#### Bước 3 — Khôi phục trên máy mới bằng đúng 1 lệnh (giống `SETUP_FROM_HF.md`)
```powershell
# Khôi phục Tầng 1 (NPC có sẵn & benchmark)
hf download notworLe/hospital-npc-existing-assets --repo-type dataset --local-dir . --exclude "README.md" --exclude "manifest_sha256.json"

# (Tuỳ chọn) Khôi phục Tầng 2 (Digital Twin bundles thuan_v7, lam_v8)
hf download notworLe/hospital-npc-twins-private --repo-type dataset --local-dir exports\npc_bundles --include "bundles/*"

Remove-Item -Recurse -Force .cache\huggingface -ErrorAction SilentlyContinue
```

> **Lưu ý tiết kiệm dung lượng upload:** Riêng `data/external/hsrd100/` (`2.82 GB`) đã có sẵn công khai vĩnh viễn trên Hugging Face gốc [`digitalrealitylab/HSRD-100`](https://huggingface.co/datasets/digitalrealitylab/HSRD-100) và tải tự động lại bằng `python src/experiments/real_npc_bench/download_real_npcs.py` + `fetch_frontal_real_photos.py`. Do đó **gói Tầng 1 cốt lõi cần upload chỉ còn ~`415 MB`** (`hsrd100_bench` `173 MB` + `godot_renders` `104 MB` + `blend` `78 MB` + `data/external/valid` `39 MB` + `bad_walk_animation.mp4` `20 MB`)!
