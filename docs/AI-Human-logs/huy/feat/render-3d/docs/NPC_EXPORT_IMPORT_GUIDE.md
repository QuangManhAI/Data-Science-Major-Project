# Cấu trúc Dự án, Kiểm kê NPC & Quy chuẩn Export / Import Digital Twin (`render-3d`)

- **Ngày cập nhật:** 2026-12-08
- **Phạm vi kiểm kê:** Toàn bộ repo Windows (`feat/custom-npc`) + Mac mini (`feat/npc-nhat-sgod` & worktree `antigravity`)
- **Tài liệu liên quan:** [FLOW.md](./FLOW.md) · [EVALUATION.md](./EVALUATION.md) · [render-evaluator.md](../../../rules/render-evaluator.md) · [sim_vision/README.md](../../../../../../sim_vision/README.md) · [CREDITS.md](../../../../../../sim_vision/godot/assets/CREDITS.md)

---

[STATUS: ACTIVE]

## 1. Cấu trúc Thư mục Liên quan đến NPC (Tổng thể Repo)

```text
Data-Science-Major-Project/
├── data/
│   └── scans/                                   # [INPUT RAW - .gitignore] Video/frames/masks/USDZ/carve từng người
│       ├── <name>_head/                         #   A1–A6: frames, posed.usdz, posed_obj, tu/1_neutral.{obj,jpg}
│       ├── <name>_body/                         #   B1–B5: frames, masks, rb_human_m06.json, posed_obj, carve.npz
│       └── <name>_eval/                         #   Script wrapper riêng, pre-Godot check, rec_v5/, bench_v5/
│
├── sim_vision/
│   ├── README.md                                # Tài liệu cài đặt & chạy Sim_Vision
│   ├── python/identity/
│   │   ├── make_npc_faces.py                    # [EXPORT LỚP 1] Ảnh mặt 2D hộp -> npc_faces/<slot>.png
│   │   ├── make_npc_faces_3d.py                 # [EXPORT LỚP 2] Lưới mặt trước 3D -> npc_faces_3d/<slot>.{json,png}
│   │   ├── make_npc_heads_tu.py                 # [EXPORT LỚP 3/4] Đầu TU / Đầu quét 3D -> npc_heads_{tu,scan}/<id>.{json,png}
│   │   └── scan/
│   │       ├── extract_frames.py                # Tách frame video quay 360°
│   │       ├── usdz_to_obj.py                   # Chuyển Object Capture USDZ -> OBJ + tex 4K
│   │       ├── scan_to_tu.py                    # Khớp đầu quét về topo FaceScape TU
│   │       ├── fix_eyes.py                      # Vá hốc mắt thật
│   │       ├── project_frames.py                # Chiếu UV 4K đa khung hình + lọc chớp mắt EAR
│   │       ├── carve_body.py                    # Visual Hull tách tay/chân khỏi nền
│   │       ├── reconstruct_gaps.py              # CSG đóng vách + skinning giải phẫu 20 xương
│   │       └── scan_body.py                     # [EXPORT LỚP 4] Xuất thân 3D -> npc_bodies_scan/<id>.{json,png}
│   │
│   └── godot/
│       ├── assets/
│       │   ├── CREDITS.md                       # Nguồn & giấy phép toàn bộ asset 3D
│       │   ├── models/                          # [BASE SKELETON & MESH]
│       │   │   ├── human_m06/                   #   Skeleton chuẩn 81 xương + anims/{idle,walk,f_idle,f_sit_waiting}.res
│       │   │   ├── medical_{m01,f01}/           #   Rocketbox Bác sĩ & Điều dưỡng (.fbx)
│       │   │   ├── patient_{m02,m05,f02,f08,f14,elder_*}/ # Rocketbox Bệnh nhân (.fbx)
│       │   │   ├── valid/                       #   [Nhánh feat/custom-npc] 5 model Asian .glb
│       │   │   └── hsrd100_samples/             #   [Nhánh feat/custom-npc] 3 model người thật HSRD-100 .glb
│       │   └── textures/
│       │       ├── npc_faces/                   #   [IMPORT LỚP 1] Mặt 2D dán hộp
│       │       ├── npc_faces_3d/                #   [IMPORT LỚP 2] Mặt trước 3D FaceScape
│       │       ├── npc_heads_tu/                #   [IMPORT LỚP 3 - .gitignore] Đầu TU-Model
│       │       ├── npc_heads_scan/              #   [IMPORT LỚP 4 - .gitignore] Đầu quét 3D Digital Twin (<id>.{json,png})
│       │       └── npc_bodies_scan/             #   [IMPORT LỚP 4 - .gitignore] Thân quét 3D Digital Twin (<id>.{json,png})
│       ├── scenes/
│       │   ├── main.tscn                        # Cảnh mô phỏng bệnh viện chính (gồm Human + Room)
│       │   ├── human.tscn                       # NPC bệnh nhân chính (gắn skeleton Rocketbox)
│       │   ├── room.tscn                        # Sảnh tầng 1 (chứa các HospitalNpc dưới node Furniture/)
│       │   └── props/npc_*.tscn                 # Prefab từng NPC (medical_*, patient_*, real_hsr*)
│       ├── scripts/
│       │   ├── npc_face.gd                      # [CORE IMPORTER] attach_body_scan() + attach_3d() + attach()
│       │   ├── main.gd                          # [RUNTIME BINDING] _apply_face_paste() & _attach_twin()
│       │   ├── human.gd / hospital_npc.gd       # Hành vi đi bộ, ngồi chờ, nhường đường, hộ tống
│       │   └── patient_identity.gd              # Ghi nhớ & nhận diện bệnh nhân bằng SFace + OSNet
│       └── tools/                               # Công cụ preview / quay video / benchmark độc lập theo <id>
│           ├── export_rb_pose.gd                # Xuất xương chuẩn rb_human_m06.json cho Python
│           ├── preview_body.gd                  # Render ảnh 10 góc -> face_versions_preview/<id>_preview.png
│           ├── record_twin_video.{gd,tscn}      # Quay video 15s (450f) + 16 lossless RGBA/mask
│           ├── capture_benchmark.gd             # Chụp lưới 1m–5m × 6 góc cho benchmark Sim↔Real
│           ├── inspect_body.{gd,tscn}           # Soi & chỉnh trực quan khớp cổ
│           └── walk_twin[_interactive].{gd,tscn}# Xem nhân vật đi bộ trực tiếp
│
└── docs/
    ├── references/                              # Tài liệu kỹ thuật chung toàn dự án
    └── AI-Human-logs/huy/                       # Tài liệu, bằng chứng & log riêng của Huy (tracked Git)
        ├── rules/render-evaluator.md            # Rule kiểm duyệt ảnh/video v2.0
        ├── docs/prompts/v0001..v0016_*.md       # Nhật ký kỹ thuật từng phiên bản
        └── feat/render-3d/
            ├── docs/                            # FLOW.md, EVALUATION.md, NPC_EXPORT_IMPORT_GUIDE.md
            ├── thuan/v1..v7/                    # Thành phẩm render (video, preview, lossless, lưới 1m–5m, JSON)
            └── eval/thuan_v4, thuan_v5/         # Báo cáo & ảnh lỗi từ Render Evaluator
```

---

## 2. Kiểm kê Toàn bộ NPC Hiện có (4 Nhóm)

### 2.1. Nhóm A — 10 Slot NPC Chính trong Cảnh Bệnh viện (`main.tscn` + `room.tscn`)

| Slot `look` trong `main.gd` | Node / Prefab trong Scene | Vai trò (`staff_role`) | Model mặc định (Mac `antigravity`) | Model nhánh `feat/custom-npc` (Windows) |
|---|---|---|---|---|
| `patient_m02` | `Main/Human` (`human.tscn`) | Bệnh nhân mục tiêu chính | Rocketbox `patient_m02` (81 xương) | Rocketbox / `valid/Asian_M_1_Casual.glb` |
| `medical_doctor` *(alias `medical_m01`)* | `Furniture/MedicalStaffDoctor` (`npc_medical_doctor.tscn`) | `doctor` | Rocketbox `medical_m01.fbx` | `valid/Asian_M_2_Medi.glb` |
| `medical_nurse` *(alias `medical_f01`)* | `Furniture/MedicalStaffNurse` (`npc_medical_nurse.tscn`) | `nurse` | Rocketbox `medical_f01.fbx` | `valid/Asian_F_1_Medi.glb` |
| `patient_f02` | `Furniture/Patient_01` (`npc_patient_f02.tscn`) | `patient` | Rocketbox `patient_f02.fbx` | `valid/Asian_F_3_Casual.glb` |
| `patient_elder_m03` | `Furniture/Patient_02` (`npc_patient_elder_m03.tscn`) | `patient` | Rocketbox `patient_elder_m03.fbx` | Rocketbox `Male_Adult_03.fbx` |
| `patient_elder_f09` | `Furniture/Patient_03` (`npc_patient_elder_f09.tscn`) | `patient` | Rocketbox `patient_elder_f09.fbx` | Rocketbox `Female_Adult_09.fbx` |
| `patient_m05` | `Furniture/Patient_04` (`npc_patient_m05.tscn`) | `patient` | Rocketbox `patient_m05.fbx` | `valid/Asian_M_2_Casual.glb` |
| `patient_elder_m14` | `Furniture/Patient_05` (`npc_patient_elder_m14.tscn`) | `patient` | Rocketbox `patient_elder_m14.fbx` | Rocketbox `Male_Adult_14.fbx` |
| `patient_f08` | `Furniture/Patient_06` (`npc_patient_f08.tscn`) | `patient` | Rocketbox `patient_f08` / `patient_f14` | Rocketbox `Female_Adult_08.fbx` |
| `human_m06` | Base rig & anim template (`human_m06/anims/*.res`) | Template xương | Rocketbox `Male_Adult_06` (81 xương) | Rocketbox `Male_Adult_06` |

*(Ngoài ra nhánh Windows `feat/custom-npc` có thêm 3 khách vãng lai HSRD-100: `npc_real_hsr023.tscn`, `npc_real_hsr028.tscn`, `npc_real_hsr081.tscn` dùng model tĩnh `.glb` trong `assets/models/hsrd100_samples/`.)*

### 2.2. Nhóm B — Toàn bộ Digital Twin Quét 3D Hiện có trên Mac mini (`.gitignore`)

| ID (`<id>`) | Người phụ trách | Vị trí trên Mac mini | Đầu (`npc_heads_scan/`) | Thân (`npc_bodies_scan/`) | Trạng thái & Ghi chú |
|---|---|---|---|---|---|
| **`thuan`** | `duchuy` | Worktree `antigravity` | Có (`4.1 MB + 3.1 MB`) | Có (`15.6 MB + 11.8 MB`) | **`v7` hoàn chỉnh** (tay 2 đoạn thẳng, 0 lỗ áo quần, khớp cổ `0.40 mm`, sẵn sàng nghiệm thu QA vòng 3) |
| **`patient_m02`** *(Huy)* | `quangmanh` | Mac Root & `antigravity` | Có (`4.0 MB + 3.5 MB`) | Có (`13.8–30.0 MB + 11.0 MB`) | Gắn trực tiếp vào slot `Human` trong `main.gd` |
| **`human_m06`** *(Nhật)* | `hoangtuan` | Mac Root (`feat/npc-nhat-sgod`) | Có (`1.0 MB + 9.8 MB`) | Có (`17.0 MB + 1.8 MB`) | Đang phát triển song song ở nhánh `feat/npc-nhat-sgod` (`data/scans/nhat_*`) |
| **`manh`** | `quangmanh` | Worktree `antigravity` | Có (`4.0 MB + 2.8 MB`) | Có (`8.8 MB + 2.7 MB`) | Đủ đầu + thân (`data/scans/manh_{head,body}`) |
| **`duc`** | `quangmanh` | Worktree `antigravity` | Có (`4.0 MB + 2.3 MB`) | Có (`3.8 MB + 3.3 MB`) | Đủ đầu + thân (`data/scans/duc_{head,body}`) |
| **`ha`** | `quangmanh` | Worktree `antigravity` | Có (`4.0 MB + 2.7 MB`) | Có (`4.2 MB + 3.1 MB`) | Đủ đầu + thân (`data/scans/ha_{head,body}`) |
| **`tien`** | `quangmanh` | Worktree `antigravity` | Có (`4.0 MB + 2.2 MB`) | Có (`23.5 MB + 2.9 MB`) | Đủ đầu + thân bản 1 |
| **`tien_v2`** | `hale` | Worktree `antigravity` | Có (`4.0 MB + 2.3 MB`) | Có (`21.1 MB + 2.8 MB`) | Đủ đầu + thân bản 2 (cập nhật 2026-12-07) |
| `patient_m05` *(Tuấn)* | `quangmanh` | Mac Root & `antigravity` | Có (`4.0 MB + 3.9 MB`) | Chưa có thân | Mới có đầu quét (`data/scans/tuan_hq`) |

---

## 3. Quy hoạch Chuẩn Vị trí EXPORT & IMPORT (Luồng Dữ liệu)

```mermaid
flowchart LR
    RAW["1. RAW INPUT (.gitignore)\ndata/scans/<id>_{head,body}/"] --> EXP["2. PYTHON EXPORTER\nmake_npc_heads_tu.py + scan_body.py"]
    EXP --> OUT["3. RUNTIME EXPORT DIR (.gitignore)\nsim_vision/godot/assets/textures/\n- npc_heads_scan/<id>.{json,png}\n- npc_bodies_scan/<id>.{json,png}"]
    OUT --> BDL["4. GÓI BÀN GIAO (Bundle ngoài Git)\nexports/npc_bundles/<id>_<ver>/\n(4 file runtime + manifest.json)"]
    OUT --> IMP1["5A. IMPORT TOOL ĐỘC LẬP\npreview_body / record_twin_video\n/ walk_twin (-- <id>)"]
    OUT --> IMP2["5B. IMPORT VÀO GAME BỆNH VIỆN\nmain.gd:_attach_twin(npc, look)\nqua NpcFace.attach_body_scan + attach_3d"]
    BDL -. "Chép vào 2 thư mục\nnpc_{heads,bodies}_scan/" .-> OUT
```

### 3.1. Chỗ EXPORT chuẩn (Đầu ra từ Pipeline Python)
Mọi Digital Twin 3D chuẩn hóa gồm **đúng 4 file runtime** đặt tại 2 thư mục cố định (đều nằm trong `.gitignore` vì là dữ liệu sinh trắc học & dung lượng ~30 MB/người):

| Thành phần | Đường dẫn Export cố định | Script sinh file | Hợp đồng dữ liệu bắt buộc |
|---|---|---|---|
| **Đầu 3D** | `sim_vision/godot/assets/textures/npc_heads_scan/<id>.json` + `.png` | `python -m identity.make_npc_heads_tu --scan ... --keep-eyes` | Có `vertices`, `uvs`, `indices`, `neck_w`, `eyes` (nhãn cầu 3D), `glasses` (nếu đeo kính) |
| **Thân 3D** | `sim_vision/godot/assets/textures/npc_bodies_scan/<id>.json` + `.png` | `python -m identity.scan.scan_body ... <id> --carve ...` *(hoặc wrapper `run_scan_body_<id>.py`)* | Có `vertices`, `normals`, `uvs`, `indices`, `bones`, `weights` (20 xương Rocketbox `human_m06`, `zero_weight_verts == 0`), `bone_names`, `binds`, `neck_seam` |

### 3.2. Gói Bàn giao Chuyển máy / Lưu trữ (Export Bundle — đề xuất chuẩn hóa)
Vì 2 thư mục `npc_{heads,bodies}_scan/` bị `.gitignore` và mỗi người dùng 1 worktree khác nhau (`Mac root`, `antigravity`, máy Windows), khi chốt xong một phiên bản (như `thuan v7`) nên đóng gói thành **1 gói tự chứa duy nhất** (đặt ngoài Git tại `exports/npc_bundles/<id>_<ver>/`, chia sẻ qua Tailscale / Drive / ổ chung):

```text
exports/npc_bundles/thuan_v7/
├── manifest.json          # id, version, base_rig="human_m06", date, sha256 của 4 file runtime, trạng thái QA
├── head/
│   ├── thuan.json
│   └── thuan.png
├── body/
│   ├── thuan.json
│   └── thuan.png
└── preview/
    ├── thuan_preview.png
    └── v7_final_metrics.json
```

### 3.3. Chỗ IMPORT chuẩn vào Godot (2 Đường Nạp)

**Đường 1 — Nạp trực tiếp theo `<id>` trong các Tool xem / quay / benchmark (đã chạy sẵn):**
- Bộ loader duy nhất là [npc_face.gd](../../../../../../sim_vision/godot/scripts/npc_face.gd):
  ```gdscript
  NpcFace.attach_body_scan(npc, "<id>")                         # đọc res://assets/textures/npc_bodies_scan/<id>.{json,png}
  NpcFace.attach_3d(npc, "<id>", NpcFace.HEADS_SCAN_DIR, true)  # đọc res://assets/textures/npc_heads_scan/<id>.{json,png}
  ```
- Lưu ý quan trọng: `npc` gốc **bắt buộc phải dùng skeleton Rocketbox 81 xương** (`human.tscn` / `human_m06` hoặc `patient_*.fbx` — **không** gắn lên model `.glb` `valid/` hoặc `hsrd100` vì khác tên xương `Bip01 *`).

**Đường 2 — Import `<id>` vào Cảnh Bệnh viện Chính (`main.tscn` / `room.tscn`):**
- **Cơ chế hiện hành trong `main.gd` (`_apply_face_paste` + `_attach_twin`):**
  1. `main.gd` quét `Human` (hardcode `look = "patient_m02"`) và các `HospitalNpc` trong `Room/Furniture` (lấy `look` từ tên thư mục cha của `tex_dir`, qua bảng `FACE_LOOK_ALIASES`).
  2. Nếu tồn tại đủ cả `npc_bodies_scan/<look>.json` và `npc_heads_scan/<look>.json` (và không truyền `--no-twin`), Godot tự ẩn mesh Rocketbox gốc và gắn Digital Twin toàn thân giữ nguyên mọi animation đi bộ, ngồi chờ, nhường đường, hộ tống!
  3. **Cách gắn ngay (không sửa code dùng chung):** copy hoặc symlink 4 file của `thuan` thành tên 1 slot trống trong 10 slot Rocketbox (ví dụ `patient_m05.{json,png}` hoặc `patient_m02.{json,png}`).
  4. **Cảnh báo xung đột với nhánh `feat/custom-npc`:** trên nhánh `feat/custom-npc` (Windows), 5 prefab (`npc_medical_doctor`, `npc_medical_nurse`, `npc_patient_f02`, `npc_patient_m02`, `npc_patient_m05`) đang để `tex_dir = ""` và dùng model `.glb` của `valid/`, nên `_apply_face_paste()` sẽ **không** gắn được Digital Twin lên 5 slot đó nếu không chuyển về skeleton Rocketbox.
- **Đề xuất nâng cấp gọn khi cả nhóm chốt merge (1 file config duy nhất, không cần copy đổi tên đè file):**
  - Thêm file cấu hình không bị xung đột (ví dụ `sim_vision/godot/assets/textures/npc_twins_map.json`, hoặc `@export var twin_id: String` trên `Human`/`HospitalNpc`):
    ```json
    {
      "Human": "thuan",
      "Patient_01": "ha",
      "Patient_02": "duc",
      "Patient_04": "manh",
      "Patient_06": "tien_v2"
    }
    ```
  - Khi đó **tất cả các bạn trong nhóm** chỉ cần export đúng tên thật `<id>.{json,png}` vào 2 thư mục `npc_{heads,bodies}_scan/` rồi khai báo 1 dòng trong `npc_twins_map.json` — không bao giờ ghi đè `patient_m02` hay `human_m06` của nhau!

---

## 4. Quy hoạch Chỗ Đặt DOCS (Phân tầng Rõ ràng)

| Tầng Tài liệu | Đường dẫn | Quyền sửa & Mục đích |
|---|---|---|
| **1. Docs tổng quan dự án (Git chung)** | `sim_vision/README.md`, `sim_vision/godot/assets/CREDITS.md` | Hướng dẫn cài đặt chung & bản quyền asset (chỉ sửa khi merge PR chung) |
| **2. Docs chuẩn Export/Import chung (đề xuất khi merge PR)** | `docs/references/NPC_EXPORT_IMPORT_SPEC.md` | Hợp đồng chung cho cả nhóm (`duchuy`, `quangmanh`, `hoangtuan`, `hale`) để không đè file nhau |
| **3. Docs kỹ thuật `render-3d` của Huy** | `docs/AI-Human-logs/huy/feat/render-3d/docs/` (`FLOW.md`, `EVALUATION.md`, `NPC_EXPORT_IMPORT_GUIDE.md`) | Quy trình build, bảng gate `v1–v7`, và bản đồ cấu trúc/Export–Import hiện hành |
| **4. Rule Kiểm duyệt QA** | `docs/AI-Human-logs/huy/rules/render-evaluator.md` | Tiêu chuẩn chấm `Real vs Sim` (`1m–5m`, chống Goodhart) |
| **5. Bằng chứng Render từng phiên bản** | `docs/AI-Human-logs/huy/feat/render-3d/<name>/v<N>/` | Lưu video MP4, preview 10 góc, 16 lossless PNG, 5 lưới `Real vs Sim`, `v<N>_final_metrics.json` |
| **6. Nhật ký Prompt Log** | `docs/AI-Human-logs/huy/docs/prompts/vXXXX_<slug>.md` | Ghi vết nguyên nhân gốc, thay đổi, kết quả đo & link bằng chứng |
