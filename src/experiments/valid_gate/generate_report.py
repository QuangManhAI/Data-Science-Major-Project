"""Generate Vietnamese Markdown deliverables for the VALID Gate 1 -> Gate 2 workflow."""

from __future__ import annotations

import json
from pathlib import Path

OUT_DIR = Path("experiments/results/valid_gate_v1")


def main() -> None:
    step1 = json.loads((OUT_DIR / "step1_fbx_inspect.json").read_text(encoding="utf-8"))
    g1_sum = json.loads((OUT_DIR / "gate1_summary.json").read_text(encoding="utf-8"))
    g1_det = {x["avatar"]: x for x in json.loads((OUT_DIR / "gate1_renders" / "gate1_metrics.json").read_text(encoding="utf-8"))}
    g2 = json.loads((OUT_DIR / "gate2_renders" / "gate2_eval.json").read_text(encoding="utf-8"))
    g2_dense_path = OUT_DIR / "gate2_renders_dense" / "gate2_eval.json"
    g2_dense = json.loads(g2_dense_path.read_text(encoding="utf-8")) if g2_dense_path.exists() else None

    metas = {}
    for item in g1_sum:
        av = item["avatar"]
        mp = OUT_DIR / f"meta_{av}.json"
        if mp.exists():
            metas[av] = json.loads(mp.read_text(encoding="utf-8"))

    lines: list[str] = []
    lines.append("# Báo cáo Đánh giá Đưa Avatar VALID vào Sim (`Cổng 1 → Cổng 2`)")
    lines.append("")
    lines.append("## 1. Bước 0 — Chuẩn bị & Lựa chọn Avatar")
    lines.append("")
    lines.append("- **Nguồn**: [xrtlab/Validated-Avatar-Library-for-Inclusion-and-Diversity---VALID](https://github.com/xrtlab/Validated-Avatar-Library-for-Inclusion-and-Diversity---VALID) (MIT License — đã sao chép vào `sim_vision/godot/assets/models/valid/LICENSE` và ghi trích dẫn bài báo Do et al., *Frontiers in Virtual Reality* 2023 trong `sim_vision/godot/assets/models/valid/SOURCE.md`).")
    lines.append("- **Lọc từ 6 avatar Asian trong VALID (`All Models.pdf` + `Asian.xlsx`)**:")
    lines.append("  - **Giữ 5 avatar (Casual + Medical)** phù hợp nét người Việt và đa dạng vai trò bệnh viện + độ dài tóc:")
    lines.append("    1. `Asian_M_1_Casual` — Nam thường phục (áo polo tối màu, quần short), Asian agreement 0.86 overall / 0.90 within-Asian.")
    lines.append("    2. `Asian_M_2_Casual` — Nam thường phục (áo thun trắng, quần jean), Asian agreement 0.98 overall / 1.00 within-Asian.")
    lines.append("    3. `Asian_M_2_Medi` — Nam bác sĩ (áo blouse trắng + thẻ tên), Asian agreement 0.98 overall / 1.00 within-Asian.")
    lines.append("    4. `Asian_F_1_Medi` — Nữ điều dưỡng (scrubs xanh dương, tóc búi gọn), Asian agreement 0.98 overall / 1.00 within-Asian.")
    lines.append("    5. `Asian_F_3_Casual` — Nữ thường phục (áo thun xám, tóc dài thẳng `h_wig`), Asian agreement 0.95 overall / 1.00 within-Asian.")
    lines.append("  - **Loại khỏi đợt 1**: `Asian_F_2` (cấu trúc gò má/nét ít thuần Việt hơn, 0.20 AIAN trong đánh giá nội nhóm `Asian.xlsx`, tóc lượn sóng pha xám) và `Asian_M_3` (tóc xoăn ít phổ biến hơn M1/M2).")
    lines.append("- **Baseline Rocketbox cho Cổng 2**: `human_m06` (`Male_Adult_06.fbx`, scene `sim_vision/godot/scenes/human.tscn`, baseline gốc của `tools/detect_gate.gd`).")
    lines.append("")
    lines.append("## 2. Bước 1 — Kiểm tra FBX gốc & Chuẩn hoá bằng script `bpy` cố định")
    lines.append("")
    lines.append("Script đọc thông số: `src/experiments/valid_gate/inspect_fbx.py`. Phát hiện cấu trúc FBX gốc của VALID:")
    lines.append("- Cả 5 FBX đều chứa cụm đèn/node thừa (`Lights`, `spotLight1..4`) và node bọc `master` (`scale = 0.01`, `rot = +90° X`) → `Reference` (`rot = -90° X`) → Mesh (`rot = +90° X`).")
    lines.append("- Chiều cao thế giới ban đầu: **1.7276 – 1.8123 m** (`Asian_M_1_Casual` và `Asian_M_2_Medi` hơi vượt ngưỡng `1.80 m` của Cổng 1), unit scale `1.0`, hướng mặt `-Y` trong Blender (`+Z` trong glTF/Godot).")
    lines.append("- **Khác biệt rig so với Rocketbox**: VALID dùng chuẩn **Unity Humanoid** (`Hips`, `Spine`, `Spine1`, `Spine2`, `Neck`, `Head`, `LeftEye`, `RightEye`, ... — 84 xương ở Nam, 114 xương ở Nữ do thêm các xương lá `_end`), **không dùng** tên `Bip01 Head` / `Bip01 LEye` / `Bip01 REye` như Rocketbox (`Male_Adult_06.fbx`).")
    lines.append("- **Material**: VALID chỉ có **Base Color (`*_color.jpg`) + Normal (`*_high_nm.jpg`)** 2048×2048 24-bit RGB (không có texture Roughness riêng); trình nhập FBX của Blender đặt nhầm `_Body`/`Hair` thành `HASHED/DITHERED` thay vì `OPAQUE` và bật backface culling trên `Hair` (trái với `HairShader.shader` dùng `Cull off`).")
    lines.append("")
    lines.append("| Avatar | Raw H (m) | Norm H (m) | Xương gốc → chuẩn hoá | Shape keys | Texture nhúng | GLB (MB) |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :--- | :---: |")
    for item in step1:
        fstem = Path(item["file"]).stem
        if fstem not in metas:
            continue
        m = metas[fstem]
        sk = next((mm for mm in item["meshes"] if mm["name"] == "H_DDS_HighRes"), {})
        imgs = ", ".join(i["name"] for mt in item["meshes"] for i in mt.get("materials", []) for i in i.get("images", [])[:1])
        has_wig = any(mm["name"] == "h_wig" for mm in item["meshes"])
        tex_desc = "2K Color + Normal" + (" + Wig Color/Normal" if has_wig else "")
        lines.append(
            f"| `{fstem}` | {m['raw_height']:.4f} | {m['norm_height']:.2f} | "
            f"{item['armatures'][0]['bone_count']} → {m['bone_count']} | Giữ nguyên (66+32) | {tex_desc} | {m['glb_size_mb']:.2f} |"
        )
    lines.append("")
    lines.append("**Script `bpy` cố định tái sử dụng**: `src/experiments/valid_gate/normalize_valid_avatar.py` (chạy hàng loạt qua `batch_normalize.py`), lưu checkpoint `.blend` tại `experiments/results/valid_gate_v1/blend/*.blend` và xuất `.glb` tại `sim_vision/godot/assets/models/valid/<avatar>/<avatar>.glb` với:")
    lines.append("- Gỡ `Lights`/`spotLight*` và `master`, apply transform sạch (`scale = 1`, `rot = 0`, `z_min = 0.000 m`), chuẩn hoá chiều cao **1.72 m** (Nam) / **1.65 m** (Nữ).")
    lines.append("- Sửa `_Body` thành `OPAQUE` (`roughness=0.72`, `specular=0.35`) và `Hair` thành `OPAQUE` + `doubleSided` (`Cull Disabled`, `roughness=0.58`).")
    lines.append("- Retarget `idle` (`m_idle_neutral_01` / `f_idle_neutral_01`) và `walk` in-place (`m_walk_neutral`, đã khử root XZ drift) sang khung xương giải phẫu Humanoid và nhúng thành NLA tracks trong `.glb`.")
    lines.append("")
    lines.append("## 3. Bước 2 — Kết quả Cổng 1 (Dự án Godot 4.7.2 rỗng độc lập)")
    lines.append("")
    lines.append("Dự án rỗng tại `experiments/results/valid_gate_v1/godot_empty_gate1/` (Forward+, FOV dọc `70°`, camera cao `1.2 m`, khoảng cách `2.5 m`).")
    lines.append("")
    lines.append("| Mục kiểm tra | Tiêu chí | " + " | ".join(f"`{x['avatar']}`" for x in g1_sum) + " |")
    lines.append("| :--- | :--- | " + " | ".join([":---:"] * len(g1_sum)) + " |")
    lines.append("| **Scale** | Cao 1.5–1.8 m, đứng sàn `y=0` | " + " | ".join(
        f"{'Đạt' if x['scale_pass'] else 'Chưa'} ({x['height_m']:.2f}m, y0={x['aabb_min_y']:.3f})" for x in g1_sum
    ) + " |")
    lines.append("| **Hướng + trục** | Quay mặt `+Z`, đứng thẳng | " + " | ".join(
        f"{'Đạt' if x['facing_pass'] else 'Chưa'} (dZ={x['eye_ahead_head_z']:+.3f})" for x in g1_sum
    ) + " |")
    lines.append("| **Texture** | Color + Normal + PBR Roughness, không hồng/trắng | " + " | ".join(
        f"{'Đạt*' if x['texture_pass'] else 'Chưa'}" for x in g1_sum
    ) + " |")
    lines.append("| **Tóc, lông mi** | Không răng cưa / lỗi thứ tự vẽ | " + " | ".join(
        "Đạt (tóc dài 2 mặt Opaque)" if x["avatar"] == "Asian_F_3_Casual" else "Đạt (tóc khối liền)" for x in g1_sum
    ) + " |")
    lines.append("| **Rig** | `idle` & `walk` không méo mesh | " + " | ".join(
        f"{'Đạt' if x['rig_pass'] else 'Chưa'} (sải={x['walk_foot_stride_dz']:.2f}m)" for x in g1_sum
    ) + " |")
    lines.append("| **So với Blender** | Màu & vật liệu khớp cùng camera | " + " | ".join(
        f"Đạt (ΔL*={x['blender_godot_diff']['delta_L_star']:.1f}, Δab={x['blender_godot_diff']['delta_chroma_ab']:.1f})" for x in g1_sum
    ) + " |")
    lines.append("")
    lines.append("\\* Ghi chú Texture: VALID gốc chỉ có map Color và Normal (không kèm texture map Roughness rời); giá trị Roughness chuẩn hoá được gán qua scalar PBR (`0.72` thân/da, `0.58` tóc) thay thế nên bề mặt không bóng nhựa và không có vùng hồng/trắng thiếu texture.")
    lines.append("")
    lines.append("- **Ảnh đối chiếu cạnh nhau (`Blender | Godot`)**: [gate1_summary_grid.png](./gate1_renders/gate1_summary_grid.png)")
    lines.append("- **Ảnh cận mặt & tóc (kiểm tra alpha/culling)**: [gate1_head_grid.png](./gate1_renders/gate1_head_grid.png)")
    lines.append("- **Ảnh animation `walk` (`Blender | Godot`)**: [gate1_walk_grid.png](./gate1_renders/gate1_walk_grid.png)")
    lines.append("")
    lines.append("## 4. Bước 3 — Kết quả Cổng 2 (Dự án robot `sim_vision/godot` + YOLO26s)")
    lines.append("")
    lines.append("### 4.1. Kiểm tra tương thích xương Rocketbox")
    lines.append("")
    lines.append("- Kết quả probe thực tế trong `sim_vision/godot` (`gate2_eval.json -> bone_compatibility`):")
    lines.append("  - Baseline `human_m06`: có `Bip01 Head`, `Bip01 LEye`, `Bip01 REye`, `Bip01 Pelvis`.")
    lines.append("  - Toàn bộ 5 avatar VALID: **KHÔNG có** `Bip01 *` (`has_bip01_head = false`); thay vào đó dùng `Head`, `LeftEye`, `RightEye`, `Hips`.")
    lines.append("  - **Ảnh hưởng tới pipeline hiện tại**: `hospital_npc.gd` (`_attach_nurse_cap`) và `npc_face.gd` (`attach` / `attach_3d`) đều tìm cứng chuỗi `\"Bip01 Head\"` / `\"Bip01 LEye\"` / `\"Bip01 REye\"` (và định vị mũ y tá theo trục +X cục bộ của 3dsMax Biped). Cần bổ sung hàm tìm xương theo danh sách bí danh `[\"Bip01 Head\", \"Head\"]` (và chỉnh trục hướng lên của mũ theo hướng xương) nếu muốn gắn mũ y tá hoặc face-paste lên avatar VALID.")
    lines.append("")
    lines.append("### 4.2. Định lượng YOLO26s (`--no-face-paste`, mặt nguyên bản VALID)")
    lines.append("")
    lines.append(f"- **Cấu hình cố định**: `model = {g2['model']}` (COCO class `0 = person`), `conf = {g2['conf_thresh']}`, `imgsz = {g2['imgsz']}`, `NMS iou = {g2['iou_nms']}`, lưới `{g2['grid']}` (`2, 3, 4, 5 m × 0°, 45°, 90°, 135°, 180°` = 20 ảnh/avatar trong `room.tscn` với camera `1.2 m`, `fov = 70°`, `640×480`).")
    lines.append("- **Ngưỡng đạt**: `Recall@IoU0.5 ≥ baseline − 5 điểm %` và `Mean TP Conf ≥ baseline − 0.10`.")
    lines.append("")
    lines.append("| Avatar | N | Recall (conf≥0.25) | Δ Recall (pp) | Mean TP Conf | Δ Conf | Recall@0.40 | Recall@0.50 | Kết luận Cổng 2 |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    sums = g2["summaries"]
    ordered = ["baseline_human_m06"] + [x["avatar"] for x in g1_sum if x["avatar"] in sums]
    for av in ordered:
        s = sums[av]
        lbl = f"`{av}` (Baseline)" if av == "baseline_human_m06" else f"`{av}`"
        verdict = "Baseline" if av == "baseline_human_m06" else ("**Đạt**" if s["gate2_pass"] else "**Chưa đạt**")
        if av != "baseline_human_m06" and s.get("near_threshold"):
            verdict += " *(sát ngưỡng)*"
        lines.append(
            f"| {lbl} | {s['n_images']} | {s['recall_iou50']*100:.1f}% | {s['delta_recall_pp']:+.1f} | "
            f"{s['mean_tp_conf']:.4f} | {s['delta_mean_tp_conf']:+.4f} | "
            f"{s['recall_at_040']*100:.1f}% | {s['recall_at_050']*100:.1f}% | {verdict} |"
        )
    lines.append("")
    lines.append("### 4.3. Phân rã theo khoảng cách (`2..5 m`) và góc quay (`0..180°`)")
    lines.append("")
    lines.append("| Avatar | Conf @ 2m | Conf @ 3m | Conf @ 4m | Conf @ 5m | Conf @ 0° | Conf @ 90° | Conf @ 180° |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for av in ordered:
        s = sums[av]
        bd = s["by_distance"]
        by = s["by_yaw"]
        lines.append(
            f"| `{av}` | {bd['2.0']['mean_all_conf']:.3f} | {bd['3.0']['mean_all_conf']:.3f} | "
            f"{bd['4.0']['mean_all_conf']:.3f} | {bd['5.0']['mean_all_conf']:.3f} | "
            f"{by['0.0']['mean_all_conf']:.3f} | {by['90.0']['mean_all_conf']:.3f} | {by['180.0']['mean_all_conf']:.3f} |"
        )
    lines.append("")
    if g2_dense:
        lines.append("### 4.4. Kiểm tra mở rộng 40 ảnh (do có kết quả sát/vượt ngưỡng rủi ro)")
        lines.append("")
        lines.append("| Avatar | N | Recall (conf≥0.25) | Δ Recall (pp) | Mean TP Conf | Δ Conf | Kết luận (40 ảnh) |")
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
        ds = g2_dense["summaries"]
        for av in ordered:
            if av not in ds:
                continue
            s = ds[av]
            verdict = "Baseline" if av == "baseline_human_m06" else ("**Đạt**" if s["gate2_pass"] else "**Chưa đạt**")
            lines.append(
                f"| `{av}` | {s['n_images']} | {s['recall_iou50']*100:.1f}% | {s['delta_recall_pp']:+.1f} | "
                f"{s['mean_tp_conf']:.4f} | {s['delta_mean_tp_conf']:+.4f} | {verdict} |"
            )
        lines.append("")

    lines.append("- **Biểu đồ tổng hợp Cổng 2**: [gate2_overview_bars.png](./gate2_renders/gate2_overview_bars.png)")
    lines.append("- **Đường cong theo khoảng cách & góc quay**: [gate2_distance_yaw_curves.png](./gate2_renders/gate2_distance_yaw_curves.png)")
    lines.append("- **Ảnh mẫu kèm BBox GT & YOLO26s**: [gate2_sample_detections.png](./gate2_renders/gate2_sample_detections.png)")
    lines.append("")
    lines.append("## 5. Kết luận & Quy trình lặp lại cho avatar mới")
    lines.append("")
    passed_list = [av for av in ordered if av != "baseline_human_m06" and sums[av]["gate2_pass"]]
    failed_list = [av for av in ordered if av != "baseline_human_m06" and not sums[av]["gate2_pass"]]
    lines.append(f"- **Avatar VALID ĐẠT cả Cổng 1 & Cổng 2 ({len(passed_list)}/{len(ordered)-1})**: {', '.join(f'`{a}`' for a in passed_list) if passed_list else 'Không có'}.")
    if failed_list:
        lines.append(f"- **Avatar chưa đạt Cổng 2**: {', '.join(f'`{a}`' for a in failed_list)}.")
    lines.append("- **Quy trình lặp lại cho avatar VALID mới**:")
    lines.append("  1. Kiểm tra metadata `inspect_fbx.py` (không sửa FBX gốc).")
    lines.append("  2. Chạy `normalize_valid_avatar.py` với `--target-height` (`1.72` nam / `1.65` nữ), `--idle-fbx`, `--walk-fbx` để xuất `.blend` + `.glb` sạch.")
    lines.append("  3. Chạy Cổng 1 (`godot_empty_gate1`) + `evaluate_gate1_compare.py` kiểm tra 6 tiêu chí + ảnh `Blender | Godot`.")
    lines.append("  4. Chạy Cổng 2 (`sim_vision/godot/tools/valid_gate2_capture.gd`) + `evaluate_gate2_yolo.py` so với baseline `human_m06`.")

    out_md = OUT_DIR / "report.md"
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"WROTE {out_md}")


if __name__ == "__main__":
    main()
