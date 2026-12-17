# Raw Prompt — 0004_render-thuan-3d-digital-twin

- **Ngày giờ:** 2026-12-05 12:34:08 +07:00
- **Người thực hiện:** Huy (`notworle`)
- **Rule áp dụng:** [RULES.md](../../../feat/custom-npc/RULES.md)

## Raw Prompt (nguyên văn)

```text
> cái vscode của tui đang chạy remote ssh sếp tui bảo cần làm render model trong
  project data science này chạy render model ở tren hunggingaface https://huggingface.co/datasets/notworLe/thu-video-3d/tree/main nhưng không biết bắt đầu từ đâu
```

## Phạm vi chốt bổ sung trong phiên

- **Đối tượng duy nhất:** **Thuận** (`thuan`: `Thuận_1.mp4` + `Thuận_2.mp4`, khớp 100% byte với `notworLe/thu-video-3d/thuan`).
- **Đầu ra yêu cầu:** Full Digital Twin vào Godot (`npc_heads_scan/thuan.{json,png}` + `npc_bodies_scan/thuan.{json,png}`) + ảnh preview (`face_versions_preview/thuan_preview.png`) + video showcase 360° đi bộ (`face_versions_preview/thuan_3d_godot.mp4`, chuẩn giống `manh` / `tien`).
- **Máy thực thi:** `Nhus-Mac-mini` (`nhus-mac-mini.tailbb77c5.ts.net`, Apple M4, 16 GB RAM, macOS 26.5.2, tài khoản SSH/VNC `duchuy`).
