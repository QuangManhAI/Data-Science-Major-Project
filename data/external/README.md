# Dữ liệu Ngoài & Sao lưu Cục bộ (`data/external/`)

- **Motivation/Background**: Các bản sao lưu cục bộ dung lượng lớn hoặc tài nguyên thu thập ngoài luồng (chẳng hạn gói lưu trữ các tệp legacy không theo dõi trước ngày 2026-11-30) không nên làm phình lịch sử Git hay lẫn vào tầng `audio/bronze/`.
- **Purpose**: Cung cấp vùng lưu trữ cục bộ an toàn bên ngoài quản lý phiên bản Git (trừ `.gitkeep` và `README.md`).
- **Overview Pipeline**: Đóng gói tài nguyên ngoài hoặc bản sao lưu cũ -> đặt tại `data/external/<tên_gói>/` -> truy xuất thủ công khi cần đối chiếu.
- **Detailed Plan**: §1 Quy ước lưu trữ; §2 Nội dung cục bộ hiện có.
- **References**: [../README.md](../README.md), [../audio/README.md](../audio/README.md), [.gitignore](../../.gitignore)
- **Created**: 2026-12-01T08:35:00+07:00
- **Last Updated**: 2026-12-01T08:40:00+07:00

---

[STATUS: ACTIVE]

## Mục lục

- [1. Quy ước lưu trữ](#1-quy-ước-lưu-trữ)
- [2. Nội dung cục bộ hiện có](#2-nội-dung-cục-bộ-hiện-có)

---

## 1. Quy ước lưu trữ

- Không đưa tệp nhị phân lớn trong `data/external/` lên Git.
- Chỉ `.gitkeep` và [README.md](README.md) được theo dõi trong [.gitignore](../../.gitignore) để đảm bảo thư mục luôn tồn tại sau khi clone mới.

---

## 2. Nội dung cục bộ hiện có

- `legacy_local_backup_20261130/`: Chứa gói nén `legacy_local_files_20261130.zip` (`1,833` mục gồm `1,832` tệp cũ chưa theo dõi và tệp hướng dẫn giải thích), được giữ hoàn toàn cục bộ trên máy phát triển và không theo dõi trên Git.
