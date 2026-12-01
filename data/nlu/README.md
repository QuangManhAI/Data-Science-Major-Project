# Dữ liệu NLU (`data/nlu/`)

- **Motivation/Background**: Module hiểu ngôn ngữ tự nhiên (NLU) phân loại ý định bệnh nhân sử dụng một tập hạt giống viết tay nhỏ và ổn định, trong khi các tập mở rộng tổng hợp có thể sinh lại tự động nên không cần đẩy lên Git.
- **Purpose**: Lưu giữ bộ hạt giống NLU gốc (`seed.csv`) và tài liệu thống kê đi kèm (`stats.md`).
- **Overview Pipeline**: Tập hạt giống thủ công [seed.csv](seed.csv) -> sinh dữ liệu mở rộng cục bộ (bị `.gitignore` bỏ qua) -> huấn luyện / kiểm thử NLU.
- **Detailed Plan**: §1 Tệp được theo dõi; §2 Quy tắc `.gitignore`.
- **References**: [../README.md](../README.md), [seed.csv](seed.csv), [stats.md](stats.md), [.gitignore](../../.gitignore)
- **Created**: 2026-12-01T08:35:00+07:00
- **Last Updated**: 2026-12-01T08:40:00+07:00

---

[STATUS: ACTIVE]

## Mục lục

- [1. Tệp được theo dõi](#1-tệp-được-theo-dõi)
- [2. Quy tắc `.gitignore`](#2-quy-tắc-gitignore)

---

## 1. Tệp được theo dõi

- [seed.csv](seed.csv): Tập câu mẫu NLU viết tay dùng làm hạt giống.
- [stats.md](stats.md): Bảng thống kê mô tả dữ liệu NLU.
- [README.md](README.md): Tài liệu định hướng thư mục này.

---

## 2. Quy tắc `.gitignore`

Mọi tệp phát sinh thêm bên trong `data/nlu/*` đều mặc định bị [.gitignore](../../.gitignore) bỏ qua; chỉ [seed.csv](seed.csv), [stats.md](stats.md) và [README.md](README.md) được phép theo dõi trên Git.
