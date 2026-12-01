# Tầng Artifacts (`data/audio/artifacts/`) — Đánh giá, Triage & Cache TTS

- **Motivation/Background**: Trước khi tái cấu trúc (`D-080`), các tệp dự đoán benchmark (`asr_predictions_180*`), hàng đợi rà soát (`review_queue.csv`, `triage_audit_per_record.csv`) và bộ nhớ đệm TTS (`tts_cache/`) nằm rải rác ở nhiều tầng, dễ gây nhầm lẫn với dữ liệu nguồn hoặc làm rối thư mục `src/` và `data/`.
- **Purpose**: Tập trung các kết quả đầu ra phụ trợ (đánh giá mô hình, phân loại triage và cache âm thanh TTS sinh cục bộ) vào một phân vùng riêng, tách biệt khỏi nguồn dữ liệu huấn luyện.
- **Overview Pipeline**: Đầu ra từ các script đánh giá & triage ghi vào `evaluation/` hoặc `triage/`; cache phát âm TTS sinh động ghi vào `tts_cache/` (được `.gitignore` bỏ qua).
- **Detailed Plan**: §1 Thành phần lưu trữ; §2 Chính sách Git và sử dụng.
- **References**: [../README.md](../README.md), [../silver/README.md](../silver/README.md), [gemini_relabel_20/README.md](benchmarks/gemini_relabel_20/README.md), [AUDIO_DATA_STATE_SUMMARY.md](../../../docs/AUDIO_DATA_STATE_SUMMARY.md), [ASR_LABEL_HUMAN_FIX_WORKFLOW.md](../../../docs/ASR_LABEL_HUMAN_FIX_WORKFLOW.md), [.gitignore](../../../.gitignore)
- **Created**: 2026-12-01T08:35:00+07:00
- **Last Updated**: 2026-12-01T18:35:00+07:00

---

[STATUS: ACTIVE]

## Mục lục

- [1. Thành phần lưu trữ](#1-thành-phần-lưu-trữ)
- [2. Chính sách Git và sử dụng](#2-chính-sách-git-và-sử-dụng)

---

## 1. Thành phần lưu trữ

| Thư mục con | Số lượng tệp | Mô tả |
| :--- | :--- | :--- |
| [benchmarks/gemini_relabel_20/](benchmarks/gemini_relabel_20/README.md) | `20` WAV + HTML + `2` CSV | Bộ kiểm thử 20 mẫu độc lập kèm `label_20.html` và `subagent_input_20.csv` mù |
| [evaluation/](evaluation/) | `10` tệp (`metrics/`, `predictions/`, `error_analysis/`, [human_review_manifest.csv](evaluation/human_review_manifest.csv)) | Kết quả benchmark lịch sử trên `180` mẫu và phân tích lỗi WER/CER |
| [triage/](triage/) | `4` tệp ([pilot_review_batch_30.csv](triage/pilot_review_batch_30.csv), [review_queue.csv](triage/review_queue.csv), [triage_audit_per_record.csv](triage/triage_audit_per_record.csv), [gemini_relabel_benchmark_20.csv](triage/gemini_relabel_benchmark_20.csv)) | Hàng đợi ưu tiên kiểm định thủ công & bộ 20 mẫu thử nghiệm Gemini |
| [legacy_manifests/](legacy_manifests/) | `8` mục (các CSV manifest lịch sử cũ) | Các bảng điều phối phân mảnh trước `D-081` (`pending_review`, `pending_transcripts`, `unannotated`, `audio_inventory.csv`, v.v.) |
| [tts_cache/](tts_cache/) | `46` tệp `.wav` (chỉ cục bộ) | Bộ nhớ đệm âm thanh tổng hợp phục vụ kịch bản kiểm thử TTS |

---

## 2. Chính sách Git và sử dụng

- [evaluation/](evaluation/) và [triage/](triage/) được giữ lại làm bằng chứng thực nghiệm lịch sử (đã cập nhật đường dẫn sang chuẩn Medallion).
- [tts_cache/](tts_cache/) bị loại trừ trong [.gitignore](../../../.gitignore) (kể cả trên nhánh `feat/data`) để không đưa tệp cache phát sinh cục bộ lên Git.
- Không coi các tệp trong `artifacts/` là nhãn chuẩn cho huấn luyện; mọi nguồn huấn luyện phải lấy từ [../gold/README.md](../gold/README.md).
