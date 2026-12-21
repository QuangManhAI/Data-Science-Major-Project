# Báo cáo Kỹ thuật: Quy trình Fine-tune PhoBERT-base-v2 cho NLU Bệnh Viện

> [!NOTE]
> Báo cáo này tổng hợp toàn bộ mã nguồn huấn luyện, log thực tế (`train_phobert.log`, `train_report.md` của v1 & v2), thống kê dữ liệu (`data/nlu`), và kết quả kiểm thử đầu-cuối trên **1,440 mẫu âm thanh thực tế** khi ghép với **STT cũ** và **STT mới (`TDV/PhoASR-whisper-small-hospital-vi`)**.

## 1. Tóm tắt điều hành (Executive Summary)

- **Bài toán**: Phân loại **20 intent giao tiếp bệnh viện** (bao gồm 1 lớp khẩn cấp `cap_cuu` và 1 lớp ngoài miền `unknown`) cho robot dẫn đường.
- **Mô hình gốc**: `PhoBERT-base-v2` (`RobertaForSequenceClassification`, 12 tầng Transformer, 768 hidden, 12 attention heads, vocab 64,001, ~135M tham số), chạy hoàn toàn **offline** trên Apple Silicon (**MPS**).
- **Lịch sử fine-tune**: Đã thực hiện **2 lượt huấn luyện chính thức** cùng bộ siêu tham số chuẩn hóa:
  - **v1 (`2026-10-22`)**: 2,642 câu train / 360 câu val ➔ `val_loss = 0.0205`, `val_F1 = 1.0000`, `test_ref` (40 câu) = **92.5%**, `test_stt` (STT cũ) = **83.8%**.
  - **v2 (`2026-11-14`, hiện tại)**: 2,643 câu train / 360 câu val (cải thiện cân bằng dữ liệu `hoi_phong` ↔ `tien_ich`) ➔ `val_loss = 0.0207`, `val_F1 = 1.0000`, `test_ref` (95 câu) = **98.9%**, `test_stt` (STT cũ) = **88.6%**, và khi ghép **STT mới (`PhoASR-whisper-small-hospital-vi`)** vọt lên **97.4% Accuracy / 0.977 Macro-F1 / 97.2% Recall `cap_cuu`** (**vượt cả hệ thống luật G14**).

---

[STATUS: ARCHIVED]

## 2. Kiến trúc tổng thể: Dữ liệu ➔ Huấn luyện ➔ Suy luận

```mermaid
flowchart LR
    subgraph DATA["1. Dựng dữ liệu (build_dataset.py)"]
        A["seed.csv + hospital_map.json"] --> B["Ghép slot & Biến thể ngữ pháp\n(đại từ, tiền/hậu tố, đọc số)"]
        B --> C["Lọc rò rỉ dữ liệu\n(Levenshtein >= 0.9 -> loại 8 câu)"]
        C --> D["Chia phân tầng 85/15\n(20 lớp x 18 val = 360 val)"]
        D --> E["Augment 30% nhiễu STT\n(asr_noise.py: bỏ dấu, đồng âm, xóa/lặp)"]
        E --> F["Tách từ tiếng Việt\n(VnCoreNLP RDRSegmenter)"]
    end

    subgraph TRAIN["2. Fine-tune (train_phobert.py)"]
        F --> G["PhoBERT-base-v2\n+ Classifier Head 20 lớp"]
        G --> H["AdamW (lr=2e-5, wd=0.01)\nLinear Warmup 10% + GradClip 1.0"]
        H --> I["Chọn ckpt: max val_F1\n(bằng điểm -> min val_loss)"]
        I --> J["Quét ngưỡng 0.30..0.90\n-> conf_threshold = 0.60"]
    end

    subgraph RUNTIME["3. Suy luận Hybrid (nlu.py)"]
        K["Text từ STT"] --> L["normalize() + slot_lib.extract()"]
        L --> M{"Khớp luật khẩn cấp\nemergency_rule()?"}
        M -- "Có (0.2 ms)" --> N["Trả ngay: cap_cuu (conf=1.0)"]
        M -- "Không" --> O["VnCoreNLP segment()\n-> PhoBERT (10.6 ms)"]
        O --> P["Intent + Top-3 + Slots\n(max_prob < 0.6 -> clarify)"]
    end
```

---

## 3. Quy trình xây dựng & làm sạch dữ liệu (`data/nlu`)

Nguồn mã: [build_dataset.py](file:///Users/quangmanh/Project/Data-Science-Major-Project/sim_vision/python/nlu/build_dataset.py) · [asr_noise.py](file:///Users/quangmanh/Project/Data-Science-Major-Project/sim_vision/python/nlu/asr_noise.py) · [segment.py](file:///Users/quangmanh/Project/Data-Science-Major-Project/sim_vision/python/nlu/segment.py)

1. **Sinh câu có kiểm soát theo bản đồ bệnh viện**:
   - Từ `seed.csv`, điền các slot khoa/phòng/tiện ích lấy trực tiếp từ `hospital_map.json` (loại trừ *Cấp cứu* khỏi `hoi_khoa`/`dan_duong` để tránh xung đột nhãn `cap_cuu`).
   - Tạo biến thể hội thoại tự nhiên với 5 đại từ (*tôi, em, mình, bác, cháu*), tiền tố lịch sự (*dạ, bạn ơi, robot ơi, cho ... hỏi*), hậu tố (*ạ, nhé, nha, vậy, với*), và chuẩn hóa cách đọc số tiếng Việt (`vi_numbers.py`).
   - Bổ sung câu vô nghĩa (`nonsense`, 30 tổ hợp âm tiết) cho lớp `unknown`.
2. **Chống rò rỉ dữ liệu (Leakage Guard)**:
   - So sánh Levenshtein chuẩn hóa với toàn bộ `test_ref` và kịch bản thu âm; mọi câu train có độ tương đồng `>= 0.90` bị loại bỏ và lưu vết tại [leak_removed.csv](file:///Users/quangmanh/Project/Data-Science-Major-Project/data/nlu/leak_removed.csv) (**8 câu** bị loại).
3. **Chia tập & tăng cường nhiễu giả lập STT (chỉ trên tập Train)**:
   - Chia phân tầng **85% train / 15% val** (`per_intent = 120` ➔ đúng **18 câu val / lớp**, tổng **360 câu val**).
   - Chọn ngẫu nhiên **30% câu train** (`603 câu`, `seed=42`) qua `asr_noise.corrupt()` áp 1–2 phép nhiễu: bỏ dấu (`strip_accent`), thay từ gần âm (`homophone`, 22 cặp như *khoa→hoa, khám→khá, phòng→phong, thuốc→thuốt*), xóa từ ngắn (`drop_short`), lặp từ ngắn (`dup_short`).
4. **Tách từ tiếng Việt bắt buộc cho PhoBERT**:
   - Toàn bộ câu train/val/test đều qua `normalize()` rồi tách từ bằng **VnCoreNLP RDRSegmenter** (`khoa tim mạch` ➔ `khoa tim_mạch`), đảm bảo khớp 100% với cách pre-train của `PhoBERT-base-v2`.

![Cơ cấu tập Train PhoBERT theo 20 Intent và Nguồn dữ liệu](/Users/quangmanh/.gemini/antigravity-cli/brain/18b3ec73-ad08-4bf7-9205-5e5366c98c7f/chart_02_dataset_composition.png)

| Tập dữ liệu | Số câu | Phân bố nguồn / Mục đích |
| :-- | --: | :-- |
| `train.csv` | **2,643** | `variant`: 1,985 · `asr_noise`: 603 · `seed`: 31 · `nonsense`: 17 · `template`: 7 |
| `val.csv` | **360** | Cân bằng tuyệt đối **18 câu × 20 intent** (không thêm nhiễu STT) |
| `test_ref.csv` | **95** | Văn bản sạch chuẩn chính tả (bản v1 dùng 40 câu, bản v2 mở rộng lên 95 câu) |
| `test_stt.csv` | **1,440** | 40 clip `ref_verified` × 36 điều kiện âm thanh (4 khoảng cách × 2 loại ồn × 4 SNR + sạch) |

---

## 4. Kiến trúc mô hình & Siêu tham số huấn luyện

Nguồn mã: [train_phobert.py](file:///Users/quangmanh/Project/Data-Science-Major-Project/sim_vision/python/nlu/train_phobert.py) · [config.json](file:///Users/quangmanh/Project/Data-Science-Major-Project/models_finetuned/phobert-intent/config.json) · [train_phobert.log](file:///Users/quangmanh/Project/Data-Science-Major-Project/sim_vision/logs/train_phobert.log)

Khi nạp `models/PhoBert-base-v2` vào `RobertaForSequenceClassification(num_labels=20)`:
- **Loại bỏ** 5 tensor `lm_head.*` của tác vụ Masked LM.
- **Khởi tạo mới** 4 tensor classification head (`classifier.dense.{weight,bias}`, `classifier.out_proj.{weight,bias}`), giữ nguyên **197 tensor backbone** và fine-tune toàn bộ (full fine-tuning).

| Tham số | Giá trị | Lý do thiết kế |
| :-- | :-- | :-- |
| **Optimizer** | `AdamW` (decoupled WD) | Không áp `weight_decay` lên `bias` và `LayerNorm.weight` |
| **Learning rate** | `2e-5` | Chuẩn ổn định cho RoBERTa/PhoBERT full fine-tuning |
| **LR Schedule** | Linear warmup `10%` (166 steps) ➔ decay về `0` | Tổng 1,660 steps (166 steps/epoch × 10 epochs) |
| **Batch size / Max len** | `16` / `64` tokens | Câu hội thoại ngắn (< 30 từ), tiết kiệm VRAM MPS |
| **Weight decay / Grad clip** | `0.01` / `1.0` | Chống bùng nổ gradient & overfitting nhẹ |
| **Precision / Device** | `FP32` trên **Apple M4 MPS** | Tránh lỗi số học FP16 trên MPS (~87 giây/epoch, tổng ~14.5 phút) |
| **Early Stopping & Selection** | `patience = 3`, ưu tiên `max val_F1` ➔ `min val_loss` | Cực kỳ quan trọng: vì `val_F1` bão hòa `1.0000` từ epoch 2, tie-breaker theo `val_loss` giúp mô hình tiếp tục hiệu chỉnh độ tự tin đến epoch 10 |
| **Threshold Tuning** | Quét `0.30 → 0.90` (bước `0.05`), chọn **`0.60`** | Dưới ngưỡng ➔ yêu cầu `clarify` (trừ `cap_cuu` luôn đi qua luật khẩn cấp trước) |
| **Kiểm chứng Reload** | Nạp lại từ đĩa trên toàn bộ val | Khớp dự đoán **100.0%**, sai lệch xác suất tối đa **`0.00e+00`** |

---

## 5. Nhật ký Loss & Hội tụ theo Epoch (v1 vs v2)

Nguồn log: [v1 train_report.md](file:///Users/quangmanh/Project/Data-Science-Major-Project/models_finetuned/phobert-intent_v1_20261022/train_report.md) · [v2 train_report.md](file:///Users/quangmanh/Project/Data-Science-Major-Project/models_finetuned/phobert-intent/train_report.md)

![Biểu đồ Loss, Val Macro-F1 và Learning Rate Schedule](/Users/quangmanh/.gemini/antigravity-cli/brain/18b3ec73-ad08-4bf7-9205-5e5366c98c7f/chart_01_training_curves.png)

| Epoch | v1 Train Loss | v1 Val Loss | v1 Val F1 | v2 Train Loss | v2 Val Loss | v2 Val F1 | Thời gian |
| --: | --: | --: | --: | --: | --: | --: | --: |
| 1 | 2.7394 | 1.9032 | 0.9392 | 2.7842 | 2.0205 | 0.9189 | 87 s |
| 2 | 1.2283 | 0.5022 | **1.0000** | 1.3177 | 0.5633 | **1.0000** | 87 s |
| 3 | 0.3604 | 0.1444 | 1.0000 | 0.3933 | 0.1538 | 1.0000 | 86 s |
| 4 | 0.1363 | 0.0699 | 1.0000 | 0.1435 | 0.0731 | 1.0000 | 88 s |
| 5 | 0.0797 | 0.0448 | 1.0000 | 0.0800 | 0.0460 | 1.0000 | 88 s |
| 6 | 0.0542 | 0.0331 | 1.0000 | 0.0553 | 0.0337 | 1.0000 | 88 s |
| 7 | 0.0419 | 0.0267 | 1.0000 | 0.0429 | 0.0271 | 1.0000 | 88 s |
| 8 | 0.0354 | 0.0231 | 1.0000 | 0.0360 | 0.0233 | 1.0000 | 86 s |
| 9 | 0.0316 | 0.0211 | 1.0000 | 0.0323 | 0.0213 | 1.0000 | 87 s |
| **10 (Best)** | **0.0298** | **0.0205** | **1.0000** | **0.0301** | **0.0207** | **1.0000** | 87 s |

> [!TIP]
> **Nhận xét động học hội tụ**:
> - Đường cong `train_loss` và `val_loss` giảm song song, **không có hiện tượng phân kỳ (divergence)** — thậm chí `val_loss` (0.0207) thấp hơn `train_loss` (0.0301) do tập train chứa 30% câu nhiễu `asr_noise` và áp dropout 0.1.
> - Tuy nhiên, `val_F1 = 1.0000` ngay từ epoch 2 cho thấy tập `val` (sinh cùng họ biến thể với `train`) khá "dễ" — vì vậy đánh giá thực chất phải dựa trên tập **`test_ref` độc lập** và **`test_stt` có nhiễu âm thanh**.

---

## 6. Đánh giá đầu-cuối: v1 ➔ v2 và STT cũ ➔ STT mới

Nguồn dữ liệu kiểm thử: [nlu_compare.md](file:///Users/quangmanh/Project/Data-Science-Major-Project/sim_vision/reports/nlu_compare.md) · [report.md](file:///Users/quangmanh/.gemini/antigravity-cli/brain/18b3ec73-ad08-4bf7-9205-5e5366c98c7f/scratch/stt_bert_eval/report.md) · [compare_full.csv](file:///Users/quangmanh/.gemini/antigravity-cli/brain/18b3ec73-ad08-4bf7-9205-5e5366c98c7f/scratch/stt_bert_eval/compare_full.csv)

![Tiến hóa hiệu năng và Macro-F1 theo SNR](/Users/quangmanh/.gemini/antigravity-cli/brain/18b3ec73-ad08-4bf7-9205-5e5366c98c7f/chart_03_pipeline_evolution_snr.png)

### 6.1. Bảng tổng hợp toàn hệ thống (`test_stt`, n = 1,440)

| Pipeline | STT WER | STT CER | NLU Accuracy | NLU Macro-F1 [95% CI] | Recall `cap_cuu` | Clarify |
| :-- | --: | --: | --: | :-- | --: | --: |
| PhoBERT **v1** + STT cũ *(22/10)* | 16.3% | 12.0% | 83.8% | 0.880 [0.864, 0.894] | 77.8% | 4.5% |
| PhoBERT **v2** + STT cũ *(14/11)* | 16.3% | 12.0% | 88.6% | 0.906 [0.890, 0.921] | 79.2% | 2.5% |
| Luật G14 + STT mới *(PhoASR-FT)* | 7.1% | 6.0% | 96.8% | 0.972 [0.962, 0.980] | 97.2% | 0.8% |
| **PhoBERT v2 + STT mới *(PhoASR-FT)*** | **7.1%** | **6.0%** | **97.4%** | **0.977 [0.968, 0.985]** | **97.2%** | **0.2%** |

- **Trên `test_ref` sạch (95 câu)**: PhoBERT v2 đạt **98.9% Accuracy / 0.994 Macro-F1** (tăng mạnh từ 92.5% của v1 nhờ sửa lệch dữ liệu cặp `hoi_phong` ↔ `tien_ich`).
- **Kiểm định McNemar (STT cũ+v2 vs STT mới+v2)**: STT mới cứu đúng **135 câu** (chỉ hỏng lại 8 câu), **`p = 5.85e-26`**.
- **Theo SNR**: Ở mức sạch, 30 dB và 20 dB, **STT mới + PhoBERT v2 đạt tuyệt đối 100.0% Accuracy / 1.000 Macro-F1 / 100.0% Recall `cap_cuu`**. Ở nhiễu rất nặng **5 dB**, Macro-F1 nhảy vọt từ **0.741 ➔ 0.917** (**+17.6 điểm %**).

### 6.2. F1 từng lớp Intent (STT cũ+v2 vs STT mới+v2)

![F1 từng lớp Intent](/Users/quangmanh/.gemini/antigravity-cli/brain/18b3ec73-ad08-4bf7-9205-5e5366c98c7f/chart_04_per_class_f1.png)

Tất cả **17/17 intent có trong `test_stt` đều tăng F1**, trong đó 100% intent đạt **F1 >= 0.959** trên STT mới + PhoBERT v2. Những lớp hưởng lợi lớn nhất gồm:
- `ho_tro_di_chuyen`: `0.827 → 0.971` (**+0.145**)
- `thanh_toan`: `0.838 → 0.977` (**+0.139**)
- `cap_cuu`: `0.844 → 0.979` (**+0.135**)
- `hoi_khoa`: `0.855 → 0.964` (**+0.109**)
- `tien_ich`: `0.872 → 0.977` (**+0.105**)

---

## 7. Kết luận & Khuyến nghị tiếp theo

> [!IMPORTANT]
> **Không cần fine-tune lại PhoBERT ngay lúc này cho 20 intent hiện tại.** Bản PhoBERT v2 (`models_finetuned/phobert-intent`) đã hội tụ rất sạch (98.9% trên text chuẩn, 97.4% đầu-cuối với STT mới — vượt cả hệ thống luật).

Chỉ nên mở đợt fine-tune **PhoBERT v3** khi bạn bổ sung một trong các yếu tố sau:
1. **Thu thêm dữ liệu người nói thật (đa giọng nam/nữ/lớn tuổi)** và câu nói tự nhiên ngoài kịch bản (kèm câu test cho 3 lớp còn thiếu `dieu_chinh_am_luong`, `nhac_lai`, `unknown`).
2. **Tạo tập `val` khó hơn (out-of-template / real-utterance val)** thay vì sinh cùng template với `train`, để tránh hiện tượng `val_F1` bão hòa `1.0000` quá sớm và chọn ngưỡng `conf_threshold` thực tế hơn.
3. **Bổ sung cặp lỗi STT thực tế của `PhoASR-whisper-small-hospital-vi`** vào `asr_noise.py` (ví dụ: *cấp cứu → căn cứ*, *đường nào → đường nặng*) nếu muốn kéo thêm ở ngưỡng cực ồn `5 dB / 3 m`.
