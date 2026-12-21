# 03_DATA_CLEANING_PLAN.md — Kế hoạch Làm sạch Dữ liệu Âm thanh Toàn diện 7 Tầng (Giai đoạn III CRISP-DM)

- **Motivation/Background**: Kiểm toán Giai đoạn II ([02_DATA_UNDERSTANDING.md](02_DATA_UNDERSTANDING.md)) trên toàn bộ `1.553` bản ghi thô nhánh `feat/data` chứng minh bài toán chất lượng dữ liệu nghiêm trọng hơn rất nhiều so với việc chỉ lệch nhãn–âm thanh: `99,6%` file `.wav` mang container WebM/Opus hoặc AAC giả danh, `70` file `.aac` có gói tin ADTS cuối bị cắt cụt, âm lượng biến thiên `43,56 dB` (`Skew = -0,946`), `17,5%` file bị cắt sát cuối `< 0,1 s` (`LH_F30_04` `81,4%`, `LH_F50` `70,0%`), `14,3%` suy hao dải tần `< 7 kHz` (`Skew = -2,365`), nghi vấn trùng người nói `PU_F20_A/B`, sai tuổi metadata `F50`, lỗi Unicode NFD trên Windows NTFS và hàng trăm nhãn trống/sai. Nếu chỉ sửa text mà bỏ qua làm sạch tầng tín hiệu, container, metadata và phân chia tập dữ liệu, mô hình ASR fine-tuned sẽ tiếp tục ảo giác hoặc rò rỉ dữ liệu.
- **Purpose**: Thiết lập bản đặc tả kỹ thuật khép kín cho quy trình làm sạch dữ liệu 7 tầng (`C1`–`C7`), biến kho thu thập thô `1.553` file thành tập dữ liệu sạch, chuẩn hóa, chống rò rỉ và sẵn sàng cho notebook thực thi Giai đoạn III (`03_data_preparation_pipeline.ipynb`) cũng như huấn luyện `PhoASR-whisper-small`.
- **Overview Pipeline**: Xuất phát từ bảng kiểm toán [collection_phase_audit_1553.csv](cache/collection_phase_audit_1553.csv) và [collection_phase_summary_stats.json](cache/collection_phase_summary_stats.json), áp dụng tuần tự 7 tầng xử lý: Cô lập pháp lý & khử trùng lặp PCM-MD5 (`C1`) ➔ Giải mã PyAV chịu lỗi gói tin & chuẩn hóa `16 kHz / Mono / PCM-16` (`C2`) ➔ Cắt khoảng lặng đệm & xử lý cắt cụt 3 cấp độ (`C3`) ➔ Cân bằng âm lượng có trần bù nhiễu, khử bão hòa & dither nền AGC (`C4`) ➔ Hợp nhất danh tính người nói & sửa metadata tuổi/vùng (`C5`) ➔ Vá nhãn xác định, chuẩn hóa chữ viết kép & duyệt HTML có chọn lọc (`C6`) ➔ Chia tập phân tầng chống lệch & cổng kiểm định 10 chốt (`C7`).
- **Detailed Plan**: §1 Tổng quan 7 Tầng Khuyết tật & Phễu Làm sạch; §2 Tầng C1 — Pháp lý, Trung lập Hóa & Khử Trùng lặp; §3 Tầng C2 — Chuẩn hóa Container, Cứu hộ ADTS & Resampling; §4 Tầng C3 — Xử lý Biên Thời gian (Collar VAD & Cắt cụt); §5 Tầng C4 — Chuẩn hóa Biên độ, Clipping, AGC & Nhiễu Phổ; §6 Tầng C5 — Làm sạch Metadata & Hợp nhất Danh tính Người nói; §7 Tầng C6 — Sửa Nhãn Xác định, Chính tả Kép & Duyệt HTML; §8 Tầng C7 — Chia Tập Chống Lệch, Trọng số & Cổng Kiểm định 10 Chốt.
- **References**: [MD_CONVENTION.md](../../../agents/rules/MD_CONVENTION.md), [00_CRISP_DM_PLAN_AND_FALLBACK.md](00_CRISP_DM_PLAN_AND_FALLBACK.md), [01_BUSINESS_UNDERSTANDING.md](01_BUSINESS_UNDERSTANDING.md), [02_DATA_UNDERSTANDING.md](02_DATA_UNDERSTANDING.md), [02_data_understanding_eda.ipynb](02_data_understanding_eda.ipynb), [collection_phase_audit_1553.csv](cache/collection_phase_audit_1553.csv), [AUDIO_DATA_STATE_SUMMARY.md](../../../docs/AUDIO_DATA_STATE_SUMMARY.md), [ASR_LABEL_HUMAN_FIX_WORKFLOW.md](../../../docs/ASR_LABEL_HUMAN_FIX_WORKFLOW.md), [validate_dataset.py](../../../src/data/stt/validate_dataset.py), [data/audio/README.md](../../../data/audio/README.md), [PLAN_ASR_LABEL_AUDIT_AND_FINETUNE.md](../../experiments/PLAN_ASR_LABEL_AUDIT_AND_FINETUNE.md).
- **Created**: 2026-12-01T08:08:00+07:00
- **Last Updated**: 2026-12-21T09:30:00+07:00

---

[STATUS: COMPLETED]

## Mục lục

- [1. Tổng quan: Tại sao Chỉ "Soát Lỗi Nhãn" Là Không Đủ?](#1-tổng-quan-tại-sao-chỉ-soát-lỗi-nhãn-là-không-đủ)
- [2. Tầng C1 — Vệ sinh Kho Dữ liệu, Pháp lý & Khử Trùng lặp Tuyệt đối](#2-tầng-c1--vệ-sinh-kho-dữ-liệu-pháp-lý--khử-trùng-lặp-tuyệt-đối)
- [3. Tầng C2 — Chuẩn hóa Định dạng Vật lý, Cứu hộ ADTS & Resampling](#3-tầng-c2--chuẩn-hóa-định-dạng-vật-lý-cứu-hộ-adts--resampling)
- [4. Tầng C3 — Xử lý Biên Thời gian: Collar VAD & Giao thức Cắt cụt 3 Cấp độ](#4-tầng-c3--xử-lý-biên-thời-gian-collar-vad--giao-thức-cắt-cụt-3-cấp-độ)
- [5. Tầng C4 — Chuẩn hóa Biên độ Có Trần, Chống Clipping & Điều kiện hóa Nhiễu/Phổ](#5-tầng-c4--chuẩn-hóa-biên-độ-có-trần-chống-clipping--điều-kiện-hóa-nhiễuphổ)
- [6. Tầng C5 — Làm sạch Metadata & Hợp nhất Danh tính Người nói](#6-tầng-c5--làm-sạch-metadata--hợp-nhất-danh-tính-người-nói)
- [7. Tầng C6 — Sửa Nhãn Xác định, Chính tả Kép & Duyệt HTML Có Mục tiêu](#7-tầng-c6--sửa-nhãn-xác-định-chính-tả-kép--duyệt-html-có-mục-tiêu)
- [8. Tầng C7 — Chia Tập Phân tầng Chống Lệch, Trọng số & Cổng Kiểm định 10 Chốt](#8-tầng-c7--chia-tập-phân-tầng-chống-lệch-trọng-số--cổng-kiểm-định-10-chốt)

---

## 1. Tổng quan: Tại sao Chỉ "Soát Lỗi Nhãn" Là Không Đủ?

Kết quả phân tích trên [02_DATA_UNDERSTANDING.md](02_DATA_UNDERSTANDING.md) cho thấy dữ liệu thu thập thô gặp khuyết tật ở mọi lớp từ định dạng nhị phân tới nhân khẩu học:

| Tầng Khuyết tật | Bằng chứng Định lượng từ Phase II | Hậu quả Nếu Bỏ qua Khi Fine-tune | Giải pháp Làm sạch Tương ứng |
| :--- | :--- | :--- | :--- |
| **C1. Pháp lý, Clone, Trùng lặp & Path OS** | `70` file rút quyền `F30_05`; `7` file `Giọng clone`; `10` bản sao `Nu_C == B_C_r`; `25` đường dẫn Unicode NFD `Male 30` hỏng trên Windows. | Vi phạm quyền dữ liệu, rò rỉ train/test do trùng MD5, hỏng dataloader trên Windows/Linux. | **Tầng C1:** Cách ly `excluded`, dedup bằng PCM-MD5, chuẩn hóa **NFC toàn cục**. |
| **C2. Container giả danh & Gói tin hỏng** | `1.160/1.165` file `.wav` thực là Opus/AAC (`99,6%`); `1.382` file `48 kHz`; `70/70` file `HT_M20` lỗi 1 gói ADTS cuối; `179` file chưa convert. | Crash `soundfile`/`scipy`, sai tần số Nyquist đầu vào encoder Whisper. | **Tầng C2:** Giải mã PyAV chịu lỗi cấp packet ➔ WAV PCM-16 `16 kHz` Mono. |
| **C3. Khoảng lặng thừa & Cắt cụt biên** | Im lặng chiếm `36,2%` thời lượng; **`266` ca cắt đầu + `257` ca cắt cuối `<0,1 s`** (`LH_F30_04` `81,4%`, `LH_F50` `70,0%`); `29` ngoại lai tốc độ. | Bộ giải mã Whisper bị dạy **ảo giác bịa chữ** ở đầu/cuối câu; lãng phí khung đệm 30 s. | **Tầng C3:** Cắt im lặng chừa đệm **Collar VAD `0,20–0,25 s`** + **Giao thức cắt cụt 3 cấp**. |
| **C4. Lệch Âm lượng, Clipping, AGC & Phổ** | RMS chênh `43,56 dB` (`Skew = -0,95`); `8` file `LH_B1` clip `>0,1%`; `139` ca ồn `<30 dB`; `LH_A2` AGC `>90 dB`; `210` ca mất dải cao `<7 kHz`. | Khuếch đại `+29 dB` làm nổ tạp âm nền (`LH_B`); AGC `0` tuyệt đối làm model ảo giác khi gặp nền bệnh viện thật. | **Tầng C4:** Chuẩn hóa `-23 dBFS` **khóa trần gain `+20 dB`** cho ca ồn, dither nền `-65 dBFS` cho AGC, tăng cường nhiễu & low-pass online. |
| **C5. Danh tính & Metadata Sai lệch** | `PU_F20_A` vs `B` trùng cao độ `F0` (`210–213 Hz`); `LH_F50` ở folder `U50` nhưng `realAge = 62`; `LH_A4` chỉ có `1` file. | Hai file của cùng 1 người rơi vào cả Train và Test (rò rỉ giọng); thống kê tuổi sai. | **Tầng C5:** Hợp nhất `SPK_PU_F20`, kiểm định cosine embedding, dùng `realAge` làm chuẩn. |
| **C6. Nhãn trống/sai & Lệch `_n` / Số** | `30` `KID` sai `A->K`; `326` `T*` trống (gồm `25` `Mơ Nướng`); `20` `B3` trống; `B8_B_09_r` đọc `B_08`; `445` ca `word_sim < 0,85`; `76` câu chứa chữ số. | Phạt sai loss cross-entropy trên `~50%` ca `_n` và chữ số; kéo sụt độ chính xác NLU. | **Tầng C6:** Vá `376` nhãn xác định + **Chính tả kép (đọc tiếng Việt vs. chuẩn số NLU)** + **Duyệt HTML v2** cho `445` ca lệch. |
| **C7. Mất cân bằng Phân tầng & Chia tập** | Nữ 20s chiếm `44,8%`; giọng Bắc chỉ có `3` người (`7,32` phút); `19` intent lệch `>10×`; v1 bỏ hết giọng Bắc khỏi Train. | Mô hình yếu nặng với người già (`50+/62`), trẻ em, nam 30, giọng Bắc & intent khẩn cấp. | **Tầng C7:** Chia tập bảo toàn thiểu số ở **cả Train & Val/Test**, tách prompt giữ riêng, gán trọng số lấy mẫu cân bằng. |

```mermaid
flowchart TD
    R["Kho Thô feat/data: 1.553 file (26 thư mục)"] --> C1["Tầng C1: Cô lập Pháp lý/Clone (77) + Khử trùng PCM-MD5 (10) + NFC Path<br/>Còn 1.466 file hợp lệ"]
    C1 --> C2["Tầng C2: Giải mã PyAV Chịu lỗi Packet (cứu 70 ADTS) + Convert 179 file mới<br/>Chuẩn hóa 100% RIFF WAV PCM-16, 16 kHz, Mono"]
    C2 --> C3["Tầng C3: Cắt im lặng thừa giữ Collar 0.25s + Phân 3 cấp 523 ca Cắt sát biên (<0.1s)"]
    C3 --> C4["Tầng C4: RMS -23 dBFS (khóa trần Gain <= +20dB khi SNR<35dB, Peak <= -1dBFS)<br/>Dither -65 dBFS cho cụm AGC + Lọc rác không lời"]
    C4 --> C5["Tầng C5: Hợp nhất Danh tính PU_F20_A/B + Sửa Tuổi realAge=62 (F50) + Check LH_A/A2"]
    C5 --> C6["Tầng C6: Vá 376 Nhãn Xác định + Shift B8_09r + Chính tả kép Số học<br/>Rà soát HTML cho 445 ca word_sim<0.85 & 100% Val/Test"]
    C6 --> C7["Tầng C7: Chia tập Speaker-Disjoint + Prompt-Heldout + Trọng số Cân bằng<br/>Cổng Kiểm định Tự động 10 Chốt (0 Errors)"]
```

---

## 2. Tầng C1 — Vệ sinh Kho Dữ liệu, Pháp lý & Khử Trùng lặp Tuyệt đối

1. **Cách ly Tuyệt đối 3 Nhóm Không Hợp lệ (đã tách vật lý theo `D-080` khỏi [bronze/real_voice/](../../../data/audio/bronze/real_voice/)):**
   - `Lê Hà/Nữ 30/F30_05` (`70` file): Lý do `withdrawn_subject` — đã cách ly toàn bộ bản thô + `metadata.json` + `.zip` sang [quarantine/withdrawn/F30_05/](../../../data/audio/quarantine/withdrawn/F30_05/), cấm tuyệt đối copy sang `silver/` hoặc `gold/`.
   - `Phương Uyên/Giọng clone` (`7` file): Lý do `synthetic_clone` — đã tách sang [bronze/synthetic_voice/giong_clone/](../../../data/audio/bronze/synthetic_voice/giong_clone/) và `silver/wav/synthetic_voice/giong_clone/` (chỉ cho phép tăng cường `Train` nếu cần, cấm vào `Val`/`Test`).
   - `Hoàng Tuấn/Nữ 20 tuổi/Nu_C01..10` (`10` file): Lý do `duplicate_alias` — kiểm chứng bằng **MD5 trên luồng PCM-16 `16 kHz` sau giải mã** trùng từng byte với `Phương Uyên/Nữ 20 tuổi/B_C01..10_r`; đã tách sang [quarantine/duplicates/](../../../data/audio/quarantine/duplicates/raw/Ho%C3%A0ng%20Tu%E1%BA%A5n/N%E1%BB%AF%2020%20tu%E1%BB%95i/) và ghi nhận trong [excluded/metadata.csv](../../../data/audio/quarantine/excluded/metadata.csv).
2. **Xử lý Phiên Thu Dở (`LH_A4` — `1/80` file):** Vì chỉ có duy nhất `A_A_01_r.wav` (`~3,7 s`), chỉ đưa vào `Train` (không bao giờ đưa vào `Val`/`Test` vì không đủ đại diện thống kê cho một người nói) hoặc gộp nhãn cẩn trọng sau khi kiểm tra danh tính giọng.
3. **Chuẩn hóa Đường dẫn Unicode NFC Toàn Hệ thống *(ĐÃ HOÀN TẤT ở `D-080`)*:** Đã áp dụng `unicodedata.normalize("NFC", path_str)` cho **toàn bộ cột đường dẫn (`audio_path`, `raw_path`, `rel_path`)** trên mọi manifest `.csv`/`.json`, xóa bỏ dứt điểm `25` lỗi `missing audio_path` trên `Male 30/Mơ Nướng*.wav` khi chạy [validate_dataset.py](../../../src/data/stt/validate_dataset.py) trên Windows NTFS (`0 errors`, `1,297` đường dẫn hợp lệ). Tiếp tục duy trì bất biến NFC khi ghi bất kỳ manifest mới nào trong Phase III.

---

## 3. Tầng C2 — Chuẩn hóa Định dạng Vật lý, Cứu hộ ADTS & Resampling

1. **Loại bỏ Phụ thuộc CLI `ffmpeg` & Chuẩn hóa Chuỗi Byte:** Dùng **PyAV (`av.open` + `AudioResampler(format="s16", layout="mono", rate=16000)`)** cho toàn bộ `1.466` file (trong đó tạo mới `179` file WAV cho `B7`, `B8`, `M50`, `F50`, đồng thời giữ quyền kiểm chứng tái tạo sạch cho `1.287` file cũ).
2. **Giải mã Chịu lỗi Cấp Gói tin (`Packet-level Fault Tolerance`):**
   - Giữ vòng lặp `for packet in container.demux(stream): try ... except Exception: corrupted_packets += 1` để cứu nguyên vẹn `70/70` file `.aac` trong `Hoàng Tuấn/Nam 20 tuổi/` (mỗi file có 1 gói tin cuối bị cắt cụt).
   - **Ngưỡng loại bỏ cứng (`Hard-Drop Gate`):** Loại bỏ ngay bất kỳ bản ghi nào có `decode_error == True`, `corrupted_packets > 2`, hoặc thời lượng thực tế sau giải mã `< 0,50 s` hay `> 30,0 s` (vượt khung encoder Whisper).
3. **Xóa Metadata Container & Chuẩn RIFF:** Ghi đầu ra không kèm metadata ID3/RIFF ẩn (`-map_metadata -1` tương đương ghi trực tiếp mảng `int16` chuẩn via `soundfile` `subtype="PCM_16"`).

---

## 4. Tầng C3 — Xử lý Biên Thời gian: Collar VAD & Giao thức Cắt cụt 3 Cấp độ

Dữ liệu hiện có **36,2% thời lượng là khoảng lặng** (trung bình `0,84 s` đầu + `0,71 s` cuối, tối đa `4,22 s`), nhưng lại có **`266` ca (`18,1%`) cắt sát đầu** và **`257` ca (`17,5%`) cắt sát cuối `< 0,10 s`**.

1. **Cắt Khoảng lặng Thừa Có Đệm Bảo vệ (`Collar VAD Trimming`):**
   - Với các bản ghi có `lead_silence_s > 0,40 s` hoặc `trail_silence_s > 0,40 s`, cắt bớt phần im lặng ngoài ngưỡng speech mask nhưng **luôn giữ lại lớp đệm bảo vệ `0,20–0,25 s` ở cả hai đầu** (`collar = 0,22 s`).
   - *Lý do:* Giữ đúng phản ứng tự nhiên của bộ phát hiện tiếng nói (VAD) khi chạy robot thực tế, giảm ~25% thời lượng đệm rác mà không làm mất phụ âm bật (*p, t, k, c*) hay thanh ngã/hỏi cuối âm tiết.
2. **Giao thức Cứu hộ vs. Loại bỏ `523` ca Cắt sát Biên (`< 0,10 s`, đặc biệt `LH_F30_04` `81,4%`, `LH_F50` `70,0%`, `PU_F20_A` `67,5%`, `LH_B3` `87,5%` cắt đầu):**

| Cấp độ Biên | Điều kiện Phát hiện Tự động / Duyệt | Hành động Tiền xử lý Âm thanh | Quy tắc Nhãn & Chia Tập |
| :--- | :--- | :--- | :--- |
| **Cấp 1 — Đủ Âm vị** | `lead/trail < 0,10 s` **nhưng** mô hình ASR + người nghe xác nhận **không mất âm tiết** đầu/cuối. | Đệm **`0,20 s` nhiễu nền đồng nhất** của chính clip (lấy từ khung `p10` năng lượng thấp nhất, **không chèn số 0 tuyệt đối**) để tránh méo phổ STFT tại biên `t=0` / `t=T`. | Giữ nguyên nhãn; dùng bình thường ở `Train` / `Val` / `Test`. |
| **Cấp 2 — Mất 1–2 Từ Biên** | Mất rõ 1 từ đầu hoặc âm tiết cuối (vd: `LH_A3__C01_r` mất *"Cho tôi"*), phần còn lại nghe rõ `>= 3` từ. | Đệm `0,20 s` nhiễu nền tại mép bị cắt + đánh cờ `boundary_clipped_partial=True`. | **Bắt buộc sửa nhãn thành đúng phần chữ thật nghe thấy** trong HTML review; **chỉ dùng cho `Train`, cấm đưa vào `Val`/`Test`**. |
| **Cấp 3 — Cắt Nát / Hụt Giữa Âm** | Mất âm giữa từ hoặc bản ghi `< 0,60 s`, không nghe ra nghĩa hoàn chỉnh. | Không cứu — giữ bản thô để đối chiếu audit. | Đưa vào `excluded/metadata.csv` (`severe_boundary_truncation`). |

3. **Kiểm toán `29` Ngoại lai Tốc độ Nói:** Toàn bộ `12` file `> 6,5` âm tiết/s (nghi thiếu chữ/cắt mạnh) và `17` file `< 1,3` âm tiết/s (nghi ngập ngừng dài/nói thêm ngoài kịch bản) bị đưa bắt buộc vào hàng đợi duyệt HTML.

---

## 5. Tầng C4 — Chuẩn hóa Biên độ Có Trần, Chống Clipping & Điều kiện hóa Nhiễu/Phổ

1. **Chuẩn hóa Âm lượng Kép Có Trần Bảo vệ (`Gain-Capped -23 dBFS Normalization`):**
   - Áp dụng công thức cải tiến thay cho công thức thô ở `v1`:
     $$\text{gain}_{\text{dB}} = \min\left(-23.0 - \text{RMS}_{\text{speech}},\; -1.0 - \text{Peak}_{\text{dBFS}},\; G_{\max}(\text{SNR})\right)$$
   - Trong đó $G_{\max}(\text{SNR}) = +20.0\text{ dB}$ nếu $\text{SNR} < 35\text{ dB}$ (và $+30.0\text{ dB}$ nếu $\text{SNR} \ge 35\text{ dB}$).
   - *Mục tiêu:* Thu hẹp độ lệch phổ biến từ dải rộng **`43,56 dB`** (`-51,86` tới `-8,30 dBFS`, `Skew = -0,946`) về cụm hẹp quanh `-23 dBFS` mà **không khuếch đại quá mức tạp âm nền** của các file nhỏ tiếng như `LH_B` (`-46,09 dBFS`) khi SNR chỉ ở mức trung bình.
2. **Xử lý Bão hòa Tín hiệu (`Clipping`, `8` file `LH_B1` có `clip_ratio > 0,1%`):**
   - Hạ đỉnh về `-1,0 dBFS` để chống tràn số học, kiểm tra nghe thử `8` file `LH_B1` (vì tỉ lệ `0,1%–0,5%` vẫn nghe hiểu được nên cho phép vào `Train` nhưng **loại khỏi `Val`/`Test`**; mọi ca `> 1,0%` mẫu bão hòa đều loại bỏ).
3. **Điều kiện hóa Khoảng lặng AGC (`LH_A2` — `80` file `SNR > 90 dB`):**
   - Các thiết bị bật chống ồn AGC kéo các khoảng lặng về `0` tuyệt đối (`-120 dBFS`), tạo bước nhảy năng lượng phi thực tế khi so với micro robot hành lang.
   - **Giải pháp:** Nếu `noise_floor_p10 < -85 dBFS`, chèn nhiễu hồng/nền nhẹ mức **`-65 dBFS`** (tương đương nhiễu nhiệt micro thật, không ảnh hưởng độ rõ tiếng nói) nhằm triệt tiêu hiện tượng Whisper tự sinh chữ trên vùng im lặng tuyệt đối.
4. **Chính sách Cấm Lọc Nhiễu Phá Hủy & Bù Dải Tần (`139` ca `< 30 dB` + `210` ca `< 7 kHz`):**
   - **KHÔNG chạy thuật toán khử nhiễu offline (spectral gating / Wiener)** lên tập dữ liệu trước khi train, vì lọc nhiễu đơn kênh hay gây méo giọng ("musical noise") và xóa mất môi trường thật của hành lang bệnh viện.
   - Chỉ loại bỏ các file nhiễu quá nặng làm mất hoàn toàn tiếng nói (ví dụ `LH_A3__C06_n` dài `1,08 s` chỉ còn *"Dạ vâng"* hoặc `SNR < 15 dB` không nghe được tiếng người).
   - Với `210` file suy hao băng thông `< 7 kHz` (`PU_F10` ở `4.960 Hz`), bảo toàn nguyên gốc và dùng **tăng cường online lúc train** (pha tạp âm bệnh viện `SNR 5–20 dB` + lọc thông thấp ngẫu nhiên `4,5–7,5 kHz`) cho toàn tập `Train`.

---

## 6. Tầng C5 — Làm sạch Metadata & Hợp nhất Danh tính Người nói

1. **Sửa Sai lệch Tuổi ở Metadata (`LH_F50`):** Mọi pipeline thống kê và chia tập phải ưu tiên đọc `metadata.json` $\to$ `realAge` (`LH_F50 = 62` tuổi, nhóm Người cao tuổi `60+`), tuyệt đối **không suy diễn tuổi từ tên thư mục cha** (`Nữ 50/`).
2. **Hợp nhất Danh tính Người nói Ẩn Trùng (`Speaker Entity Resolution`):**
   - Dữ liệu F0 ở [02_DATA_UNDERSTANDING.md](02_DATA_UNDERSTANDING.md) chứng minh `PU_F20_A` (`60` file `A_*_(1)`) và `PU_F20_B` (`100` file `B_*`) có trung vị `F0 ~ 210–213 Hz` gối sát nhau. Hợp nhất thành **một thực thể người nói vật lý duy nhất (`SPK_PU_F20`)** khi phân chia tập để ngăn tuyệt đối rò rỉ giọng qua biên giới Train/Test.
   - Chạy kiểm chứng tương đồng speaker-embedding (hoặc `F0` + phổ formant) giữa `LH_A` (tuổi 20, TP.HCM) và `LH_A2` (tuổi 18, TP.HCM) trước khi khóa danh sách tách speaker ở `C7`.
3. **Bổ sung Vùng miền (`region`):** Khớp nối lại các người nói còn `"Chưa rõ"` (`376` file = `27,94 phút`) nếu đội ngũ thu thập xác nhận được xuất xứ của `Hoàng Tuấn`, `Phương Uyên`, `Female 30`, `Male 30`; ngược lại giữ nhãn tường minh `"unknown"` thay vì để trống `""`.

---

## 7. Tầng C6 — Sửa Nhãn Xác định, Chính tả Kép & Duyệt HTML Có Mục tiêu

Đây là tầng giải quyết trực tiếp `376+` lỗi nhãn trên `feat/data` và sự bất nhất trong chữ viết:

1. **Bước C6.1 — Vá Nhãn Xác định Tự động (`Deterministic Repair`):**
   - Kéo `voice_scripts_ref.json` (bản đầy đủ `110` câu / `19` intent) về `configs/voice_scripts.json` trên nhánh làm việc.
   - Ghi đúng nhãn `K01..K15` cho **`30` file Trẻ em (`KID_M10_A_01..15`, `KID_F10_A_01..15`)** (thay cho nhãn sai `A_01..15`).
   - Điền đầy đủ **`301` nhãn `T01..T25` trống** (`Female 30`, `LH_M30`, `LH_F30_01..04`).
   - Ánh xạ **`25` file `Male 30` (`Mơ Nướng.wav` … `Mơ Nướng 25.wav`)** sang đúng **`T01..T25`**.
   - Điền **`20` nhãn `C01..C10` trống** của `LH_B3`, cùng **`179` dòng mới** từ `B7`, `B8`, `M50`, `F50`.
   - Khớp chéo toàn bộ 110 câu để tự động bắt ca đọc nhầm câu (`LH_B8__B_09_r.wav` $\to$ tái gán hoặc đối chiếu với **`B_08`**; `F30_T08_n_wrong-order.m4a` đánh cờ xác minh trật tự mệnh đề).
2. **Bước C6.2 — Chính sách Chính tả Kép Tiếng Việt (`Dual-Column Text Hygiene`):**
   Với `76` câu hợp lệ chứa chữ số (`304`, `205`, `112`, `QR`) và sự khác biệt kiểu bỏ dấu (*hòa/hoà*, *thủy/thuỷ*), mỗi bản ghi sau làm sạch sẽ lưu song song 2 trường chuẩn hóa:
   - **`transcript_spoken_target` (Dùng cho Training Cross-Entropy):** Unicode NFC, chuẩn kiểu bỏ dấu mới thống nhất toàn tập, giữ nguyên từ đệm thực tế nghe được, và **chữ số viết đúng thành từ tiếng Việt mà người nói đã phát âm** (ví dụ: *"ba lẻ bốn"*, *"hai trăm linh lăm"*) để không phạt mô hình vì viết chữ đúng âm thanh.
   - **`transcript_eval_canon` (Dùng cho Eval `numnorm_wer` & NLU):** Áp dụng chuẩn hóa số học `vi_number_norm` (`"ba lẻ bốn"` $\leftrightarrow$ `"304"`) khớp hợp đồng với [hospital_map.json](../../../sim_vision/python/voice/hospital_map.json) và `PhoBERT`.
3. **Bước C6.3 — Sàng lọc & Rà soát HTML Có Chủ đích ([ASR_LABEL_HUMAN_FIX_WORKFLOW.md](../../../docs/ASR_LABEL_HUMAN_FIX_WORKFLOW.md)):**
   - Gộp dự đoán của `PhoASR-whisper-small` (kết hợp mô hình đồng bộ khung hình như `Zipformer-30M-RNNT` nếu tích hợp theo [PLAN_ASR_LABEL_AUDIT_AND_FINETUNE.md](../../experiments/PLAN_ASR_LABEL_AUDIT_AND_FINETUNE.md)) để phân tầng ưu tiên duyệt HTML:
     - **Ưu tiên 1 (100% duyệt tay):** Toàn bộ mẫu thuộc `Val` & `Test`, **`445` ca hợp lệ có `word_sim < 0,85`** (trong đó có `256 _n`, `179 _r`, `10 _u`), các ca cắt cụt `< 0,1 s`, `29` ngoại lai tốc độ nói, `139` ca `< 30 dB` và `LH_B8__B_09_r`.
     - **Ưu tiên 2 (Kiểm tra xác suất 5%):** Các câu `_r` sạch mà mô hình khớp $\ge 95\%$ với kịch bản sau khi vá lỗi C6.1.
   - Đóng gói file HTML tự chứa kèm huy hiệu chẩn đoán (`[CẮT BIÊN]`, `[NHIỄU <30dB]`, `[LỆCH CÂU -> khớp B_08]`), xuất JSON `keep / edit / drop` và tổng hợp lại thành bảng nhãn sạch duy nhất.

---

## 8. Tầng C7 — Chia Tập Phân tầng Chống Lệch, Trọng số & Cổng Kiểm định 10 Chốt

### 8.1 Quy tắc Chia tập Khắc phục Sai sót của `v1`

1. **Bảo toàn Nhóm Thiểu số ở CẢ `Train` lẫn `Val/Test`:** Không đẩy toàn bộ người nói giọng Bắc hay trẻ em vào riêng `Test` như thiết kế `v1` cũ (vốn làm `Train` bị `0` giọng Bắc). Bố trí tối thiểu:
   - **Giọng Bắc (`LH_B2`, `LH_M50`, `LH_F50`):** Đặt `LH_B2` (`80` câu) + `LH_M50` (`10`) hoặc luân phiên sao cho **ít nhất 1 người Bắc nằm trong `Train` và ít nhất 1 người Bắc nằm trong `Val/Test`**.
   - **Trẻ em (`PU_M10`, `PU_F10`):** Một em (`PU_M10`, `25` câu) vào `Train` (kèm augmentation cao độ khi train), một em (`PU_F10`, `25` câu) vào `Test`.
   - **Nam 30s (`LH_M30`, `X_M30`):** Một người vào `Train`, một người vào `Test`.
   - **Cấm đưa ca hỏng nặng vào `Test`:** Các tập có tỷ lệ cắt cuối quá cao (`LH_F30_04` `81,4%`, `PU_F20_A` `67,5%`) hoặc clip `LH_B1` không được dùng làm chuẩn đo ở `Test`.
2. **Tách `heldout_text` (`~15%` mã câu):** Duy trì danh sách mã câu chưa từng xuất hiện trong `Train` (`test_newtext`) để đo kiểm xem mô hình có học thuộc vẹt 110 câu kịch bản hay không.
3. **Trọng số Lấy mẫu Chống Lệch (`Inverse Square-Root Reweighting`):** Khi huấn luyện, áp dụng trọng số $w_i \propto (N_{\text{speaker}(i)})^{-0.5} \cdot (N_{\text{intent}(i)})^{-0.3}$ (cắt trần `max_w / min_w <= 4,0`) để nhóm Nữ 20s (`44,8%`) không đè bẹp người già (`50+/62`), trẻ em và các ý định hiếm (`ho_tro_di_chuyen`, `dieu_chinh_am_luong`, `dung_lai`).

### 8.2 Cổng Kiểm định Tự động 10 Chốt (`validate_dataset.py` v2)

Trước khi cho phép bước sang **Giai đoạn IV (Modeling)**, dữ liệu sau làm sạch bắt buộc vượt qua `10/10` kiểm tra tự động với **`0 errors`**:
1. `0` file nằm ngoài danh sách cho phép (`withdrawn` `F30_05` & `Giọng clone` bị loại triệt để).
2. `100%` file là RIFF WAV, `PCM_16`, `16.000 Hz`, `Mono`, thời lượng thuộc `[0,50 s; 30,0 s]`.
3. `0` cặp audio trùng PCM-MD5 giữa các split hoặc lặp trong cùng split (`is_exact_duplicate_audio == False`).
4. `100%` đường dẫn chuẩn Unicode NFC và tồn tại trên Windows/Linux/macOS.
5. Phân phối `speech_rms_dbfs` nằm trong `[-26, -20] dBFS` (trừ ca giới hạn peak `-1 dBFS` / trần gain `+20 dB`) và không có clip `> 0,5%` bão hòa trong `Val`/`Test`.
6. Không tồn tại bất kỳ clip cắt nát Cấp 3 (`severe_boundary_truncation`) hoặc lỗi giải mã trong `Train/Val/Test`.
7. **Tách biệt người nói vật lý (`Speaker-Disjoint`):** `PhysicalSpeakers(Train) ∩ PhysicalSpeakers(Val) ∩ PhysicalSpeakers(Test) == ∅` (kiểm chứng cả `SPK_PU_F20` đã gộp).
8. `100%` hàng thuộc `Val` và `Test` phải có `human_verified == 1`; `Train` chỉ nhận hàng `human_verified == 1` hoặc đồng thuận đa mô hình đã kiểm chuẩn.
9. Không có `transcript_spoken_target` rỗng hoặc chứa ký tự số thô chưa khớp âm thanh trên tập train.
10. Xuất báo cáo **So sánh Trước vs. Sau Làm sạch** trong `03_data_preparation_pipeline.ipynb` (`figures/03_data_preparation/`), chứng minh độ lệch phân phối (`|Skewness|`) của âm lượng, khoảng lặng thừa và tỷ lệ lỗi nhãn–âm thanh đều giảm mạnh về vùng ổn định.
