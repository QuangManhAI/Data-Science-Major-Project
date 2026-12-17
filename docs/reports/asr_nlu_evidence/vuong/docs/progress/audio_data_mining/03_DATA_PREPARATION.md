# 03_DATA_PREPARATION.md — Giai đoạn III CRISP-DM: Tiền xử lý Tín hiệu Tầng Silver & Hợp nhất Manifest (`C2`–`C6`)

- **Motivation/Background**: Kiểm toán Giai đoạn II ([02_DATA_UNDERSTANDING.md](02_DATA_UNDERSTANDING.md)) chỉ ra dữ liệu thu âm thô mang đồng thời 5 khuyết tật vật lý (`99,6%` tệp `.wav` sai container, `70` tệp `.aac` hỏng gói cuối, `39,5%` khoảng lặng chết, `~18%` biên cắt sát `< 0,10 s`, độ rộng âm lượng `42,8 dB` kèm đáy AGC `-120 dBFS`) cùng `376` nhãn trống/sai và `179` tệp (`B7`, `B8`, `M50`, `F50`) chưa giải mã. Nếu chỉ sửa text mà giữ nguyên âm thanh thô, mô hình ASR vẫn ảo giác tại biên cắt và khoảng lặng tuyệt đối.
- **Purpose**: Thực thi và ghi nhận đầy đủ pipeline tiền xử lý 5 bước (`C2`–`C4`) cho toàn bộ `1.466` tệp giọng thật + `7` tệp tổng hợp sang chuẩn WAV `16 kHz / Mono / PCM-16` với tên **ASCII tiếng Việt không dấu**, hợp nhất thành [silver_master_manifest.csv](../../../data/audio/silver/manifests/silver_master_manifest.csv), sửa sạch `376 + 179` nhãn tham chiếu và xuất bộ 20 mẫu kiểm thử cho thực nghiệm gán nhãn lại bằng Gemini.
- **Overview Pipeline**: Đọc bất biến từ [data/audio/bronze/](../../../data/audio/bronze/README.md) ➔ chạy [build_silver_dataset.py](../../../src/data/stt/build_silver_dataset.py) (PyAV ➔ Collar VAD `0,22 s` ➔ Room-tone Pad `0,20 s` ➔ Gain-capped `-23 dBFS` ➔ Thermal Dither `-65 dBFS` ➔ GPU `PhoASR-whisper-small`) ➔ kiểm chứng phân phối trong [03_data_preparation_pipeline.ipynb](03_data_preparation_pipeline.ipynb) và khóa cổng bằng [validate_dataset.py](../../../src/data/stt/validate_dataset.py).
- **Detailed Plan**: §1 Tổng quan Kiến trúc Tầng Silver Sau Làm sạch (`D-081`); §2 Quy chuẩn Đặt tên Không Dấu & Hợp nhất Manifest; §3 Đặc tả Chi tiết 5 Bước Xử lý Tín hiệu (DSP); §4 Kết quả Định lượng Trước vs. Sau DSP; §5 Vá Lỗi Nhãn Xác định & Bộ 20 Mẫu Kiểm thử Gemini.
- **References**: [MD_CONVENTION.md](../../../agents/rules/MD_CONVENTION.md), [00_CRISP_DM_PLAN_AND_FALLBACK.md](00_CRISP_DM_PLAN_AND_FALLBACK.md), [02_DATA_UNDERSTANDING.md](02_DATA_UNDERSTANDING.md), [03_DATA_CLEANING_PLAN.md](03_DATA_CLEANING_PLAN.md), [03_data_preparation_pipeline.ipynb](03_data_preparation_pipeline.ipynb), [build_silver_dataset.py](../../../src/data/stt/build_silver_dataset.py), [validate_dataset.py](../../../src/data/stt/validate_dataset.py), [voice_scripts.json](../../../configs/voice_scripts.json), [silver_master_manifest.csv](../../../data/audio/silver/manifests/silver_master_manifest.csv), [gemini_relabel_benchmark_20.csv](../../../data/audio/artifacts/triage/gemini_relabel_benchmark_20.csv).
- **Created**: 2026-12-01T09:35:00+07:00
- **Last Updated**: 2026-12-01T09:35:00+07:00

---

[STATUS: COMPLETED]

## Mục lục

- [1. Tổng quan Kiến trúc Tầng Silver Sau Làm sạch (`D-081`)](#1-tổng-quan-kiến-trúc-tầng-silver-sau-làm-sạch-d-081)
- [2. Quy chuẩn Đặt tên Tiếng Việt Không Dấu & Hợp nhất Manifest](#2-quy-chuẩn-đặt-tên-tiếng-việt-không-dấu--hợp-nhất-manifest)
- [3. Đặc tả Chi tiết Quy trình Xử lý Tín hiệu 5 Bước (`C2`–`C4`)](#3-đặc-tả-chi-tiết-quy-trình-xử-lý-tín-hiệu-5-bước-c2c4)
- [4. Kết quả Định lượng Trước vs. Sau Xử lý Tín hiệu](#4-kết-quả-định-lượng-trước-vs-sau-xử-lý-tín-hiệu)
- [5. Vá Nhãn Xác định & Bộ 20 Mẫu Kiểm thử Gemini](#5-vá-nhãn-xác-định--bộ-20-mẫu-kiểm-thử-gemini)

---

## 1. Tổng quan Kiến trúc Tầng Silver Sau Làm sạch (`D-081`)

- **Tái tạo sạch 100% từ Bronze bất biến:** Toàn bộ `1.287` tệp WAV chưa xử lý tín hiệu trước đây trong [data/audio/silver/](../../../data/audio/silver/README.md) đã được thay thế bằng **`1.466` tệp WAV giọng thật** đã qua xử lý tín hiệu (`24` thư mục người thu ASCII tương ứng **`23` người nói vật lý**) cộng **`7` tệp giọng nhân bản** trong `silver/wav/synthetic_voice/giong_clone/` (`Train` augmentation only).
- **Bao phủ toàn bộ `179` tệp tồn đọng:** Bổ sung đầy đủ `Lê Hà/Nữ 20/B7` (`80`), `B8` (`79`), `Nam 50/M50` (`10`) và `Nữ 50/F50` (`10`) từ tầng Bronze sang Silver.
- **Giữ nguyên 100% tại Silver (không tự xóa file):** Không một bản ghi nào trong `1.466` mẫu hợp lệ bị tự động xóa sang `quarantine/` ở bước này; toàn bộ mẫu nghi vấn được gắn cờ `qa_flags` và phân loại `auto_triage` (`980 likely_clean`, `484 needs_relabel`, `2 suspect_corrupt`) để phục vụ thẩm định nhãn ở bước kế tiếp.

---

## 2. Quy chuẩn Đặt tên Tiếng Việt Không Dấu & Hợp nhất Manifest

### 2.1 Quy ước Tên Đường dẫn Không Dấu (Bất biến Người nói & Câu)

Thay thế toàn bộ tên thư mục có dấu/khoảng trắng (như `Lê Hà/Nữ 50/F50/` hay `Male 30/Mơ Nướng 10.wav`) ở tầng Silver bằng quy ước **ASCII tiếng Việt không dấu**, chỉ nhúng thuộc tính **bất biến** (`NgườiThu_GiớiTính_TuổiThật[_ĐợtThu]__<MãCâu>_<r|n>[_take2].wav`), còn các nhãn dễ thay đổi (`region`, `intent`, `auto_triage`, `split`) được quản lý trong CSV:

| Nguồn gốc Bronze (`legacy speaker_id`) | Thư mục Silver mới (`speaker_slug`) | Định danh Vật lý (`physical_speaker_id`) | Ghi chú |
| :--- | :--- | :--- | :--- |
| `Hoàng Tuấn/Nam 20 tuổi` (`HT_M20`) | `Hoang_Tuan_Nam_20` | `Hoang_Tuan_Nam_20` | `Nam_C01..10` chuẩn hóa sang mode `_r` |
| `Lê Hà/Nữ 50/F50` (`LH_F50`) | `Le_Ha_Nu_62_F50` | `Le_Ha_Nu_62_F50` | Dùng tuổi thật `62` theo `metadata.json` |
| `Lê Hà/Nữ 20/B8` (`LH_B8`) | `Le_Ha_Nu_20_B8` | `Le_Ha_Nu_20_B8` | Ca `B_B_09_r.wav` đổi mã thành `...__B08_r_take2.wav` |
| `Phương Uyên/Nữ 20 tuổi` (`PU_F20_A`, `PU_F20_B`) | `Phuong_Uyen_Nu_20_LoA`, `Phuong_Uyen_Nu_20_LoB` | `Phuong_Uyen_Nu_20` | Gộp chung `physical_speaker_id` để chống rò rỉ Train/Test |
| `Phương Uyên/Trẻ con/{Nam 10, Nữ 10}` | `Phuong_Uyen_Nam_10`, `Phuong_Uyen_Nu_10` | Giữ nguyên từng em | Sửa toàn bộ `A_01..15` $\to$ `K01..K15` |
| `Female 30` (`X_F30`), `Male 30` (`X_M30`) | `Khac_Nu_30_F30`, `Khac_Nam_30_M30` | Giữ nguyên | `Mơ Nướng 1..25` $\to$ `T01..T25_r`; `T08_wrong-order` $\to$ `T08_n_take2` |

### 2.2 Hợp nhất Manifest Tầng Silver

Toàn bộ các manifest phân mảnh trước đây (`pending_review`, `pending_transcripts`, `unannotated`, `stt_dataset_manifest.csv`, v.v.) đã được chuyển sang [artifacts/legacy_manifests/](../../../data/audio/artifacts/legacy_manifests/) và thay bằng **2 tệp duy nhất**:
- [silver_master_manifest.csv](../../../data/audio/silver/manifests/silver_master_manifest.csv): `1.466` dòng giọng người thật với đầy đủ thông số tín hiệu trước/sau DSP, `script_reference`, `transcript_spoken_draft`, `transcript_eval_canon`, `phoasr_prediction`, `wer_vs_script`, `word_sim_vs_script`, `qa_flags`, `auto_triage`, `human_verified=0`.
- [silver_synthetic_manifest.csv](../../../data/audio/silver/manifests/silver_synthetic_manifest.csv): `7` dòng `Giong_Clone__*` (chính sách `train_augment_only_never_val_test`).

---

## 3. Đặc tả Chi tiết Quy trình Xử lý Tín hiệu 5 Bước (`C2`–`C4`)

Mỗi tệp trong [silver/wav/](../../../data/audio/silver/README.md) đều được tái tạo từ đầu từ bản gốc Bronze bằng [build_silver_dataset.py](../../../src/data/stt/build_silver_dataset.py) theo đúng **5 bước nối tiếp không phá hủy giọng**:

| Bước | Tên kỹ thuật | Vấn đề gốc giải quyết | Tham số & Công thức áp dụng | Ràng buộc an toàn (`Guardrails`) |
| :---: | :--- | :--- | :--- | :--- |
| **1** | **PyAV Packet-Tolerant Decode** | `99,6%` tệp `.wav` là WebM/Opus hoặc AAC; `70` tệp `.aac` lỗi gói cuối; `89%` ở `48 kHz` | `av.AudioResampler(format="s16", layout="mono", rate=16000)` đọc ở mức gói tin (`packet.decode()`), bỏ qua lỗi gói hỏng cục bộ | Chuẩn cứng `16 kHz / Mono / PCM-16` trên toàn bộ `1.466 + 7` tệp (`0` lỗi giải mã) |
| **2** | **Collar VAD Silence Trimming (`0,22 s`)** | `39,5%` thời lượng là khoảng lặng thừa đầu/cuối; nhiều tệp chờ bấm thu/tắt lâu | Khung `20 ms / hop 10 ms`, ngưỡng thích nghi $\max(p_{10}+12, \min(p_{95}-22, -42))\text{ dBFS}$; bắc cầu khe hở $\le 250\text{ ms}$, bỏ nhiễu đơn lẻ $< 40\text{ ms}$. Nếu `lead/trail > 0,40 s` thì cắt giữ lại lớp đệm **`0,22 s`** + fade `10 ms` | Không bao giờ cắt ngắn tổng thời lượng xuống dưới `0,50 s`; giữ `0,22 s` để không rụng phụ âm bật/thanh điệu |
| **3** | **Ambient Edge Padding (`0,20 s`)** | `210` ca cắt sát đầu & `182` ca cắt sát cuối `< 0,10 s` gây click STFT tại biên | Lấy mẫu khung yên tĩnh `p05–p20` của **chính clip đó**, trộn overlap-add cửa sổ Hann tạo buffer `0,20 s`, ghép bằng crossfade cosine `10 ms` tại mép `< 0,10 s` | Không dùng số `0` cứng; nếu đáy clip quá tĩnh (`< -85 dBFS`) dùng nền nhiệt `-65 dBFS` xác định theo `CRC32(sample_id)` |
| **4** | **Gain-Capped `-23 dBFS` RMS Normalization** | Độ to giọng trải rộng `42,8 dB` (`-51,96` đến `-9,12 dBFS`); `8` tệp `LH_B1` bão hòa | Tính hệ số $\Delta G = \min(-23.0 - \text{RMS}_{\text{speech}},\; -1.0 - \text{Peak},\; G_{\max}(\text{SNR}))$ với $G_{\max} = +20\text{ dB}$ khi $\text{SNR} < 35\text{ dB}$ và $+30\text{ dB}$ khi $\text{SNR} \ge 35\text{ dB}$; giới hạn đỉnh cứng `-1,0 dBFS` (`0,891251`) | Bảo vệ tuyệt đối mẫu ồn yếu tiếng (`19` clip bị khóa trần `+20 dB`) để tạp âm hành lang không bị thổi phồng; **0 mẫu clipping** |
| **5** | **Thermal Dither `-65 dBFS` cho Đáy AGC** | `102` tệp (tập trung ở `LH_A2`) có noise gate kéo im lặng về `-120 dBFS` dễ gây Whisper bịa chữ | Nếu `noise_floor_p10 < -85 dBFS` sau Bước 4, cộng nhiễu Gaussian nhẹ mức **`-65,0 dBFS`** có seed cố định (`CRC32`) | Vô thanh với tai người nhưng triệt tiêu khoảng `-inf` trên phổ Log-Mel |

*(Lưu ý: Tuyệt đối **không chạy lọc nhiễu phổ đơn kênh / spectral gating** trước khi train để bảo toàn nguyên vẹn thanh điệu tiếng Việt và đặc trưng âm học hành lang bệnh viện thật.)*

---

## 4. Kết quả Định lượng Trước vs. Sau Xử lý Tín hiệu

![Hình 1: Thời lượng, Khoảng lặng & Khắc phục Cắt sát Biên](figures/03_data_preparation/fig01_duration_and_silence_before_after.png)

![Hình 2: Co hẹp Phân phối Âm lượng, Trần Peak & Nền AGC](figures/03_data_preparation/fig02_loudness_rms_and_peak_before_after.png)

![Hình 3: So sánh Phổ Log-Mel 80 Kênh Trước vs. Sau 5 Bước DSP](figures/03_data_preparation/fig03_waveform_and_logmel_5step_showcase.png)

Bảng tổng hợp đo trên toàn bộ **`1.466` tệp giọng thật** từ [silver_cleaning_summary_stats.json](cache/silver_cleaning_summary_stats.json):

| Biến định lượng | Trước DSP (Mean ± Std \| Median [IQR]) | Sau DSP (Mean ± Std \| Median [IQR]) | Min – Max (Trước $\to$ Sau) | Thay đổi Cốt lõi |
| :--- | :---: | :---: | :---: | :--- |
| `duration_s` (s) | `4,257 ± 1,262` \| `4,14` [`1,63`] | **`3,031 ± 1,094` \| `2,89` [`1,47`]** | `1,08–10,92` $\to$ `0,83–9,12` | Giảm ~28,8% thời lượng đệm rác trung bình |
| `silence_ratio` | `0,395 ± 0,177` \| `0,404` [`0,265`] | **`0,192 ± 0,091` \| `0,171` [`0,097`]** | `0,003–0,944` $\to$ `0,027–0,944` | Giảm phân nửa tỷ lệ khoảng lặng dư thừa |
| `lead_silence_s` (s) | `0,902 ± 0,666` \| `0,880` [`1,175`] | **`0,266 ± 0,198` \| `0,220` [`0,020`]** | `0,00–2,93` $\to$ `0,00–2,58` | Gom sát đích Collar `0,22 s` (`IQR` giảm `58×`) |
| `trail_silence_s` (s) | `0,777 ± 0,617` \| `0,671` [`0,772`] | **`0,267 ± 0,187` \| `0,230` [`0,020`]** | `0,00–4,22` $\to$ **`0,10–2,54`** | Xóa sạch vùng cắt sát `< 0,10 s` ở cuối câu |
| `speech_rms_dbfs` | `-23,51 ± 8,075` \| `-22,65` [`8,925`] | **`-23,07 ± 0,809` \| `-23,00` [`0,040`]** | `-51,96–-9,12` $\to$ `-31,92–-20,93` | Độ lệch chuẩn giảm **`10×`** (`8,07 -> 0,81 dB`) |
| `peak_dbfs` | `-7,86 ± 7,974` \| `-6,46` [`11,74`] | **`-7,55 ± 3,061` \| `-7,83` [`4,23`]** | `-37,07–0,00` $\to$ `-17,07–-1,00` | `0` mẫu clipping (`Skewness`: `-1,074` $\to$ `+0,278`) |
| `noise_floor_p10` | `-71,86 ± 17,52` \| `-70,37` [`25,76`] | **`-60,52 ± 11,05` \| `-59,62` [`15,46`]** | `-100,0–-40,2` $\to$ `-85,8–-35,6` | `102` ca AGC được dither `-65 dBFS`; `Skew` `-0,31 -> -0,07` |

---

## 5. Vá Nhãn Xác định & Bộ 20 Mẫu Kiểm thử Gemini

![Hình 4: Vá Nhãn Xác định, Độ khớp ASR Sau DSP & Bộ 20 Mẫu Gemini](figures/03_data_preparation/fig04_label_repair_and_post_dsp_asr_impact.png)

1. **Hoàn tất 100% nhãn kịch bản tham chiếu (`0` dòng trống):** Toàn bộ `30` dòng trẻ em `KID` (`A -> K`), `301` dòng `T01..T25`, `25` tệp `Mơ Nướng 1..25` (`T01..T25`), `20` dòng `B3` (`C01..10`), `179` tệp mới (`B7, B8, M50, F50`), và `2` ca đặc biệt (`Le_Ha_Nu_20_B8__B08_r_take2`, `Khac_Nu_30_F30__T08_n_take2`) đã được vá chính xác từ [configs/voice_scripts.json](../../../configs/voice_scripts.json).
2. **Sẵn sàng cột văn bản song song & dự đoán hậu DSP:** Mỗi dòng trong [silver_master_manifest.csv](../../../data/audio/silver/manifests/silver_master_manifest.csv) đều mang `transcript_spoken_draft` (đã mở rộng chữ số như `304 -> ba lẻ bốn`), `transcript_eval_canon` và kết quả chạy `PhoASR-whisper-small` trên WAV sạch (`auto_triage`: `980 likely_clean`, `484 needs_relabel`, `2 suspect_corrupt`).
3. **Bộ 20 mẫu kiểm thử gán nhãn tự động bằng Gemini ([gemini_relabel_benchmark_20.csv](../../../data/audio/artifacts/triage/gemini_relabel_benchmark_20.csv)):** Chọn lọc 20 ca lỗi/khó đại diện đa dạng (`_n` nói tự nhiên, nhiễu hành lang `LH_A3__C06_n`, cắt sát đầu/cuối, đọc lệch `B08_r_take2`, đảo trật tự `T08_n_take2`, trẻ em `K`, người cao tuổi giọng Bắc `F50`/`M50` và câu chứa chữ số) kèm các cột trống `gemini_hydrogen_pred`, `gemini_neon_pred`, `gemini_carbon_pred`, `human_gold_reference` để người dùng đo độ tin cậy trước khi quyết định dùng mô hình hay rà soát thủ công.
4. **Kiểm định toàn vẹn:** [validate_dataset.py](../../../src/data/stt/validate_dataset.py) xác nhận **`RESULT: PASS` (`0 errors`, `1,483 / 1,483` đường dẫn WAV `16 kHz mono` hợp lệ — gồm `1,466` Silver thật + `7` Silver tổng hợp + `10` Quarantine)** và chỉ còn `1` cảnh báo dự kiến do 3 tập Gold đang chờ xác nhận nhãn để nạp vào.
