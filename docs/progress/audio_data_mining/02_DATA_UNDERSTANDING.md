# 02_DATA_UNDERSTANDING.md — Giai đoạn II CRISP-DM: Thấu hiểu Dữ liệu Âm thanh & Phân tích Phân phối

- **Motivation/Background**: Trước khi triển khai bất kỳ bước chuyển đổi định dạng, cân bằng âm lượng hay sửa nhãn nào trong Giai đoạn III (Data Preparation), nhóm cần bức tranh định lượng chính xác trên toàn bộ `1.553` file thô của nhánh `feat/data` (`ebb8e1c`), bao gồm cả 4 lô dữ liệu chưa từng được tiền xử lý (`B7`, `B8`, `M50`, `F50`), độ lệch phân phối thống kê (**Skewness, Kurtosis, Gini**) và bằng chứng sai lệch giữa sóng âm với nhãn văn bản.
- **Purpose**: Trình bày toàn bộ kết quả kiểm toán đa tầng từ dữ liệu thô, bảng phân phối mô tả, danh mục bất thường kỹ thuật và 9 bộ biểu đồ trực quan đã kiểm chứng trên RTX 4060 GPU làm căn cứ trực tiếp cho Giai đoạn III.
- **Overview Pipeline**: Thực thi [compute_collection_audit.py](scripts/compute_collection_audit.py) (giải mã PyAV cấp gói tin kết hợp suy luận `PhoASR-whisper-small` FP16 CUDA trên 1.553 file) xuất ra [collection_phase_audit_1553.csv](cache/collection_phase_audit_1553.csv) và [collection_phase_summary_stats.json](cache/collection_phase_summary_stats.json), sau đó phân tích trực quan trong [02_data_understanding_eda.ipynb](02_data_understanding_eda.ipynb).
- **Detailed Plan**: §1 Tổng quan Tập dữ liệu Thu thập & Tính toàn vẹn Định dạng; §2 Nhân khẩu học & Mất cân bằng Thời lượng; §3 Phân tích Phân phối Thống kê, Độ lệch (Skewness) & Ngoại lai Tín hiệu; §4 Kiểm toán Độ khớp Nhãn–Âm thanh & Bẫy Kỹ thuật trên `feat/data`; §5 Yêu cầu Rút ra Chuyển giao cho Giai đoạn III.
- **References**: [MD_CONVENTION.md](../../../agents/rules/MD_CONVENTION.md), [00_CRISP_DM_PLAN_AND_FALLBACK.md](00_CRISP_DM_PLAN_AND_FALLBACK.md), [01_BUSINESS_UNDERSTANDING.md](01_BUSINESS_UNDERSTANDING.md), [02_data_understanding_eda.ipynb](02_data_understanding_eda.ipynb), [compute_collection_audit.py](scripts/compute_collection_audit.py), [collection_phase_audit_1553.csv](cache/collection_phase_audit_1553.csv), [AUDIO_DATA_STATE_SUMMARY.md](../../../docs/AUDIO_DATA_STATE_SUMMARY.md), [ASR_LABEL_HUMAN_FIX_WORKFLOW.md](../../../docs/ASR_LABEL_HUMAN_FIX_WORKFLOW.md), [data/audio/README.md](../../../data/audio/README.md).
- **Created**: 2026-12-01T07:56:00+07:00
- **Last Updated**: 2026-12-01T08:42:00+07:00

---

[STATUS: COMPLETED]

## Mục lục

- [1. Tổng quan Tập dữ liệu Thu thập & Tính toàn vẹn Định dạng](#1-tổng-quan-tập-dữ-liệu-thu-thập--tính-toàn-vẹn-định-dạng)
- [2. Nhân khẩu học & Mất cân bằng Thời lượng](#2-nhân-khẩu-học--mất-cân-bằng-thời-lượng)
- [3. Phân tích Phân phối Thống kê, Độ lệch (Skewness) & Ngoại lai Tín hiệu](#3-phân-tích-phân-phối-thống-kê-độ-lệch-skewness--ngoại-lai-tín-hiệu)
- [4. Kiểm toán Độ khớp Nhãn–Âm thanh & Bẫy Kỹ thuật trên `feat/data`](#4-kiểm-toán-độ-khớp-nhãnâm-thanh--bẫy-kỹ-thuật-trên-featdata)
- [5. Yêu cầu Rút ra Chuyển giao cho Giai đoạn III](#5-yêu-cầu-rút-ra-chuyển-giao-cho-giai-đoạn-iii)

---

## 1. Tổng quan Tập dữ liệu Thu thập & Tính toàn vẹn Định dạng

Toàn bộ `1.553` bản ghi thô (`1,856 giờ` tổng thời lượng, kèm `18 metadata.json` trong `26` thư mục thu thập ban đầu trên `feat/data` `ebb8e1c`) đã được quy hoạch theo quyết định `D-080` về [data/audio/bronze/real_voice/](../../../data/audio/bronze/real_voice/) (`1.466` tệp hợp lệ), [bronze/synthetic_voice/](../../../data/audio/bronze/synthetic_voice/giong_clone/) (`7` tệp), [quarantine/withdrawn/F30_05/](../../../data/audio/quarantine/withdrawn/F30_05/) (`70` tệp) và [quarantine/duplicates/](../../../data/audio/quarantine/duplicates/raw/Ho%C3%A0ng%20Tu%E1%BA%A5n/N%E1%BB%AF%2020%20tu%E1%BB%95i/) (`10` tệp). Tất cả `1.553/1.553` tệp giải mã thành công bằng PyAV (`decode_error = 0`), với phân bổ trạng thái như sau:

| Nhóm Phân loại (`pool_status`) | Số file | Tỷ lệ | Thời lượng / Ghi chú |
| :--- | :---: | :---: | :--- |
| **Hợp lệ — Đã chuyển WAV (`usable_processed`)** | **1.287** | `82,9%` | Đã có bản 16 kHz mono trong `data/audio/silver/wav/real_voice/`. |
| **Hợp lệ — Chưa chuyển WAV (`usable_unprocessed`)** | **179** | `11,5%` | `B7` (`80`), `B8` (`79`, thiếu `B_B_08_n`), `M50` (`10`), `F50` (`10`, `realAge=62`). |
| **Rút quyền dữ liệu (`withdrawn_subject`)** | **70** | `4,5%` | `F30_05` — giữ lưu trữ thô, **tuyệt đối không xử lý hay huấn luyện**. |
| **Bản sao trùng nội dung (`duplicate_alias`)** | **10** | `0,6%` | `Nu_C01..10` trùng MD5 từng byte PCM với `B_C01..10_r`. |
| **Giọng tổng hợp (`synthetic_clone`)** | **7** | `0,5%` | `Phương Uyên/Giọng clone` — loại khỏi tập giọng người thật. |
| **Tổng cộng (`usable` = `1.287 + 179`)** | **1.553** (`1.466` hợp lệ) | `100%` | Tập hợp lệ đạt **`1,733 giờ`** với **`24 người nói`**. |

![Hình 1: Phân nhóm, Codec giả danh .wav & Tần số lấy mẫu](figures/02_data_understanding/fig01_collection_inventory_and_types.png)

**Phát hiện Kỹ thuật Trọng yếu (Hình 1):**
- **99,6% file `.wav` bị gắn sai container (`1.160 / 1.165` file `.wav`):** Chỉ đúng `5` file giọng clone là `pcm_s16le`; còn lại **`1.000` file `.wav` thực chất là WebM/Opus** và **`160` file `.wav` là AAC** (cộng với `388` file `.m4a` cũng là AAC).
- **89,0% thu ở tần số `48 kHz` (`1.382` file):** Chỉ `166` file (`10,7%`) có `16 kHz`, buộc Phase III phải resample đồng loạt về `16 kHz` chuẩn Whisper.
- **70/70 file `Hoàng Tuấn/Nam 20 tuổi/` bị lỗi 1 gói tin ADTS cuối (`corrupted_packets = 1` mỗi file):** Đòi hỏi dùng PyAV demuxer bắt lỗi cấp gói tin như trong [compute_collection_audit.py](scripts/compute_collection_audit.py).

---

## 2. Nhân khẩu học & Mất cân bằng Thời lượng

![Hình 2: Nhân khẩu học & Độ lệch Thời lượng Người nói](figures/02_data_understanding/fig02_demographics_and_speaker_skewness.png)

Phân tích trên `1.466` file hợp lệ (`24` người nói) cho thấy sự mất cân bằng nghiêm trọng về cơ cấu bệnh nhân mô phỏng:
- **Theo Tuổi × Giới (`Hình 2B`):** **Nữ 20s** chiếm **`46,55 phút` (`639` file, `8` người)** và **Nữ 30s** chiếm **`27,24 phút` (`351` file, `5` người)**. Trong khi đó các nhóm yếu thế trọng tâm của đề án lại rất mỏng: **Nam 30s** chỉ có **`5,87 phút` (`95` file)**, **Trẻ em (`10` tuổi)** chỉ có **`3,53 phút` (`50` file)** và nhóm **`50+`** mới chỉ đạt **`1,68 phút` (`20` file từ `LH_M50` 50 tuổi và `LH_F50` 62 tuổi)**.
- **Theo Vùng miền (`Hình 2C`):** Giọng **Nam** áp đảo với **`54,34 phút` (`760` file)**, giọng **Trung** đạt **`14,40 phút` (`230` file)**, còn giọng **Bắc** chỉ đạt **`7,32 phút` (`100` file thuộc 3 người nói: `LH_B2`, `LH_M50`, `LH_F50`)**; phần còn lại **`27,94 phút` (`376` file)** khuyết thông tin vùng miền.
- **Bất bình đẳng giữa người nói (`Hình 2A`):** Hệ số `Gini = 0,2603` — ổn định ở nhóm 20–30 (`4–7 phút`/người) nhưng kéo đuôi mạnh ở `LH_A4` (`1` file, `0,06 phút`) và cặp `U50` (`10` file/người).

---

## 3. Phân tích Phân phối Thống kê, Độ lệch (Skewness) & Ngoại lai Tín hiệu

Bảng tổng hợp độ lệch (**Skewness $\gamma_1$**) và độ nhọn (**Kurtosis**) đo trên toàn bộ `1.466` bản ghi hợp lệ:

| Biến định lượng | Trung bình | Độ lệch chuẩn | Trung vị (`IQR`) | Miền giá trị (`Min – Max`) | Skewness ($\gamma_1$) | Kurtosis | Nhận định Hình dạng Phân phối |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `duration_s` (s) | `4,257` | `1,262` | `4,14` (`3,36–4,99`) | `1,08 – 10,92` | **`+0,725`** | `+1,330` | Lệch phải nhẹ, mọi file `< 30 s` của Whisper. |
| `speech_duration_s` (s) | `2,709` | `1,167` | `2,53` (`1,86–3,32`) | `0,63 – 10,01` | **`+1,189`** | `+2,501` | Lệch phải mạnh; phần có tiếng ngắn, nhiều đệm. |
| `lead_silence_s` (s) | `0,839` | `0,679` | `0,78` (`0,15–1,40`) | `0,00 – 3,14` | `+0,440` | `-0,864` | Hai cực: quá dài (`>1s`) lẫn cắt sát đầu (`<0,1s`). |
| `trail_silence_s` (s) | `0,709` | `0,627` | `0,59` (`0,22–1,03`) | `0,00 – 4,22` | **`+1,315`** | `+2,486` | Lệch phải mạnh; `17,5%` cụm sát `0` (cắt cuối). |
| `speech_rms_dbfs` (dBFS) | `-23,14` | `8,23` | `-22,38` (`-27,1 – -17,8`) | `-51,86 – -8,30` | **`-0,946`** | `+1,355` | Lệch trái do cụm ghi rất nhỏ tiếng (`LH_B`). |
| `peak_dbfs` (dBFS) | `-7,86` | `7,97` | `-6,46` (`-12,2 – -0,43`) | `-37,07 – 0,00` | **`-1,074`** | `+0,740` | Lệch trái; `8` file `LH_B1` chạm bão hòa `>0,1%`. |
| `snr_db` (dB) | `52,34` | `19,27` | `49,77` (`36,5–67,7`) | `12,64 – 93,91` | `+0,428` | `-0,763` | Dải rộng: từ ồn `<30 dB` (`9,5%`) đến AGC `>90 dB`. |
| `bandwidth_hz` (Hz) | `7.566` | `835,8` | `8.000` (`7.560–8.000`) | `3.840 – 8.000` | **`-2,365`** | `+4,953` | **Lệch trái cực mạnh**: `14,3%` mất dải cao `<7 kHz`. |
| `f0_median_hz` (Hz) | `210,5` | `51,4` | `225,4` (`168,4–250,0`) | `88,9 – 372,1` | `-0,556` | `-0,820` | Đa đỉnh sinh lý theo Nam / Nữ / Trẻ em. |
| `speaking_rate_syl_s` | `3,275` | `1,062` | `3,24` (`2,52–3,94`) | `0,71 – 8,29` | `+0,456` | `+0,600` | Có `12` ngoại lai `>6,5` & `17` ngoại lai `<1,3` âm tiết/s. |
| `wer_vs_true_script` | `0,146` | `0,219` | `0,00` (`0,00–0,214`) | `0,00 – 1,60` | **`+2,364`** | `+7,549` | **Lệch phải cực mạnh**: đuôi dài do `_n` & nhãn lỗi. |
| `word_sim_true_script` | `0,881` | `0,172` | `1,00` (`0,818–1,00`) | `0,00 – 1,00` | **`-2,002`** | `+4,716` | **Lệch trái cực mạnh**: `445` ca `< 0,85` cần duyệt. |

### 3.1 Thời lượng, Tốc độ nói & Khoảng lặng Biên

![Hình 3: Thời lượng, Tốc độ nói & Tương quan Nhãn](figures/02_data_understanding/fig03_duration_and_speaking_rate_skew.png)

![Hình 5: Khoảng lặng & Cắt cụt Đầu/Cuối](figures/02_data_understanding/fig05_silence_and_boundary_truncation.png)

- Tương quan giữa độ dài câu kịch bản và thời lượng file chỉ đạt **`r = 0,490`** (`Hình 3C`), phản ánh khoảng lặng thừa chiếm **`36,2%`** thời lượng cùng độ sai lệch nội dung ở chế độ tự nhiên (`_n`).
- Ghi nhận **`266` ca (`18,1%`) bị cắt sát đầu** và **`257` ca (`17,5%`) bị cắt sát cuối (`< 0,1 s`)**, tập trung nghiêm trọng ở **`LH_F30_04` (`81,4%` cắt cuối)**, **`LH_F50` (`70,0%` cắt cuối)**, **`PU_F20_A` (`67,5%` cắt cuối)**, **`HT_M20` (`51,4%` cắt cuối / `55,7%` cắt đầu)** và **`LH_B3` (`87,5%` cắt đầu)**.

### 3.2 Âm lượng, SNR, Băng thông & Phổ Log-Mel Thực tế

![Hình 4: Độ phân tán Âm lượng & Clipping](figures/02_data_understanding/fig04_loudness_clipping_and_gain_spread.png)

![Hình 6: Nhiễu nền SNR, Băng thông & Phổ Log-Mel](figures/02_data_understanding/fig06_snr_and_bandwidth_distributions.png)

- Độ to tiếng nói trải rộng **`43,56 dB`** (`-51,86` đến `-8,30 dBFS`), trong đó trung vị giữa `LH_B` (`-46,09 dBFS`) và `LH_A2` (`-10,58 dBFS`) cách nhau hơn **`35 dB`**, kéo theo cần khuếch đại lên tới `+28,86 dB` ở `LH_B`. Có **`8` file `LH_B1`** bị bão hòa clipping `> 0,1%`.
- Có **`139` file (`9,5%`) có SNR dưới `30 dB`** (toàn bộ `80/80` file `LH_A3` ở ~`23 dB`, `31` file `X_F30`), và **`210` file (`14,3%`) suy hao băng thông `< 7 kHz`** (thấp nhất là trẻ em `PU_F10` ở `4.960 Hz`). Hình `C1–C3` của Hình 6 minh họa trực quan nền nhiễu dày đặc trên `LH_A3` và phổ tiếng nói cắt sát mép phải `0,005 s` trên `LH_F30_04`.

### 3.3 Cao độ Sinh lý F0 & Bất thường Danh tính Người nói

![Hình 7: Cao độ F0 & Bất thường Danh tính](figures/02_data_understanding/fig07_pitch_f0_and_speaker_anomalies.png)

- `PU_F20_A` và `PU_F20_B` có dải cao độ `F0` gối chồng sát nhau quanh **`210–213 Hz`** — dấu hiệu mạnh là **cùng một nữ sinh viên thu cả hai bộ kịch bản A và B**, cần xếp chung split để tránh rò rỉ giọng nói.
- `LH_F50` nằm trong thư mục `Lê Hà/Nữ 50/F50` nhưng `metadata.json` ghi rõ **`realAge = 62`**, thuộc nhóm người cao tuổi.

---

## 4. Kiểm toán Độ khớp Nhãn–Âm thanh & Bẫy Kỹ thuật trên `feat/data`

![Hình 8: Phân bố 19 Intent & Bản đồ Lỗi Manifest](figures/02_data_understanding/fig08_text_intent_and_manifest_bugs.png)

![Hình 9: Thẩm định Độ lệch Audio–Nhãn bằng GPU PhoASR-whisper-small](figures/02_data_understanding/fig09_asr_label_discrepancy_skewness.png)

Kết hợp rà soát manifest nay đặt tại `data/audio/silver/` và suy luận toàn bộ `1.553` file bằng `PhoASR-whisper-small` trên GPU `RTX 4060` đã khẳng định **6 nhóm vấn đề lõi**:

1. **Lỗi ánh xạ & bỏ trống trong [unannotated/metadata.csv](../../../data/audio/silver/manifests/unannotated/metadata.csv):**
   - **`30` file Trẻ em (`KID_M10_A_01..15_r`, `KID_F10_A_01..15_r`) gán nhầm Kịch bản `A` thay vì Kịch bản `K`:** Khi sửa đúng sang Kịch bản `K`, WER đo bằng PhoASR gốc lập tức giảm từ **`65,88% -> 12,53%`** (`PU_M10`) và **`72,83% -> 20,15%`** (`PU_F10`).
   - **`326` file tuổi 30 bị trống `script_reference`:** Gồm `301` câu mã `T01..T25` và **`25` file `Male 30` (`Mơ Nướng`..`Mơ Nướng 25`)** — kết quả GPU PhoASR đạt **`12,38%` WER** khi khớp đúng theo thứ tự `T01..T25`.
   - **`20` file `Lê Hà/Nữ 20/B3` (`C01..C10`)** bị bỏ trống `script_reference`, cùng `178` (+1 = `179`) file thuộc `B7`, `B8`, `M50`, `F50` chưa được đưa vào manifest.
2. **Lệch câu đọc chuẩn `LH_B8__B_09_r.wav` (`WER = 85,7% -> 22,2%`):** File mang tên `B_09_r` nhưng người nói đọc nguyên văn câu `B_08` (*"Em cần nộp phiếu chỉ định ở đâu ạ?"*).
3. **Khác biệt bản chất giữa `_r` và `_n` (`Hình 9A–9B`):**
   - **Đọc chuẩn (`_r`, `n = 750`):** `Median WER = 0,00%`, `Mean WER = 9,89%`, `56,9%` khớp 100%, chỉ `10,3%` (`77` file) lệch `>= 30%`.
   - **Tự nhiên (`_n`, `n = 681`):** `Median WER = 11,11%`, **`Mean WER = 19,97%`**, tới **`25,4%` (`173` file) lệch `>= 30%`** và **`51` câu nói dư `>= +3` từ đệm/biến thể** (so với chỉ `1` câu ở `_r`). Tổng cộng trên tập hợp lệ có **`445` file (`256 _n + 179 _r + 10 _u`) có `word_sim < 0,85`** cần rà soát.
4. **Lỗi đường dẫn Unicode NFD trên Windows (`25` file `Male 30` — đã xử lý ở `D-080`):** Tên file trong CSV ban đầu lưu dạng **NFD** khiến [validate_dataset.py](../../../src/data/stt/validate_dataset.py) báo `25` lỗi `missing audio_path` trên NTFS; toàn bộ đường dẫn manifest hiện đã được chuẩn hóa về **NFC** (`0 errors`).
5. **Chữ số trong văn bản (`76` file hợp lệ):** Các mã phòng/số như `304`, `205`, `112` trong nhãn gốc cần đồng bộ sang dạng đọc tiếng Việt ở văn bản đích khi huấn luyện để tránh phạt sai cross-entropy.
6. **Chênh lệch 19 Intent (`Hình 8A`):** Ý định nhiều nhất (`hoi_phong`: `253`) gấp hơn `10×` ý định hiếm (`ho_tro_di_chuyen`: `23`, `dieu_chinh_am_luong`: `27`).

---

## 5. Yêu cầu Rút ra Chuyển giao cho Giai đoạn III

Mọi phát hiện trên được chuyển thành 5 tiêu chí kỹ thuật bắt buộc cho Giai đoạn III (**Data Preparation** — xem kế hoạch chi tiết tại [00_CRISP_DM_PLAN_AND_FALLBACK.md](00_CRISP_DM_PLAN_AND_FALLBACK.md#giai-đoạn-iii--chuẩn-bị-dữ-liệu-kế-hoạch-chi-tiết-cho-phiên-kế-tiếp)):

1. **Giải mã & Chuẩn hóa Tín hiệu:** Chạy PyAV packet-tolerant decode cho toàn bộ `179` file mới (`B7, B8, M50, F50`) và chuẩn hóa mức âm lượng về `-23 dBFS` (peak `<= -1 dBFS`), kèm kiểm chứng giảm phương sai/skewness sau xử lý.
2. **Vá Sạch Nhãn Xác định & NFC:** Khôi phục toàn bộ `376` nhãn trống/sai (`KID -> K`, `T*`, `Mơ Nướng -> T01..T25`, `B3 C*`), sửa `LH_B8__B_09_r -> B_08`, chuẩn hóa Unicode NFC trên mọi manifest CSV.
3. **Tạo Công cụ Duyệt HTML cho `445` Mẫu Lệch + Nhóm Cắt cụt:** Áp dụng quy trình [ASR_LABEL_HUMAN_FIX_WORKFLOW.md](../../../docs/ASR_LABEL_HUMAN_FIX_WORKFLOW.md) để người nghe chép lại đúng lời nói `_n` (hoặc `drop` các đoạn bị cắt mất chữ/nhiễu không nghe rõ).
4. **Đồng bộ Số học & Tăng cường Nhiễu Online:** Chuyển chữ số (`304`) sang chữ đọc trong nhãn train; dùng tăng cường nhiễu hành lang `0–20 dB SNR` và băng thông thấp để bù đắp `9,5%` mẫu ồn và `14,3%` mẫu mất dải cao.
5. **Chia Tập Chống Rò rỉ Đa chiều:** Tách biệt hoàn toàn `F30_05`, `Giọng clone`, `Nu_C` trùng MD5; đặt `PU_F20_A/B` cùng một split; phân tầng bảo toàn nhóm thiểu số (`Bắc: LH_B2, M50, F50`, `Trẻ em`, `Nam 30`) kèm tập `test_newtext` giữ riêng ~15% mã câu.
