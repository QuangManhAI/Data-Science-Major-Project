# 01_BUSINESS_UNDERSTANDING.md — Giai đoạn I CRISP-DM: Thấu hiểu Nghiệp vụ Robot Trợ lý Bệnh viện

- **Motivation/Background**: Hiệu quả của mô hình Nhận dạng Giọng nói Tiếng Việt (STT) trong dự án Robot trợ lý dẫn đường bệnh viện không chỉ được đo bằng sai số từ thuần túy, mà phụ thuộc trực tiếp vào bối cảnh tương tác người–robot (HRI) tại hành lang bệnh viện, đặc thù người bệnh dễ tổn thương và hợp đồng dữ liệu với các module NLU/RL/TTS phía sau.
- **Purpose**: Chuẩn hóa toàn bộ yêu cầu nghiệp vụ của hệ thống tương tác giọng nói trong bệnh viện thành bài toán khai phá dữ liệu, ma trận chi phí sai số bất đối xứng, các ngưỡng nghiệm thu định lượng (KPIs) và lộ trình tiền xử lý dữ liệu âm thanh cần thiết.
- **Overview Pipeline**: Phân tích tài liệu đề cương dự án ([Đề cương đồ án](../../../docs/%C4%90%E1%BB%81%20c%C6%B0%C6%A1ng%20%C4%91%E1%BB%93%20%C3%A1n%20Robot%20tr%E1%BB%A3%20l%C3%BD%20d%E1%BA%ABn%20%C4%91%C6%B0%E1%BB%9Dng%20b%E1%BB%87nh%20vi%E1%BB%87n.md)), bản đồ bệnh viện ([hospital_map.json](../../../sim_vision/python/voice/hospital_map.json)), thống kê ý định NLU ([stats.md](../../../data/nlu/stats.md)), kiến trúc dịch vụ STT ([stt_server.py](../../../sim_vision/python/voice/stt_server.py)) và hiện trạng dữ liệu thu thập ([AUDIO_DATA_STATE_SUMMARY.md](../../../docs/AUDIO_DATA_STATE_SUMMARY.md)).
- **Detailed Plan**: §1 Bối cảnh Thực tiễn & Nỗi đau Vận hành; §2 Kiến trúc Tích hợp Voice AI trong Hệ thống Đa tầng; §3 Ma trận Rủi ro & Chi phí Sai số Bất đối xứng; §4 Chuyển hóa Mục tiêu Nghiệp vụ sang KPIs Khai phá Dữ liệu; §5 Vai trò của Tiền xử lý Dữ liệu Âm thanh trong Chuỗi CRISP-DM.
- **References**: [MD_CONVENTION.md](../../../agents/rules/MD_CONVENTION.md), [00_CRISP_DM_PLAN_AND_FALLBACK.md](00_CRISP_DM_PLAN_AND_FALLBACK.md), [Đề cương đồ án](../../../docs/%C4%90%E1%BB%81%20c%C6%B0%C6%A1ng%20%C4%91%E1%BB%93%20%C3%A1n%20Robot%20tr%E1%BB%A3%20l%C3%BD%20d%E1%BA%ABn%20%C4%91%C6%B0%E1%BB%9Dng%20b%E1%BB%87nh%20vi%E1%BB%87n.md), [hospital_map.json](../../../sim_vision/python/voice/hospital_map.json), [stats.md](../../../data/nlu/stats.md), [stt_server.py](../../../sim_vision/python/voice/stt_server.py), [AUDIO_DATA_STATE_SUMMARY.md](../../../docs/AUDIO_DATA_STATE_SUMMARY.md).
- **Created**: 2026-12-01T07:45:00+07:00
- **Last Updated**: 2026-12-01T07:45:00+07:00

---

[STATUS: COMPLETED]

## Mục lục

- [1. Bối cảnh Thực tiễn & Nỗi đau Vận hành tại Bệnh viện Việt Nam](#1-bối-cảnh-thực-tiễn--nỗi-đau-vận-hành-tại-bệnh-viện-việt-nam)
- [2. Kiến trúc Tích hợp Voice AI trong Hệ sinh thái Robot Dẫn đường Đa tầng](#2-kiến-trúc-tích-hợp-voice-ai-trong-hệ-sinh-thái-robot-dẫn-đường-đa-tầng)
- [3. Ma trận Rủi ro & Chi phí Sai số Bất đối xứng](#3-ma-trận-rủi-ro--chi-phí-sai-số-bất-đối-xứng)
- [4. Chuyển hóa Mục tiêu Nghiệp vụ sang KPIs Khai phá Dữ liệu](#4-chuyển-hóa-mục-tiêu-nghiệp-vụ-sang-kpis-khai-phá-dữ-liệu)
- [5. Vai trò của Tiền xử lý Dữ liệu Âm thanh trong Chuỗi CRISP-DM](#5-vai-trò-của-tiền-xử-lý-dữ-liệu-âm-thanh-trong-chuỗi-crisp-dm)

---

## 1. Bối cảnh Thực tiễn & Nỗi đau Vận hành tại Bệnh viện Việt Nam

Theo [Đề cương đồ án Robot trợ lý dẫn đường bệnh viện](../../../docs/%C4%90%E1%BB%81%20c%C6%B0%C6%A1ng%20%C4%91%E1%BB%93%20%C3%A1n%20Robot%20tr%E1%BB%A3%20l%C3%BD%20d%E1%BA%ABn%20%C4%91%C6%B0%E1%BB%9Dng%20b%E1%BB%87nh%20vi%E1%BB%87n.md), bài toán thực tế tập trung vào việc giảm tải áp lực lặp đi lặp lại tại quầy tiếp đón và hướng dẫn di chuyển trong không gian bệnh viện đa tầng (được kiểm chứng trên môi trường mô phỏng 3D Godot cùng dữ liệu khảo sát thật).

1. **Áp lực quá tải quầy tiếp đón & biển chỉ dẫn:** Bệnh nhân mới đến thường xuyên phải hỏi lại vị trí phòng khám, quầy đăng ký, bảo hiểm y tế (BHYT/VNeID), nhà thuốc và quy trình xét nghiệm.
2. **Nhóm người dùng đa dạng và dễ gặp rào cản công nghệ:**
   - **Người cao tuổi (nhóm tuổi 50–80+):** Khó thao tác trên kiosk cảm ứng, thường nói chậm, âm lượng không đều, đi kèm yêu cầu hỗ trợ di chuyển (`xe lăn`, `đi chậm thôi cháu`).
   - **Trẻ em (khoảng 10 tuổi):** Cao độ giọng (F0) cao, từ vựng thân mật (*"Robot ơi, con bị lạc mẹ rồi"*), dễ bị mô hình huấn luyện trên giọng người lớn nhận diện sai.
   - **Đa dạng vùng miền (Bắc – Trung – Nam):** Sự khác biệt thanh điệu, từ địa phương (*ni, tê, răng, rứa, nghen*) và cách đọc số phòng (*"ba lẻ bốn"* vs. *"ba không bốn"*).
3. **Môi trường âm học khắc nghiệt:** Hành lang bệnh viện có tạp âm nền liên tục (tiếng bước chân, xe đẩy, tiếng nói chuyện chồng lấn, chuông thang máy, máy thở/màn hình theo dõi), làm suy giảm mạnh tỷ số tín hiệu trên nhiễu (SNR) ở khoảng cách micro robot.
4. **Phạm vi giới hạn an toàn (Out-of-Scope):** Robot **không** tư vấn y khoa hay chẩn đoán bệnh; các câu hỏi vượt thẩm quyền (như *"Mình phải nhịn ăn trước khi xét nghiệm không?"*) phải được nhận dạng đúng ngữ cảnh để phân loại vào nhóm `khong_ho_tro` và chuyển hướng phù hợp.

---

## 2. Kiến trúc Tích hợp Voice AI trong Hệ sinh thái Robot Dẫn đường Đa tầng

Trong hệ thống mô phỏng và dịch vụ backend hiện tại ([stt_server.py](../../../sim_vision/python/voice/stt_server.py), [hospital_map.json](../../../sim_vision/python/voice/hospital_map.json), [stats.md](../../../data/nlu/stats.md)), giọng nói bệnh nhân là **tín hiệu kích hoạt quyết định hành vi dẫn đường** cho toàn bộ robot:

```mermaid
flowchart LR
    P["Bệnh nhân / NPC<br/>(Giọng nói 16 kHz)"] --> STT["WebSocket Port 8766<br/>PhoASR-whisper-small<br/>(Chuyển giọng nói → Văn bản)"]
    STT --> NLU["PhoBERT + Rule Slots<br/>(19 Ý định + Trích xuất Thực thể)<br/>hospital_map.json"]
    NLU --> DEC{"Độ tin cậy &<br/>Loại Ý định"}
    DEC -->|"dan_duong / hoi_khoa / hoi_phong<br/>(13 Khoa, 16 Phòng, 12 Tiện ích)"| RL["WebSocket Port 8768<br/>PPO Visual RL Policy<br/>(Dẫn đường 3 tầng + Giữ khoảng cách)"]
    DEC -->|"dieu_chinh_toc_do / dung_lai /<br/>cap_cuu / gap_nhan_vien"| CTRL["Điều khiển Khẩn cấp /<br/>Thay đổi Vận tốc / Gọi Nhân viên"]
    DEC --> TTS["WebSocket Port 8767<br/>VieNeu-TTS v3 Turbo<br/>(Phản hồi bằng giọng nói)"]
```

- **Quy mô không gian nghiệp vụ (`hospital_map.json`):** Hệ thống NLU và dẫn đường cần ánh xạ chính xác các thực thể thuộc **Tầng 0–4**, gồm **13 khoa chuyên môn** (*Tim mạch, Tiêu hóa, Tai mũi họng, Cơ xương khớp, Nhi, Sản, Cấp cứu, Nội tổng quát, Hô hấp, Thần kinh, Da liễu, Mắt, Răng hàm mặt*), **16 phòng chức năng** (kèm mã số phòng như `101, 110, 112, 115, 130, 205, 208, 302, 303, 304, 310...`) và **12 tiện ích công cộng** (*tiếp đón, ưu tiên, BHYT, thu ngân, nhà thuốc, thang máy, nhà vệ sinh, gửi xe, ghế chờ, căng tin, xe lăn*).
- **Không gian ý định NLU ([stats.md](../../../data/nlu/stats.md)):** Gồm **19 lớp ý định nghiệp vụ** (`hoi_khoa`, `hoi_phong`, `dan_duong`, `dang_ky_kham`, `bao_hiem`, `thanh_toan`, `nha_thuoc`, `thoi_gian_cho`, `tien_ich`, `ho_tro_di_chuyen`, `dieu_chinh_toc_do`, `dieu_chinh_am_luong`, `dung_lai`, `tiep_tuc`, `nhac_lai`, `gap_nhan_vien`, `cap_cuu`, `cam_on`, `khong_ho_tro`) cùng lớp `unknown`.

---

## 3. Ma trận Rủi ro & Chi phí Sai số Bất đối xứng

Không phải mọi lỗi nhận dạng (WER) đều gây hậu quả như nhau trong vận hành bệnh viện. Sai số trên câu nói có **tính bất đối xứng rất cao**:

| Mức độ Rủi ro | Nhóm Lỗi Nhận dạng Điển hình | Ví dụ Thực tế Đã Ghi nhận | Hậu quả Nghiệp vụ Trực tiếp |
| :--- | :--- | :--- | :--- |
| **Nghiêm trọng (Critical)** | Sai ý định khẩn cấp / an toàn di chuyển (`cap_cuu`, `dung_lai`, `dieu_chinh_toc_do`) | *"Đi chậm lại giúp tôi"* $\to$ *"là em chết rồi"* | Robot không giảm tốc hoặc bỏ lỡ ca cấp cứu ngất xỉu, đau ngực. |
| **Cao (High)** | Sai tên khoa/phòng hoặc nhầm số phòng/tầng (`304` vs `205`) | *"X-quang"* $\to$ *"ít khoan"* / *"ít quạt"*; *"siêu âm"* $\to$ *"sự ăn"*; *"khoa sản"* $\to$ *"pha sẵn"* | `PhoBERT`/Slot extractor bắt sai đích đến, robot **dẫn bệnh nhân đi nhầm phòng**. |
| **Cao (High)** | Áp đặt câu kịch bản lên lời nói tự nhiên (Hallucination do nhãn `_n` sai) | Nhãn ép theo kịch bản cũ khiến mô hình tự sửa lời nói thật ngoài kịch bản | Robot mất khả năng tổng quát hóa với câu hỏi tự phát của bệnh nhân thật. |
| **Trung bình (Medium)** | Sai dấu thanh / danh từ chung khi giao tiếp | *"mấy"* $\to$ *"máy"*; *"tầng"* $\to$ *"từng"* | Giảm độ tin cậy của bộ phân loại NLU, buộc robot phải hỏi lại nhiều lần (`nhac_lai`). |
| **Thấp (Low)** | Khác biệt từ đệm giao tiếp không đổi nghĩa | *"Cho mình hỏi..."*, *"ờ"*, *"dạ"*, *"nha"*, *"ạ"* | Không làm sai lệch ý định hay phòng ban đích nếu từ khóa cốt lõi được giữ nguyên. |

---

## 4. Chuyển hóa Mục tiêu Nghiệp vụ sang KPIs Khai phá Dữ liệu

Để kết nối yêu cầu HRI phía trên với các vòng lặp CRISP-DM (`Data Understanding`, `Data Preparation`, `Modeling`, `Evaluation`), các mục tiêu nghiệp vụ được lượng hóa thành 6 ngưỡng nghiệm thu bắt buộc:

| Yêu cầu Nghiệp vụ | Chỉ số Khai phá / Mô hình | Baseline Gốc (`PhoASR-whisper-small`) | Ngưỡng Mục tiêu Sau Fine-tune (Acceptance) | Điều kiện Đo lường Bắt buộc |
| :--- | :--- | :---: | :---: | :--- |
| Hiểu chính xác câu hỏi chuẩn & số phòng | **WER Chế độ Đọc rõ (`_r`)** | `13,33%` (trên 405 câu test v1) | **$\le 5,0\%$** | Đo trên tập `test` tách biệt hoàn toàn người nói (speaker-disjoint). |
| Hiểu trung thực lời nói tự nhiên có từ đệm | **WER Chế độ Tự nhiên (`_n`)** | `25,46%` (bị thổi phồng do thiếu nhãn verbatim) | **$\le 10,0\%$** | **Bắt buộc đo trên nhãn chép nguyên văn (`verbatim_transcript`)**, không đo trên nhãn kịch bản giả. |
| Nhận diện đúng khoa, phòng, thủ tục y tế | **Domain Medical Lexicon Recall** | Hay biến dạng (*X-quang, siêu âm, BHYT*) | **$\ge 90,0\%$** | Thống kê tỷ lệ giữ đúng danh sách từ khóa chuyên ngành bệnh viện. |
| Hoạt động ổn định ở hành lang bệnh viện ồn | **WER dưới nhiễu (`SNR < 30 dB`)** | `47,40%` (`LH_A3`) | **$\le 15,0\%$** | Kiểm thử trên ca ồn thật (`LH_A3`) và tập pha nhiễu giả lập `SNR 5–20 dB`. |
| Không học thuộc vẹt 110 câu kịch bản | **Khoảng cách `test_newtext` vs. `test`** | Chênh `~2,9%` (chưa fine-tune) | **Chênh lệch $< 3,0\%$** | Giữ riêng ~15% mã câu chưa từng xuất hiện trong `train`. |
| Phản hồi hội thoại thời gian thực | **Real-Time Factor (RTF)** | `0,054` (MPS) / `0,027` (RTX 4060) | **$< 0,080$** | Suy luận batch hoặc đơn câu trên GPU `RTX 4060 Laptop GPU`. |

---

## 5. Vai trò của Tiền xử lý Dữ liệu Âm thanh trong Chuỗi CRISP-DM

Dữ liệu thô từ giai đoạn thu thập (`1.553` bản ghi đa thiết bị, đa trình duyệt, hai chế độ `_r`/`_n`) **không thể đưa trực tiếp vào mô hình Seq2Seq Transformer (`PhoASR-whisper-small`)** vì 5 nguyên nhân vật lý và thống kê cốt lõi:

1. **Đồng nhất Container & Tần số Lấy mẫu Nyquist (`16 kHz / Mono / PCM-16`):** Bộ trích xuất Log-Mel của Whisper yêu cầu đầu vào đơn kênh `16 kHz` (dải tần hữu ích `0–8 kHz`). File gốc từ WebM/Opus (`48 kHz`), AAC (`48 kHz`) hoặc file gắn nhầm đuôi `.wav` phải được giải mã bền vững ở cấp gói tin qua PyAV và kiểm tra suy hao băng thông (`cutoff_hz`).
2. **Ổn định Động lực học Biên độ (`Loudness Normalization`):** Dữ liệu thực tế ghi nhận mức chênh âm lượng tới **~35 dB** giữa các người nói; nếu không đưa RMS phần có tiếng về mức chuẩn (`-23 dBFS`, giới hạn peak `-1 dBFS`), nhiễu nền ở các bản thu nhỏ tiếng sẽ chiếm tỷ trọng bất thường trong thang động 80 dB của phổ Log-Mel.
3. **Kiểm soát Khoảng lặng & Rủi ro Cắt cụt Biên (`VAD / Truncation QC`):** Khoảng lặng quá dài làm lãng phí cửa sổ 30 giây của bộ mã hóa Whisper, trong khi các bản ghi bị cắt sát cuối (`< 0,1 s`) làm mất âm tiết cuối — biến nhãn đúng thành "nhãn ảo giác" ép mô hình đoán bừa chữ không có trong sóng âm.
4. **Sửa lệch Nhãn–Âm thanh & Chuẩn hóa Chữ viết (Text/Unicode Hygiene):** Khắc phục các lỗi ánh xạ kịch bản (`Trẻ con` gán nhầm kịch bản `A`, tuổi 30 bị trống nhãn, `Mơ Nướng` chưa khớp `T01..T25`, `LH_B8__B_09_r` đọc nhầm câu `B_08`), chuẩn hóa Unicode NFC trên Windows NTFS, đồng bộ chữ số sang cách đọc tiếng Việt, và kiểm duyệt các bản ghi `_n` bằng quy trình Human-in-the-Loop ([ASR_LABEL_HUMAN_FIX_WORKFLOW.md](../../../docs/ASR_LABEL_HUMAN_FIX_WORKFLOW.md)).
5. **Tách tập Chống Rò rỉ đa chiều (`Speaker-Disjoint` + `Prompt-Disjoint` + Loại trừ trùng lặp):** Chặn rò rỉ từ các cặp bản sao MD5 (`Nu_C*` vs. `B_C*_r`), cô lập giọng tổng hợp (`Giọng clone`) và tôn trọng dữ liệu đã rút quyền (`F30_05`).
