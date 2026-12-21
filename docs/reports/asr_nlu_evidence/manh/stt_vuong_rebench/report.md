# So sánh: STT cũ + PhoBERT vs STT mới (`TDV/PhoASR-whisper-small-hospital-vi`) + PhoBERT

[STATUS: ARCHIVED]

- Tập test: **1,440 mẫu** (40 clip `ref_verified=True` × 36 điều kiện khoảng cách/SNR/ồn, cùng `seed=0`).
- PhoBERT: `models_finetuned/phobert-intent` (v2, 2026-11-14, ngưỡng 0.6).
- Trên `test_ref.csv` sạch (95 câu): PhoBERT Acc = **98.9%**, Macro-F1 = **0.994**.

## 1. Tổng hợp toàn tập (n = 1,440)

| Pipeline | STT WER | STT CER | NLU Accuracy | NLU Macro-F1 [95% CI] | Recall `cap_cuu` (n=72) | Tỉ lệ clarify |
| :-- | --: | --: | --: | :-- | --: | --: |
| **STT cũ + PhoBERT** | 16.3% | 12.0% | 88.6% | 0.906 [0.890, 0.921] | 79.2% (72) | 2.5% |
| **STT mới + PhoBERT** | 7.1% | 6.0% | 97.4% | 0.977 [0.968, 0.985] | 97.2% (72) | 0.2% |
| **STT cũ + Luật** | 16.3% | 12.0% | 86.3% | 0.917 [0.902, 0.929] | 76.4% (72) | 12.1% |
| **STT mới + Luật** | 7.1% | 6.0% | 96.8% | 0.972 [0.962, 0.980] | 97.2% (72) | 0.8% |

**McNemar (STT cũ+BERT vs STT mới+BERT)**: cũ đúng / mới sai (`b`) = **8**, cũ sai / mới đúng (`c`) = **135**, `p = 5.85e-26`.

## 2. Theo mức nhiễu (SNR)

| SNR | n | WER cũ | WER mới | Acc cũ+BERT | Acc mới+BERT | F1 cũ+BERT | F1 mới+BERT | Recall `cap_cuu` cũ→mới | McNemar b/c, p |
| :-- | --: | --: | --: | --: | --: | --: | --: | --: | --: |
| sạch | 160 | 5.4% | 3.4% | 100.0% | 100.0% | 1.000 | 1.000 | 100.0% → 100.0% | 0/0, 1 |
| 30 dB | 320 | 5.9% | 3.3% | 98.4% | 100.0% | 0.988 | 1.000 | 75.0% → 100.0% | 0/5, 0.0625 |
| 20 dB | 320 | 7.5% | 3.4% | 96.6% | 100.0% | 0.975 | 1.000 | 81.2% → 100.0% | 0/11, 0.000977 |
| 10 dB | 320 | 18.7% | 5.0% | 84.4% | 98.1% | 0.864 | 0.979 | 81.2% → 100.0% | 3/47, 1.19e-09 |
| 5 dB | 320 | 38.4% | 18.7% | 69.4% | 90.3% | 0.741 | 0.917 | 68.8% → 87.5% | 5/72, 5.42e-14 |

## 3. Theo khoảng cách

| Khoảng cách | n | WER cũ | WER mới | Acc cũ+BERT | Acc mới+BERT | F1 cũ+BERT | F1 mới+BERT | Recall `cap_cuu` cũ→mới |
| :-- | --: | --: | --: | --: | --: | --: | --: | --: |
| 0.5 m | 360 | 6.8% | 3.3% | 96.9% | 99.7% | 0.981 | 0.999 | 88.9% → 100.0% |
| 1 m | 360 | 8.8% | 3.5% | 95.8% | 99.4% | 0.973 | 0.994 | 94.4% → 100.0% |
| 2 m | 360 | 18.7% | 6.8% | 86.1% | 98.1% | 0.887 | 0.981 | 66.7% → 94.4% |
| 3 m | 360 | 30.8% | 15.0% | 75.6% | 92.5% | 0.781 | 0.934 | 66.7% → 94.4% |

## 4. Theo loại nhiễu

| Loại ồn | n | WER cũ | WER mới | Acc cũ+BERT | Acc mới+BERT | F1 cũ+BERT | F1 mới+BERT |
| :-- | --: | --: | --: | --: | --: | --: | --: |
| babble | 640 | 21.8% | 11.2% | 85.0% | 95.2% | 0.871 | 0.957 |
| none | 160 | 5.4% | 3.4% | 100.0% | 100.0% | 1.000 | 1.000 |
| white | 640 | 13.4% | 4.0% | 89.4% | 99.1% | 0.917 | 0.991 |

## 5. F1 từng lớp (STT cũ+BERT vs STT mới+BERT)

| Intent | n | F1 cũ+BERT | F1 mới+BERT | Chênh lệch |
| :-- | --: | --: | --: | --: |
| bao_hiem | 72 | 0.964 | 0.986 | +0.022 |
| cam_on | 72 | 0.932 | 0.993 | +0.061 |
| cap_cuu | 72 | 0.844 | 0.979 | +0.135 |
| dan_duong | 72 | 0.952 | 0.966 | +0.014 |
| dang_ky_kham | 72 | 0.986 | 1.000 | +0.014 |
| dieu_chinh_toc_do | 72 | 0.943 | 0.986 | +0.043 |
| dung_lai | 36 | 0.899 | 0.959 | +0.060 |
| gap_nhan_vien | 72 | 0.878 | 0.965 | +0.087 |
| ho_tro_di_chuyen | 36 | 0.827 | 0.971 | +0.145 |
| hoi_khoa | 180 | 0.855 | 0.964 | +0.109 |
| hoi_phong | 252 | 0.887 | 0.974 | +0.087 |
| khong_ho_tro | 36 | 0.889 | 0.971 | +0.083 |
| nha_thuoc | 72 | 0.957 | 0.979 | +0.022 |
| thanh_toan | 108 | 0.838 | 0.977 | +0.139 |
| thoi_gian_cho | 72 | 0.972 | 0.993 | +0.021 |
| tien_ich | 108 | 0.872 | 0.977 | +0.105 |
| tiep_tuc | 36 | 0.907 | 0.971 | +0.065 |

## 6. Phân tích ca thay đổi & lỗi còn lại
- STT mới **cứu đúng** (cũ sai → mới đúng): **135** câu
- STT mới **làm hỏng** (cũ đúng → mới sai): **8** câu
- Cả hai cùng sai: **29** câu

### Top clip bị sai nhiều nhất trên STT mới + BERT:
- `A_07_r` (hoi_phong, sai **4/36**): gốc *"Phòng khám số 205 đi đường nào?"* → STT mới vd: *"Phòng khám số hai trăm linh năm đi đường nặng"* → BERT đoán `hoi_khoa`
- `A_04_r` (bao_hiem, sai **2/36**): gốc *"Mình quên mang thẻ bảo hiểm, dùng căn cước công dân được không?"* → STT mới vd: *"Bố mình qua phiền thuộc hệ thống hệ, dùng căn cước công dân được không?"* → BERT đoán `thanh_toan`
- `A_20_r` (ho_tro_di_chuyen, sai **2/36**): gốc *"Bố mình đi lại hơi khó, bệnh viện có cho mượn xe lăn không?"* → STT mới vd: *"Bố mình ăn đồ ăn khó, bệnh viện có cho mượn khám không?"* → BERT đoán `tien_ich`
- `A_C05_r` (thanh_toan, sai **2/36**): gốc *"Quầy thu ngân ở đâu?"* → STT mới vd: *"Quầy thuộc khoa xưa hôm nay lên đường"* → BERT đoán `unknown`
- `A_C02_r` (hoi_khoa, sai **2/36**): gốc *"Khoa nhi ở tầng mấy?"* → STT mới vd: *"Quà nhi ở tầng mấy?"* → BERT đoán `hoi_phong`
- `A_27_r` (gap_nhan_vien, sai **2/36**): gốc *"Mình muốn gặp nhân viên hướng dẫn."* → STT mới vd: *"Dạ, khoa cấp cứu gặp nhân viên giữ"* → BERT đoán `cap_cuu`
- `A_26_r` (cap_cuu, sai **2/36**): gốc *"Khoa cấp cứu ở đâu?"* → STT mới vd: *"Khoa căn cứ ở đâu?"* → BERT đoán `hoi_phong`
- `A_24_r` (tiep_tuc, sai **2/36**): gốc *"Được rồi, đi tiếp đi."* → STT mới vd: *"Cũng được rồi, thang máy gần đây"* → BERT đoán `tien_ich`
