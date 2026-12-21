# Đo nhận diện đúng người trên camera robot (Godot)

[STATUS: COMPLETED]

Ghi nhớ từ 1 frame / người (lúc nói chuyện: đứng, nhìn thẳng, 2.0 m). 10 người, 1232 frame, 1218 frame thử. Đúng = giống người đã ghi nhớ hơn 9 người còn lại.

## Phát hiện (YOLO của robot, lớp patient/doctor) và mặt (YuNet) theo khoảng cách

| Khoảng cách (m) | YOLO thấy người | Thấy mặt (khi nhìn trước) | Cỡ mặt (px) |
|---|---|---|---|
| 1.0 | 100% | 100% | 73 |
| 1.5 | 100% | 100% | 46 |
| 2.0 | 100% | 100% | 34 |
| 3.0 | 100% | 100% | 21 |
| 4.0 | 100% | 91% | 14 |
| 5.0 | 100% | 68% | 12 |
| 6.0 | 98% | 17% | 9 |

## Tỉ lệ bám đúng người theo khoảng cách

| Khoảng cách (m) | Toàn thân OSNet x0_25 | n |
|---|---|---|
| 1.0 | 85% | 176 |
| 1.5 | 91% | 176 |
| 2.0 | 92% | 165 |
| 3.0 | 91% | 176 |
| 4.0 | 90% | 176 |
| 5.0 | 89% | 176 |
| 6.0 | 87% | 173 |

## Tỉ lệ bám đúng người theo hướng nhìn

| Hướng | Toàn thân OSNet x0_25 | n |
|---|---|---|
| ngang (90°) | 88% | 305 |
| sau (135–180°) | 89% | 462 |
| trước (0–45°) | 91% | 451 |

## Tình huống dẫn đường (bệnh nhân đi phía trước, quay lưng, 1–3 m)

| Cách | Bám đúng |
|---|---|
| Toàn thân OSNet x0_25 | 89% (n=132) |

## Ngưỡng chấp nhận (lúc chạy: không box nào vượt ngưỡng ➔ coi như mất dấu, không bám người lạ)

Ngưỡng = phân vị 99% điểm giống của người lạ giống nhất ➔ ≤ 1% frame nhận nhầm người lạ.

| Model | Ngưỡng cosine | Nhận đúng người (≥ ngưỡng) | Nhận đúng, lúc quay lưng 1–3 m |
|---|---|---|---|
| OSNet x0_25 | 0.88 | 19% | 8% |

## Theo từng người (toàn thân)

| Người | OSNet x0_25 | Hay nhầm với (x0_25) |
|---|---|---|
| human_m06 | 28% | patient_m02 |
| medical_doctor | 99% | medical_nurse |
| medical_nurse | 96% | medical_doctor |
| patient_elder_f09 | 100% | – |
| patient_elder_m03 | 96% | patient_elder_f09 |
| patient_elder_m14 | 99% | patient_elder_f09 |
| patient_f02 | 97% | human_m06 |
| patient_f08 | 100% | – |
| patient_m02 | 68% | human_m06 |
| patient_m05 | 100% | – |
| vuong | 100% | – |

---

# Đo nhận diện đúng người trên camera robot (Godot)

Ghi nhớ từ 2 frame / người (lúc nói chuyện nhìn thẳng + lúc vừa quay lưng đi theo robot, 2.0 m). 10 người, 1232 frame, 1207 frame thử. Đúng = giống người đã ghi nhớ hơn 9 người còn lại.

## Phát hiện (YOLO của robot, lớp patient/doctor) và mặt (YuNet) theo khoảng cách

| Khoảng cách (m) | YOLO thấy người | Thấy mặt (khi nhìn trước) | Cỡ mặt (px) |
|---|---|---|---|
| 1.0 | 100% | 100% | 73 |
| 1.5 | 100% | 100% | 46 |
| 2.0 | 100% | 100% | 34 |
| 3.0 | 100% | 100% | 21 |
| 4.0 | 100% | 91% | 14 |
| 5.0 | 100% | 68% | 12 |
| 6.0 | 98% | 17% | 9 |

## Tỉ lệ bám đúng người theo khoảng cách

| Khoảng cách (m) | Toàn thân OSNet x0_25 | n |
|---|---|---|
| 1.0 | 88% | 176 |
| 1.5 | 93% | 176 |
| 2.0 | 89% | 154 |
| 3.0 | 90% | 176 |
| 4.0 | 91% | 176 |
| 5.0 | 91% | 176 |
| 6.0 | 89% | 173 |

## Tỉ lệ bám đúng người theo hướng nhìn

| Hướng | Toàn thân OSNet x0_25 | n |
|---|---|---|
| ngang (90°) | 91% | 305 |
| sau (135–180°) | 90% | 451 |
| trước (0–45°) | 90% | 451 |

## Tình huống dẫn đường (bệnh nhân đi phía trước, quay lưng, 1–3 m)

| Cách | Bám đúng |
|---|---|
| Toàn thân OSNet x0_25 | 88% (n=132) |

## Ngưỡng chấp nhận (lúc chạy: không box nào vượt ngưỡng ➔ coi như mất dấu, không bám người lạ)

Ngưỡng = phân vị 99% điểm giống của người lạ giống nhất ➔ ≤ 1% frame nhận nhầm người lạ.

| Model | Ngưỡng cosine | Nhận đúng người (≥ ngưỡng) | Nhận đúng, lúc quay lưng 1–3 m |
|---|---|---|---|
| OSNet x0_25 | 0.92 | 13% | 36% |

## Theo từng người (toàn thân)

| Người | OSNet x0_25 | Hay nhầm với (x0_25) |
|---|---|---|
| human_m06 | 33% | patient_m02 |
| medical_doctor | 99% | medical_nurse |
| medical_nurse | 97% | medical_doctor |
| patient_elder_f09 | 100% | – |
| patient_elder_m03 | 99% | patient_elder_f09 |
| patient_elder_m14 | 99% | patient_elder_f09 |
| patient_f02 | 96% | human_m06 |
| patient_f08 | 100% | – |
| patient_m02 | 68% | human_m06 |
| patient_m05 | 100% | – |
| vuong | 100% | – |
