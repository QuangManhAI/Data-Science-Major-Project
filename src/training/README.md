# src/training — Môi trường và train RL

Policy đang dùng là **Engage V3** (59 observation, 4 action). Mỗi lớp môi trường kế thừa lớp trước:

`HospitalShiftEnv` → `HospitalVisualShiftEnv` → `HospitalPureVisionEnv` (V1) → `HospitalPureVisionV2Env` (V2) → `HospitalEngageV3Env` (V3)

Vì vậy các file `hospital_env*.py` cũ vẫn cần cho V3, không xóa được.

| Nhóm | File |
|---|---|
| Môi trường | `hospital_env.py`, `hospital_env_vision.py`, `hospital_env_pure_vision.py`, `hospital_env_pure_vision_v2.py`, `hospital_env_engage_v3.py` |
| Phần dùng chung | `camera_vision_model.py` (camera), `local_memory.py` (trí nhớ), `layout_gen.py` (bản đồ ngẫu nhiên), `hospital_layout*.json` (bản đồ) |
| Train V2 | `train_pure_vision_v2.py` |
| Train V3 (Python 2D) | `train_engage_v3.py` (vòng đầu, từ trọng số V2), `train_engage_v3_skills.py` (từ vòng 9) |
| Train V3 (Godot) | `train_godot_v3.py`, `godot_reward.py` |
| Đánh giá | `eval_engage_v3.py` |
| [legacy/](legacy) | Trainer trước V2, giữ để tái lập kết quả cũ |

Chỉ train bằng các script này, không train trong notebook
([LOGGING_CHECKPOINT_RULES.md](../../agents/rules/LOGGING_CHECKPOINT_RULES.md)).
Thiết kế và kết quả từng vòng: [docs/RL_V3_DESIGN.md](../../docs/RL_V3_DESIGN.md).
