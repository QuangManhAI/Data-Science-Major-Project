# Bản đồ code — cần chỉ phần nào thì mở file nào

- **Motivation/Background**: Repo có hơn 200 file code chia ở nhiều thư mục, khó nhớ hết.
- **Purpose**: Tìm nhanh đoạn code của từng phần khi trình bày hoặc bảo trì.
- **Overview Pipeline**: Khởi động → RL → Vision → Giọng nói → Godot → Đánh giá.
- **Detailed Plan**: Mở file ở cột giữa, rồi tìm (Ctrl/Cmd + F) tên hàm ở cột phải. `tests/test_code_map.py` kiểm tra mọi file và tên hàm trong các bảng còn tồn tại.
- **References**: [README.md](../README.md), [scripts/README.md](../scripts/README.md), [src/training/README.md](../src/training/README.md)
- **Created**: 2026-12-24T21:00:00+07:00
- **Last Updated**: 2026-12-24T21:00:00+07:00

---

## 1. Luồng chạy của hệ thống

```text
run_simulation.py ─ mở 4 server Python + Godot
Camera Godot ─► yolo_server (:8765) ─► box người, mặt, ReID ─┐
Giọng nói    ─► stt_server  (:8766) ─► chữ, ý định, câu đáp  ├─► main.gd
Câu đáp      ─► tts_server  (:8767) ─► âm thanh              │
Trạng thái   ─► rl_policy_server (:8768) ─► v, ω, pitch, ask ┘─► robot.gd
```

| Cần chỉ | File | Tìm |
|---|---|---|
| Khởi động toàn bộ | [run_simulation.py](../run_simulation.py) | `main`, `wait_for_ws` |
| Vòng lặp chính của mô phỏng | [main.gd](../sim_vision/godot/scripts/main.gd) | `_physics_process`, `_step_policy` |

## 2. Reinforcement Learning

| Cần chỉ | File | Tìm |
|---|---|---|
| Mạng PPO actor-critic | [ppo_agent.py](../src/models/ppo_agent.py) | `PPOHospitalAgent`, `get_action_and_value` |
| Đổi action [−1, 1] ra m/s, rad/s | [ppo_agent.py](../src/models/ppo_agent.py) | `decode_action` |
| Môi trường gốc: bản đồ, tường, tìm đường | [hospital_env.py](../src/training/hospital_env.py) | `HospitalShiftEnv`, `NavGrid`, `set_active_layout` |
| **V2**: observation 21 chiều và reward | [hospital_env_pure_vision_v2.py](../src/training/hospital_env_pure_vision_v2.py) | `HospitalPureVisionV2Env`, `_get_obs`, `step` |
| **V3**: observation 59 chiều | [hospital_env_engage_v3.py](../src/training/hospital_env_engage_v3.py) | `OBS_DIM_V3`, `_get_obs` |
| **V3**: action 4 chiều và reward | [hospital_env_engage_v3.py](../src/training/hospital_env_engage_v3.py) | `ACT_DIM_V3`, `step`, `_ask` |
| Trí nhớ vật cản, người, bệnh nhân | [local_memory.py](../src/training/local_memory.py) | `ObstacleMemory`, `person_slots`, `PatientTrack` |
| Train V3 từ trọng số V2 | [train_engage_v3.py](../src/training/train_engage_v3.py) | `warm_start_from_v2`, `train` |
| Bài tập kỹ năng, nhiều bản đồ | [train_engage_v3_skills.py](../src/training/train_engage_v3_skills.py) | `rollout`, `evaluate`, `train` |
| Sinh bản đồ bệnh viện ngẫu nhiên | [layout_gen.py](../src/training/layout_gen.py) | `generate`, `check_active_layout` |
| Train ngay trong Godot | [train_godot_v3.py](../src/training/train_godot_v3.py) | `GodotTrainer`, `update` |
| Reward khi train trong Godot | [godot_reward.py](../src/training/godot_reward.py) | `GodotReward`, `episode_score` |
| Policy điều khiển robot lúc chạy | [rl_policy_server.py](../sim_vision/python/rl_policy_server.py) | `PolicyRunner`, `observe`, `respond` |
| Depth từ LiDAR và camera | [robot.gd](../sim_vision/godot/scripts/robot.gd) | `get_depth_readings` |

## 3. Vision và nhận diện người

| Cần chỉ | File | Tìm |
|---|---|---|
| Chọn detector (T2b → M2 → v6) | [detector.py](../sim_vision/python/detector.py) | `resolve_model_path`, `YoloDetector` |
| Server nhận ảnh, trả box | [yolo_server.py](../sim_vision/python/yolo_server.py) | `process_message` |
| Nhận mặt và ReID | [reid_service.py](../sim_vision/python/identity/reid_service.py) | `ReidAugmenter`, `augment` |
| Model YuNet, SFace, OSNet | [models.py](../sim_vision/python/identity/models.py) | `FaceModel`, `ReidModel` |
| Nhớ đúng bệnh nhân đang dẫn | [patient_identity.gd](../sim_vision/godot/scripts/patient_identity.gd) | |
| Chia dữ liệu ảnh thật, tránh rò rỉ | [real_split.py](../scripts/vision/real_split.py) | `dhash` |
| Fine-tune detector (R2, M2, T2b) | [real_train.py](../scripts/vision/real_train.py) | |
| Chấm mAP trên ảnh thật và ảnh sim | [real_eval.py](../scripts/vision/real_eval.py) | `gt_of` |

## 4. Giọng nói: STT → NLU → TTS

| Cần chỉ | File | Tìm |
|---|---|---|
| Server nhận giọng nói | [stt_server.py](../sim_vision/python/voice/stt_server.py) | `SttService`, `build_transcriber` |
| Model Gipformer | [gipformer_transcriber.py](../sim_vision/python/voice/gipformer_transcriber.py) | `GipformerTranscriber` |
| Model PhoASR / PhoWhisper | [transcriber.py](../sim_vision/python/voice/transcriber.py) | `PhoWhisperTranscriber` |
| Trộn tiếng ồn bệnh viện | [audio_sim.py](../sim_vision/python/voice/audio_sim.py) | |
| Hiểu ý định, ưu tiên cấp cứu | [nlu.py](../sim_vision/python/nlu/nlu.py) | `understand`, `emergency_rule` |
| Ý định bằng PhoBERT | [phobert_intent.py](../sim_vision/python/nlu/phobert_intent.py) | `PhoBertIntent` |
| Ý định bằng luật | [intent.py](../sim_vision/python/voice/intent.py) | `classify` |
| Lấy số phòng, tên khoa | [slots.py](../sim_vision/python/nlu/slots.py) | `extract` |
| Quyết định trả lời hay hỏi lại | [policy.py](../sim_vision/python/nlu/policy.py) | `decide` |
| Đọc câu trả lời | [tts_engine.py](../sim_vision/python/tts/tts_engine.py) | `VieneuEngine`, `Synthesizer` |
| Fine-tune ASR | [train_asr_finetune.py](../scripts/asr/train_asr_finetune.py) | |
| Fine-tune PhoBERT | [train_phobert.py](../sim_vision/python/nlu/train_phobert.py) | |

## 5. Mô phỏng Godot (Digital Twin)

| Cần chỉ | File | Tìm |
|---|---|---|
| Hội thoại một lượt | [dialogue_manager.gd](../sim_vision/godot/scripts/dialogue_manager.gd) | |
| Bắt đầu, theo dõi, kết thúc dẫn đường | [main.gd](../sim_vision/godot/scripts/main.gd) | `_begin_escort_hri`, `_update_escort_hri`, `_finish_escort` |
| Đi thang máy | [main.gd](../sim_vision/godot/scripts/main.gd) | `_execute_elevator_transit` |
| Quan sát tương tác gửi cho V3 | [main.gd](../sim_vision/godot/scripts/main.gd) | `_v3_features`, `_on_policy_engage` |
| Luật quay về người nói (không phải RL) | [main.gd](../sim_vision/godot/scripts/main.gd) | `_face_speaker` |
| Chặn an toàn | [main.gd](../sim_vision/godot/scripts/main.gd) | `apply_safety` |
| Chuyển động robot | [robot.gd](../sim_vision/godot/scripts/robot.gd) | |
| Bệnh nhân, bác sĩ, điều dưỡng | [hospital_npc.gd](../sim_vision/godot/scripts/hospital_npc.gd) | |
| Gắn đầu quét người thật | [npc_face.gd](../sim_vision/godot/scripts/npc_face.gd) | `has_scan_head` |
| Dựng 3D từ bản quét | [scan_to_tu.py](../sim_vision/python/identity/scan/scan_to_tu.py) | |

## 6. Đánh giá và kết quả

| Cần chỉ | File | Tìm |
|---|---|---|
| Đánh giá trọn ca trong Godot | [eval_godot_escort.py](../scripts/rl/eval_godot_escort.py) | |
| So luật viết tay với V3 | [eval_engage_v3.py](../src/training/eval_engage_v3.py) | `main` |
| So detector với cùng policy (EXP-02) | [run_benchmark.py](../experiments/vision_rl_benchmark/run_benchmark.py) | |
| Kết quả EXP-03 | [EXP_03](experiments/EXP_03_RL_DETECTOR_PAIRED_EVAL.md) | |
| Các vòng train V3 | [RL_V3_DESIGN.md](RL_V3_DESIGN.md) | |
| Test Python | [tests/](../tests), [sim_vision/python/tests/](../sim_vision/python/tests) | |
| Test Godot | [sim_vision/godot/tests/](../sim_vision/godot/tests) | |
