# Report — 0005_explain-robot-still-and-rl-v3

- **Ngày thực hiện:** 2026-12-05
- **Câu hỏi:** Vì sao robot đứng yên khi mở Godot trực tiếp, và weight `RL V3` / bản mới nhất nằm ở đâu?

## 1. Vì sao robot đứng yên khi chỉ chạy Godot (`--path sim_vision\godot`)

1. Chạy thẳng `Godot...exe --path sim_vision\godot` **chỉ bật riêng giao diện Godot**, không bật 4 WebSocket server Python phụ trợ:
   - YOLO + ReID + YuNet (`ws://127.0.0.1:8765`, `sim_vision/python/yolo_server.py`)
   - STT + NLU (`ws://127.0.0.1:8766`, `sim_vision/python/voice/stt_server.py`)
   - TTS (`ws://127.0.0.1:8767`, `sim_vision/python/tts/tts_server.py`)
   - RL Policy (`ws://127.0.0.1:8768`, `sim_vision/python/rl_policy_server.py`)
2. Trong `sim_vision/godot/scripts/main.gd`:
   - Mặc định `use_rl_controller = false` (chỉ bật RL khi nhận tham số `--controller=rl` hoặc `--rl`).
   - Với chế độ mặc định (FSM), `_on_connection_changed(false)` ép `robot.set_command(0.0, 0.0)`; cả `_on_detections()` (dòng 1412) và `_process()` (dòng 291, điều kiện `if _connected`) đều không chạy `_controller.step()` khi chưa kết nối YOLO server.
   - Với chế độ RL, `_step_policy()` (dòng 461, 520) chỉ chạy khi `_policy_active()` (`RLPolicyClient` kết nối tới `ws://127.0.0.1:8768`).
   - Còn các NPC đi lại độc lập bên trong GDScript (`Human` / `HospitalNpc`), không phụ thuộc server Python nên vẫn đi bình thường.

## 2. Vị trí Weight RL V3 & phiên bản mới nhất trên máy / git

Toàn bộ trọng số RL đã có sẵn trong `experiments/checkpoints/` và **nhánh hiện tại `feat/custom-npc` đã chứa đầy đủ các commit mới nhất của `origin/main` (bao gồm PR #5 `feat/rl-v3-engagement`)**:

| File checkpoint | Kích thước | Obs / Act | Ý nghĩa phiên bản | Khuyên dùng |
|---|---:|---|---|---|
| `experiments/checkpoints/PPOHospital-EngageV3_best.pt` | `0.578 MB` (`606,583 B`) | `59-D` / `4-D` | **RL V3 Vòng 12 (mới nhất & tốt nhất)**: train trực tiếp trong Godot từ 11c, checkpoint cập nhật `u52` (`ep=98`, `steps=213,083`, `eval_score=29.0`, điểm Godot tb `+25.9`, `sha1: 4718919c...` khớp `docs/RL_V3_DESIGN.md`) | **Mới nhất / Dùng qua `--policy v3`** |
| `experiments/checkpoints/PPOHospital-EngageV3_round12_godot_u83.pt` | `0.578 MB` | `59-D` / `4-D` | Vòng 12 cập nhật cuối `u83` (`ep=157`, `steps=339,969`, điểm Godot `+20.0`, thấp hơn `u52`) | Để đối chứng |
| `experiments/checkpoints/PPOHospital-EngageV3_round11c_59d.pt` | `0.578 MB` | `59-D` / `4-D` | Vòng 11c train trong env Python (`ep=800`, điểm Godot `+0.4`) | Bản cũ hơn |
| `experiments/checkpoints/PPOHospital-EngageV3_round10_45d.pt` | `0.537 MB` | `45-D` / `4-D` | Vòng 10 (tự chờ bệnh nhân, chưa quay lại hỏi) | Bản cũ hơn |
| `experiments/checkpoints/PPOHospital-EngageV3_round9_45d.pt` | `0.537 MB` | `45-D` / `4-D` | Vòng 9 | Bản cũ hơn |
| `experiments/checkpoints/PPOHospital-EngageV3_round8_35d.pt` | `0.507 MB` | `35-D` / `4-D` | Vòng 8 | Bản cũ hơn |
| `experiments/checkpoints/PPOHospital-EngageV3_round3_31d.pt` | `0.498 MB` | `32-D` / `4-D` | Vòng 3 | Bản cũ hơn |
| `experiments/checkpoints/PPOHospital-PureVisionV2_best.pt` | `0.463 MB` | `21-D` / `2-D` | RL V2 (mặc định nếu chỉ truyền `--controller rl` mà không truyền `--policy v3`) | Bản V2 (`--policy v2`) |

> **Lưu ý:** Nếu chỉ chạy `python run_simulation.py --controller rl` mà **không** thêm `--policy v3`, `run_simulation.py` + `rl_policy_server.py` sẽ nạp mặc định bản V2 (`PPOHospital-PureVisionV2_best.pt`). Muốn dùng đúng bản RL V3 mới nhất cần truyền `--policy v3` (hoặc `--rl-checkpoint experiments/checkpoints/PPOHospital-EngageV3_best.pt`).

## 3. Lệnh chạy đầy đủ (Robot tự chạy bằng RL V3 mới nhất)

```powershell
python run_simulation.py --controller rl --policy v3
```
*(Trường hợp muốn chắc chắn chọn đúng bản GUI / console Godot: thêm `--godot "D:\GODOT\Godot_v4.7.2-stable_mono_win64\Godot_v4.7.2-stable_mono_win64.exe"`.)*
