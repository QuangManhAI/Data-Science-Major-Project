# SETUP_FROM_HF.md — Dựng và Chạy Sim Robot Bệnh Viện trên Máy Mới (Từ Hugging Face)

- **Motivation/Background**: Toàn bộ trọng số model nặng (YOLO26n, RL Engage V3, YuNet/OSNet, PhoASR, PhoBERT NLU, VnCoreNLP, VieNeu-TTS, MOSS codec) và 1.669 file giọng NPC không được commit vào Git nên máy mới cần một quy trình tải đồng bộ từ Hugging Face.
- **Purpose**: Hướng dẫn từng bước từ máy trống để tải toàn bộ model/âm thanh từ Hugging Face (`ManhQuangAI/Robot-tics`), cài môi trường Python/Godot 4.7.2, kiểm thử và chạy `run_simulation.py` với policy RL Engage V3 (`59-D`).
- **Overview Pipeline**: Cài phần mềm hệ thống (Python 3.12, Godot 4.7.2, JDK 17) → clone nhánh `antigravity` → tạo `.venv` & `.venv-tts` → `hf download` vào gốc repo → `voice.sync_voices` → import Godot → chạy `pytest`/GUT & `run_simulation.py --controller rl --policy v3 --nlu phobert`.
- **Detailed Plan**: §0 Nguồn & bảng đường dẫn model; §1 Phần mềm hệ thống; §2 Lấy code; §3 Hai môi trường Python; §4 Tải model + giọng NPC từ HF; §5 Chuẩn bị giọng NPC cho Godot; §6 Import project Godot; §7 Kiểm thử; §8 Chạy sim & kiểm tra V3 `59-D`; §9 Lỗi thường gặp; §10 Lưu ý Windows.
- **References**: [`README.md`](README.md), [`SETUP.md`](SETUP.md), [`docs/RL_V3_DESIGN.md`](docs/RL_V3_DESIGN.md), [`run_simulation.py`](run_simulation.py), [`sim_vision/python/nlu/config.py`](sim_vision/python/nlu/config.py), [`sim_vision/python/rl_policy_server.py`](sim_vision/python/rl_policy_server.py).
- **Created**: 2026-11-11T06:05:55+07:00
- **Last Updated**: 2026-12-10T18:05:00+07:00

---

[STATUS: ACTIVE]

Mục tiêu: từ một máy trống, tại **thư mục gốc repo** (`Robo-helper-in-Hospital`), tải toàn bộ model + giọng NPC từ Hugging Face (`ManhQuangAI/Robot-tics`, private) và chạy [`run_simulation.py`](run_simulation.py) với robot RL Engage V3 (`59-D`) dẫn bệnh nhân.

Làm tuần tự. Mỗi bước có lệnh **kiểm tra**; chỉ sang bước sau khi kiểm tra ra đúng kết quả mong đợi.
Mọi lệnh chạy từ thư mục gốc repo, trừ khi ghi khác. Ví dụ bên dưới dùng macOS/Linux; Windows xem [§10. Windows](#10-windows).

---

## 0. Những gì có sẵn ở đâu

| Thứ | Nguồn |
|---|---|
| Code | GitHub `QuangManhAI/Data-Science-Major-Project`, nhánh **`antigravity`** |
| Model (YOLO26n, RL, STT, PhoBERT, VnCoreNLP, TTS, codec) | HF `ManhQuangAI/Robot-tics` (private) |
| Giọng NPC + manifest, âm nền bệnh viện, cache TTS | HF `ManhQuangAI/Robot-tics` (private), cùng repo |

Cấu trúc thư mục trên HF **giống hệt repo**: tải thẳng vào thư mục gốc là các file nằm đúng chỗ code tìm.

| Thành phần | Đường dẫn trong repo |
|---|---|
| YOLO26n detect 17 lớp (mAP50 92.6 %) | `models/yolo26n_hospital_robot_v6_best/yolo26n_hospital_robot_best_map92.6.pt` (nhãn trong [`sim_vision/python/classes_17.json`](sim_vision/python/classes_17.json)) |
| RL PPO Engagement V3 active (vòng 12, **59-D** obs, **4-D** action, train ngay trong Godot từ vòng 11c, cập nhật 52; dùng `--controller rl --policy v3`) | `experiments/checkpoints/PPOHospital-EngageV3_best.pt` |
| RL V3 các mốc lịch sử để đối chứng (vòng 11c 59-D Python env, vòng 12 cập nhật 83, vòng 9–10 45-D, vòng 8 35-D, vòng 3 31-D; nếu muốn chạy thử thì trỏ `--rl-checkpoint`) | `experiments/checkpoints/PPOHospital-EngageV3_round11c_59d.pt`, `..._round12_godot_u83.pt`, `..._round10_45d.pt`, `..._round9_45d.pt`, `..._round8_35d.pt`, `..._round3_31d.pt` |
| RL PPO Pure-Vision V2 (21-D, không LiDAR, chỉ lái không tự hỏi/đối mặt; `--policy v2`) | `experiments/checkpoints/PPOHospital-PureVisionV2_best.pt` |
| Nhận diện bệnh nhân lúc dẫn: YuNet (mặt), OSNet x0.25 MSMT17 (ReID thân), SFace (chỉ để đánh giá) | `models/identity/` |
| STT PhoASR-whisper-small fine-tune (mặc định: LoRA v2 merged qua `resolve_stt_model_id()`, tải public từ `TDV/PhoASR-whisper-small-hospital-vi` bằng `scripts/download_phoasr_hospital.py`; fallback bản cũ `models_finetuned/phoasr_small_hospital_best/`) | `models/PhoASR-whisper-small-hospital-merged/` |
| NLU PhoBERT intent (mặc định mới; `resolve_phobert_ft_dir()` ưu tiên thư mục này trước bản cũ `models_finetuned/phobert-intent/`) | `models/PhoBERT-base-v2-hospital-nlu/` |
| Tách từ cho PhoBERT | `models/VnCoreNLP/` (cần Java) |
| TTS VieNeu v3 Turbo ONNX | `models/Vie-neu-v3-turbo/` (dùng `onnx_update/`) |
| Codec của TTS | `models/MOSS-Audio-Tokenizer-Nano-ONNX/` |
| Giọng NPC (8 nam, 14 nữ, người lớn — 1.669 clip) | `data/processed/manifest.csv` + `data/processed/wav/` |
| Âm nền bệnh viện | `sim_vision/godot/assets/sounds/hospital_ambience.wav`, `monitor_beep.wav` |
| Cache câu trả lời TTS | `data/tts_cache/` |

---

## 1. Phần mềm hệ thống

| Cần | Phiên bản | Kiểm tra |
|---|---|---|
| Python | `3.12` (`3.11–3.12` được; **không** `3.13`) | `python3.12 --version` |
| Godot | **`4.7.2`** (bản standard, không phải .NET) | `godot --version` ➔ `4.7.2.stable...` |
| Java (JDK) | ≥ `8`, khuyên `17` | `java -version` |
| ffmpeg | bất kỳ | `ffmpeg -version` (chỉ cần khi xử lý lại dữ liệu giọng) |
| git, git-lfs không cần | | |

Cài (macOS): `brew install python@3.12 openjdk@17 ffmpeg` + tải Godot `4.7.2` từ `godotengine.org`.
Cài (Ubuntu): `sudo apt install python3.12 python3.12-venv openjdk-17-jdk ffmpeg` + Godot `4.7.2` Linux x86_64.

Godot phải gọi được: hoặc có `godot` trong `PATH`, hoặc đặt `export GODOT_BIN=/đường/dẫn/tới/godot`.

**`JAVA_HOME` bắt buộc đặt** (mặc định trong [`sim_vision/python/nlu/config.py`](sim_vision/python/nlu/config.py) trỏ đường dẫn Homebrew macOS):
```bash
# macOS (Homebrew):  export JAVA_HOME=/opt/homebrew/opt/openjdk@17/libexec/openjdk.jdk/Contents/Home
# Ubuntu:            export JAVA_HOME=/usr/lib/jvm/java-17-openjdk-amd64
ls "$JAVA_HOME/bin/java"          # phải tồn tại
```
Ghi `export JAVA_HOME=...` (và `GODOT_BIN` nếu dùng) vào `~/.zshrc` / `~/.bashrc` để các tiến trình con thấy.

---

## 2. Lấy code

```bash
git clone https://github.com/QuangManhAI/Data-Science-Major-Project.git Robo-helper-in-Hospital
cd Robo-helper-in-Hospital
git checkout antigravity
```
Kiểm tra: `git branch --show-current` ➔ `antigravity`; có file [`run_simulation.py`](run_simulation.py), [`SETUP_FROM_HF.md`](SETUP_FROM_HF.md).

---

## 3. Hai môi trường Python

Launcher [`run_simulation.py`](run_simulation.py) tự tìm `.venv` (ở gốc repo) hoặc `sim_vision/python/.venv` (sim, YOLO, STT, NLU, RL) và `sim_vision/python/.venv-tts` (TTS riêng vì gói `vieneu` kéo nhiều phụ thuộc). Tạo đúng tên và đúng chỗ:

```bash
python3.12 -m venv sim_vision/python/.venv
sim_vision/python/.venv/bin/pip install -U pip
sim_vision/python/.venv/bin/pip install -r sim_vision/python/requirements.txt
sim_vision/python/.venv/bin/pip install scipy huggingface_hub

python3.12 -m venv sim_vision/python/.venv-tts
sim_vision/python/.venv-tts/bin/pip install -U pip
sim_vision/python/.venv-tts/bin/pip install "vieneu==3.8.3" websockets
```
GPU NVIDIA (tùy chọn): cài PyTorch bản CUDA trước rồi mới `-r requirements.txt`. STT tự chọn thiết bị `mps` ➔ `cuda` ➔ `cpu`.

Kiểm tra:
```bash
sim_vision/python/.venv/bin/python -c "import ultralytics, torch, transformers, py_vncorenlp; print('sim venv ok')"
sim_vision/python/.venv-tts/bin/python -c "import vieneu, onnxruntime; print('tts venv ok')"
```

---

## 4. Tải model + giọng NPC từ Hugging Face

Repo private: cần token **Read** của tài khoản có quyền (`huggingface.co` ➔ Settings ➔ Access Tokens).
Hỏi người dùng token nếu chưa đăng nhập; không ghi token vào file nào trong repo.

```bash
sim_vision/python/.venv/bin/hf auth login            # dán token
sim_vision/python/.venv/bin/hf auth whoami           # phải in user=...
sim_vision/python/.venv/bin/hf download ManhQuangAI/Robot-tics --local-dir . --exclude "README.md" --exclude ".gitattributes"
rm -rf .cache/huggingface          # metadata của lệnh tải, không nằm trong .gitignore ➔ xóa cho sạch git status
```
Tải khoảng ~2.5 GB+.

Kiểm tra đủ file:
```bash
ls -la models/yolo26n_hospital_robot_v6_best/yolo26n_hospital_robot_best_map92.6.pt \
       experiments/checkpoints/PPOHospital-EngageV3_best.pt \
       models_finetuned/phoasr_small_hospital_best/model.safetensors \
       models/PhoBERT-base-v2-hospital-nlu/model.safetensors \
       models/VnCoreNLP/VnCoreNLP-1.2.jar models/VnCoreNLP/models/wordsegmenter/wordsegmenter.rdr \
       models/Vie-neu-v3-turbo/onnx_update/vieneu_backbone_shared.data \
       models/MOSS-Audio-Tokenizer-Nano-ONNX \
       data/processed/manifest.csv sim_vision/godot/assets/sounds/hospital_ambience.wav
ls data/processed/wav | wc -l                        # = số dòng manifest.csv trừ 1 (1669)
```

**Quan trọng — file phải là file thật, không phải symlink sang thư mục khác.** `onnxruntime` từ chối file `.data` nằm ngoài thư mục model (`External data path escapes model directory`), và `VnCoreNLP` tìm `models/wordsegmenter` cạnh vị trí thật của `.jar`. `hf download --local-dir` tạo file thật nên không gặp, trừ khi tự tạo symlink.

---

## 5. Chuẩn bị giọng NPC cho Godot

STT server đọc `data/processed/`; Godot đọc bản sao trong `sim_vision/godot/assets/voices/` (không có trên HF vì tạo lại được):
```bash
cd sim_vision/python
.venv/bin/python -m voice.sync_voices
cd ../..
```
Kiểm tra: in `copy 1669, giữ 0, xóa 0 ➔ .../godot/assets/voices`; `ls sim_vision/godot/assets/voices/clips.json`.

Không chạy `python -m voice.add_dataset_voices` ở máy mới: script đó dựng lại manifest từ bộ thu âm gốc (không upload lên HF). Manifest tải về đã là kết quả cuối.

---

## 6. Import project Godot (một lần)

```bash
"${GODOT_BIN:-godot}" --headless --path sim_vision/godot --import
```
Kiểm tra: lệnh tự thoát, không có dòng `ERROR` về script. (Lần đầu mất 1–3 phút.)

---

## 7. Kiểm thử trước khi chạy

```bash
# Python test suite (cả tests/ gốc và sim_vision/python/tests/ theo pytest.ini)
sim_vision/python/.venv/bin/python -m pytest -q -p no:warnings; echo "exit=$?"

# Godot GUT headless (không có Failing)
cd sim_vision/godot && "${GODOT_BIN:-godot}" --headless -s addons/gut/gut_cmdln.gd -gconfig=res://.gutconfig.json -gexit 2>&1 | grep -E "^Tests|Passing|Failing"; cd ../..
```
Lưu ý: nếu chạy với môi trường chưa cài `gradio`, [`tests/test_dashboard.py`](tests/test_dashboard.py) sẽ bỏ qua hoặc cần `gradio` từ [`requirements.txt`](requirements.txt).

---

## 8. Chạy sim

```bash
sim_vision/python/.venv/bin/python run_simulation.py --controller rl --policy v3 --nlu phobert
# chỉ các ca dẫn đường:                      ... --escort-only
# không mở Godot (chỉ server, để debug):     ... --no-godot
```
Launcher bật 4 server (`YOLO 8765`, `STT+NLU 8766`, `TTS 8767`, `RL Policy 8768`) rồi mở cửa sổ Godot `4.7.2`. Log nằm trong `logs/` (`yolo.log`, `stt.log`, `tts.log`, `rl_policy_server.log`, `godot.log`). Kết quả mong đợi trong terminal:
```text
[Launcher] Starting YOLO server ... (model: yolo26n_hospital_robot_best_map92.6.pt)
[Launcher] -> YOLO Server is ready!
[Launcher] -> STT Server is ready!
[Launcher] -> TTS Server is ready!
[Launcher] -> RL Policy Server is ready!
[Launcher] Launching Godot: ... (controller=rl)
```
Kiểm tra sau ~60 s:
```bash
grep "obs_dim=59" logs/rl_policy_server.log                 # policy V3 (59-D) đã nạp (PPOHospital-EngageV3_best.pt)
grep "clips" logs/stt.log                                   # "... phoasr_small_hospital_best ... 1669 clips"
grep -c "^ERROR\|SCRIPT ERROR" logs/godot.log               # 0
grep "Ambience" logs/godot.log                              # nền=true, máy theo dõi có tiếng bíp=5
ls -t sim_vision/logs/dialogue_*.csv | head -1 | xargs tail -3   # lượt hội thoại: hyp_text, intent, action
```
Phím trong Godot: `R` đặt lại · `C` đổi góc nhìn · `A`/`D` xoay camera · `I`/`Tab` thông số · `M` bật/tắt tiếng ồn · `Esc` thoát.

Đánh giá tự động 25 phút (tùy chọn):
```bash
sim_vision/python/.venv/bin/python scripts/eval_godot_escort.py --minutes 25
```
➔ xuất kết quả vào `experiments/results/godot_eval_<thời gian>/summary.json`.

---

## 9. Lỗi thường gặp

| Triệu chứng | Nguyên nhân | Cách sửa |
|---|---|---|
| `TTS Server exited`, log: `External data path escapes model directory` | file `.onnx`/`.data` là symlink sang thư mục khác | thay symlink bằng file thật (tải lại bằng `hf download`) |
| Robot hỏi xong luôn hiện "Xin lỗi, tôi chưa nghe rõ", NPC không có phụ đề | NLU lỗi: thiếu Java / `JAVA_HOME` sai / `wordsegmenter.rdr is not found` hoặc thiếu `models/PhoBERT-base-v2-hospital-nlu/` | đặt `JAVA_HOME` (bước 1), kiểm tra `models/VnCoreNLP/models/wordsegmenter/` và `models/PhoBERT-base-v2-hospital-nlu/model.safetensors` |
| Robot đứng im hoặc lỗi mismatch chiều obs/action trong `rl_policy_server.log` | truyền sai `--policy` / `--rl-checkpoint` hoặc code không đúng nhánh `antigravity` | kiểm tra `git checkout antigravity` và chạy với `--controller rl --policy v3` |
| `Checkpoint not found` | thiếu file RL V3 | kiểm tra `experiments/checkpoints/PPOHospital-EngageV3_best.pt` |
| NPC không nói | thiếu giọng | làm lại bước 4 (kiểm tra `data/processed/wav`) và bước 5 |
| `Godot executable not found` | không có trong `PATH` | `export GODOT_BIN=...` hoặc `--godot /đường/dẫn` |
| `port ... in use` / server không lên | lần chạy trước chưa tắt | `pkill -f run_simulation.py; pkill -f "tts_server|rl_policy_server|yolo_server|stt_server"` |
| YOLO log ghi model `yolov8n.pt` | thiếu file YOLO26n v6 | kiểm tra bước 4 (`models/yolo26n_hospital_robot_v6_best/yolo26n_hospital_robot_best_map92.6.pt`) |

---

## 10. Windows

- venv: dùng `.venv\Scripts\python.exe` hoặc `sim_vision\python\.venv\Scripts\python.exe` (launcher [`run_simulation.py`](run_simulation.py) tự nhận cả hai).
- `JAVA_HOME`: `setx JAVA_HOME "<đường dẫn JDK 17>"` rồi mở terminal mới.
- Godot: `setx GODOT_BIN "<đường dẫn tới Godot_v4.7.2-stable_win64_console.exe>"` (nên dùng bản `_console` để thấy log).
- Các lệnh `grep`/`ls` ở trên: dùng PowerShell `Select-String` / `Get-ChildItem`, hoặc Git Bash.
