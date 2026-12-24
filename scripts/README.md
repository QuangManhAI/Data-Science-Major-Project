# scripts — Công cụ chạy tay, chia theo mảng

Chạy từ thư mục gốc của repo, ví dụ `python scripts/setup/download_tts.py`. Code chạy lúc mô phỏng không nằm ở đây; xem [docs/CODE_MAP.md](../docs/CODE_MAP.md).

## asr/ — Giọng nói: dữ liệu, fine-tune, đánh giá STT / NLU

| Script | Việc làm |
|---|---|
| [bench_gipformer_gpu.py](asr/bench_gipformer_gpu.py) | So tốc độ Gipformer trên GPU RTX 4060 và CPU |
| [build_dataset_v2.py](asr/build_dataset_v2.py) | Build voice_dataset_v2: synthetic + Bud500 for train/val, ALL real recordings for test |
| [convert_audio.py](asr/convert_audio.py) | Đổi file ghi âm (.m4a, .mp3, .wav) sang WAV 16 kHz mono |
| [eda_voice_dataset.py](asr/eda_voice_dataset.py) | EDA for the STT fine-tuning dataset built by prepare_voice_dataset.py |
| [eval_asr_testset.py](asr/eval_asr_testset.py) | Evaluate an ASR checkpoint on a split of data/processed/voice_dataset |
| [eval_gipformer_gold_4cond.py](asr/eval_gipformer_gold_4cond.py) | So Gipformer với PhoASR LoRA v2 trên tập Gold, 4 điều kiện ồn |
| [evaluate_asr.py](asr/evaluate_asr.py) | Comprehensive ASR evaluation benchmark on real hospital voice dataset (70 samples) |
| [gen_hospital_texts.py](asr/gen_hospital_texts.py) | Generate a hospital-domain Vietnamese sentence bank for synthetic TTS training data |
| [gen_synth_tts.py](asr/gen_synth_tts.py) | Synthesize hospital-domain training audio with OmniVoice (zero-shot clone + voice design) |
| [infer_gipformer.py](asr/infer_gipformer.py) | Quick standalone CLI inference test for Gipformer-1.5-Hospital v2 (sherpa-onnx) |
| [parse_annotations.py](asr/parse_annotations.py) | Parse docs/kich_ban_thu_am.md into structured annotations for STT and Intent testing |
| [plot_gipformer_vs_phoasr.py](asr/plot_gipformer_vs_phoasr.py) | Vẽ 5 biểu đồ so Gipformer với PhoASR LoRA v2 |
| [plot_phobert_v3_comparison.py](asr/plot_phobert_v3_comparison.py) | Vẽ biểu đồ so 4 cấu hình NLU (PhoASR / Gipformer + PhoBERT v2, v3, v3.1) |
| [prepare_voice_dataset.py](asr/prepare_voice_dataset.py) | Build the STT fine-tuning dataset from every real-voice recording we hold |
| [qc_synth_asr.py](asr/qc_synth_asr.py) | Kiểm tra âm thanh tổng hợp: nhận dạng lại rồi tính CER |
| [run_synth_pipeline.sh](asr/run_synth_pipeline.sh) | Synthesize, QC and build voice_dataset_v2 in one run |
| [select_bud500_refs.py](asr/select_bud500_refs.py) | Chọn giọng mẫu từ Bud500 để nhân bản giọng và trộn vào tập train ASR |
| [test_asr.py](asr/test_asr.py) | Test script to verify offline PhoASR-whisper-small model without Hugging Face cache |
| [train_asr_finetune.py](asr/train_asr_finetune.py) | Fine-tune PhoASR-whisper-small on the hospital voice dataset, with heavy hospital-noise augmentation and light everything-else augmentation |

## vision/ — Detector, nhận diện người, depth

| Script | Việc làm |
|---|---|
| [bench_vision_runtime.py](vision/bench_vision_runtime.py) | Runtime benchmark of the Sim / hybrid / Real detectors (Chapter 5, runtime trade-off) |
| [bushle_v4_audit.py](vision/bushle_v4_audit.py) | Audit bushle/hospital-real-patient-doctor-v4 before using it to fine-tune N1 |
| [eval_depth_anything.py](vision/eval_depth_anything.py) | Can Depth Anything V2 replace the Godot depth ray-cast as the RL depth input? |
| [eval_depth_fused.py](vision/eval_depth_fused.py) | Check the fused LiDAR + camera depth in robot.gd against a dense reference, and how much it changes the RL input |
| [eval_r0_coco_person.py](vision/eval_r0_coco_person.py) | R0: đo YOLO26 gốc (COCO), chưa fine-tune |
| [grid_detect_rate.py](vision/grid_detect_rate.py) | Detection rate on the team's real distance/angle grids (one person per photo) |
| [ha_v2_report_figures.py](vision/ha_v2_report_figures.py) | Vẽ hai hình benchmark ha_v2 cho Chương 5 |
| [r1_role_classifier.py](vision/r1_role_classifier.py) | R1: COCO tìm người, rồi phân loại vai trò trên ảnh cắt |
| [r2_finetune_detector.py](vision/r2_finetune_detector.py) | R2: fine-tune YOLO26 thành detector 2 lớp trên ảnh thật |
| [real_eval.py](vision/real_eval.py) | Common evaluator for the Real-first study (docs/VISION_REAL_FIRST_PLAN.md) |
| [real_extra_build.py](vision/real_extra_build.py) | Tạo thêm dữ liệu train từ các bộ Roboflow, quy về 2 lớp |
| [real_first_figures.py](vision/real_first_figures.py) | Figures for latex/real_first from experiments/vision_real_first/eval/*.json |
| [real_r1_crops.py](vision/real_r1_crops.py) | Tạo ảnh cắt cho R1 từ tập ảnh thật đã chia không rò rỉ |
| [real_split.py](vision/real_split.py) | Leak-free 80/20 re-split of HF Hale485/hospital-doctor-nurse-yolo26 @ be89e91 (Real data) |
| [real_train.py](vision/real_train.py) | Fine-tune a detector on the Real split (real_split.py) for the Real-first study |
| [real_val_select.py](vision/real_val_select.py) | Score finished R2 tuning runs on the VAL split only (68 images), so the variant is chosen without looking at the test set |
| [rename_session2_images.py](vision/rename_session2_images.py) | Rename and convert Session 2 phone-captured images into pose-labeled PNGs |
| [sim_retain_build.py](vision/sim_retain_build.py) | Build data yamls for the 'Sim-pretrained yolo26s, fine-tuned on Real, keep Sim within 3 points' study |
| [sim_retain_select.py](vision/sim_retain_select.py) | Chấm các bản train trên cả tập kiểm định ảnh thật và ảnh sim |
| [twin_grid_detect.py](vision/twin_grid_detect.py) | Tỉ lệ bắt được người trên lưới khoảng cách / góc trong Godot |
| [twin_identity_eval.py](vision/twin_identity_eval.py) | Do the digital twins imported into Godot help the robot in the real world? |
| [twin_identity_improve.py](vision/twin_identity_improve.py) | Improving twin-only enrollment (follow-up of twin_identity_eval.py) |
| [vision_report_figures.py](vision/vision_report_figures.py) | Figures for the vision chapter of latex/main.tex (Sim model v6, trade-off model M2, Real model T2b) |
| [vision_runtime_figures.py](vision/vision_runtime_figures.py) | Runtime trade-off figures for Chapter 5 (reads runtime_bench.json + accuracy JSONs) |

## rl/ — Chạy và đánh giá policy

| Script | Việc làm |
|---|---|
| [eval_godot_escort.py](rl/eval_godot_escort.py) | Đánh giá trọn ca trong Godot: policy, YOLO, STT, NLU, TTS |
| [eval_visual_checkpoint.py](rl/eval_visual_checkpoint.py) | Evaluation and Diagnostic Benchmark for Pure Visual Search RL Checkpoints |
| [plot_training_metrics.py](rl/plot_training_metrics.py) | Training Curves Plotter for Visual RL In-The-Wild |
| [run_inference_pure_vision.py](rl/run_inference_pure_vision.py) | Interactive Pure-Vision (Zero LiDAR) RL Policy Inference & Visual Demonstration |
| [run_test_env_fewshot.py](rl/run_test_env_fewshot.py) | Launch Few-Shot adapted RL inference on the unseen EXP-01 Test Hospital (T4: room_test.tscn) |
| [run_test_env_zeroshot.py](rl/run_test_env_zeroshot.py) | Launch Zero-Shot RL inference on the unseen EXP-01 Test Hospital (T4: room_test.tscn) |
| [visual_mock_train.py](rl/visual_mock_train.py) | Interactive Visual Mock-Training Runner for Hospital Pure-Vision RL |

## setup/ — Tải model và tài nguyên

| Script | Việc làm |
|---|---|
| [download_hospital_assets.py](setup/download_hospital_assets.py) | Download CC0 1K glTF hospital, laboratory, clinic & interior 3D models from Poly Haven |
| [download_phoasr.py](setup/download_phoasr.py) | Standalone downloader for Qualcomm-AI-Research/PhoASR-whisper-small |
| [download_phoasr_hospital.py](setup/download_phoasr_hospital.py) | Standalone downloader for TDV/PhoASR-whisper-small-hospital-vi |
| [download_tts.py](setup/download_tts.py) | Tải model TTS (VieNeu v3 Turbo và MOSS codec) |

## report/ — Tạo báo cáo HTML và slide

| Script | Việc làm |
|---|---|
| [build_end_to_end_html_report.py](report/build_end_to_end_html_report.py) | Build the standalone, 100% offline 6-Page Clinical Robotics Monograph HTML |
| [build_end_to_end_html_report_vi.py](report/build_end_to_end_html_report_vi.py) | Build the standalone, 100% offline 7-Page Vietnamese Clinical Robotics Monograph (v2) |
| [build_intro_slides_vi.py](report/build_intro_slides_vi.py) | Build a standalone, 100% offline 10-Slide Vietnamese Introduction Deck designed for a first-time reader with zero prior context about the project |
| [plot_3lens_data_overview.py](report/plot_3lens_data_overview.py) | Generate 3-Lens EDA Overview Figures & Summary JSON for RL, Vision, ASR, and NLU |
| [update_slides_3lens.py](report/update_slides_3lens.py) | Inject 3 selective 3-Lens Data Overview slides + Q&A 2x2 lightbox into slides_10p_standalone.html |
