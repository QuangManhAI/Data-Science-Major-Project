# src — RL và giao diện theo dõi

Code chạy lúc mô phỏng (vision, giọng nói, policy server) nằm ở [sim_vision/python/](../sim_vision/python).
Tìm theo chức năng: [docs/CODE_MAP.md](../docs/CODE_MAP.md).

| Thư mục | Nội dung |
|---|---|
| [models/](models) | Mạng PPO (`ppo_agent.py`) |
| [training/](training/README.md) | Môi trường, reward, train và đánh giá RL |
| [ui/](ui) | Dashboard theo dõi train (`run_dashboard.py` mở) |
| [utils/](utils/README.md) | Ghi log, lưu và nạp checkpoint |
| `data/`, `eval/`, `experiments/` | Khung thư mục theo quy ước của nhóm, chưa có code |
