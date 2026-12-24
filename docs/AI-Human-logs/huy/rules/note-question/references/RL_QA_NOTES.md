# Ghi chú Hỏi–Đáp nhanh RL, MDP & DP (`RL_QA_NOTES.md`)

- **Motivation/Background**: Tổng hợp các thắc mắc nền tảng và câu hỏi dễ bị hỏi xoáy nhất khi ôn vấn đáp Lab 1 (phiên `2026-12-17` về `terminated`/`truncated`, bản chất $P(s' \mid s, a)$, tất định vs ngẫu nhiên, "Model" trong RL, kiểm định Model; và phiên `2026-12-21` về cấu trúc PE/PI, 2 cách giải PI, `vòng ngoài` vs `sweep`, log scale, bảng & 5 biểu đồ Mục 4.4–4.5, ngưỡng dừng `eps` vs *Model Exploitation*, và hướng tối ưu cả vị trí `x` & vận tốc `v` của xe).
- **Purpose**: Lưu gọn 8 câu hỏi–đáp cốt lõi bằng văn giải thích tự nhiên, ngắn gọn, dễ nhớ, gắn đúng đường dẫn mã nguồn, cấu hình và biểu đồ trong repository kèm mục lưu ý dễ nhầm khi vấn đáp.
- **Overview Pipeline**: Trích xuất các câu hỏi thực tế trong quá trình học Lab 1 → diễn đạt gọn theo ngôn ngữ con người → liên kết chéo sang mã nguồn, bảng và biểu đồ thực nghiệm → đúc kết bảng lưu ý nhanh trước buổi vấn đáp.
- **Detailed Plan**: Q1 (`terminated` vs `truncated`); Q2 ($P(s' \mid s, a)$ — What/Why/When/Which); Q3 (Transition tất định hay ngẫu nhiên); Q4 ("Model" ở Mục 4.3); Q5 (Tại sao phải kiểm định Model trước DP); Q6 (Mục 4.4–4.5: PI gồm PE + PI, 2 cách giải PE, `vòng ngoài` vs `sweep`, log scale, đọc nhanh bảng & 5 biểu đồ 4.4–4.5); Q7 (Ngưỡng dừng `eps` trong DP & rủi ro khi quá nhỏ / Model Exploitation); Q8 (Làm sao tối ưu cả vị trí `x` và vận tốc `v` của xe); Lưu ý nhanh dễ nhầm khi vấn đáp.
- **References**: [LAB1_KNOWLEDGE.md](LAB1_KNOWLEDGE.md), [QUESTIONS.md](QUESTIONS.md), [PHASE2_REPORT.md](PHASE2_REPORT.md), [PHASE3_REPORT.md](PHASE3_REPORT.md), [FINAL_REPORT.md](FINAL_REPORT.md), [config_lab1_csr.yaml](../configs/config_lab1_csr.yaml), [model_audit.py](../src/model_audit.py), [run_phase2_audit.py](../src/run_phase2_audit.py), [phase3_dp_core.py](../src/phase3_dp_core.py), [demo_cartpole_dp_inference.py](../src/demo/demo_cartpole_dp_inference.py), [nb_10/metrics.json](../experiments/phase3_dp/results/nb_10/metrics.json), [nb_10/convergence.png](../experiments/phase3_dp/plots/nb_10/convergence.png), [nb_10/resources.png](../experiments/phase3_dp/plots/nb_10/resources.png), [nb_14/resources.png](../experiments/phase3_dp/plots/nb_14/resources.png), [nb_10/eval_vs_random.png](../experiments/phase3_dp/plots/nb_10/eval_vs_random.png), [nb_10/heatmap_V_pi.png](../experiments/phase3_dp/plots/nb_10/heatmap_V_pi.png), [MD_CONVENTION.md](../../../agents/rules/MD_CONVENTION.md).
- **Created**: 2026-12-21T14:07:00+07:00
- **Last Updated**: 2026-12-21T17:06:35+07:00

`[STATUS: ACTIVE]`

---

## Table of Contents

- [Q1. CartPole có phải `terminated` khi `±2.4` / `±12°`, còn `truncated` khi đạt 500 reward?](#q1-cartpole-có-phải-terminated-khi-24--12-còn-truncated-khi-đạt-500-reward)
- [Q2. Trong MDP, `P(s' | s, a)` là gì? (What / Why / When / Which)](#q2-trong-mdp-ps--s-a-là-gì-what--why--when--which)
- [Q3. Transition trong bài MDP Lab 1 là `deterministic` hay `non-deterministic`?](#q3-transition-trong-bài-mdp-lab-1-là-deterministic-hay-non-deterministic)
- [Q4. "Model" trong câu *"Model ước lượng có chính xác không?"* là môi trường hay là Agent?](#q4-model-trong-câu-model-ước-lượng-có-chính-xác-không-là-môi-trường-hay-là-agent)
- [Q5. Tại sao cần kiểm tra Model ước lượng có chính xác không? (What / Why / When / Which)](#q5-tại-sao-cần-kiểm-tra-model-ước-lượng-có-chính-xác-không-what--why--when--which)
- [Q6. Mục 4.4–4.5: PI gồm PE + PI, 2 cách giải PE, `vòng ngoài` vs `sweep` và cách đọc bảng + 5 biểu đồ](#q6-mục-4445-pi-gồm-pe--pi-2-cách-giải-pe-vòng-ngoài-vs-sweep-và-cách-đọc-bảng--5-biểu-đồ)
- [Q7. Ngưỡng dừng `eps` trong DP: config thế nào, giảm quá nhỏ có bị overfit không?](#q7-ngưỡng-dừng-eps-trong-dp-config-thế-nào-giảm-quá-nhỏ-có-bị-overfit-không)
- [Q8. Làm sao để tối ưu luôn cả vị trí `x` và vận tốc `v` của xe CartPole?](#q8-làm-sao-để-tối-ưu-luôn-cả-vị-trí-x-và-vận-tốc-v-của-xe-cartpole)
- [Lưu ý nhanh dễ nhầm khi vấn đáp](#lưu-ý-nhanh-dễ-nhầm-khi-vấn-đáp)

---

## Q1. CartPole có phải `terminated` khi `±2.4` / `±12°`, còn `truncated` khi đạt 500 reward?

- **`terminated = True` khi $|x| > 2.4$ hoặc $|\theta| > 12^\circ$ ($\approx 0.2095$ rad):** **Đúng.** Đây là điều kiện thua tự nhiên theo luật vật lý game.
- **`truncated = True` khi đạt 500 reward:** **Chưa đúng về bản chất — đúng phải là đủ `500` bước.**
  - Cờ `truncated` do wrapper `TimeLimit` đếm số bước (`max_episode_steps = 500`), **không** nhìn vào tổng reward.
  - Hai con số chỉ tình cờ bằng nhau vì `CartPole-v1` mặc định cộng `+1` mỗi bước. Nếu bạn đổi cách tính thưởng (reward shaping), game vẫn chỉ `truncated` khi chạm đúng bước thứ `500`.

---

## Q2. Trong MDP, `P(s' | s, a)` là gì? (What / Why / When / Which)

- **What (Là gì):** Xác suất chuyển trạng thái — *"đang ở trạng thái $s$, bấm hành động $a$, thì khả năng bước kế tiếp rơi vào $s'$ là bao nhiêu?"* Mọi hàng phải có tổng $\sum_{s'} P(s' \mid s, a) = 1$. Khi ước lượng từ dữ liệu mẫu, ta đếm tần suất: $\hat{P}(s' \mid s, a) = N(s, a, s') / N(s, a)$.
- **Why (Tại sao cần):**
  1. Để DP tính kỳ vọng phần thưởng tương lai trong công thức Bellman mà không cần chơi lại game thật: `R[:, a] + gamma * (P[a] @ V)`.
  2. Để chạy mô phỏng ảo (model rollout) kiểm tra xem mô hình rời rạc có giống game thật không.
- **When (Khi nào dùng):** Cần dựng bảng $P$ khi làm **Model-Based RL / Dynamic Programming** (Lab 1). Không cần dựng $P$ khi làm **Model-Free RL** (Q-Learning, DQN, PPO) vì Agent học trực tiếp từ trải nghiệm `env.step(a)`.
- **Which (Ở code nào):**
  - Ước lượng CSR $\hat{P}$ & mô phỏng rollout kiểm chứng: `build_empirical_model_audit` ([model_audit.py](../src/model_audit.py#L514)) và `simulate_random_episodes_in_model` ([model_audit.py](../src/model_audit.py#L658)).
  - Kiểm tra tổng hàng $= 1$, nạp $\hat{P}$ và tính `P[a] @ V` trong VI/PI: `validate_dp_model` ([phase3_dp_core.py](../src/phase3_dp_core.py#L91)), `load_phase2_dp_model` ([phase3_dp_core.py](../src/phase3_dp_core.py#L153)), `compute_q_matrix` ([phase3_dp_core.py](../src/phase3_dp_core.py#L224)).

---

## Q3. Transition trong bài MDP Lab 1 là `deterministic` hay `non-deterministic`?

Cần tách rõ **2 tầng**:

1. **Game `CartPole-v1` gốc (trạng thái liên tục): `Deterministic` (Tất định).** Cùng một vector 4 số thực $(x, \dot{x}, \theta, \dot{\theta})$ và cùng một nút bấm $a$, công thức vật lý luôn ra duy nhất 1 trạng thái kế tiếp *(chỉ bước `reset()` khởi tạo vị trí ban đầu mới ngẫu nhiên)*.
2. **MDP đã chia bin trong Lab 1 ($\hat{P}$): `Non-deterministic` (Ngẫu nhiên / Stochastic).** Vì nhiều điểm liên tục khác nhau bị gộp chung vào 1 ô bin (*aliasing*), nên cùng 1 ô `(s, a)` có thể nhảy sang nhiều ô đích khác nhau.
   - **Bằng chứng thực tế ở `NB = 10`** ([nb_10/metrics.json](../experiments/phase3_dp/results/nb_10/metrics.json)): `20,000` cặp `(s, a)` nhưng ma trận $\hat{P}$ có tới **`134,006` phần tử khác 0** (trung bình mỗi cặp rẽ ra `~6.7` đích khác nhau; riêng state `5595`, `a = 0` rẽ sang 5 đích gồm cả `TERM`).

---

## Q4. "Model" trong câu *"Model ước lượng có chính xác không?"* là môi trường hay là Agent?

- Trong Model-Based RL (Phase 2), **"Model" là bản sao ảo của MÔI TRƯỜNG** — tức cặp bảng $(\hat{P}, \hat{R})$ thống kê từ dữ liệu mẫu — **tuyệt đối không phải là Agent**.
  - **Environment thật:** `CartPole-v1` trong Gymnasium.
  - **Model (Phase 2):** bảng $(\hat{P}, \hat{R})$ học cách mô phỏng lại môi trường.
  - **Agent / Policy $\pi^*$ (Phase 3):** bộ chọn nút bấm tối ưu được DP giải ra *dựa trên* Model đó.
- **Trả lời câu *"Model ước lượng có chính xác không?"*:** **Chỉ là xấp xỉ, không tuyệt đối.**
  - $\hat{R}$ chính xác 100% (vì CartPole luôn thưởng `+1`).
  - $\hat{P}$ bị lệch bởi 2 phía: **chia ít bin** (`NB = 4..10`) thì ô thô nên gộp điểm sai (*aliasing*, mô phỏng chết sớm hơn thật `22.3` bước); **chia quá nhiều bin** (`NB = 18` với `500k` mẫu) thì thiếu dữ liệu nên `81.8%` ván dừng sớm do đụng ô chưa từng gặp (`unseen`).

---

## Q5. Tại sao cần kiểm tra Model ước lượng có chính xác không? (What / Why / When / Which)

- **What:** Kiểm tra xem "bản đồ ảo" $(\hat{P}, \hat{R})$ có đủ dữ liệu (`Coverage`, `n_min`) và mô phỏng hành vi có sát `CartPole-v1` thật hay không (so phân phối 10k ván Random trong Model vs 10k ván thật).
- **Why:**
  1. **Tránh "rác vào → rác ra" (Model Bias):** Phase 3 DP chỉ nhìn vào bảng $(\hat{P}, \hat{R})$ để tính $\pi^*$; bản đồ sai thì chiến lược tối ưu trên giấy vẫn thua khi chơi thật.
  2. **Chọn đúng độ mịn lưới (`NB`) & số mẫu (`N`):** Nhờ bước kiểm định mới chốt được `NB = 10` (an toàn) và `NB = 14` (đối chiếu), loại ngay `NB = 18`.
  3. **Khoanh vùng khi debug:** Nếu sang Phase 3 Agent chơi kém, biết ngay lỗi do Model bị lệch hay do code DP sai.
- **When:** Làm **ngay sau khi dựng $(\hat{P}, \hat{R})$ và trước khi chạy DP** (cuối Phase 2), và lặp lại mỗi khi đổi `NB`, `N`, `bounds` hay kiểu lấy mẫu.
- **Which:** [run_phase2_audit.py](../src/run_phase2_audit.py), [model_audit.py](../src/model_audit.py#L514), và kết quả tổng hợp tại [PHASE2_REPORT.md](PHASE2_REPORT.md).
- **Kết luận 1 câu:** Kiểm định Model giống như **kiểm tra bản đồ trước khi tìm đường** — bản đồ đúng thì tìm đường (DP) mới có giá trị.

---

## Q6. Mục 4.4–4.5: PI gồm PE + PI, 2 cách giải PE, `vòng ngoài` vs `sweep` và cách đọc bảng + 5 biểu đồ

### 1. Vì sao đề chỉ yêu cầu 2 thuật toán (VI & PI) mà bảng Mục 4.4 có 6 dòng?
- **Không phải 6 thuật toán**, mà là **`2 mức lưới (10 bins & 14 bins)` × `3 cách chạy`** (vẫn đúng 2 thuật toán gốc **VI** và **PI**, cùng hội tụ về 1 chiến lược tối ưu $\pi^*$ khớp `100%` ở `10 bins`):
  - **Value Iteration (VI):** 1 cách chạy duy nhất (cập nhật trực tiếp Bellman Optimality).
  - **Policy Iteration (PI):** Gồm 2 bước lặp luân phiên là **Policy Evaluation (PE — chấm điểm chiến lược hiện tại $\pi$)** và **Policy Improvement (PI — đổi sang nút bấm tốt hơn)**. Riêng bước **PE** có **2 cách giải kinh điển**, nên tách thành 2 dòng để đo công bằng tốc độ & RAM:
    1. **`PI-iter` (Đánh giá lặp):** Quét lặp cập nhật dần $V^\pi$ tới khi sai số $< 10^{-7}$ → nhẹ RAM, nhanh (`1.015s`).
    2. **`PI-spsolve` (Giải trực tiếp):** Giải thẳng hệ phương trình tuyến tính $(I - \gamma P^\pi)V^\pi = R^\pi$ trong 1 phát → chính xác tuyệt đối nhưng rất nặng RAM & chậm (`10.1s` → `120.2s`).
  - **Chạy thêm `14 bins` (`38,416` ô)** bên cạnh `10 bins` (`10,000` ô) để đo trực tiếp **tốc độ phình RAM và thời gian** khi không gian trạng thái tăng gấp `3.84×`.

### 2. Giải thích cột `Số vòng ngoài` vs `Tổng lượt quét (sweep)` trong bảng Mục 4.4
- **1 lượt quét (`sweep`):** 1 lần tính cập nhật lại toàn bộ bảng giá trị $V(s)$ cho tất cả các ô trạng thái (`10,000` ô ở `10 bins`).
- **1 vòng ngoài (outer iteration):**
  - Với **VI:** Không có vòng trong — mỗi vòng vừa cập nhật $V$ vừa lấy $\max_a$ luôn ⇒ **`1 vòng ngoài = 1 sweep`** (`969` vòng = `969` sweeps).
  - Với **PI:** Là **1 lần đổi chiến lược $\pi$** (*PE → Improvement*). PI chỉ cần đổi chiến lược **`8` lần** (`10 bins`) hoặc **`11` lần** (`14 bins`) là xong, **nhưng bên trong mỗi vòng ngoài**:
    - `PI-iter` phải quét lặp hàng trăm sweeps cho bước PE ⇒ cộng dồn `8` vòng thành **`4,676` sweeps** (`14 bins`: **`9,774` sweeps**).
    - `PI-spsolve` không quét lặp mà gọi bộ giải hệ tuyến tính **`8` lần** (`14 bins`: **`11` lần**).

### 3. Cách đọc nhanh 3 biểu đồ ở Mục 4.4 ([FINAL_REPORT.md §4.4](FINAL_REPORT.md#44-áp-dụng-dynamic-programming-value-iteration-vs-policy-iteration))
1. **Biểu đồ 1 — Tốc độ hội tụ ([nb_10/convergence.png](../experiments/phase3_dp/plots/nb_10/convergence.png)):**
   - **Trục Y dùng `log scale` (`10¹ → 10⁻⁷`, mỗi nấc chia 10 lần):** Vì sai số giảm chênh `300 triệu lần` (nếu vẽ thang thường sẽ dính bệt xuống đáy `0`), đồng thời biến tốc độ co lũy thừa `0.99^k` của VI thành **đường thẳng tắp**.
   - **Đường xanh dương (VI):** Giảm thẳng đều từ `10⁰` xuống chạm vạch đỏ đứt $\varepsilon = 10^{-6}$ sau đúng **`969` sweeps**.
   - **Đường cam hình răng cưa (`PI-iter`):** Đếm đúng **`8` chấm tròn cam** = `8` vòng ngoài đổi chiến lược; mỗi lần đổi $\pi$, nhiều ô đổi nút bấm làm `ΔV` bật lên rồi quét tụt xuống vạch tím $\varepsilon_{\text{eval}} = 10^{-7}$ → tổng **`4,676` sweeps**. Số ô đổi nút bấm giảm dần `6,699 → 3,036 → 1,468 → 499 → 103 → 18 → 2 → 0`; tới hết vòng 8 **`n_changed = 0`** (không ô nào đổi nữa = đạt $\pi^*$ tối ưu) nên dừng hẳn, không nhảy lên lần 9.
   - **Đường xanh lá thẳng đứng sát trục 0 (`PI-spsolve`):** Chỉ cần đúng **`8` lần giải hệ** nên nằm gọn ngay đầu trục hoành — ít vòng nhất nhưng mỗi vòng cực nặng.
2. **Biểu đồ 2 — Tài nguyên ở `10 bins` ([nb_10/resources.png](../experiments/phase3_dp/plots/nb_10/resources.png)):**
   - **Thời gian:** `VI (0.905s)` và `PI-iter (1.015s)` thấp ngang nhau (~1 giây), còn `PI-spsolve (10.099s)` vọt cao gấp **`11.2×`** VI.
   - **RAM đỉnh:** `VI (126.1 MB, +0.2 MB)` và `PI-iter (129.4 MB, +3.7 MB)` gần như không tốn thêm RAM, trong khi `PI-spsolve (227.3 MB, +101.6 MB)` ngốn thêm hơn `100 MB` do phân rã ma trận thưa bị phình dày (*LU fill-in*).
3. **Biểu đồ 3 — Tài nguyên ở `14 bins` ([nb_14/resources.png](../experiments/phase3_dp/plots/nb_14/resources.png)):**
   - Khi số ô tăng gấp `3.84×` (`10k → 38.4k`), `VI (4.240s, +6.2 MB)` và `PI-iter (6.310s, +13.1 MB)` vẫn tăng êm và siêu nhẹ; ngược lại **`PI-spsolve` vọt lên `120.201s` (chậm hơn VI `28.3×`) và ngốn tới `516.5 MB` (`+389.0 MB`)** — chứng minh trực quan vì sao giải trực tiếp nhanh chóng bế tắc khi bài toán lớn.

### 4. Cách đọc nhanh 2 biểu đồ đánh giá ở Mục 4.5 ([FINAL_REPORT.md §4.5](FINAL_REPORT.md#45-đánh-giá--so-sánh-policy-dp-vs-random-agent-chơi-trên-cartpole-v1-thật-100-ván))
4. **Biểu đồ 4 — Boxplot DP Policy vs Random Agent trên `CartPole-v1` thật ([nb_10/eval_vs_random.png](../experiments/phase3_dp/plots/nb_10/eval_vs_random.png)):**
   - **Hộp xanh dương bên trái (`Random Agent`, 10,000 ván):** Bẹp sát đáy ở mức **`22.3 ± 11.9`** (thoi đỏ = trung bình), kể cả ván ăn may nhất (chấm ngoại lệ cao nhất) cũng chỉ **`113`**, và **`0.0%`** chạm trần `500`.
   - **Hộp xanh lá bên phải (`DP Policy`, 100 ván):** Tách biệt hoàn toàn lên phía trên — trung bình **`329.2 ± 114.1`** (**gấp `14.8×` Random**), ván tệ nhất **`157`** vẫn cao hơn ván tốt nhất của Random (`113`), và **`17.0%`** số ván chạm thẳng vạch xanh đứt trần **`500`**.
   - **Vì sao nhiều ván chưa đạt 500?** Cả **`100/100` ván đều giữ gậy không đổ (`0%` đổ gậy)**; các ván dừng sớm chỉ vì xe trôi chạm biên ngang `±2.4` do lưới `10 bins` theo trục vị trí xe $x$ còn thô.
5. **Biểu đồ 5 — Bản đồ nhiệt `V*` & ranh giới quyết định `π*` ([nb_10/heatmap_V_pi.png](../experiments/phase3_dp/plots/nb_10/heatmap_V_pi.png)):**
   - **Ý nghĩa lát cắt:** Cố định xe ở giữa ray và gần đứng yên (`x_bin = 5, v_bin = 5`), vẽ lưới `10 × 10` theo **góc gậy $\theta$ (`-12° → +12°`, trục ngang)** và **tốc độ nghiêng $\dot{\theta}$ (`-3 → +3 rad/s`, trục dọc)**.
   - **Màu nền (`V*(s)`):** Dải **vàng sáng** chạy chéo qua tâm (`V* ≈ 70–79`) là vùng an toàn nhất (gậy gần đứng thẳng hoặc đang tự quay hồi về giữa); hai góc **tím đậm** trên-phải và dưới-trái (`V* < 10`) là vùng nguy hiểm sắp thua (gậy vừa nghiêng lớn vừa lao nhanh thêm cùng chiều).
   - **Chữ `L`/`R` & đường gãy màu trắng (`π*(s)`):** Gậy nghiêng/đổ sang phải thì DP đẩy **`R` (Phải)**, nghiêng/đổ sang trái thì đẩy **`L` (Trái)** — đường trắng phân chia `L ↔ R` rất mượt, chứng tỏ DP **tự học ra đúng quy tắc vật lý chạy đón gậy** chỉ từ `500k` mẫu *(riêng 2 ô tím đậm góc trên-phải ghi `L` là vùng "hết cứu", bấm bên nào cũng gần như thua ngay nên $Q(s,L) \approx Q(s,R)$)*.

---

## Q7. Ngưỡng dừng `eps` trong DP: config thế nào, giảm quá nhỏ có bị overfit không?

- **Cơ chế dừng & config ở Lab 1:** DP lặp tới khi độ lệch lớn nhất giữa 2 lượt quét liên tiếp thỏa $\max_s |V_{k+1}(s) - V_k(s)| < \varepsilon$. Tại [config_lab1_csr.yaml](../configs/config_lab1_csr.yaml#L31-L36):
  - `eps: 1.0e-6` cho **Value Iteration** *(đảm bảo sai số với $V^*$ thật nhỏ hơn $\frac{\gamma}{1-\gamma}\varepsilon \approx 10^{-4}$)*.
  - `eps_eval: 1.0e-7` cho bước **Policy Evaluation lặp (`PI-iter`)** *(siết chặt gấp 10 lần để đánh giá $\pi$ sạch trước khi đổi chiến lược)*.
  - Kèm giới hạn an toàn `max_iter = 10,000` trong [phase3_dp_core.py](../src/phase3_dp_core.py#L276).
- **Giảm `eps` quá bé có bị "overfit" kiểu Deep Learning không?** **Không — trong 1 MDP cố định.** Toán tử Bellman là **phép co (contraction)** có duy nhất 1 điểm cố định $V^*$, nên lặp thêm chỉ kéo $V$ sát hơn tới đúng đáp án đó chứ không bao giờ "chạy lố". Thực tế chiến lược nút bấm $\pi^*$ thường chốt xong từ rất sớm; các vòng cuối chỉ làm tròn thêm chữ số thập phân của $V$.
- **3 rủi ro thực tế nếu đặt `eps` quá nhỏ (hoặc giải quá sát trên mô hình méo):**
  1. **Tốn thời gian vô ích:** Với $\gamma = 0.99$, giảm `eps` thêm `10×` tốn thêm khoảng **`~230` sweeps** nhưng nút bấm $\pi^*$ không đổi thêm ô nào → điểm chơi thật không tăng.
  2. **Đụng giới hạn làm tròn `float64` (~`1e-16`):** Nếu `eps < 1e-13`, nhiễu làm tròn khiến $\max|\Delta V|$ không rớt xuống dưới `eps` → chạy kịch trần `max_iter`.
  3. **Model Exploitation ("overfit" thật sự của Model-Based DP):** Không do `eps`, mà do giải quá kỹ trên một bản đồ $\hat{P}$ thiếu mẫu — ví dụ ở **`14 bins`**, bản đồ sinh ra **`22%` ô ảo tưởng điểm trần $V \approx 100$**, DP tận dụng triệt để lỗi ảo giác đó nên điểm chơi thật tụt nhẹ (`329.2 → 325.3`).
- *(Ngược lại, `eps` quá lớn như `1e-1` làm dừng non khi $V$ chưa hội tụ → chọn sai nút bấm $\pi^*$; nên `1e-6` là điểm cân bằng chuẩn.)*

---

## Q8. Làm sao để tối ưu luôn cả vị trí `x` và vận tốc `v` của xe CartPole?

- **Nguyên nhân policy `NB = 10` giữ gậy đứng `0/100` ván đổ nhưng vẫn trôi xe vượt biên `|x| > 2.40`** (nhìn rõ trong demo [demo_cartpole_dp_inference.py](../src/demo/demo_cartpole_dp_inference.py)):
  1. **Bin chia đều quá thô ở `(x, v)`:** Mỗi ô vị trí rộng `0.48` (`[-2.4, 2.4]/10`), mỗi ô vận tốc rộng `0.60` (`[-3, 3]/10`) → xe trôi chậm kẹt nhiều bước trong 1 ô nên DP khó nhận ra xu hướng trượt ra mép.
  2. **Thưởng gốc `+1` phẳng lì mọi vị trí:** Ở giữa ray (`x = 0`) hay sát mép (`x = 2.3`) đều được `+1` như nhau → DP dồn lực chống lỗi thua nhanh nhất là góc gậy $\theta$, lực kéo xe về tâm yếu.
- **4 hướng cải tiến (từ giữ nguyên DP bảng → RL hiện đại):**
  1. **Chia bin không đều (Non-uniform bins — ngay trong DP Lab 1):** Nén nhiều bin quanh `v ≈ 0` (thay vì trải rộng tới `±3.0`) và chia mịn hơn gần biên `x`, hoặc phân bổ bin lệch theo độ nhạy như `(x, v, θ, ω) = (12, 10, 10, 8)`.
  2. **Reward Shaping nhẹ khi lập kế hoạch (Planning):** Dùng thưởng dẫn hướng $r'(s, a) = 1 - \alpha (x/2.4)^2 - \beta v^2$ ($\alpha, \beta$ nhỏ) để ép DP chủ động kéo xe về tâm `x ≈ 0` và hãm `v ≈ 0` *(khi đánh giá thực chiến vẫn chấm bằng `+1` gốc của Gymnasium)*.
  3. **Lấy mẫu tập trung quỹ đạo thật (On-policy / DAgger-style):** Cho policy DP vòng 1 chạy thật thu thêm mẫu đúng vùng xe hay trôi ra biên rồi ước lượng lại $\hat{P}$ để giảm *aliasing* cục bộ.
  4. **Xấp xỉ hàm liên tục (Tile Coding / DQN / PPO — cầu nối sang Lab 2–3):** Nhận thẳng 4 số thực liên tục `(x, v, θ, ω)`, bỏ hoàn toàn bước chia bin nên đạt trần `500/500` ổn định.

---

## Lưu ý nhanh dễ nhầm khi vấn đáp

1. **`truncated` là 500 bước, không phải 500 điểm:** Đừng trả lời "đạt 500 reward thì truncate" — hãy nói rõ là giới hạn bước của `TimeLimit`, chỉ trùng số 500 vì mặc định mỗi bước `+1`.
2. **Đừng nhầm biên `observation_space` với biên thua thật của CartPole:** Gymnasium khai báo `Box` rộng `±4.8` và `±24°`, nhưng ngưỡng cắt `terminated` thực tế hẹp bằng một nửa: **`±2.4` và `±12°`**.
3. **Nhớ tách 2 tầng khi hỏi Deterministic vs Stochastic:** Vật lý gốc `CartPole-v1` là **tất định**, nhưng **MDP chia bin** ở Phase 2–3 là **xác suất (non-deterministic)** vì hiệu ứng gộp ô (*aliasing*).
4. **Đừng đánh đồng từ "Model" giữa Deep Learning và RL:** Bên DL, "model" là mạng neural (Agent); còn trong **Model-Based RL**, "Model" là **mô hình mô phỏng môi trường $(\hat{P}, \hat{R})$**.
5. **Phân biệt rõ vai trò lấy mẫu (`uniform`) vs kiểm định (`Random Policy`):** Ở Phase 2 chuẩn hóa, ta thu `500k` mẫu đều (`uniform`) để phủ kín hộp 4D dựng Model, sau đó mới thả cùng `Random Policy` chạy song song trên Env thật và Model ảo để chấm độ sát — không dùng `Random Policy` đi thu mẫu vì sẽ bỏ trống hơn 90% không gian.
6. **Hỏi "VI hay PI nhanh hơn?" phải tách 2 ý:** Theo **số vòng đổi chiến lược**, PI ít hơn hẳn (`8` vs `969`); nhưng theo **thời gian chạy thật & RAM**, **VI nhanh và nhẹ nhất** (`0.905s`, `+0.2 MB`) vì mỗi vòng của PI gánh nặng bước Policy Evaluation bên trong (`4,676` sweeps hoặc giải hệ tuyến tính tốn `+101.6 MB` / `+389.0 MB`).
7. **Đừng nhầm giảm `eps` với overfit Deep Learning:** DP hội tụ về đúng 1 điểm cố định $V^*$ nên không bị overfit theo số vòng lặp; rủi ro thật sự là **tốn sweep vô ích / đụng nhiễu `float64`**, còn thứ làm giảm điểm chơi thật ở `14 bins` là **Model Exploitation** (tối ưu trên bản đồ $\hat{P}$ bị thiếu dữ liệu).
8. **Nếu dùng Reward Shaping để giữ xe ở giữa ray `x ≈ 0`:** Phải tách bạch rõ **thưởng dẫn hướng lúc giải DP** vs **thưởng gốc `+1` lúc đánh giá trên môi trường thật** để phép so sánh với Random Agent luôn công bằng.
