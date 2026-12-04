---
language:
- vi
pipeline_tag: text-classification
base_model: vinai/phobert-base-v2
datasets:
- notworLe/robo-helper-hospital-vi-asr
tags:
- phobert
- text-classification
- intent-detection
- vietnamese
- hospital
- medical-robot
- noise-robust
---

# PhoBERT-base-v2-hospital-nlu-vi (20 Intents)

Hospital Vietnamese Natural Language Understanding (Intent Classification) model for the **Robo-helper-in-Hospital** voice assistant, fine-tuned from [`vinai/phobert-base-v2`](https://huggingface.co/vinai/phobert-base-v2) using Optuna HPO on a **speaker-disjoint hybrid dataset** combining filtered templates, out-of-domain `unknown` samples, and real hospital speech + LoRA v2 noisy ASR transcripts (`clean_1m` & `babble_10dB_2m`).

Drop-in compatible with `sim_vision/python/nlu/phobert_intent.py` (includes `label_map.json` for 20 classes and calibrated `threshold.json` = `0.35`).

## Held-Out Gold Test Evaluation (`N = 265`, 5 Unseen Speakers)

Evaluated across ground-truth transcripts and real outputs from [`TDV/PhoASR-whisper-small-hospital-vi`](https://huggingface.co/TDV/PhoASR-whisper-small-hospital-vi) (LoRA v2):

| Input Tier | Rule-Based (G14) | G19 PhoBERT *(Unseg.)* | TF-IDF + LogReg | **PhoBERT NLU v2** | Macro-F1 (19) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`gt_clean`** (`WER 0%`) | `93.58%` | `94.34%` | `96.98%` | **`99.25%`** | **`99.35%`** |
| **`asr_clean_1m`** (`WER 1.87%`) | `93.21%` | `94.72%` | `96.60%` | **`98.87%`** | **`98.91%`** |
| **`asr_babble_20dB_1m`** (`WER 2.28%`) | `92.83%` | `93.96%` | `96.23%` | **`98.49%`** | **`98.42%`** |
| **`asr_babble_10dB_2m`** (`WER 11.05%`) | `85.66%` | `89.06%` | `92.83%` | **`93.21%`** | **`93.24%`** |
| **`asr_babble_5dB_3m`** (`WER 86.85%`) | `34.34%` | `34.34%` | `35.47%` | **`36.23%`** | **`35.53%`** |

### 5-Fold Speaker-Grouped Cross-Validation (`18` Unseen Speakers, `1,201` Clips)

| Fold | Val Clips (`Speakers`) | Clean v2 ASR Acc / F1 | Babble 10 dB / 2 m Acc / F1 |
| :---: | :---: | :---: | :---: |
| **Fold 1** | `240` (`3 spk`) | `100.00% / 100.00%` | `90.00% / 89.71%` |
| **Fold 2** | `231` (`4 spk`) | `98.70% / 99.08%` | `93.51% / 91.48%` |
| **Fold 3** | `230` (`3 spk`) | `99.57% / 99.70%` | `93.91% / 95.36%` |
| **Fold 4** | `254` (`4 spk`) | `99.61% / 99.86%` | `98.03% / 98.50%` |
| **Fold 5** | `246` (`4 spk`) | `98.78% / 98.26%` | `94.72% / 93.99%` |
| **Mean ± Std** | **`1,201` (`18 spk`)** | **`99.33% ± 0.51%` Acc** (`99.38%` F1) | **`94.03% ± 2.57%` Acc** (`93.81%` F1) |

## Training Summary

- **Word Segmentation:** Pure-Python `underthesea` word segmentation (zero Java dependency).
- **Hybrid Training Pool (`1,504` samples, 20 classes):** Levenshtein $\ge 0.90$-filtered `seed.csv` templates + `hospital_map.json` slots + synthetic `unknown` OOD queries + Gold Train (`946` clips clean GT & LoRA v2 `clean_1m` / `babble_10dB_2m`).
- **Optuna Best Trial (#9):** `lr=5.18e-5`, `batch_size=16`, `weight_decay=1.23e-4`, `warmup_ratio=0.0827`, `label_smoothing=0.0569`, class-weighted CrossEntropy (`0.22–3.27`), Cosine LR, `conf_threshold=0.35` calibrated on Composite Val + OOD (`95.22%` Macro-F1).

## Usage (`transformers` + `underthesea`)

```python
import json
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from underthesea import word_tokenize

model_dir = "models/PhoBERT-base-v2-hospital-nlu"  # or HF repo ID
label_map = json.loads(open(f"{model_dir}/label_map.json", encoding="utf-8").read())
id2label = {idx: name for name, idx in label_map.items()}
threshold = json.loads(open(f"{model_dir}/threshold.json", encoding="utf-8").read())["conf_threshold"]

tokenizer = AutoTokenizer.from_pretrained(model_dir)
model = AutoModelForSequenceClassification.from_pretrained(model_dir).eval()

seg = word_tokenize("cho tôi hỏi khoa tim mạch ở đâu", format="text")
enc = tokenizer([seg], max_length=64, truncation=True, return_tensors="pt")
with torch.inference_mode():
    probs = torch.softmax(model(**enc).logits.float(), dim=-1)[0]
conf, idx = float(probs.max()), int(probs.argmax())
intent = id2label[idx] if conf >= threshold else "unknown"
print(intent, round(conf, 4))
```
