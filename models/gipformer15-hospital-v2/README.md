# Gipformer-1.5-Hospital v2 (`Zipformer RNN-T`, ONNX INT8 / FP32)

Fine-tuned Vietnamese hospital ASR model trained from [`g-group-ai-lab/gipformer1.5-68M-rnnt`](https://huggingface.co/g-group-ai-lab/gipformer1.5-68M-rnnt) on speaker-disjoint Gold data (`TDV/robo-helper-hospital-vi-asr`, `946 Train / 255 Val / 265 Test`, 0 speaker overlap) using the `v2` augmentation recipe (`35% Clean / 45% Train-Only Babble + Distance / 20% Child` + SpecAugment) via [`notebooks/07_gipformer15_hospital_v2_colab.ipynb`](../../notebooks/07_gipformer15_hospital_v2_colab.ipynb).

- **Architecture:** `Zipformer2` RNN-T (`68.6M` params, 16 kHz, 80-dim Fbank, UPPERCASE 2,000-token BPE)
- **License:** `CC-BY-NC-4.0` (inherited from `g-group-ai-lab/gipformer1.5-68M-rnnt`)
- **Report:** [`docs/progress/audio_data_mining/10_GIPFORMER_VS_PHOASR_RESULTS.md`](../../docs/progress/audio_data_mining/10_GIPFORMER_VS_PHOASR_RESULTS.md)

## Tracked vs. Local Files (GitHub 100 MB File Limit)

- **Tracked in Git (recommended CPU edge deployment, `71.77 MB` total, `< 100 MB` per file):**
  - `encoder.int8.onnx` (`~72.8 MB`), `decoder.int8.onnx` (`~1.3 MB`), `joiner.int8.onnx` (`~1.0 MB`)
  - `tokens.txt`, `bpe.model`, `bpe.vocab`, `config.json`, `SHA256SUMS.txt`
- **Local / Colab Drive only (ignored by `.gitignore` due to GitHub's 100 MB file limit):**
  - `encoder.onnx` FP32 (`263.1 MB`), `decoder.onnx` (`5.17 MB`), `joiner.onnx` (`4.10 MB`), and PyTorch `best.pt` (`274.9 MB`).

## Benchmark Summary (`Test N=265 x 4`, Plain `modified_beam_search beam=4`)

| Variant | Runtime | Comp. Val WER | Test `clean_1m` WER / EM | Test `babble_10dB_2m` WER / EM | `10dB_2m` PhoBERT Intent | Latency P50 / VRAM |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`INT8 Plain` (Git default)** | CPU (`4` threads) | `4.56%` | `2.05%` / `92.08%` | `6.07%` / `83.40%` | **`98.11%`** | **`59–78 ms`** / **`0 MB`** |
| **`FP32 Plain`** | CPU (`4` threads) | **`4.41%`** | **`1.96%`** / **`92.83%`** | **`5.34%`** / **`84.53%`** | **`98.11%`** | `~65–74 ms` / **`0 MB`** |
| **`FP32 Plain`** | RTX 4060 GPU | `—` | `1.96%` / `92.83%` | `5.39%` / `84.15%` | `—` | `280–362 ms` / `783 MB` |
| *Reference: `PhoASR LoRA v2`* | *RTX 4060 GPU FP16* | *`8.44%`* | *`1.87%` / `90.94%`* | *`11.05%` / `71.32%`* | *`93.58%`* | *`292 ms` / `1,080 MB`* |
