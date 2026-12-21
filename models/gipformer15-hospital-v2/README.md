# Gipformer-1.5-Hospital v2 (`Zipformer RNN-T`, ONNX INT8 / FP32)

Fine-tuned Vietnamese hospital ASR model trained from [`g-group-ai-lab/gipformer1.5-68M-rnnt`](https://huggingface.co/g-group-ai-lab/gipformer1.5-68M-rnnt) on speaker-disjoint Gold data ([`notworLe/robo-helper-hospital-vi-asr`](https://huggingface.co/datasets/notworLe/robo-helper-hospital-vi-asr), `946 Train / 255 Val / 265 Test`, 0 speaker overlap) using the `v2` augmentation recipe (`35% Clean / 45% Train-Only Babble + Distance / 20% Child` + SpecAugment) via [`notebooks/07_gipformer15_hospital_v2_colab.ipynb`](../../notebooks/07_gipformer15_hospital_v2_colab.ipynb).

- **Hugging Face:** [`TDV/gipformer1.5-hospital-vi`](https://huggingface.co/TDV/gipformer1.5-hospital-vi) (public — hosts both INT8 & FP32 ONNX weights + benchmark plots)

- **Architecture:** `Zipformer2` RNN-T (`68.6M` params, 16 kHz, 80-dim Fbank, UPPERCASE 2,000-token BPE)
- **License:** `CC-BY-NC-4.0` (inherited from `g-group-ai-lab/gipformer1.5-68M-rnnt`)
- **Report:** [`docs/progress/audio_data_mining/10_GIPFORMER_VS_PHOASR_RESULTS.md`](../../docs/progress/audio_data_mining/10_GIPFORMER_VS_PHOASR_RESULTS.md)

## Tracked vs. Local Files (GitHub 100 MB File Limit)

- **Tracked in Git (recommended CPU edge deployment, `71.77 MB` total, `< 100 MB` per file):**
  - `encoder.int8.onnx` (`~72.8 MB`), `decoder.int8.onnx` (`~1.3 MB`), `joiner.int8.onnx` (`~1.0 MB`)
  - `tokens.txt`, `bpe.model`, `bpe.vocab`, `config.json`, `SHA256SUMS.txt`
- **Hugging Face / Local only (ignored by `.gitignore` due to GitHub's 100 MB file limit):**
  - FP32 ONNX (`encoder.onnx` `250.92 MiB`, `decoder.onnx` `4.93 MiB`, `joiner.onnx` `3.91 MiB`) are hosted on [`TDV/gipformer1.5-hospital-vi`](https://huggingface.co/TDV/gipformer1.5-hospital-vi); PyTorch `best.pt` (`262.14 MiB`) remains local / Colab Drive only.

## Benchmark Summary (`Test N=265 x 4`, Plain `modified_beam_search beam=4`)

| Variant | Runtime | Comp. Val WER | Test `clean_1m` WER / EM | Test `babble_10dB_2m` WER / EM | `10dB_2m` PhoBERT Intent | Latency P50 / VRAM |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`INT8 Plain` (Git default)** | CPU (`4` threads) | `4.56%` | `2.05%` / `92.08%` | `6.07%` / `83.40%` | **`98.11%`** | **`59–78 ms`** / **`0 MB`** |
| **`FP32 Plain`** | CPU (`4` threads) | **`4.41%`** | **`1.96%`** / **`92.83%`** | **`5.34%`** / **`84.53%`** | **`98.11%`** | `~65–74 ms` / **`0 MB`** |
| **`FP32 Plain`** | RTX 4060 GPU | `—` | `1.96%` / `92.83%` | `5.39%` / `84.15%` | `—` | `280–362 ms` / `783 MB` |
| *Reference: `PhoASR LoRA v2`* | *RTX 4060 GPU FP16* | *`8.44%`* | *`1.87%` / `90.94%`* | *`11.05%` / `71.32%`* | *`93.58%`* | *`292 ms` / `1,080 MB`* |
