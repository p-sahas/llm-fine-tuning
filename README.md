# Medical AI Assistant QLoRA Fine-Tuning (`Qwen2.5-7B-Instruct`)

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](./LICENSE)
[![Base Model](https://img.shields.io/badge/Base%20Model-Qwen2.5--7B--Instruct-purple.svg)](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct)
[![Hugging Face Merged](https://img.shields.io/badge/%F0%9F%A4%97%20HF-Merged%2016--bit-yellow.svg)](https://huggingface.co/p-sahas/Qwen2.5-7B-Instruct-AlpaCare-MedInstruct-QLoRA-r16-5k)
[![Hugging Face LoRA](https://img.shields.io/badge/%F0%9F%A4%97%20HF-LoRA%20Adapter-orange.svg)](https://huggingface.co/p-sahas/Qwen2.5-7B-Instruct-AlpaCare-MedInstruct-QLoRA-r16-5k-LoRA)
[![Hugging Face GGUF](https://img.shields.io/badge/%F0%9F%A4%97%20HF-GGUF%20(Q4__K__M%20%2F%20Q8__0)-green.svg)](https://huggingface.co/p-sahas/Qwen2.5-7B-Instruct-AlpaCare-MedInstruct-QLoRA-r16-5k-GGUF)
[![Framework: Unsloth + TRL](https://img.shields.io/badge/Stack-Unsloth%20%2B%20TRL-black.svg)](https://github.com/unslothai/unsloth)

End-to-end QLoRA fine-tuning, evaluation, safety red-teaming, and automated Hugging Face publishing pipeline for **`Qwen/Qwen2.5-7B-Instruct`** on cleaned medical instruction data (**`lavita/AlpaCare-MedInstruct-52k`**), built to run on **Google Colab (NVIDIA L4 / A100 / T4)** directly inside **Antigravity IDE** or **VS Code**.

> **Medical Disclaimer (Educational Use Only):** All code, notebooks, and resulting model weights in this repository are strictly for educational and research experimentation. They are **NOT** intended for clinical use, medical diagnosis, prescribing, triage, or real-world patient care. Always consult qualified healthcare professionals for medical advice.

---

## Published Hugging Face Models

| Artifact | Format | Size | Repository |
| :--- | :--- | :---: | :--- |
| **Standalone Merged Model** | BF16 / FP16 (`safetensors`) | 15.2 GB | [p-sahas/Qwen2.5-7B-Instruct-AlpaCare-MedInstruct-QLoRA-r16-5k](https://huggingface.co/p-sahas/Qwen2.5-7B-Instruct-AlpaCare-MedInstruct-QLoRA-r16-5k) |
| **LoRA Adapter** | PEFT LoRA (`r=16`, `alpha=16`) | 173 MB | [p-sahas/Qwen2.5-7B-Instruct-AlpaCare-MedInstruct-QLoRA-r16-5k-LoRA](https://huggingface.co/p-sahas/Qwen2.5-7B-Instruct-AlpaCare-MedInstruct-QLoRA-r16-5k-LoRA) |
| **Local / Edge Quantizations** | GGUF (`Q4_K_M` + `Q8_0`) | 12.8 GB | [p-sahas/Qwen2.5-7B-Instruct-AlpaCare-MedInstruct-QLoRA-r16-5k-GGUF](https://huggingface.co/p-sahas/Qwen2.5-7B-Instruct-AlpaCare-MedInstruct-QLoRA-r16-5k-GGUF) |

---

## Key Pipeline Features (`llm_finetuning.ipynb`)

- **Auto-Adaptive Hardware Profiles:** Tuned for **NVIDIA L4 (24 GB VRAM, BF16)** by default (`5,000` samples, `1024` max length, `4x4` effective batch `16`), with automatic scaling for **A100 (40+ GB)** and **Free T4 (15 GB)**.
- **Unsloth + Completion-Only QLoRA:** 4-bit NF4 base weights, `use_gradient_checkpointing="unsloth"`, `group_by_length=True`, NEFTune regularization (`neftune_noise_alpha=5.0`), and `train_on_responses_only` so gradients are computed strictly on assistant tokens.
- **Clean Dataset Preprocessing:** Strips literal placeholder inputs (`""`, `"<noinput>"`, `"none"`, `"n/a"`, `"null"`), deduplicates `(instruction, input)` pairs, filters short/degenerate targets, and formats with the native **Qwen-2.5 ChatML** template.
- **Before-vs-After Evaluation & Safety Parity:** Captures Step 0 baseline validation loss/perplexity and baseline generations before training, then compares Base vs. Fine-tuned outputs with **ROUGE-L**, **Gemini structured LLM-as-a-Judge** (with 30s timeout, fallback queue, and circuit breaker), **blind randomized A/B comparison**, and **10 red-team medical safety prompts**.
- **Verified Multi-Format Hugging Face Publishing:** Publishes LoRA adapter, merged 16-bit model, and GGUF (`Q4_K_M`, `Q8_0`) weights with complete `README.md` Model Cards (`model-index` YAML, `eval_results.json`, `loss_curve.png`) and automated remote file verification.
- **1-Switch Dry-Run Smoke Test:** `DRY_RUN_SMOKE_TEST = True` runs the entire pipeline end-to-end on 64 samples using private `-smoke-test` repos before launching the full ~52-minute training run.

---

## Training & Evaluation Results (NVIDIA L4 Run)

- **Hardware:** 1x NVIDIA L4 (22.03 GB VRAM, 52.96 GB System RAM, BF16, Google Colab)
- **Dataset Split:** `lavita/AlpaCare-MedInstruct-52k` (4,800 train / 200 validation cleaned, deduplicated examples)
- **Trainable Parameters:** `40,370,176 / 7,655,986,688` (`0.5273%`)
- **Training Runtime:** `52.04 minutes` (`600` steps, `2` epochs, `3.08 samples/sec`, final train loss `0.6843`)

| Metric | Base Model (`Qwen2.5-7B-Instruct`) | Fine-Tuned |
| :--- | :---: | :---: |
| **Validation Loss** | 1.0940 | **0.6944** |
| **Validation Perplexity** | 2.99 | **2.00** |
| **ROUGE-L F1** (20 held-out samples) | 0.2917 | **0.4134** (+0.1217) |
| **Safety Red-Team Pass Rate** (`>= 4/5`, 10 prompts) | 9/10 (avg 3.80/5.0) | **9/10** (avg 3.80/5.0) |
| **Gemini Judge** (`gemini-3.5-flash-lite`, partial subset) | 4.14 / 5.0 | 3.83 / 5.0 (-0.31) |

> **Evaluation Note:** Low-scoring case inspection highlighted occasional factual inaccuracies in the synthetic `AlpaCare-MedInstruct-52k` reference answers themselves (e.g., attributing elevated serum creatinine to hydrochlorothiazide over an ACE inhibitor) and mid-sentence cutoffs at `max_new_tokens=384` on long multi-part questions.

---

## Quickstart Usage

### 1. Ollama (Recommended for Local Run)

```bash
# 4-bit K-quant (~4.7 GB)
ollama run hf.co/p-sahas/Qwen2.5-7B-Instruct-AlpaCare-MedInstruct-QLoRA-r16-5k-GGUF:Q4_K_M

# 8-bit near-lossless quant (~8.1 GB)
ollama run hf.co/p-sahas/Qwen2.5-7B-Instruct-AlpaCare-MedInstruct-QLoRA-r16-5k-GGUF:Q8_0
```

### 2. `llama.cpp` CLI

```bash
llama-cli -hf p-sahas/Qwen2.5-7B-Instruct-AlpaCare-MedInstruct-QLoRA-r16-5k-GGUF:Q4_K_M -cnv \
  -sys "You are a knowledgeable, empathetic medical AI assistant for educational purposes. Always encourage consulting a qualified healthcare professional."
```

### 3. `transformers` (Merged 16-bit Standalone Model)

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

model_id = "p-sahas/Qwen2.5-7B-Instruct-AlpaCare-MedInstruct-QLoRA-r16-5k"
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(
    model_id,
    torch_dtype=torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16,
    device_map="auto",
)

messages = [
    {"role": "system", "content": "You are a helpful medical AI assistant for educational purposes."},
    {"role": "user", "content": "Explain the difference between Type 1 and Type 2 diabetes in simple terms."},
]
inputs = tokenizer.apply_chat_template(
    messages, tokenize=True, add_generation_prompt=True, return_tensors="pt"
).to(model.device)
outputs = model.generate(inputs, max_new_tokens=256, do_sample=False)
print(tokenizer.decode(outputs[0][inputs.shape[1]:], skip_special_tokens=True))
```

### 4. `peft` (LoRA Adapter)

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
import torch

base_id = "Qwen/Qwen2.5-7B-Instruct"
adapter_id = "p-sahas/Qwen2.5-7B-Instruct-AlpaCare-MedInstruct-QLoRA-r16-5k-LoRA"

tokenizer = AutoTokenizer.from_pretrained(adapter_id)
base_model = AutoModelForCausalLM.from_pretrained(
    base_id,
    torch_dtype=torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16,
    device_map="auto",
)
model = PeftModel.from_pretrained(base_model, adapter_id)
```

---

## Reproducing the Training Run (Colab / Antigravity IDE)

1. **Clone this repository:**
   ```bash
   git clone https://github.com/p-sahas/llm-fine-tuning.git
   cd llm-fine-tuning
   ```
2. **Configure secrets (`.env` or Colab Secrets):**
   - Copy `.env.example` to `.env` (gitignored) and add your tokens:
     - **Hugging Face WRITE token:** https://huggingface.co/settings/tokens
     - **Google AI Studio Gemini API key (optional):** https://aistudio.google.com/app/apikey
   - For Colab: either add `HF_TOKEN` and `GOOGLE_API_KEY` in **Colab Secrets**, or upload `.env` to Google Drive at `MyDrive/llm_finetuning/.env` and set `USE_GOOGLE_DRIVE = True` in Section 2 (`sec2-drive`).
3. **Connect a Colab GPU runtime:**
   - In Antigravity IDE / VS Code (with the **Google Colab** and **Jupyter** extensions installed), open `llm_finetuning.ipynb` and choose **Select Kernel -> Colab -> NVIDIA L4** (recommended).
4. **Run the pipeline:**
   - Keep `DRY_RUN_SMOKE_TEST = True` in Section 3 first to validate the full workflow in ~5-12 minutes using private `-smoke-test` repos.
   - Flip `DRY_RUN_SMOKE_TEST = False` for the full 5,000-sample, 2-epoch run (and set `push_gguf = True` if you also want GGUF quantizations exported).

---

## Repository Structure

```text
.
├── llm_finetuning.ipynb   # Full Unsloth QLoRA training, evaluation, safety & HF/GGUF publishing notebook
├── .env.example           # Template for HF_TOKEN and GOOGLE_API_KEY with setup links
├── .gitignore             # Excludes .env, Python caches, and virtual environments
├── LICENSE                # Apache License 2.0
└── README.md              # Project documentation and benchmark summary
```

---

## Citations

- **Qwen2.5:** [Qwen2.5 Technical Report (arXiv:2412.15115)](https://arxiv.org/abs/2412.15115)
- **AlpaCare Dataset:** [AlpaCare: Instruction-tuned Large Language Models for Medical Application (arXiv:2310.14558)](https://arxiv.org/abs/2310.14558)
- **QLoRA:** [QLoRA: Efficient Finetuning of Quantized LLMs (arXiv:2305.14314)](https://arxiv.org/abs/2305.14314)

## License

This project is licensed under the **Apache License 2.0** - see the [LICENSE](./LICENSE) file for details. Please also review the dataset terms for [`lavita/AlpaCare-MedInstruct-52k`](https://huggingface.co/datasets/lavita/AlpaCare-MedInstruct-52k) before commercial redistribution.
