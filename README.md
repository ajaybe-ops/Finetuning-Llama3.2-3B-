<div align="center">

# Fine-Tuning Llama 3.2 3B with Unsloth

**Parameter-efficient supervised fine-tuning of Llama-3.2-3B-Instruct on 100k instructions — 4-bit QLoRA, one 16 GB T4, 13 minutes of training.**

[![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.10-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Unsloth](https://img.shields.io/badge/Unsloth-2026.5.1-00A67E)](https://github.com/unslothai/unsloth)
[![Transformers](https://img.shields.io/badge/%F0%9F%A4%97%20Transformers-5.5-FFD21E)](https://huggingface.co/docs/transformers)
[![PEFT](https://img.shields.io/badge/PEFT-QLoRA%20r%3D16-7B61FF)](https://huggingface.co/docs/peft)
[![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter&logoColor=white)](https://jupyter.org/)
[![GPU](https://img.shields.io/badge/GPU-1x%20T4%2016GB-76B900?logo=nvidia&logoColor=white)](https://colab.research.google.com/)
[![License](https://img.shields.io/badge/License-MIT-green)](./LICENSE)

[Quickstart](#quickstart) · [How it works](#how-it-works-step-by-step) · [Results](#hardware--performance) · [Roadmap](#roadmap)

</div>

---

## At a glance

| | |
|---|---|
| **Base model** | [`unsloth/Llama-3.2-3B-Instruct`](https://huggingface.co/unsloth/Llama-3.2-3B-Instruct) (Meta Llama 3.2, 3.2B params) |
| **Technique** | QLoRA — 4-bit NF4 base + LoRA adapters on all 7 projection matrices |
| **Trainable params** | 24,313,856 / 3,237,063,680 — **0.75%** of the model |
| **Dataset** | [`mlabonne/FineTome-100k`](https://huggingface.co/datasets/mlabonne/FineTome-100k) — 100,000 ShareGPT conversations |
| **Stack** | Unsloth · TRL `SFTTrainer` · PEFT · Transformers · bitsandbytes |
| **Hardware** | 1× Tesla T4, 14.6 GB VRAM (free-tier Colab) |
| **Throughput** | 1.23 samples/s · 0.077 steps/s at effective batch size 16 |
| **Measured run** | 60 steps in **780 s (13.0 min)**, final train loss **1.017** |

---

## Executive summary

This repository fine-tunes **Llama-3.2-3B-Instruct** on 100k instruction-following conversations using **Unsloth**, a kernel-level optimization layer that makes LoRA training roughly **2× faster** and cuts **up to 70% of VRAM** versus a stock Hugging Face + FlashAttention-2 QLoRA setup. The goal is a reproducible, single-GPU reference pipeline: from a raw ShareGPT dataset to a chat-formatted SFT dataset, a 4-bit QLoRA training run, saved adapter weights, and a working inference loop — no multi-GPU cluster, no 40 GB card, no cloud bill.

The engineering point is not that a 3B model can be fine-tuned. It is that the **entire lifecycle** — data normalization, chat templating, memory budget, training configuration, artifact management, and generation — is handled explicitly, with every hyperparameter and every measured number documented.

---

## Key features & technical highlights

- **Parameter-efficient fine-tuning (PEFT)** — LoRA rank `r=16`, `α=16` on `q, k, v, o, gate, up, down`; only 0.75% of weights are updated, so the run fits a consumer GPU and the artifact is ~50 MB instead of 6.4 GB.
- **4-bit quantized base (QLoRA)** — `load_in_4bit=True` loads the frozen backbone in NF4, dropping weight memory from ~6.4 GB (fp16) to ~2.3 GB while leaving the trainable adapters in higher precision.
- **Unsloth patched kernels** — custom Triton kernels + manual autograd for RoPE, RMSNorm, SwiGLU and cross-entropy; the run logs `28 QKV layers, 28 O layers, 28 MLP layers` patched.
- **Memory-aware configuration** — explicit `max_seq_length`, gradient accumulation to reach an effective batch of 16 on a 14.6 GB card, and Unsloth's gradient checkpointing path.
- **Automatic precision selection** — `bf16` when the GPU supports it, `fp16` otherwise; on a T4 (SM 7.5, no bf16) the run correctly falls back to fp16.
- **Correct chat formatting** — ShareGPT conversations normalized with `standardize_sharegpt()`, then rendered through the **Llama 3.1 chat template** via `apply_chat_template(tokenize=False)`, producing a single `text` field for `SFTTrainer`.
- **Reproducible training telemetry** — loss, throughput, step timing and trainable-parameter counts are captured from the actual run (see [Results](#hardware--performance)), not estimated.
- **End-to-end inference path** — reload the saved adapter, apply the same chat template, and generate with sampling; the notebook includes a real generated sample.

---

## Tech stack

| Layer | Tool | Version | Role |
|---|---|---|---|
| Model | Meta Llama 3.2 3B Instruct | 3.2 | Base instruct-tuned LLM |
| Training kernel | [Unsloth](https://github.com/unslothai/unsloth) | 2026.5.1 | Fast patched forward/backward, memory savings |
| Trainer | [TRL](https://huggingface.co/docs/trl) `SFTTrainer` | 0.24.0 | Supervised fine-tuning loop |
| Adapters | [PEFT](https://huggingface.co/docs/peft) | 0.18.1 | LoRA injection and serialization |
| Quantization | bitsandbytes | 0.49.2 | 4-bit NF4 weight loading |
| Runtime | PyTorch + CUDA | 2.10.0 / cu128 | GPU execution |
| Model I/O | Transformers + `datasets` | 5.5.0 / 4.3.0 | Loading, tokenization, dataset mapping |
| Environment | Python · Jupyter/Colab | 3.12 | Notebook execution |

---

## Architecture & workflow

```text
+--------------------------------------------------------------------------+
| 1.  DATA                                                                 |
|     mlabonne/FineTome-100k  ->  100,000 ShareGPT conversations           |
+--------------------------------------------------------------------------+
                                   |
                                   v
+--------------------------------------------------------------------------+
| 2.  PROMPT FORMATTING                                                    |
|     standardize_sharegpt()  ->  get_chat_template("llama-3.1")           |
|     apply_chat_template(tokenize=False)  ->  one "text" column           |
+--------------------------------------------------------------------------+
                                   |
                                   v
+--------------------------------------------------------------------------+
| 3.  4-BIT MODEL LOAD                                                     |
|     Llama-3.2-3B-Instruct  |  load_in_4bit=True  |  seq_len 2,048        |
|     ~2.3 GB frozen weights (vs ~6.4 GB in fp16)                          |
+--------------------------------------------------------------------------+
                                   |
                                   v
+--------------------------------------------------------------------------+
| 4.  LoRA ADAPTERS                                                        |
|     r=16, alpha=16  |  q,k,v,o,gate,up,down  |  24.3M trainable (0.75%)  |
+--------------------------------------------------------------------------+
                                   |
                                   v
+--------------------------------------------------------------------------+
| 5.  SFT  (TRL SFTTrainer + Unsloth patched kernels)                      |
|     batch 4 x grad-accum 4 = 16  |  lr 2e-4  |  60 steps  |  fp16 on T4  |
+--------------------------------------------------------------------------+
                                   |
                                   v
+--------------------------------------------------------------------------+
| 6.  ARTIFACTS                                                            |
|     finetuned_model/ -> adapter_config.json + adapter_model.safetensors  |
+--------------------------------------------------------------------------+
                                   |
                                   v
+--------------------------------------------------------------------------+
| 7.  INFERENCE                                                            |
|     reload adapter  ->  apply_chat_template                              |
|     generate(max_new_tokens=512, temperature=0.7, do_sample=True)        |
+--------------------------------------------------------------------------+
```

The only parameters that ever move are the LoRA matrices injected into the attention and MLP projections. The 4-bit backbone stays frozen, which is why a 3B model trains comfortably inside 16 GB.

---

## Repository structure

```text
Finetuning-Llama3.2-3B-/
├── README.md
├── LICENSE
├── requirements.txt
├── .gitignore
├── notebooks/
│   └── 01_sft_llama32_3b_unsloth.ipynb   # full pipeline, executed end-to-end
├── src/
│   ├── train.py                          # notebook → CLI script
│   ├── infer.py                          # adapter loader + generation
│   └── push_to_hub.py                    # publish adapter to HF Hub
├── configs/
│   └── qlora_r16.yaml                    # hyperparameters, versioned
├── assets/
│   └── loss_curve.png
└── outputs/                              # git-ignored
    └── finetuned_model/                  # adapter_config.json + adapter_model.safetensors
```

> `notebooks/` is the working implementation. `src/`, `configs/` and `assets/` are the refactor target — see the [Roadmap](#roadmap).

---

## Quickstart

### Prerequisites

- A CUDA GPU with **≥ 16 GB VRAM** (T4, L4, A10G, A100). CPU-only will not work.
- Python **3.10–3.12**, NVIDIA driver supporting CUDA 12.x.
- ~5 GB free disk for the 4-bit weights and the dataset.

### 1. Environment

```bash
conda create -n llama32-sft python=3.12 -y
conda activate llama32-sft
```

### 2. PyTorch (match your CUDA)

```bash
# CUDA 12.8 — change the index URL if you run 12.1 / 12.4
pip install --upgrade pip
pip install torch==2.10.0 torchvision --index-url https://download.pytorch.org/whl/cu128
```

### 3. Unsloth + training stack

```bash
pip install unsloth          # pulls trl, transformers, datasets, peft, bitsandbytes, xformers
pip install jupyterlab
```

### 4. Verify the GPU is actually visible

```bash
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))"
```

If this prints a CPU-only build or the wrong CUDA version, fix PyTorch **before** installing Unsloth — a mismatched `torch` is the single most common setup failure.

### 5. Run

```bash
jupyter lab notebooks/01_sft_llama32_3b_unsloth.ipynb
```

Execute top to bottom. Training takes ~13 minutes for the committed 60-step configuration on a T4.

<details>
<summary><b>Colab (zero install)</b></summary>

Open the notebook in Colab, select **Runtime → Change runtime type → T4 GPU**, and run all cells. The first cell installs the stack. Note that free-tier Colab is fp16-only (no bf16 on T4) and has a session time limit.
</details>

### CUDA compatibility notes

| GPU | Compute capability | Recommended dtype | Notes |
|---|---|---|---|
| T4 | 7.5 | `fp16` | No bf16, no FlashAttention-2; this is the reference run |
| L4 / A10G | 8.9 | `bf16` | Faster memory bandwidth, bf16 stable |
| A100 / H100 | 8.0 / 9.0 | `bf16` | FlashAttention-2 path enabled automatically |

The notebook handles this with `bf16=torch.cuda.is_bf16_supported()` and `fp16=not torch.cuda.is_bf16_supported()` — never hardcode `bf16=True` on a T4.

---

## How it works (step by step)

### 1. Configuration

| Knob | Value | Rationale |
|---|---|---|
| `max_seq_length` | 2,048 | Covers the bulk of FineTome turns while keeping activation memory inside 16 GB |
| `load_in_4bit` | `True` | NF4 backbone; ~2.3 GB of frozen weights |
| `r` / `lora_alpha` | 16 / 16 | `α/r = 1`; enough capacity for style/format adaptation without overfitting |
| `target_modules` | all 7 projections | Full-rank coverage beats attention-only LoRA at this scale |
| `per_device_train_batch_size` | 4 | Largest micro-batch that fits a T4 at 2,048 tokens |
| `gradient_accumulation_steps` | 4 | Effective batch **16** |
| `learning_rate` | 2e-4 | Standard LoRA range; higher than full fine-tuning since only adapters move |
| `warmup_steps` | 5 | Short ramp for a short run |
| `max_steps` | 60 | Pipeline validation, not convergence |
| `logging_steps` | 1 | Full loss trace for the curve |

### 2. Load the model in 4-bit

```python
from unsloth import FastLanguageModel

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name="unsloth/Llama-3.2-3B-Instruct",
    max_seq_length=2048,
    load_in_4bit=True,
)
```

Unsloth resolves this to its pre-quantized `llama-3.2-3b-instruct-unsloth-bnb-4bit` build, so the download is ~2.35 GB rather than the ~6.4 GB fp16 checkpoint. The base weights are frozen for the rest of the run; only the adapters receive gradients.

### 3. Attach LoRA adapters

```python
model = FastLanguageModel.get_peft_model(
    model,
    r=16,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                    "gate_proj", "up_proj", "down_proj"],
    lora_alpha=16,
    lora_dropout=0.0,
    bias="none",
    use_gradient_checkpointing="unsloth",   # recompute activations, ~30% less VRAM
    random_state=3407,
)
```

Result: **24,313,856 trainable parameters out of 3,237,063,680 (0.75%)**, confirmed in the training banner.

### 4. Build the SFT dataset

```python
from unsloth.chat_templates import get_chat_template, standardize_sharegpt
from datasets import load_dataset

tokenizer = get_chat_template(tokenizer, chat_template="llama-3.1")
ds = load_dataset("mlabonne/FineTome-100k", split="train")
dataset = standardize_sharegpt(ds)

dataset = dataset.map(
    lambda examples: {
        "text": [
            tokenizer.apply_chat_template(convo, tokenize=False)
            for convo in examples["conversations"]
        ]
    },
    batched=True,
)
```

Three deliberate choices: ShareGPT rows are **normalized** before templating (role names and turn structure vary across sources); the **Llama 3.1 chat template** is applied so training matches the inference-time prompt format exactly; and templating runs with `tokenize=False` so `SFTTrainer` owns tokenization and truncation via `dataset_text_field="text"`. A train/inference template mismatch is the most common cause of "the model ignores its fine-tune" — this pipeline avoids it structurally.

### 5. Train with `SFTTrainer`

```python
from trl import SFTTrainer
from transformers import TrainingArguments
import torch

trainer = SFTTrainer(
    model=model,
    train_dataset=dataset,
    dataset_text_field="text",
    max_seq_length=2048,
    args=TrainingArguments(
        per_device_train_batch_size=4,
        gradient_accumulation_steps=4,
        warmup_steps=5,
        max_steps=60,
        learning_rate=2e-4,
        fp16=not torch.cuda.is_bf16_supported(),
        bf16=torch.cuda.is_bf16_supported(),
        logging_steps=1,
        output_dir="outputs",
    ),
)
trainer.train()
```

`max_steps=60` rather than `num_train_epochs` is intentional: 100k examples at 1.23 samples/s is a ~22-hour epoch on a T4, so the committed run is a **cheap pipeline proof** (60 × 16 = 960 samples, 0.96% of one epoch) that exercises every stage — data mapping, forward/backward, checkpointing, saving, generation — in 13 minutes.

### 6. Training metrics

The run reports, verbatim:

```python
TrainOutput(global_step=60, training_loss=1.0173590699831645, metrics={
    'train_runtime': 780.2905,
    'train_samples_per_second': 1.23,
    'train_steps_per_second': 0.077,
    'train_loss': 1.0173590699831645,
    'epoch': 0.0096
})
```

| Metric | Value |
|---|---|
| Global step | 60 / 60 |
| Final train loss | **1.017** |
| Wall clock | **780 s (13.0 min)** |
| Samples/s | 1.23 |
| Steps/s | 0.077 |
| Epochs completed | 0.0096 (0.96%) |
| Memory footprint | Fits a 14.6 GB T4 (4-bit weights ≈ 2.3 GB) |

A final train loss of **1.017** after 60 steps shows the adapters are fitting the chat-formatted target distribution rather than diverging. It is **not** a convergence result — see the reproducibility notes below.

### 7. Save the adapter — and publish it

The notebook saves the adapter locally:

```python
model.save_pretrained("finetuned_model")
tokenizer.save_pretrained("finetuned_model")   # required for standalone reload
```

To publish to the Hugging Face Hub (recommended for a portfolio — makes the work verifiable):

```python
from huggingface_hub import login

login()  # or set HF_TOKEN in the environment
model.push_to_hub("ajaybe-ops/Llama-3.2-3B-Instruct-FineTome-QLoRA", private=False)
tokenizer.push_to_hub("ajaybe-ops/Llama-3.2-3B-Instruct-FineTome-QLoRA", private=False)
```

Optionally merge the adapter into the base weights for a standalone checkpoint, or export GGUF for `llama.cpp` / Ollama:

```python
model.save_pretrained_merged("merged_model", tokenizer, save_method="merged_16bit")
model.save_pretrained_gguf("gguf_model", tokenizer, quantization_method="q4_k_m")
```

> **Never commit the `finetuned_model/` directory.** Adapters belong on the Hub behind a version tag; binaries in git are a review smell.

### 8. Inference

```python
from unsloth import FastLanguageModel

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name="finetuned_model",
    max_seq_length=2048,
    load_in_4bit=True,
)
FastLanguageModel.for_inference(model)   # switches to Unsloth's faster inference path

messages = [{"role": "user", "content": "What are the key principles of investment?"}]
prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
inputs = tokenizer(prompt, return_tensors="pt").to("cuda")

outputs = model.generate(
    **inputs,
    max_new_tokens=512,
    temperature=0.7,
    do_sample=True,
    pad_token_id=tokenizer.pad_token_id,
)
print(tokenizer.batch_decode(outputs, skip_special_tokens=True)[0])
```

Sample output from the committed run:

> **Q:** What are the key principles of investment?
>
> **A:** 1. Diversification: Investing in a variety of assets to reduce risk and increase potential returns. 2. Long-term perspective: Investing for the long-term, rather than trying to make quick profits. 3. Risk management: Understanding and managing risk to minimize potential losses. 4. Dollar-cost averaging: Investing a fixed amount of money at regular intervals, regardless of market conditions. 5. Compounding: Reinvesting earnings to take advantage of the power of compounding. 6. Rebalancing: Periodically reviewing and adjusting your portfolio to maintain its target asset allocation. […]

The response style is the signal: structured, numbered, imperative — the FineTome distribution, not the base model's default voice.

---

## Hardware & performance

| GPU | VRAM | Dtype | 60 steps (batch 16) | Full epoch (100k) |
|---|---|---|---|---|
| **Tesla T4** (Colab free) | 16 GB | fp16 | **13.0 min — measured** | ~22.5 h |
| L4 | 24 GB | bf16 | ~5–7 min (est.) | ~10 h (est.) |
| A100 40GB | 40 GB | bf16 | ~2–4 min (est.) | ~4 h (est.) |

Estimates are extrapolated from the measured T4 throughput and typical memory-bandwidth scaling; only the T4 row is verified in this repository.

**Memory levers, in order of impact**

1. `max_seq_length` — activation memory scales with sequence length; 2,048 → 1,024 roughly halves it.
2. `per_device_train_batch_size` — drop to 1–2 and raise `gradient_accumulation_steps` to preserve the effective batch.
3. `use_gradient_checkpointing="unsloth"` — recomputes activations instead of storing them.
4. 4-bit loading — already applied; this is what makes a 3B model fit a 16 GB card at all.
5. Sequence packing (`packing=True`) — removes padding waste; the largest available throughput win on short conversations.

**Reproducibility notes**

- The committed run used `max_seq_length=2,848` and Unsloth's default LoRA arguments; the snippets above pin 2,048 and explicit LoRA values. Re-run to match artifacts exactly.
- 60 steps = 0.96% of one epoch. Loss 1.017 proves the pipeline is correct, not that the model has converged. A real training run needs 1–3 epochs on a curated subset (start at 1–5k examples, not 100k).
- Adapters are not committed to this repository. Clone and run the notebook to reproduce; or pull the published adapter from the Hub.

---

## Roadmap

| Area | Next step | Why it matters |
|---|---|---|
| **Evaluation** | MMLU / GSM8K / MT-Bench subset before and after fine-tuning | A fine-tune without a benchmark is an anecdote. This is the first thing a reviewer looks for. |
| **Data quality** | Curate a 1–5k domain subset, add dedup + length filtering | 100k noisy rows teaches format, not capability. Data work is the highest-leverage lever. |
| **Alignment** | DPO / ORPO on preference pairs after SFT | SFT teaches format; preference optimization teaches behavior. |
| **Quantization** | GGUF export (`q4_k_m`, `q5_k_m`) + Ollama modelfile | Makes the model runnable on laptops and edge devices, not just GPUs. |
| **Serving** | FastAPI + vLLM (or TGI) with streaming, batching, health checks | Turns a notebook into a service with a p99 latency number. |
| **RAG** | Vector store + retrieval over a domain corpus, grounded citations | Fine-tuning changes style; retrieval changes knowledge. Production systems need both. |
| **Engineering hygiene** | Refactor notebook → `src/train.py` + YAML config, pin `requirements.txt`, CI smoke test, W&B tracking | The difference between a demo and a maintainable repo. |

---

## Contributing

Issues and PRs are welcome — particularly evaluation harnesses, dataset curation scripts, and serving benchmarks.

```bash
git clone https://github.com/ajaybe-ops/Finetuning-Llama3.2-3B-.git
cd Finetuning-Llama3.2-3B-
git checkout -b feature/your-feature
# make changes, run the notebook end to end, then open a PR
```

Please keep changes reproducible: pin versions, log the hardware you ran on, and include before/after numbers.

---

## Acknowledgements

Built on [Unsloth](https://github.com/unslothai/unsloth), [TRL](https://github.com/huggingface/trl), [PEFT](https://github.com/huggingface/peft), [Transformers](https://github.com/huggingface/transformers), and [bitsandbytes](https://github.com/bitsandbytes-foundation/bitsandbytes). Base model: [Meta Llama 3.2](https://ai.meta.com/blog/llama-3-2-connect-2024-vision-edge-mobile-devices/) (Llama 3.2 Community License). Dataset: [`mlabonne/FineTome-100k`](https://huggingface.co/datasets/mlabonne/FineTome-100k).

---

<div align="center">

### Ajay Krishna M.

**AI Engineer** — LLM fine-tuning · PEFT/QLoRA · inference optimization · applied ML systems

[![GitHub](https://img.shields.io/badge/GitHub-ajaybe--ops-181717?logo=github&logoColor=white)](https://github.com/ajaybe-ops)
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97-Hugging%20Face-FFD21E)](https://huggingface.co/ajaybe-ops)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-Connect-0A66C2?logo=linkedin&logoColor=white)](https://www.linkedin.com/in/)

*If this pipeline saved you a cloud bill, a star helps others find it.*

</div>

---

## License

Released under the [MIT License](./LICENSE). The Llama 3.2 base weights remain subject to the **Llama 3.2 Community License** — review it before any commercial deployment.
