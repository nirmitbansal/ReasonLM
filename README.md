# ReasonLM — A Reasoning LLM Built from Absolute Scratch

**ReasonLM** is an end-to-end, pure-PyTorch reasoning language model built from first principles—zero `transformers`, `tiktoken`, `tokenizers`, `nn.Embedding`, `nn.MultiheadAttention`, `nn.LayerNorm`, `nn.RMSNorm`, or `F.scaled_dot_product_attention`. Every component, from byte-level BPE tokenization through RoPE, Grouped-Query Attention (GQA), SwiGLU, cross-entropy loss, Stage 1 pretraining, Stage 2 `<think>` SFT, and Stage 3 GRPO reinforcement learning with verifiable rewards, is implemented and verified explicitly.

---

## Architecture Overview

```text
Raw UTF-8 Text
   │
   ▼
01_tokenizer.py / 08_cloud_data_prep.py
   Byte-Level BPE (base 0..255 -> 32,768 merges on cloud)
   + 8 atomic SFT special tokens (<|pad|>, <|eos|>, <|user|>, <|assistant|>,
     <think>, </think>, <answer>, </answer>) => vocab_size = 32,776
   │
   ▼
02_embeddings_rope.py
   TokenEmbedding (raw 2D Parameter lookup table; weight-tied to lm_head)
   + Rotary Position Embeddings (RoPE, precomputed cos/sin rotation)
   │
   ▼
03_transformer_block.py  (× 16 layers for 125M | × 7 layers for 5M local)
   Pre-Norm Residual Layout:
     x = x + CausalSelfAttention_GQA_RoPE(RMSNorm(x), cos, sin)
     x = x + SwiGLUFeedForward(RMSNorm(x))
       where SiLU(z) = z * sigmoid(z)
   │
   ▼
04_local_micro_llm.py (ReasonLM, weight-tied lm_head)
   Final RMSNorm -> Linear(d_model, vocab_size, bias=False)
   │
   ├──► Stage 1: 05_pretrain_125m.py  (Next-token pretraining, uint16 memmap shards, SHA-256 atomic ckpts)
   ├──► Stage 2: 06_sft_think.py      (Reasoning SFT, embedding resize, -100 prompt/pad masking)
   └──► Stage 3: 07_grpo_rl.py        (GRPO RLVR: PPO clipping + Schulman k3 KL vs. frozen pi_ref)
```

| Config | `vocab_size` | `d_model` | `n_layers` | `n_heads` / `n_kv_heads` | `hidden_dim` | `max_seq_len` | Trainable Params |
| :--- | ---: | ---: | ---: | :---: | ---: | ---: | ---: |
| `local_smoke` (Stage 1 / 2–3) | `276` / `284` | `256` | `7` | `8` / `4` | `688` | `128` | `5.15M` |
| `cloud_125m` (Stage 1 / 2–3) | `32,768` / `32,776` | `768` | `16` | `12` / `4` | `2,048` | `1,024` | `125.85M` / `125.86M` |

---

## Training Results (Honest Evaluation)

### 1. 125.86M Cloud Run (Kaggle T4, `float16` AMP + `GradScaler`)

Full evaluation scorecard: [CLOUD_TRAINING_RESULTS.md](CLOUD_TRAINING_RESULTS.md) · Full run log: [cloud_training.log](cloud_training.log)

| Stage | Dataset & Steps | Key Metrics | Outcome |
| :--- | :--- | :--- | :--- |
| **Stage 1: Pretraining** | FineWeb-Edu + ~10% procedural math, `1,800` steps (`~118M` tokens, `vocab=32,768`) | `ValLoss 3.9034` / `PPL 49.57` | Base checkpoint verified (`125.85M` params, SHA-256 `c8a59e4f15bedbb9...`) |
| **Stage 2: Think SFT** | GSM8K train (`7,473`) + procedural math (`12,000`), `600` steps (`vocab=32,776`) | `ValLoss 3.7981 -> 0.8388` · Format/EOS `87.0%` · Exact Match `89/200 (44.5%)` | Clean `<think>...</think><answer>...</answer><|eos|>` format learned; `125.86M` params |
| **Stage 3: GRPO RL** | `60` steps (`G=6`, `prompts/step=2`, `kl_beta=0.04`, `lr=1e-5`) | Format/EOS **`87.0% -> 97.0% (+10.0%)`** · Mean Reward `0.6625 -> 0.3625 (-0.3000)` · Exact Match `89/200 (44.5%) -> 24/200 (12.0%) (-32.5%)` | Format/EOS improved cleanly; frozen `pi_ref` diff `0.00e+00`; **see diagnosis below** |

**Stage 3 GRPO Diagnosis (Why Exact Match Regressed on T4):**
With only `prompts/step=2` (`12` rollouts/step) and an ungrounded exact-answer reward, small-batch variance drove sharp KL spikes (`0.35–0.46` at steps 52 and 58) while strongly rewarding `<think>...</think><answer>...</answer><|eos|>` formatting (`+0.25`) over harder multi-step word problems. As a result, format/EOS compliance jumped to `97.0%`, but the policy regressed on exact math accuracy (including cases with lucky final answers over flawed scratchpad steps). Larger `prompts_per_step`, tighter KL control, and **operand-grounded verifiable rewards** directly address this—validated locally in `08_grpo_math_lift.py` below.

### 2. Local CPU Grounded-Reward Math Lift (`08_grpo_math_lift.py`, 50 Strictly Held-Out Unseen Problems)

To isolate and verify GRPO math lift after clearing the Cold-Start SFT threshold (`25%–65%`), `08_grpo_math_lift.py` introduces a **grounded verifiable reward** (`max = 1.40`: `+0.25` format/EOS, `+0.15` true tens/ones operand grounding inside `<think>`, `+1.00` exact match gated on grounding):

| Metric (50 Held-Out Unseen Problems, Greedy) | Step-6 Static SFT | Phase-A Cold-Start SFT (step 300) | Phase-B Post-GRPO (45 steps) | GRPO Lift |
| :--- | ---: | ---: | ---: | ---: |
| Format Pass % | `96.0%` | `100.0%` | `98.0%` | `-2.0%` |
| EOS Clean-Stop % | `100.0%` | `100.0%` | `100.0%` | `+0.0%` |
| Operand-Grounded `<think>` % | `0.0%` | `86.0%` | **`96.0%`** | **`+10.0%`** |
| Greedy Exact-Match Math % | `0.0% (0/50)` | `26.0% (13/50)` | **`28.0% (14/50)`** | **`+2.0%`** |
| Mean Grounded Reward (`/1.40`) | `0.2440` | `0.6390` | **`0.6710`** | **`+0.0320`** |

Verified held-out arithmetic slip fixes:
- `15 + 46` (expected `61`): `5+6=12, 50+12=62 -> <answer> 62` (`0.40`) **fixed to** `5+6=11, 50+11=61 -> <answer> 61` (`1.40`).
- `46 - 44` (expected `2`): `6-4=1, 0+1=1 -> <answer> 1` (`0.40`) **fixed to** `6-4=2, 0+2=2 -> <answer> 2` (`1.40`).

---

## Model Weights (GitHub Release `v1.0.0`)

Large model binaries are excluded from Git via `.gitignore` and hosted on GitHub Releases:

- **Release page**: https://github.com/nirmitbansal/ReasonLM/releases/tag/v1.0.0
- **Direct download**: https://github.com/nirmitbansal/ReasonLM/releases/download/v1.0.0/reasonlm_125m_grpo_fp16_weights.pt
- **File size**: `288.12 MB` (`302,114,289` bytes, FP16 inference-only export)
- **SHA-256 prefix**: `0227B56E78C6CEE3`
- **Expected local path**: `checkpoints/grpo_cloud_125m/reasonlm_125m_grpo_fp16_weights.pt`

The matching 32K tokenizers are tracked directly in the repository at:
- `data/cloud_125m/cloud_tokenizer.json` (Stage 1 base BPE, `32,768` tokens)
- `data/cloud_125m/cloud_sft_tokenizer.json` (Stage 2/3 SFT+GRPO, `32,776` tokens)

```bash
mkdir -p checkpoints/grpo_cloud_125m
curl -L -o checkpoints/grpo_cloud_125m/reasonlm_125m_grpo_fp16_weights.pt \
  https://github.com/nirmitbansal/ReasonLM/releases/download/v1.0.0/reasonlm_125m_grpo_fp16_weights.pt
```

---

## Quickstart

### 1. Environment Setup
```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# Linux / macOS:      source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Local CPU Reproduction (`01` → `08`, $0)
```bash
python 01_tokenizer.py          # Train byte-level BPE -> tokenizer.json
python 02_embeddings_rope.py    # Verify row-lookup embeddings & RoPE invariances
python 03_transformer_block.py  # Verify RMSNorm, GQA causal mask, SwiGLU & grad flow
python 04_local_micro_llm.py    # Train ~5.15M micro-LLM sanity check (150 steps)
python 05_pretrain_125m.py --profile local_smoke --reset --stop-after-step 6
python 05_pretrain_125m.py --profile local_smoke   # SHA-256 verified resume (steps 7..10)
python 06_sft_think.py --profile local_smoke       # Special-token resize & masked SFT
python 07_grpo_rl.py --profile local_smoke         # GRPO unit tests, invariants & 30-step run
python 08_grpo_math_lift.py                        # Cold-Start SFT + grounded GRPO lift
```

To inspect the `cloud_125m` parameter audit locally with zero RAM allocated:
```bash
python 05_pretrain_125m.py --audit-only
```

### 3. Cloud GPU Training Launch (24 GB GPU)
```bash
python 09_package_cloud.py          # Runs offline synthetic dry run & creates reasonlm_cloud_bundle.zip
# On a Linux CUDA GPU instance:
unzip reasonlm_cloud_bundle.zip -d reasonlm && cd reasonlm
bash cloud_run_all.sh --auto-stop   # Optional TARGET_TOKENS=1000000000
```

---

## Repository Structure
- `01_tokenizer.py` — Pure-Python byte-level BPE tokenizer (`tokenizer.json`)
- `02_embeddings_rope.py` — Manual `TokenEmbedding` table and 3D/4D `apply_rope`
- `03_transformer_block.py` — `RMSNorm`, GQA `CausalSelfAttention`, `SwiGLUFeedForward`, `TransformerBlock`
- `04_local_micro_llm.py` — Weight-tied `ReasonLM`, from-scratch cross-entropy, cosine LR, generator
- `05_pretrain_125m.py` — Stage 1 pretraining engine (`uint16` `np.memmap`, AMP auto-select, atomic SHA-256 ckpts)
- `06_sft_think.py` — Stage 2 SFT (`SFTTokenizer`, tied embedding resize, `-100` masked CE)
- `07_grpo_rl.py` — Stage 3 GRPO RL (PPO clipping, Schulman k3 KL, verifiable rewards, scorecard writer)
- `08_grpo_math_lift.py` — Local CPU Cold-Start SFT + grounded-reward GRPO lift experiment
- `08_cloud_data_prep.py` — Fast word-cached 32K BPE trainer + streaming FineWeb-Edu/GSM8K builder
- `09_package_cloud.py` — Offline cloud-wiring dry run & zip packager
- `cloud_run_all.sh` — End-to-end Linux GPU launcher with optional `--auto-stop`
- `requirements.txt` / `requirements_cloud.txt` — Minimal dependencies (`torch>=2.6.0`, `numpy>=2.0`, `pyarrow`, `huggingface_hub`)
- `CLOUD_TRAINING_RESULTS.md` / `cloud_training.log` — 125M Kaggle T4 scorecard and full execution log

## License
Released under the [MIT License](LICENSE).
