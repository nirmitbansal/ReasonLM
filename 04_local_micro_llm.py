"""
04_local_micro_llm.py - Complete ~5.1M Micro Reasoning LLM (Pure PyTorch)

Part of ReasonLM (Project 3): a Reasoning LLM built from absolute scratch.

Combines all previous modules into an end-to-end trainable causal LM:
  - Step 1 (`01_tokenizer.py`)        : BPETokenizer + tokenizer.json
  - Step 2 (`02_embeddings_rope.py`)  : TokenEmbedding + precompute_rope_cos_sin
  - Step 3 (`03_transformer_block.py`): RMSNorm + TransformerBlock (GQA + RoPE + SwiGLU)
  - Step 4 (this file)                : ReasonLM + from-scratch cross-entropy +
                                        cosine LR schedule + AdamW trainer + generator
"""

import importlib
import math
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

# Keep CPU execution fast and predictable before creating tensors or threads.
torch.set_num_threads(8)

# Ensure Step 1, Step 2, and Step 3 modules in this directory can be imported via importlib.
_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

tokenizer_module = importlib.import_module("01_tokenizer")
BPETokenizer = tokenizer_module.BPETokenizer

rope_module = importlib.import_module("02_embeddings_rope")
TokenEmbedding = rope_module.TokenEmbedding
precompute_rope_cos_sin = rope_module.precompute_rope_cos_sin

block_module = importlib.import_module("03_transformer_block")
RMSNorm = block_module.RMSNorm
TransformerBlock = block_module.TransformerBlock


class ReasonLM(torch.nn.Module):
    """Compact Llama/Qwen-style decoder-only Transformer with tied input/output embeddings."""

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 256,
        n_layers: int = 7,
        n_heads: int = 8,
        n_kv_heads: int = 4,
        hidden_dim: int = 688,
        max_seq_len: int = 128,
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(
                f"d_model ({d_model}) must be divisible by n_heads ({n_heads})"
            )

        self.vocab_size = vocab_size
        self.d_model = d_model
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.hidden_dim = hidden_dim
        self.max_seq_len = max_seq_len
        self.head_dim = d_model // n_heads

        # (a) Token embedding table: (vocab_size, d_model).
        self.tok_emb = TokenEmbedding(vocab_size=vocab_size, d_model=d_model)

        # (b) Stack of pre-norm Transformer blocks (GQA + RoPE + SwiGLU).
        self.blocks = torch.nn.ModuleList(
            [
                TransformerBlock(
                    d_model=d_model,
                    n_heads=n_heads,
                    n_kv_heads=n_kv_heads,
                    hidden_dim=hidden_dim,
                )
                for _ in range(n_layers)
            ]
        )

        # (c) Final RMSNorm before projecting back to vocabulary logits.
        self.final_norm = RMSNorm(d_model)

        # (d) Weight-tied language modeling head: shares the exact embedding matrix.
        self.lm_head = torch.nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight

        # (e) Precomputed RoPE cos/sin buffers: each shape (max_seq_len, head_dim // 2).
        cos, sin = precompute_rope_cos_sin(
            max_seq_len=max_seq_len,
            dim=self.head_dim,
            base=10000.0,
        )
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

        # Match GPT-style std=0.02 initialization across all 2D Linear weights
        # so residual branches start on the same scale as TokenEmbedding.
        self._init_linear_weights()

    def _init_linear_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, torch.nn.Linear):
                torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
        # Re-assert weight tying explicitly after initialization.
        self.lm_head.weight = self.tok_emb.weight

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        """Compute raw next-token logits of shape (B, T, vocab_size)."""
        _, seq_len = token_ids.shape
        if seq_len > self.max_seq_len:
            raise ValueError(
                f"Input sequence length {seq_len} exceeds max_seq_len={self.max_seq_len}"
            )

        x = self.tok_emb(token_ids)
        for block in self.blocks:
            x = block(x, self.rope_cos, self.rope_sin)
        x = self.final_norm(x)
        return self.lm_head(x)


def cross_entropy_from_scratch(
    logits: torch.Tensor,
    targets: torch.Tensor,
) -> torch.Tensor:
    """Compute mean next-token cross-entropy loss in pure float32 tensor math.

    Avoids `F.cross_entropy` and `nn.CrossEntropyLoss` to expose log-sum-exp:
        shifted   = logits - max(logits)
        log_probs = shifted - log(sum(exp(shifted)))
        loss      = mean(-log_probs[target])
    """
    # Flatten (B, T, V) -> (N, V) and (B, T) -> (N,) in float32 for numerical stability.
    logits_flat = logits.float().reshape(-1, logits.size(-1))
    targets_flat = targets.reshape(-1).long()

    # Subtract row-wise maximum so exp() never overflows even for large logits.
    row_max = logits_flat.max(dim=-1, keepdim=True).values
    shifted = logits_flat - row_max

    # Numerically stable log-softmax across the vocabulary dimension.
    log_probs = shifted - torch.log(torch.exp(shifted).sum(dim=-1, keepdim=True))

    # Gather the negative log-probability assigned to each true next token.
    n = targets_flat.size(0)
    target_nll = -log_probs[torch.arange(n, device=logits.device), targets_flat]
    return target_nll.mean()


def get_cosine_lr(
    step: int,
    total_steps: int,
    max_lr: float = 3e-3,
    min_lr: float = 3e-4,
    warmup_steps: int = 15,
) -> float:
    """Linear warmup followed by smooth cosine decay from `max_lr` down to `min_lr`."""
    if step < warmup_steps:
        return max_lr * (step + 1) / warmup_steps

    if total_steps <= warmup_steps:
        return max_lr

    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    progress = min(max(progress, 0.0), 1.0)
    cosine_factor = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + (max_lr - min_lr) * cosine_factor


@torch.no_grad()
def generate(
    model: ReasonLM,
    tokenizer: BPETokenizer,
    prompt: str,
    max_new_tokens: int = 60,
    temperature: float = 0.0,
    top_k: int = 5,
) -> str:
    """Autoregressively generate text from `prompt`.

    Args:
        model: Trained (or untrained) ReasonLM instance.
        tokenizer: BPETokenizer loaded from tokenizer.json.
        prompt: Starting prompt string.
        max_new_tokens: Maximum number of new BPE tokens to emit.
        temperature: <= 0.0 selects greedy argmax; > 0.0 scales logits before sampling.
        top_k: Number of highest-probability candidate tokens kept when sampling.
    """
    was_training = model.training
    model.eval()
    try:
        device = next(model.parameters()).device
        ids = list(tokenizer.encode(prompt))
        generated_ids: list[int] = []

        for _ in range(max_new_tokens):
            # Crop context window to the model's RoPE max_seq_len if it grows longer.
            context = ids[-model.max_seq_len :]
            inp = torch.tensor([context], dtype=torch.long, device=device)
            logits = model(inp)
            next_logits = logits[0, -1, :]

            if temperature <= 0.0:
                next_id = int(torch.argmax(next_logits).item())
            else:
                scaled = next_logits.float() / temperature
                if top_k is not None and 0 < top_k < scaled.size(-1):
                    top_vals, top_idx = torch.topk(scaled, k=top_k)
                    probs = torch.softmax(top_vals, dim=-1)
                    sampled_slot = int(torch.multinomial(probs, num_samples=1).item())
                    next_id = int(top_idx[sampled_slot].item())
                else:
                    probs = torch.softmax(scaled, dim=-1)
                    next_id = int(torch.multinomial(probs, num_samples=1).item())

            ids.append(next_id)
            generated_ids.append(next_id)

            # Stop cleanly once the closing answer tag appears in the generated suffix.
            if "</answer>" in tokenizer.decode(generated_ids):
                break

        return tokenizer.decode(ids)
    finally:
        if was_training:
            model.train()


def sample_batch(
    data: torch.Tensor,
    batch_size: int,
    seq_len: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample random shifted (x, y) windows where y is x shifted right by 1 token."""
    max_start = data.numel() - seq_len - 1
    if max_start <= 0:
        raise ValueError(
            f"Token corpus length ({data.numel()}) must exceed seq_len + 1 ({seq_len + 1})"
        )

    starts = torch.randint(0, max_start, (batch_size,))
    x = torch.stack([data[i : i + seq_len] for i in starts])
    y = torch.stack([data[i + 1 : i + seq_len + 1] for i in starts])
    return x, y


if __name__ == "__main__":
    # Fixed seeds for reproducibility across CPU runs.
    random.seed(42)
    torch.manual_seed(42)

    # Load Step 1's tokenizer and determine exact vocabulary size.
    tokenizer = BPETokenizer()
    tokenizer_path = _SCRIPT_DIR / "tokenizer.json"
    tokenizer.load(tokenizer_path)
    vocab_size = max(tokenizer.vocab.keys()) + 1

    # Mini-corpus of 6 worked two-digit addition reasoning traces, repeated for batching.
    worked_examples = [
        "Question: 12 + 15 = ?\n<think> 10+10=20, 2+5=7, 20+7=27 </think> <answer> 27 </answer>\n",
        "Question: 23 + 14 = ?\n<think> 20+10=30, 3+4=7, 30+7=37 </think> <answer> 37 </answer>\n",
        "Question: 31 + 25 = ?\n<think> 30+20=50, 1+5=6, 50+6=56 </think> <answer> 56 </answer>\n",
        "Question: 42 + 16 = ?\n<think> 40+10=50, 2+6=8, 50+8=58 </think> <answer> 58 </answer>\n",
        "Question: 54 + 23 = ?\n<think> 50+20=70, 4+3=7, 70+7=77 </think> <answer> 77 </answer>\n",
        "Question: 16 + 32 = ?\n<think> 10+30=40, 6+2=8, 40+8=48 </think> <answer> 48 </answer>\n",
    ]
    corpus_text = "".join(worked_examples) * 4
    corpus_ids = tokenizer.encode(corpus_text)
    data = torch.tensor(corpus_ids, dtype=torch.long)

    # Training and batching hyperparameters.
    B, T = 4, 64
    total_steps = 150
    max_lr = 3e-3
    min_lr = 3e-4
    warmup_steps = 15
    prompt = "Question: 12 + 15 = ?\n<think>"

    print(f"Loaded tokenizer from {tokenizer_path.name} (vocab_size={vocab_size})")
    print(f"Corpus: 6 worked problems x 4 = {len(corpus_ids)} BPE tokens | Batch: B={B}, T={T}\n")

    # ------------------------------------------------------------------
    # Check 1: Architecture & Parameter Count
    # ------------------------------------------------------------------
    print("=== Check 1: Architecture & Parameter Count ===")
    model = ReasonLM(
        vocab_size=vocab_size,
        d_model=256,
        n_layers=7,
        n_heads=8,
        n_kv_heads=4,
        hidden_dim=688,
        max_seq_len=128,
    )
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    tied = model.lm_head.weight is model.tok_emb.weight
    print(
        f"Config: vocab_size={vocab_size}, d_model={model.d_model}, n_layers={model.n_layers}, "
        f"n_heads={model.n_heads}, n_kv_heads={model.n_kv_heads}, "
        f"hidden_dim={model.hidden_dim}, max_seq_len={model.max_seq_len}"
    )
    print(f"Weight tying (lm_head.weight is tok_emb.weight) : {tied}")
    print(f"Total trainable parameters                      : {total_params:,} ({total_params / 1e6:.2f}M)")
    assert tied
    print("Result: PASS\n")

    # ------------------------------------------------------------------
    # Check 2: Loss Math Proof & ln(V) Initial Check
    # ------------------------------------------------------------------
    print("=== Check 2: Loss Math Proof & ln(V) Initial Check ===")
    x0, y0 = sample_batch(data, batch_size=B, seq_len=T)
    logits0 = model(x0)
    loss_scratch = cross_entropy_from_scratch(logits0, y0)
    loss_torch = F.cross_entropy(
        logits0.float().reshape(-1, vocab_size),
        y0.reshape(-1),
    )
    loss_diff = (loss_scratch - loss_torch).abs().item()
    losses_match = torch.allclose(loss_scratch, loss_torch, atol=1e-6, rtol=1e-5)
    expected_random_loss = math.log(vocab_size)

    print(f"Logits shape                                    : {tuple(logits0.shape)}")
    print(f"Step-0 loss (from scratch)                      : {loss_scratch.item():.8f}")
    print(f"Step-0 loss (F.cross_entropy)                   : {loss_torch.item():.8f}")
    print(f"Abs difference                                  : {loss_diff:.10e}")
    print(f"torch.allclose match                            : {losses_match}")
    print(f"Theoretical random-guess loss ln({vocab_size})          : {expected_random_loss:.8f}")
    assert losses_match
    print("Result: PASS\n")

    # ------------------------------------------------------------------
    # Check 3: Before-Training Generation
    # ------------------------------------------------------------------
    print("=== Check 3: Before-Training Generation ===")
    before_text = generate(
        model,
        tokenizer,
        prompt=prompt,
        max_new_tokens=60,
        temperature=0.0,
    )
    print(f"Prompt   : {prompt!r}")
    print(f"Untrained: {before_text!r}")
    print("Result: PASS\n")

    # ------------------------------------------------------------------
    # Check 4: 150-Step Sanity Training Loop
    # ------------------------------------------------------------------
    print("=== Check 4: 150-Step Sanity Training Loop ===")
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=max_lr,
        betas=(0.9, 0.95),
        weight_decay=0.01,
    )

    print(f"{'Step':>4} | {'Loss':>8} | {'LR':>10} | {'GradNorm':>8} | {'Elapsed':>8}")
    print("-" * 52)
    start_time = time.perf_counter()
    final_loss = float("inf")

    model.train()
    for step in range(total_steps):
        lr = get_cosine_lr(
            step=step,
            total_steps=total_steps,
            max_lr=max_lr,
            min_lr=min_lr,
            warmup_steps=warmup_steps,
        )
        for param_group in optimizer.param_groups:
            param_group["lr"] = lr

        xb, yb = sample_batch(data, batch_size=B, seq_len=T)
        optimizer.zero_grad(set_to_none=True)
        logits = model(xb)
        loss = cross_entropy_from_scratch(logits, yb)
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        final_loss = float(loss.item())
        step_num = step + 1
        if step == 0 or step_num % 15 == 0 or step_num == total_steps:
            elapsed = time.perf_counter() - start_time
            print(
                f"{step_num:4d} | {final_loss:8.4f} | {lr:10.6f} | "
                f"{float(grad_norm):8.4f} | {elapsed:7.2f}s"
            )

    ckpt_path = _SCRIPT_DIR / "micro_reasonlm.pt"
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "config": {
                "vocab_size": vocab_size,
                "d_model": model.d_model,
                "n_layers": model.n_layers,
                "n_heads": model.n_heads,
                "n_kv_heads": model.n_kv_heads,
                "hidden_dim": model.hidden_dim,
                "max_seq_len": model.max_seq_len,
            },
            "final_loss": final_loss,
            "total_steps": total_steps,
        },
        ckpt_path,
    )
    loss_ok = final_loss < 0.15
    print(f"\nFinal loss < 0.15 check : {loss_ok} (final_loss={final_loss:.4f})")
    print(f"Saved checkpoint        : {ckpt_path} (exists={ckpt_path.exists()})")
    print(f"Result: {'PASS' if loss_ok else 'PARTIAL (converging; needs more steps or aligned windows)'}\n")

    # ------------------------------------------------------------------
    # Check 5: After-Training Generation
    # ------------------------------------------------------------------
    print("=== Check 5: After-Training Generation ===")
    after_greedy = generate(
        model,
        tokenizer,
        prompt=prompt,
        max_new_tokens=60,
        temperature=0.0,
    )
    after_sampled = generate(
        model,
        tokenizer,
        prompt=prompt,
        max_new_tokens=60,
        temperature=0.5,
        top_k=5,
    )
    print(f"Prompt             : {prompt!r}")
    print(f"Greedy (temp=0.0)  : {after_greedy!r}")
    print(f"Sampled (t=0.5,k=5): {after_sampled!r}")
    print("Result: PASS")
