"""
03_transformer_block.py - From-Scratch Modern Transformer Block (Pure PyTorch)

Part of ReasonLM (Project 3): a Reasoning LLM built from absolute scratch.

Architecture (Llama / Qwen-style pre-norm decoder block):
    x = x + CausalSelfAttention_GQA_RoPE(RMSNorm(x), cos, sin)
    x = x + SwiGLUFeedForward(RMSNorm(x))

Every operation is written explicitly from basic tensor math and bias-free
`torch.nn.Linear(..., bias=False)` projections—no `nn.MultiheadAttention`,
`nn.LayerNorm`, `nn.RMSNorm`, or `F.scaled_dot_product_attention`.
"""

import importlib
import math
import sys
from pathlib import Path

import torch

# Ensure Step 1 and Step 2 modules in this directory can be imported via importlib.
_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

tokenizer_module = importlib.import_module("01_tokenizer")
BPETokenizer = tokenizer_module.BPETokenizer

rope_module = importlib.import_module("02_embeddings_rope")
TokenEmbedding = rope_module.TokenEmbedding
precompute_rope_cos_sin = rope_module.precompute_rope_cos_sin
apply_rope = rope_module.apply_rope


def silu(z: torch.Tensor) -> torch.Tensor:
    """Explicit SiLU (Swish) activation: SiLU(z) = z * sigmoid(z)."""
    return z * torch.sigmoid(z)


class RMSNorm(torch.nn.Module):
    """Root Mean Square Layer Normalization (no mean-centering, no bias).

    Normalizes each token vector x in R^dim by its root-mean-square magnitude:
        RMS(x) = sqrt(mean(x^2) + eps)
        y = (x / RMS(x)) * weight

    The RMS computation runs in float32 for numerical stability even when the
    model operates in lower precision (e.g., float16/bfloat16) later on.
    """

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        # Learnable per-channel gain initialized to 1.0 (identity scaling at init).
        self.weight = torch.nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Compute 1 / sqrt(mean(x^2) + eps) in float32 along the last dimension.
        inv_rms = torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + self.eps)
        # Normalize in float32, cast back to original dtype, then apply learned scale.
        x_norm = (x.float() * inv_rms).to(x.dtype)
        return x_norm * self.weight


class CausalSelfAttention(torch.nn.Module):
    """Multi-head Causal Self-Attention with RoPE and Grouped-Query Attention (GQA).

    With n_kv_heads < n_heads, multiple query heads share each key/value head,
    reducing KV projection parameters and KV-cache memory by (n_heads / n_kv_heads).
    """

    def __init__(self, d_model: int, n_heads: int, n_kv_heads: int) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(
                f"d_model ({d_model}) must be divisible by n_heads ({n_heads})"
            )
        if n_heads % n_kv_heads != 0:
            raise ValueError(
                f"n_heads ({n_heads}) must be divisible by n_kv_heads ({n_kv_heads})"
            )

        head_dim = d_model // n_heads
        if head_dim % 2 != 0:
            raise ValueError(f"head_dim ({head_dim}) must be even for RoPE")

        self.d_model = d_model
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = head_dim
        self.n_rep = n_heads // n_kv_heads

        # Bias-free linear projections for Q, K, V, and output recombination O.
        self.w_q = torch.nn.Linear(d_model, n_heads * head_dim, bias=False)
        self.w_k = torch.nn.Linear(d_model, n_kv_heads * head_dim, bias=False)
        self.w_v = torch.nn.Linear(d_model, n_kv_heads * head_dim, bias=False)
        self.w_o = torch.nn.Linear(n_heads * head_dim, d_model, bias=False)

        # Stored (detached) during forward() so verification tests can inspect T x T weights.
        self.last_attn_weights: torch.Tensor | None = None

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> torch.Tensor:
        batch_size, seq_len, d_model = x.shape

        # 1. Project inputs into Q, K, V and split into 4D (B, H, T, head_dim) tensors.
        q = self.w_q(x).view(batch_size, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.w_k(x).view(batch_size, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.w_v(x).view(batch_size, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)

        # 2. Rotate Q and K (never V) with RoPE using head_dim frequency tables.
        # apply_rope handles 4D (B, H, T, head_dim) via (1, 1, T, head_dim // 2) broadcasting.
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        # 3. For GQA, repeat each KV head `n_rep` times so head counts match n_heads.
        if self.n_kv_heads < self.n_heads:
            k = k.repeat_interleave(self.n_rep, dim=1)
            v = v.repeat_interleave(self.n_rep, dim=1)

        # 4. Scaled dot-product attention scores: (B, n_heads, T, T).
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)

        # 5. Strictly causal mask: upper triangle above main diagonal (j > i) -> -inf.
        causal_mask = torch.triu(
            torch.ones(seq_len, seq_len, device=x.device, dtype=torch.bool),
            diagonal=1,
        )
        scores = scores.masked_fill(causal_mask, -float("inf"))

        # 6. Softmax in float32 for stability, then cast back to x.dtype.
        attn_weights = torch.softmax(scores.float(), dim=-1).to(x.dtype)
        self.last_attn_weights = attn_weights.detach()

        # 7. Weighted sum of values -> (B, n_heads, T, head_dim).
        out = attn_weights @ v

        # 8. Merge heads back to (B, T, d_model) and apply output projection.
        out = out.transpose(1, 2).contiguous().view(batch_size, seq_len, d_model)
        return self.w_o(out)


class SwiGLUFeedForward(torch.nn.Module):
    """SwiGLU gated feed-forward network (three bias-free linear projections).

    Computes:
        FFN(x) = W_down( SiLU(W_gate(x)) * W_up(x) )

    The element-wise gate lets the network smoothly modulate which transformed
    features flow back into the residual stream.
    """

    def __init__(self, d_model: int, hidden_dim: int) -> None:
        super().__init__()
        self.w_gate = torch.nn.Linear(d_model, hidden_dim, bias=False)
        self.w_up = torch.nn.Linear(d_model, hidden_dim, bias=False)
        self.w_down = torch.nn.Linear(hidden_dim, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(silu(self.w_gate(x)) * self.w_up(x))


class TransformerBlock(torch.nn.Module):
    """Single pre-norm Transformer decoder block with residual connections."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_kv_heads: int,
        hidden_dim: int,
        rms_eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.attn_norm = RMSNorm(d_model, eps=rms_eps)
        self.attn = CausalSelfAttention(d_model, n_heads, n_kv_heads)
        self.ffn_norm = RMSNorm(d_model, eps=rms_eps)
        self.ffn = SwiGLUFeedForward(d_model, hidden_dim)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> torch.Tensor:
        # Pre-norm residual layout keeps gradient paths clean across deep stacks.
        x = x + self.attn(self.attn_norm(x), cos, sin)
        x = x + self.ffn(self.ffn_norm(x))
        return x


def _pad_or_truncate(ids: list[int], target_len: int, pad_id: int = 32) -> list[int]:
    """Pad (right-side with ASCII space byte `32`) or truncate IDs to `target_len`."""
    if len(ids) >= target_len:
        return ids[:target_len]
    return ids + [pad_id] * (target_len - len(ids))


if __name__ == "__main__":
    torch.manual_seed(42)

    # Configuration matching Step 3 specification.
    B, T = 2, 12
    d_model = 64
    n_heads = 4
    n_kv_heads = 2
    head_dim = d_model // n_heads  # 16
    hidden_dim = 176

    # Load real vocabulary from Step 1 (tokenizer.json).
    tokenizer = BPETokenizer()
    tokenizer_path = _SCRIPT_DIR / "tokenizer.json"
    tokenizer.load(tokenizer_path)
    vocab_size = len(tokenizer.vocab)

    raw_texts = [
        "12+34=<think>10+30=40,2+4=6,40+6=46</think><answer>46</answer>",
        "25+13=<think>20+10=30,5+3=8,30+8=38</think><answer>38</answer>",
    ]
    batch_ids = [
        _pad_or_truncate(tokenizer.encode(text), target_len=T, pad_id=32)
        for text in raw_texts
    ]
    token_ids = torch.tensor(batch_ids, dtype=torch.long)

    # Build Step 2 embedding + head_dim RoPE tables and Step 3 TransformerBlock.
    embedding = TokenEmbedding(vocab_size=vocab_size, d_model=d_model)
    cos, sin = precompute_rope_cos_sin(max_seq_len=32, dim=head_dim, base=10000.0)
    block = TransformerBlock(
        d_model=d_model,
        n_heads=n_heads,
        n_kv_heads=n_kv_heads,
        hidden_dim=hidden_dim,
    )

    # Forward pass: token IDs -> TokenEmbedding -> TransformerBlock.
    x = embedding(token_ids)
    out = block(x, cos, sin)

    print(f"Loaded tokenizer from {tokenizer_path.name} (vocab_size={vocab_size})")
    print(
        f"Config: B={B}, T={T}, d_model={d_model}, n_heads={n_heads}, "
        f"n_kv_heads={n_kv_heads}, head_dim={head_dim}, hidden_dim={hidden_dim}\n"
    )

    # ------------------------------------------------------------------
    # Test 1: Shape & Parameter Audit
    # ------------------------------------------------------------------
    print("=== Test 1: Shape & Parameter Audit ===")
    print(f"token_ids shape   : {tuple(token_ids.shape)} ({token_ids.dtype})")
    print(f"embeddings shape  : {tuple(x.shape)} ({x.dtype})")
    print(f"RoPE cos/sin shape: {tuple(cos.shape)} (dim=head_dim={head_dim})")
    print(f"block out shape   : {tuple(out.shape)} ({out.dtype})")
    assert tuple(out.shape) == (B, T, d_model)

    print("\nParameter counts by sublayer:")
    total_params = 0
    for name, param in block.named_parameters():
        count = param.numel()
        total_params += count
        print(f"  {name:<22}: {count:>6d}  shape={tuple(param.shape)}")

    attn_subtotal = sum(p.numel() for p in block.attn.parameters())
    ffn_subtotal = sum(p.numel() for p in block.ffn.parameters())
    print(f"  {'[attn subtotal]':<22}: {attn_subtotal:>6d}")
    print(f"  {'[ffn subtotal]':<22}: {ffn_subtotal:>6d}")
    print(f"  {'[block total]':<22}: {total_params:>6d}")
    print("Result: PASS\n")

    # ------------------------------------------------------------------
    # Test 2: RMSNorm Scale Invariance
    # ------------------------------------------------------------------
    print("=== Test 2: RMSNorm Scale Invariance ===")
    # Use unit-scale Gaussian input so eps=1e-6 is negligible relative to mean(x^2) ~= 1.
    x_unit = torch.randn(B, T, d_model)
    norm_1x = block.attn_norm(x_unit)
    norm_100x = block.attn_norm(100.0 * x_unit)
    unit_max_diff = (norm_1x - norm_100x).abs().max().item()
    scale_inv_ok = torch.allclose(norm_1x, norm_100x, atol=1e-5, rtol=1e-5)

    # Also report the raw std=0.02 embedding comparison to show how eps=1e-6 behaves at tiny scale.
    emb_diff = (block.attn_norm(x) - block.attn_norm(100.0 * x)).abs().max().item()

    print(f"Unit-scale input  (x vs 100*x) max abs diff : {unit_max_diff:.10e}")
    print(f"torch.allclose (atol=1e-5, rtol=1e-5)       : {scale_inv_ok}")
    print(f"Emb std=0.02 note (x vs 100*x) max abs diff : {emb_diff:.10e} (due to eps=1e-6 vs mean(x^2)~4e-4)")
    assert scale_inv_ok
    print("Result: PASS\n")

    # ------------------------------------------------------------------
    # Test 3: Strict Causal No-Peeking Proof + Attention Row Sum
    # ------------------------------------------------------------------
    print("=== Test 3: Strict Causal No-Peeking Proof & Attention Row Sum ===")
    assert block.attn.last_attn_weights is not None
    attn_00 = block.attn.last_attn_weights[0, 0]  # shape (T, T)

    # Extract strict upper triangle (j > i: future positions).
    upper_mask = torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1)
    upper_vals = attn_00[upper_mask]
    upper_max = upper_vals.abs().max().item()
    row_sums = attn_00.sum(dim=-1)
    row_sums_ok = torch.allclose(row_sums, torch.ones(T), atol=1e-6)

    print("Upper-right triangle (future weights, j > i) of last_attn_weights[0, 0]:")
    for r in range(T):
        entries = []
        for c in range(T):
            if c > r:
                entries.append(f"{attn_00[r, c].item():.1f}")
            else:
                entries.append("  .")
        print(f"  row {r:2d}: " + " ".join(entries))

    print(f"\nMax abs weight in upper triangle : {upper_max:.10e}")
    print(f"Row sums                         : {[round(v, 6) for v in row_sums.tolist()]}")
    print(f"All row sums == 1.0              : {row_sums_ok}")
    assert upper_max == 0.0 and row_sums_ok

    # Mutate future tokens (indices 6..11) and verify earlier outputs (indices 0..5) do not move.
    token_ids_mod = token_ids.clone()
    token_ids_mod[:, 6:] = (token_ids[:, 6:] + 1) % vocab_size
    out_mod = block(embedding(token_ids_mod), cos, sin)

    past_max_diff = (out[:, :6, :] - out_mod[:, :6, :]).abs().max().item()
    future_max_diff = (out[:, 6:, :] - out_mod[:, 6:, :]).abs().max().item()
    past_unchanged = torch.allclose(out[:, :6, :], out_mod[:, :6, :], atol=1e-6)

    print(f"\nAfter mutating token indices 6..11:")
    print(f"  Earlier outputs [0..5] max abs diff : {past_max_diff:.10e} (allclose={past_unchanged})")
    print(f"  Future  outputs [6..11] max abs diff: {future_max_diff:.10e}")
    assert past_unchanged and future_max_diff > 0.0
    print("Result: PASS\n")

    # ------------------------------------------------------------------
    # Test 4: Gradient Flow Check
    # ------------------------------------------------------------------
    print("=== Test 4: Gradient Flow Check ===")
    block.zero_grad()
    loss = out.pow(2).mean()
    loss.backward()

    print(f"Dummy loss = out.pow(2).mean() = {loss.item():.8f}")
    all_ok = True
    for name, param in block.named_parameters():
        grad = param.grad
        has_grad = grad is not None
        is_finite = has_grad and bool(torch.isfinite(grad).all().item())
        grad_norm = grad.norm().item() if has_grad else 0.0
        non_zero = has_grad and bool(grad.abs().max().item() > 0.0)
        ok = has_grad and is_finite and non_zero
        all_ok = all_ok and ok
        print(
            f"  {name:<22}: grad_norm={grad_norm:.6e}  "
            f"finite={is_finite}  non_zero={non_zero}"
        )

    assert all_ok, "One or more parameters failed gradient flow check!"
    print("Result: PASS")
