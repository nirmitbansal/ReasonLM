"""
02_embeddings_rope.py - From-Scratch Token Embeddings & Rotary Position Embeddings (RoPE)

Part of ReasonLM (Project 3): a Reasoning LLM built from absolute scratch.

Why Token Embeddings + RoPE?
- Step 1 turned text into integer token IDs (0..275). Integer IDs carry no
  geometric meaning (token 50 is not "close to" token 51 or "twice" token 25).
- A Token Embedding layer maps each discrete ID to a dense, learnable vector
  in R^d_model by simply indexing a row from a 2D weight matrix.
- Self-attention itself is permutation-equivariant: without positional info,
  it cannot tell "12+34" apart from "34+12".
- RoPE encodes position by rotating pairs of dimensions (even, odd) by an angle
  m * theta_i proportional to sequence position m. Rotating preserves vector
  norms and makes dot products depend ONLY on relative distance (m - n).
"""

import importlib
import sys
from pathlib import Path

import torch

# Ensure Step 1 (01_tokenizer.py) in this directory can be imported via importlib.
_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

tokenizer_module = importlib.import_module("01_tokenizer")
BPETokenizer = tokenizer_module.BPETokenizer


class TokenEmbedding(torch.nn.Module):
    """Pure row-lookup token embedding table built without torch.nn.Embedding.

    Stores a single learnable 2D matrix `weight` of shape (vocab_size, d_model).
    Forward lookup `self.weight[token_ids]` gathers row `token_ids[..., t]` for
    every position in the input batch.
    """

    def __init__(self, vocab_size: int, d_model: int) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model

        # Raw 2D parameter table initialized with small Gaussian noise (std=0.02),
        # matching standard GPT-style initialization so early activations stay stable.
        self.weight = torch.nn.Parameter(torch.randn(vocab_size, d_model) * 0.02)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        """Look up embedding vectors for integer token IDs.

        Args:
            token_ids: Integer tensor of shape (B, T) with values in [0, vocab_size).

        Returns:
            Float tensor of shape (B, T, d_model).
        """
        if token_ids.dtype not in (torch.int64, torch.int32, torch.int16, torch.uint8):
            raise TypeError(f"Expected integer token_ids tensor, got {token_ids.dtype}")
        # Direct 2D fancy indexing: row i of self.weight becomes the vector for token ID i.
        return self.weight[token_ids]


def precompute_rope_cos_sin(
    max_seq_len: int,
    dim: int,
    base: float = 10000.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Precompute cosine and sine rotation tables for Rotary Position Embeddings.

    Each consecutive pair of channels (2i, 2i+1) forms a 2D plane rotated at
    angular frequency:
        theta_i = 1 / (base ** (2i / dim))    for i = 0, 1, ..., dim // 2 - 1

    Low indices (small i) rotate quickly to capture sharp local order;
    high indices (large i) rotate slowly to capture long-range relative distance.

    Args:
        max_seq_len: Maximum sequence length m supported by the table.
        dim: Embedding dimension (d_model for 3D input, head_dim for 4D input).
             Must be even so channels pair cleanly into 2D planes.
        base: Wavelength scaling base (standard value: 10000.0).

    Returns:
        Tuple (cos, sin), each of shape (max_seq_len, dim // 2).
    """
    if dim % 2 != 0:
        raise ValueError(f"RoPE dimension must be even, got {dim}")

    # Inverse frequencies theta_i of shape (dim // 2,).
    inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))

    # Position indices m = [0, 1, ..., max_seq_len - 1] of shape (max_seq_len,).
    positions = torch.arange(max_seq_len).float()

    # Outer product m * theta_i -> angle matrix of shape (max_seq_len, dim // 2).
    angles = torch.outer(positions, inv_freq)

    return torch.cos(angles), torch.sin(angles)


def apply_rope(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    """Apply Rotary Position Embeddings to a 3D or 4D tensor.

    Supports both:
      - 3D tensors: (B, T, D)              — full token embeddings
      - 4D tensors: (B, H, T, head_dim)    — multi-head Q/K projections (for Step 3)

    To rotate a single vector at an arbitrary position `p`, pass a 1-row slice
    `cos[p : p + 1]` and `sin[p : p + 1]` with `T = 1`.

    For each 2D pair (x_even, x_odd) at position m and frequency theta_i:
        x_even' = x_even * cos(m * theta_i) - x_odd * sin(m * theta_i)
        x_odd'  = x_even * sin(m * theta_i) + x_odd * cos(m * theta_i)
    """
    if x.ndim == 3:
        seq_len, dim = x.shape[1], x.shape[2]
        # Broadcast (T, dim // 2) -> (1, T, dim // 2) across batch B.
        cos_pos = cos[:seq_len].unsqueeze(0)
        sin_pos = sin[:seq_len].unsqueeze(0)
    elif x.ndim == 4:
        seq_len, dim = x.shape[2], x.shape[3]
        # Broadcast (T, head_dim // 2) -> (1, 1, T, head_dim // 2) across B and H.
        cos_pos = cos[:seq_len].unsqueeze(0).unsqueeze(0)
        sin_pos = sin[:seq_len].unsqueeze(0).unsqueeze(0)
    else:
        raise ValueError(
            f"apply_rope expects a 3D (B, T, D) or 4D (B, H, T, head_dim) tensor, "
            f"got shape {tuple(x.shape)}"
        )

    if dim % 2 != 0:
        raise ValueError(f"Last dimension must be even for RoPE, got {dim}")
    if cos.shape[0] < seq_len or sin.shape[0] < seq_len:
        raise ValueError(
            f"RoPE tables cover up to {min(cos.shape[0], sin.shape[0])} positions, "
            f"but input has sequence length {seq_len}"
        )
    if cos.shape[1] != dim // 2 or sin.shape[1] != dim // 2:
        raise ValueError(
            f"Expected RoPE table last dim {dim // 2}, "
            f"got cos={cos.shape[1]}, sin={sin.shape[1]}"
        )

    # Match dtype/device so apply_rope stays safe across float32/float64/GPU later.
    cos_pos = cos_pos.to(device=x.device, dtype=x.dtype)
    sin_pos = sin_pos.to(device=x.device, dtype=x.dtype)

    # Split channels into even (0, 2, 4, ...) and odd (1, 3, 5, ...) halves.
    x_even = x[..., 0::2]
    x_odd = x[..., 1::2]

    # Apply the 2D rotation matrix [[cos, -sin], [sin, cos]] to every pair.
    rot_even = x_even * cos_pos - x_odd * sin_pos
    rot_odd = x_even * sin_pos + x_odd * cos_pos

    # Interleave rotated pairs back into [even0, odd0, even1, odd1, ...] -> x.shape.
    return torch.stack((rot_even, rot_odd), dim=-1).reshape(x.shape)


def _pad_or_truncate(ids: list[int], target_len: int, pad_id: int = 32) -> list[int]:
    """Pad (right-side with ASCII space byte `32`) or truncate IDs to `target_len`."""
    if len(ids) >= target_len:
        return ids[:target_len]
    return ids + [pad_id] * (target_len - len(ids))


if __name__ == "__main__":
    torch.manual_seed(42)

    # Load Step 1's trained BPE vocabulary directly from tokenizer.json.
    tokenizer = BPETokenizer()
    tokenizer_path = _SCRIPT_DIR / "tokenizer.json"
    tokenizer.load(tokenizer_path)
    vocab_size = len(tokenizer.vocab)

    # Batch of B = 2 math sequences padded/truncated to T = 12 tokens.
    # Sequence 0 is longer (truncated to 12 tokens) and contains '1' (ID 49) at
    # both position 0 and position 6. Sequence 1 is shorter (padded to 12 tokens).
    B, T, d_model = 2, 12, 64
    raw_texts = [
        "12+34=<think>10+30=40,2+4=6,40+6=46</think><answer>46</answer>",
        "1+1=2",
    ]
    batch_ids = [
        _pad_or_truncate(tokenizer.encode(text), target_len=T, pad_id=32)
        for text in raw_texts
    ]
    token_ids = torch.tensor(batch_ids, dtype=torch.long)

    # Build raw lookup embeddings and precompute RoPE cos/sin tables.
    embedding = TokenEmbedding(vocab_size=vocab_size, d_model=d_model)
    cos, sin = precompute_rope_cos_sin(max_seq_len=32, dim=d_model, base=10000.0)

    x = embedding(token_ids)
    x_rope = apply_rope(x, cos, sin)

    print(f"Loaded tokenizer from {tokenizer_path.name} (vocab_size={vocab_size})")
    print(f"Batch token IDs:\n  seq[0]: {token_ids[0].tolist()}\n  seq[1]: {token_ids[1].tolist()}\n")

    # ------------------------------------------------------------------
    # Test 1: Shape Trace (3D full embeddings + 4D multi-head check)
    # ------------------------------------------------------------------
    print("=== Test 1: Shape Trace ===")
    print(f"token_ids        : shape={tuple(token_ids.shape)}, dtype={token_ids.dtype}")
    print(f"embedding.weight : shape={tuple(embedding.weight.shape)}, dtype={embedding.weight.dtype}")
    print(f"embeddings (x)   : shape={tuple(x.shape)}, dtype={x.dtype}")
    print(f"RoPE cos / sin   : shape={tuple(cos.shape)}, dtype={cos.dtype}")
    print(f"x_rope (3D)      : shape={tuple(x_rope.shape)}, dtype={x_rope.dtype}")

    # Verify 4D (B, H, T, head_dim) readiness for Step 3 multi-head attention.
    H = 4
    head_dim = d_model // H
    x_heads = x.view(B, T, H, head_dim).transpose(1, 2)
    cos_h, sin_h = precompute_rope_cos_sin(max_seq_len=32, dim=head_dim, base=10000.0)
    x_heads_rope = apply_rope(x_heads, cos_h, sin_h)
    print(f"x_heads (4D)     : shape={tuple(x_heads.shape)} -> x_heads_rope: shape={tuple(x_heads_rope.shape)}")
    assert tuple(x.shape) == (B, T, d_model)
    assert tuple(x_rope.shape) == (B, T, d_model)
    assert tuple(x_heads_rope.shape) == (B, H, T, head_dim)
    print("Result: PASS\n")

    # ------------------------------------------------------------------
    # Test 2: Position Sensitivity
    # ------------------------------------------------------------------
    print("=== Test 2: Position Sensitivity ===")
    pos_a, pos_b = 0, 6
    tok_a = int(token_ids[0, pos_a].item())
    tok_b = int(token_ids[0, pos_b].item())
    assert tok_a == tok_b, f"Expected matching tokens at pos {pos_a} and {pos_b}"

    raw_max_diff = (x[0, pos_a] - x[0, pos_b]).abs().max().item()
    rope_max_diff = (x_rope[0, pos_a] - x_rope[0, pos_b]).abs().max().item()
    tok_text = repr(tokenizer.decode([tok_a]))
    print(f"Token ID {tok_a} ({tok_text}) at positions {pos_a} and {pos_b}:")
    print(f"  Max abs diff BEFORE RoPE : {raw_max_diff:.10f}")
    print(f"  Max abs diff AFTER RoPE  : {rope_max_diff:.10f}")
    assert raw_max_diff == 0.0 and rope_max_diff > 0.0
    print("Result: PASS\n")

    # ------------------------------------------------------------------
    # Test 3: Length (Norm) Preservation
    # ------------------------------------------------------------------
    print("=== Test 3: Length Preservation ===")
    norm_before = torch.linalg.norm(x, dim=-1)
    norm_after = torch.linalg.norm(x_rope, dim=-1)
    max_norm_diff = (norm_before - norm_after).abs().max().item()
    norms_match = torch.allclose(norm_before, norm_after, atol=1e-6, rtol=1e-5)
    print(f"Max abs L2 norm diff     : {max_norm_diff:.10e}")
    print(f"torch.allclose match     : {norms_match}")
    print(f"Sample norms seq[0][:4]  : before={norm_before[0, :4].tolist()}")
    print(f"                           after ={norm_after[0, :4].tolist()}")
    assert norms_match
    print("Result: PASS\n")

    # ------------------------------------------------------------------
    # Test 4: Relative-Distance Invariance
    # ------------------------------------------------------------------
    print("=== Test 4: Relative-Distance Invariance ===")
    # Shape (B=1, T=1, D=d_model) so we reuse apply_rope directly at single positions.
    q = torch.randn(1, 1, d_model)
    k = torch.randn(1, 1, d_model)

    p_q1, p_k1 = 2, 5     # distance = p_k1 - p_q1 = 3
    p_q2, p_k2 = 10, 13   # distance = p_k2 - p_q2 = 3

    q_at_2 = apply_rope(q, cos[p_q1 : p_q1 + 1], sin[p_q1 : p_q1 + 1])
    k_at_5 = apply_rope(k, cos[p_k1 : p_k1 + 1], sin[p_k1 : p_k1 + 1])
    dot_2_5 = (q_at_2 * k_at_5).sum()

    q_at_10 = apply_rope(q, cos[p_q2 : p_q2 + 1], sin[p_q2 : p_q2 + 1])
    k_at_13 = apply_rope(k, cos[p_k2 : p_k2 + 1], sin[p_k2 : p_k2 + 1])
    dot_10_13 = (q_at_10 * k_at_13).sum()

    dot_diff = (dot_2_5 - dot_10_13).abs().item()
    dots_match = torch.allclose(dot_2_5, dot_10_13, atol=1e-6, rtol=1e-5)
    print(f"Dot(q@{p_q1}, k@{p_k1}) [dist={p_k1 - p_q1}]   : {dot_2_5.item():.8f}")
    print(f"Dot(q@{p_q2}, k@{p_k2}) [dist={p_k2 - p_q2}] : {dot_10_13.item():.8f}")
    print(f"Abs difference           : {dot_diff:.10e}")
    print(f"torch.allclose match     : {dots_match}")
    assert dots_match
    print("Result: PASS")
