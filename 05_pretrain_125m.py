"""
05_pretrain_125m.py - Stage 1 Pretraining Engine (Local Smoke & Cloud 125M Profiles)

Part of ReasonLM (Project 3): a Reasoning LLM built from absolute scratch.

Features:
  - Two presets via `--profile`:
      * `local_smoke` (default): ~5.15M model on laptop CPU (seconds, $0)
      * `cloud_125m`           : ~125.9M model for a single 24 GB cloud GPU
  - Binary `uint16` shard streaming via `np.memmap` (disk-backed, low RAM)
  - Auto-selected precision: float32 (CPU), bf16 (modern CUDA), fp16+GradScaler (T4)
  - Separated AdamW weight decay groups (2D+ decayed, 1D RMSNorm un-decayed)
  - Optional `--compile` (CUDA only)
  - Atomic SHA-256 crash-safe checkpointing (`ckpt_latest.pt`, `ckpt_backup.pt`,
    `checkpoint_meta.json`) with clean SIGINT/SIGTERM handling and exact-step resume
"""

import argparse
import contextlib
import dataclasses
import hashlib
import importlib
import json
import math
import os
import shutil
import signal
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

# Keep CPU execution fast and predictable.
torch.set_num_threads(8)

# Ensure Steps 1–4 in this directory can be imported via importlib.
_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

tokenizer_module = importlib.import_module("01_tokenizer")
BPETokenizer = tokenizer_module.BPETokenizer

micro_module = importlib.import_module("04_local_micro_llm")
ReasonLM = micro_module.ReasonLM
get_cosine_lr = micro_module.get_cosine_lr


@dataclasses.dataclass
class TrainConfig:
    """Hyperparameters for a Stage 1 pretraining run."""

    profile: str
    vocab_size: int
    d_model: int
    n_layers: int
    n_heads: int
    n_kv_heads: int
    hidden_dim: int
    max_seq_len: int
    micro_batch_size: int
    grad_accum_steps: int
    max_lr: float
    min_lr: float
    warmup_steps: int
    max_steps: int
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0
    eval_interval: int = 5
    eval_iters: int = 3
    ckpt_interval: int = 5

    @property
    def tokens_per_step(self) -> int:
        return self.micro_batch_size * self.grad_accum_steps * self.max_seq_len


def build_profile(profile_name: str, local_vocab_size: int) -> TrainConfig:
    """Construct either the `local_smoke` or `cloud_125m` preset."""
    if profile_name == "local_smoke":
        return TrainConfig(
            profile="local_smoke",
            vocab_size=local_vocab_size,
            d_model=256,
            n_layers=7,
            n_heads=8,
            n_kv_heads=4,
            hidden_dim=688,
            max_seq_len=128,
            micro_batch_size=4,
            grad_accum_steps=4,
            max_lr=1.5e-3,
            min_lr=1.5e-4,
            warmup_steps=2,
            max_steps=10,
            weight_decay=0.1,
            beta1=0.9,
            beta2=0.95,
            grad_clip=1.0,
            eval_interval=5,
            eval_iters=3,
            ckpt_interval=5,
        )
    if profile_name == "cloud_125m":
        return TrainConfig(
            profile="cloud_125m",
            vocab_size=32768,
            d_model=768,
            n_layers=16,
            n_heads=12,
            n_kv_heads=4,
            hidden_dim=2048,
            max_seq_len=1024,
            micro_batch_size=4,
            grad_accum_steps=16,  # 4 * 16 * 1024 = 65,536 tokens/step
            max_lr=6e-4,
            min_lr=6e-5,
            warmup_steps=500,
            max_steps=10000,
            weight_decay=0.1,
            beta1=0.9,
            beta2=0.95,
            grad_clip=1.0,
            eval_interval=250,
            eval_iters=20,
            ckpt_interval=500,
        )
    raise ValueError(f"Unknown profile: {profile_name}")


def audit_cloud_125m_meta() -> dict[str, int]:
    """Instantiate `cloud_125m` on PyTorch's `meta` device (zero RAM allocated)."""
    cfg = build_profile("cloud_125m", local_vocab_size=32768)
    with torch.device("meta"):
        meta_model = ReasonLM(
            vocab_size=cfg.vocab_size,
            d_model=cfg.d_model,
            n_layers=cfg.n_layers,
            n_heads=cfg.n_heads,
            n_kv_heads=cfg.n_kv_heads,
            hidden_dim=cfg.hidden_dim,
            max_seq_len=cfg.max_seq_len,
        )

    tok_emb_params = meta_model.tok_emb.weight.numel()
    block0 = meta_model.blocks[0]
    attn_norm_p = sum(p.numel() for p in block0.attn_norm.parameters())
    attn_q_p = block0.attn.w_q.weight.numel()
    attn_k_p = block0.attn.w_k.weight.numel()
    attn_v_p = block0.attn.w_v.weight.numel()
    attn_o_p = block0.attn.w_o.weight.numel()
    attn_p = attn_q_p + attn_k_p + attn_v_p + attn_o_p
    ffn_norm_p = sum(p.numel() for p in block0.ffn_norm.parameters())
    ffn_gate_p = block0.ffn.w_gate.weight.numel()
    ffn_up_p = block0.ffn.w_up.weight.numel()
    ffn_down_p = block0.ffn.w_down.weight.numel()
    ffn_p = ffn_gate_p + ffn_up_p + ffn_down_p
    block_p = attn_norm_p + attn_p + ffn_norm_p + ffn_p
    all_blocks_p = block_p * cfg.n_layers
    final_norm_p = sum(p.numel() for p in meta_model.final_norm.parameters())
    total_unique = sum(p.numel() for p in meta_model.parameters() if p.requires_grad)

    print("=== Check 1: cloud_125m Meta-Device Parameter Audit ===")
    print(
        f"Config: vocab={cfg.vocab_size}, d_model={cfg.d_model}, n_layers={cfg.n_layers}, "
        f"n_heads={cfg.n_heads}, n_kv_heads={cfg.n_kv_heads}, head_dim={cfg.d_model // cfg.n_heads}, "
        f"hidden_dim={cfg.hidden_dim}, max_seq_len={cfg.max_seq_len}"
    )
    print(f"Batch : micro_batch={cfg.micro_batch_size} x grad_accum={cfg.grad_accum_steps} x "
          f"seq_len={cfg.max_seq_len} = {cfg.tokens_per_step:,} tokens/step")
    print(f"  tok_emb.weight (tied w/ lm_head) : {tok_emb_params:>12,}")
    print(f"  1x TransformerBlock              : {block_p:>12,}")
    print(f"     attn_norm                     : {attn_norm_p:>12,}")
    print(f"     attn (q/k/v/o)                : {attn_p:>12,} "
          f"({attn_q_p:,} / {attn_k_p:,} / {attn_v_p:,} / {attn_o_p:,})")
    print(f"     ffn_norm                      : {ffn_norm_p:>12,}")
    print(f"     ffn  (gate/up/down)           : {ffn_p:>12,} "
          f"({ffn_gate_p:,} / {ffn_up_p:,} / {ffn_down_p:,})")
    print(f"  {cfg.n_layers}x TransformerBlocks             : {all_blocks_p:>12,}")
    print(f"  final_norm.weight                : {final_norm_p:>12,}")
    print(f"  TOTAL UNIQUE TRAINABLE PARAMS    : {total_unique:>12,} ({total_unique / 1e6:.2f}M)")
    assert meta_model.lm_head.weight is meta_model.tok_emb.weight
    assert total_unique == tok_emb_params + all_blocks_p + final_norm_p
    print("Result: PASS\n")

    return {
        "tok_emb": tok_emb_params,
        "per_block": block_p,
        "all_blocks": all_blocks_p,
        "final_norm": final_norm_p,
        "total": total_unique,
    }


def prepare_smoke_shards(
    tokenizer: BPETokenizer,
    out_dir: str | Path,
) -> tuple[Path, Path]:
    """Create tiny `train.bin` and `val.bin` uint16 token shards for offline CPU testing."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    train_path = out_path / "train.bin"
    val_path = out_path / "val.bin"

    train_corpus = (
        "Question: 12 + 15 = ?\n<think> 10+10=20, 2+5=7, 20+7=27 </think> <answer> 27 </answer>\n"
        "Question: 23 + 14 = ?\n<think> 20+10=30, 3+4=7, 30+7=37 </think> <answer> 37 </answer>\n"
        "Question: 31 + 25 = ?\n<think> 30+20=50, 1+5=6, 50+6=56 </think> <answer> 56 </answer>\n"
        "Question: 42 + 16 = ?\n<think> 40+10=50, 2+6=8, 50+8=58 </think> <answer> 58 </answer>\n"
        "Addition splits numbers into tens and ones before summing partial results.\n"
        "Careful step-by-step reasoning makes arithmetic easier to verify and check.\n"
    ) * 20

    val_corpus = (
        "Question: 54 + 23 = ?\n<think> 50+20=70, 4+3=7, 70+7=77 </think> <answer> 77 </answer>\n"
        "Question: 16 + 32 = ?\n<think> 10+30=40, 6+2=8, 40+8=48 </think> <answer> 48 </answer>\n"
        "Question: 21 + 44 = ?\n<think> 20+40=60, 1+4=5, 60+5=65 </think> <answer> 65 </answer>\n"
        "Step-by-step math traces separate intermediate work from the final answer.\n"
    ) * 10

    for shard_path, text in ((train_path, train_corpus), (val_path, val_corpus)):
        ids = tokenizer.encode(text)
        if not ids:
            raise ValueError(f"Encoded empty token shard for {shard_path}")
        if max(ids) >= 65536:
            raise ValueError(f"Token ID {max(ids)} exceeds uint16 max (65535)")
        arr = np.asarray(ids, dtype=np.uint16)
        arr.tofile(shard_path)

    return train_path, val_path


def get_batch(
    bin_path: str | Path,
    seq_len: int,
    batch_size: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Stream a random shifted batch (x, y) directly from a disk-backed uint16 `.bin` shard."""
    data = np.memmap(bin_path, dtype=np.uint16, mode="r")
    max_start = len(data) - seq_len - 1
    if max_start <= 0:
        raise ValueError(
            f"Shard {bin_path} has {len(data)} tokens; need > {seq_len + 1}"
        )

    # Use numpy's RNG so saving `np.random.get_state()` keeps sampling reproducible on resume.
    starts = np.random.randint(0, max_start, size=batch_size)
    x_np = np.stack([data[i : i + seq_len].astype(np.int64) for i in starts])
    y_np = np.stack([data[i + 1 : i + seq_len + 1].astype(np.int64) for i in starts])

    x = torch.from_numpy(x_np)
    y = torch.from_numpy(y_np)
    if device.type == "cuda":
        x = x.pin_memory().to(device, non_blocking=True)
        y = y.pin_memory().to(device, non_blocking=True)
    else:
        x = x.to(device)
        y = y.to(device)
    return x, y


def select_precision(device: torch.device) -> tuple[str, torch.dtype | None, torch.amp.GradScaler | None]:
    """Select the safest AMP precision and GradScaler configuration for this hardware."""
    if device.type == "cuda":
        if torch.cuda.is_bf16_supported():
            return "bfloat16 (CUDA AMP, no GradScaler)", torch.bfloat16, None
        return (
            "float16 (CUDA AMP + GradScaler)",
            torch.float16,
            torch.amp.GradScaler("cuda", enabled=True),
        )
    return "float32 (CPU)", None, None


def build_optimizer(
    model: torch.nn.Module,
    cfg: TrainConfig,
    device: torch.device,
) -> tuple[torch.optim.AdamW, dict[str, int]]:
    """Create AdamW with weight decay ONLY on 2D+ matrices (embeddings & projections)."""
    seen_ids: set[int] = set()
    decay_params: list[torch.nn.Parameter] = []
    nodecay_params: list[torch.nn.Parameter] = []

    for param in model.parameters():
        if not param.requires_grad:
            continue
        # Deduplicate tied parameters (e.g., tok_emb.weight and lm_head.weight).
        if id(param) in seen_ids:
            continue
        seen_ids.add(id(param))

        if param.ndim >= 2:
            decay_params.append(param)
        else:
            nodecay_params.append(param)

    param_groups = [
        {"params": decay_params, "weight_decay": cfg.weight_decay},
        {"params": nodecay_params, "weight_decay": 0.0},
    ]

    extra_kwargs: dict[str, object] = {}
    if device.type == "cuda":
        try:
            optimizer = torch.optim.AdamW(
                param_groups,
                lr=cfg.max_lr,
                betas=(cfg.beta1, cfg.beta2),
                fused=True,
            )
        except (TypeError, RuntimeError):
            optimizer = torch.optim.AdamW(
                param_groups,
                lr=cfg.max_lr,
                betas=(cfg.beta1, cfg.beta2),
                **extra_kwargs,
            )
    else:
        optimizer = torch.optim.AdamW(
            param_groups,
            lr=cfg.max_lr,
            betas=(cfg.beta1, cfg.beta2),
        )

    audit = {
        "decay_tensors": len(decay_params),
        "decay_numel": sum(p.numel() for p in decay_params),
        "nodecay_tensors": len(nodecay_params),
        "nodecay_numel": sum(p.numel() for p in nodecay_params),
    }
    return optimizer, audit


@torch.no_grad()
def estimate_val_loss(
    model: torch.nn.Module,
    val_bin: Path,
    cfg: TrainConfig,
    device: torch.device,
    use_amp_bf16_or_fp16: torch.dtype | None,
) -> tuple[float, float]:
    """Compute average validation loss and perplexity across `cfg.eval_iters` batches."""
    was_training = model.training
    model.eval()
    saved_np_state = np.random.get_state()
    try:
        # Deterministic validation slice so val loss comparisons across steps are apples-to-apples.
        np.random.seed(12345)
        losses: list[float] = []
        for _ in range(cfg.eval_iters):
            x, y = get_batch(val_bin, cfg.max_seq_len, cfg.micro_batch_size, device)
            amp_ctx = (
                torch.amp.autocast("cuda", dtype=use_amp_bf16_or_fp16)
                if (device.type == "cuda" and use_amp_bf16_or_fp16 is not None)
                else contextlib.nullcontext()
            )
            with amp_ctx:
                logits = model(x)
                loss = F.cross_entropy(
                    logits.float().reshape(-1, cfg.vocab_size),
                    y.reshape(-1),
                )
            losses.append(float(loss.item()))

        mean_val_loss = sum(losses) / len(losses)
        perplexity = math.exp(min(mean_val_loss, 20.0))
        return mean_val_loss, perplexity
    finally:
        np.random.set_state(saved_np_state)
        if was_training:
            model.train()


def compute_sha256(path: Path) -> str:
    """Compute the SHA-256 hex digest of a file using streaming 1 MB reads."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _raw_model(model: torch.nn.Module) -> torch.nn.Module:
    """Unwrap `torch.compile` OptimizedModule if present so keys stay clean."""
    return getattr(model, "_orig_mod", model)


def save_checkpoint(
    ckpt_dir: Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler | None,
    cfg: TrainConfig,
    step: int,
    tokens_seen: int,
    best_val_loss: float,
) -> dict[str, object]:
    """Atomically write checkpoint + backup + SHA-256 metadata (MedSentinel-style)."""
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    latest_path = ckpt_dir / "ckpt_latest.pt"
    backup_path = ckpt_dir / "ckpt_backup.pt"
    meta_path = ckpt_dir / "checkpoint_meta.json"
    tmp_path = ckpt_dir / "ckpt_latest.pt.tmp"
    backup_tmp = ckpt_dir / "ckpt_backup.pt.tmp"
    meta_tmp = ckpt_dir / "checkpoint_meta.json.tmp"

    payload = {
        "model_state_dict": _raw_model(model).state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scaler_state_dict": scaler.state_dict() if scaler is not None else None,
        "step": int(step),
        "tokens_seen": int(tokens_seen),
        "best_val_loss": float(best_val_loss),
        "profile": cfg.profile,
        "config": dataclasses.asdict(cfg),
        "rng_torch": torch.get_rng_state(),
        "rng_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        "rng_numpy": np.random.get_state(),
    }

    # 1. Save new checkpoint to a temporary file first.
    torch.save(payload, tmp_path)
    new_sha256 = compute_sha256(tmp_path)

    # 2. Rotate prior checkpoint into ckpt_backup.pt atomically if it exists and verifies.
    backup_sha256: str | None = None
    if latest_path.exists():
        shutil.copy2(latest_path, backup_tmp)
        backup_sha256 = compute_sha256(backup_tmp)
        os.replace(backup_tmp, backup_path)

    # 3. Atomically promote temporary checkpoint into ckpt_latest.pt.
    os.replace(tmp_path, latest_path)

    # 4. Atomically write checkpoint_meta.json with SHA-256 verification data.
    meta: dict[str, object] = {
        "sha256": new_sha256,
        "backup_sha256": backup_sha256,
        "step": int(step),
        "tokens_seen": int(tokens_seen),
        "best_val_loss": float(best_val_loss) if math.isfinite(best_val_loss) else None,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "profile": cfg.profile,
    }
    meta_tmp.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    os.replace(meta_tmp, meta_path)
    return meta


def load_checkpoint_if_available(
    ckpt_dir: Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler | None,
    device: torch.device,
) -> tuple[int, int, float, str | None]:
    """Verify SHA-256 and load latest (or backup) checkpoint to resume at `step + 1`."""
    latest_path = ckpt_dir / "ckpt_latest.pt"
    backup_path = ckpt_dir / "ckpt_backup.pt"
    meta_path = ckpt_dir / "checkpoint_meta.json"

    meta: dict[str, object] = {}
    if meta_path.exists():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            print("[WARN] checkpoint_meta.json could not be parsed; checking backup.")

    candidates = [
        ("ckpt_latest.pt", latest_path, meta.get("sha256")),
        ("ckpt_backup.pt", backup_path, meta.get("backup_sha256")),
    ]

    for label, path, expected_sha in candidates:
        if not path.exists():
            continue
        actual_sha = compute_sha256(path)
        if isinstance(expected_sha, str) and actual_sha != expected_sha:
            print(
                f"[WARN] SHA-256 mismatch on {label} "
                f"(expected {expected_sha[:12]}..., got {actual_sha[:12]}...); trying fallback."
            )
            continue

        # weights_only=False is required for optimizer state and numpy RNG tuples
        # inside locally created, SHA-256-verified checkpoints.
        ckpt = torch.load(path, map_location=device, weights_only=False)
        _raw_model(model).load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if scaler is not None and ckpt.get("scaler_state_dict") is not None:
            scaler.load_state_dict(ckpt["scaler_state_dict"])

        # Restore RNG states (torch CPU ByteTensor must remain on CPU).
        if ckpt.get("rng_torch") is not None:
            rng_torch = ckpt["rng_torch"]
            if rng_torch.device.type != "cpu":
                rng_torch = rng_torch.cpu()
            torch.set_rng_state(rng_torch)
        if torch.cuda.is_available() and ckpt.get("rng_cuda") is not None:
            torch.cuda.set_rng_state_all(ckpt["rng_cuda"])
        if ckpt.get("rng_numpy") is not None:
            np.random.set_state(ckpt["rng_numpy"])

        resumed_from_step = int(ckpt["step"])
        tokens_seen = int(ckpt["tokens_seen"])
        best_val_loss = float(ckpt.get("best_val_loss", float("inf")))
        info = f"{label} (sha256={actual_sha[:16]}..., saved_step={resumed_from_step})"
        return resumed_from_step + 1, tokens_seen, best_val_loss, info

    return 1, 0, float("inf"), None


def reset_checkpoint_dir(ckpt_dir: Path) -> None:
    """Remove prior checkpoint files for a clean fresh run."""
    for name in (
        "ckpt_latest.pt",
        "ckpt_backup.pt",
        "checkpoint_meta.json",
        "ckpt_latest.pt.tmp",
        "ckpt_backup.pt.tmp",
        "checkpoint_meta.json.tmp",
    ):
        target = ckpt_dir / name
        if target.exists():
            target.unlink()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="ReasonLM Stage 1 Pretraining Engine (local_smoke / cloud_125m)"
    )
    parser.add_argument(
        "--profile",
        choices=["local_smoke", "cloud_125m"],
        default="local_smoke",
        help="Training profile preset (default: local_smoke).",
    )
    parser.add_argument(
        "--stop-after-step",
        type=int,
        default=None,
        help="Stop cleanly and save checkpoint right after completing this step.",
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default=None,
        help="Directory holding train.bin / val.bin (defaults to data/smoke for local_smoke).",
    )
    parser.add_argument(
        "--ckpt-dir",
        type=str,
        default="checkpoints",
        help="Root directory for crash-safe checkpoints (default: checkpoints).",
    )
    parser.add_argument(
        "--compile",
        action="store_true",
        help="Enable torch.compile(model) when running on CUDA.",
    )
    parser.add_argument(
        "--reset",
        action="store_true",
        help="Delete existing checkpoints for this profile and start at step 1.",
    )
    parser.add_argument(
        "--audit-only",
        action="store_true",
        help="Run cloud_125m parameter audit and exit without training.",
    )
    parser.add_argument("--tokenizer-path", type=str, default=None, help="Optional path to tokenizer JSON.")
    parser.add_argument("--max-steps", type=int, default=None, help="Override preset max_steps.")
    parser.add_argument("--eval-interval", type=int, default=None, help="Override preset eval_interval.")
    parser.add_argument("--ckpt-interval", type=int, default=None, help="Override preset ckpt_interval.")
    parser.add_argument("--d-model", type=int, default=None, help="Override preset d_model.")
    parser.add_argument("--n-layers", type=int, default=None, help="Override preset n_layers.")
    parser.add_argument("--n-heads", type=int, default=None, help="Override preset n_heads.")
    parser.add_argument("--n-kv-heads", type=int, default=None, help="Override preset n_kv_heads.")
    parser.add_argument("--hidden-dim", type=int, default=None, help="Override preset hidden_dim.")
    parser.add_argument("--max-seq-len", type=int, default=None, help="Override preset max_seq_len.")
    parser.add_argument("--micro-batch-size", type=int, default=None, help="Override preset micro_batch_size.")
    parser.add_argument("--grad-accum-steps", type=int, default=None, help="Override preset grad_accum_steps.")
    parser.add_argument("--allow-cpu-dryrun", action="store_true", help="Allow tiny cloud_125m wiring dry runs on CPU.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    # Check 1: Always allow safe zero-RAM cloud_125m meta-device parameter audit.
    if args.audit_only:
        audit_cloud_125m_meta()
        return

    # Fixed seeds for reproducible initialization and batch sampling.
    np.random.seed(42)
    torch.manual_seed(42)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    data_dir = (
        Path(args.data_dir)
        if args.data_dir is not None
        else (_SCRIPT_DIR / "data" / ("smoke" if args.profile == "local_smoke" else "cloud_125m"))
    )
    if not data_dir.is_absolute():
        data_dir = _SCRIPT_DIR / data_dir

    # Load appropriate base BPE tokenizer (cloud_tokenizer.json for cloud_125m).
    if args.tokenizer_path is not None:
        tokenizer_path = Path(args.tokenizer_path)
        if not tokenizer_path.is_absolute():
            tokenizer_path = _SCRIPT_DIR / tokenizer_path
    elif args.profile == "cloud_125m":
        tokenizer_path = data_dir / "cloud_tokenizer.json"
    else:
        tokenizer_path = _SCRIPT_DIR / "tokenizer.json"

    tokenizer = BPETokenizer()
    tokenizer.load(tokenizer_path)
    loaded_vocab_size = max(tokenizer.vocab.keys()) + 1

    cfg = build_profile(args.profile, local_vocab_size=loaded_vocab_size)
    if args.profile == "cloud_125m":
        cfg.vocab_size = loaded_vocab_size

    # Optional CLI overrides for budget control and local CPU wiring dry runs.
    for attr in (
        "max_steps",
        "eval_interval",
        "ckpt_interval",
        "d_model",
        "n_layers",
        "n_heads",
        "n_kv_heads",
        "hidden_dim",
        "max_seq_len",
        "micro_batch_size",
        "grad_accum_steps",
    ):
        val = getattr(args, attr)
        if val is not None:
            setattr(cfg, attr, val)
    if cfg.warmup_steps >= cfg.max_steps:
        cfg.warmup_steps = max(1, cfg.max_steps // 2)

    if cfg.profile == "cloud_125m" and device.type != "cuda" and not args.allow_cpu_dryrun:
        audit_cloud_125m_meta()
        raise RuntimeError(
            "Refusing to train `cloud_125m` on CPU. Run on a 24 GB CUDA GPU "
            "or pass `--audit-only` to inspect its parameter breakdown."
        )

    ckpt_dir = Path(args.ckpt_dir)
    if not ckpt_dir.is_absolute():
        ckpt_dir = _SCRIPT_DIR / ckpt_dir
    profile_ckpt_dir = ckpt_dir / cfg.profile

    if args.reset:
        reset_checkpoint_dir(profile_ckpt_dir)
        print(f"[RESET] Cleared previous checkpoints in {profile_ckpt_dir}")

    # Check 2: Prepare / validate uint16 binary shards and memmap streaming.
    if cfg.profile == "local_smoke":
        train_bin, val_bin = prepare_smoke_shards(tokenizer, data_dir)
    else:
        train_bin = data_dir / "train.bin"
        val_bin = data_dir / "val.bin"
        if not train_bin.exists() or not val_bin.exists():
            raise FileNotFoundError(
                f"Expected binary shards at {train_bin} and {val_bin}."
            )

    train_kb = train_bin.stat().st_size / 1024.0
    val_kb = val_bin.stat().st_size / 1024.0
    train_tokens = train_bin.stat().st_size // 2
    val_tokens = val_bin.stat().st_size // 2
    sample_x, sample_y = get_batch(train_bin, cfg.max_seq_len, cfg.micro_batch_size, device)

    print(f"=== Check 2: Binary Shard & memmap Check ({cfg.profile}) ===")
    print(f"Device          : {device}")
    print(f"train.bin       : {train_bin} ({train_kb:.2f} KB, {train_tokens:,} tokens, 2 bytes/token)")
    print(f"val.bin         : {val_bin} ({val_kb:.2f} KB, {val_tokens:,} tokens, 2 bytes/token)")
    print(
        f"get_batch()     : x shape={tuple(sample_x.shape)} ({sample_x.dtype}), "
        f"y shape={tuple(sample_y.shape)} ({sample_y.dtype})"
    )
    print("Result: PASS\n")

    # Precision auto-selection.
    precision_label, amp_dtype, scaler = select_precision(device)

    # Build model (and optionally compile on CUDA).
    model = ReasonLM(
        vocab_size=cfg.vocab_size,
        d_model=cfg.d_model,
        n_layers=cfg.n_layers,
        n_heads=cfg.n_heads,
        n_kv_heads=cfg.n_kv_heads,
        hidden_dim=cfg.hidden_dim,
        max_seq_len=cfg.max_seq_len,
    ).to(device)

    if args.compile:
        if device.type == "cuda":
            model = torch.compile(model)  # type: ignore[assignment]
            print("[INFO] Enabled torch.compile(model) on CUDA.")
        else:
            print("[INFO] --compile requested on CPU; skipping (CUDA-only optimization).")

    optimizer, decay_audit = build_optimizer(model, cfg, device)

    # Check 4: Separated AdamW Weight Decay Group Audit.
    print("=== Check 4: AdamW Weight Decay Group Audit ===")
    print(f"Precision mode                   : {precision_label}")
    print(
        f"Weight decay ({cfg.weight_decay:<4}) [ndim >= 2] : "
        f"{decay_audit['decay_numel']:>10,} params across {decay_audit['decay_tensors']:>2d} tensors"
    )
    print(
        f"No decay     (0.0 ) [ndim <  2]  : "
        f"{decay_audit['nodecay_numel']:>10,} params across {decay_audit['nodecay_tensors']:>2d} tensors"
    )
    total_audit = decay_audit["decay_numel"] + decay_audit["nodecay_numel"]
    print(f"Total unique trainable params    : {total_audit:>10,} ({total_audit / 1e6:.2f}M)")
    print("Result: PASS\n")

    # Resume from verified checkpoint if present (unless --reset cleared it).
    start_step, tokens_seen, best_val_loss, resume_info = load_checkpoint_if_available(
        profile_ckpt_dir, model, optimizer, scaler, device
    )
    if resume_info is not None:
        print(f"[RESUME] Verified {resume_info}")
        print(
            f"[RESUME] Resuming strictly at step {start_step}/{cfg.max_steps} "
            f"(tokens_seen={tokens_seen:,}, best_val_loss={best_val_loss:.4f})\n"
        )
    else:
        print(f"[START] Starting fresh run at step 1/{cfg.max_steps} (tokens_seen=0)\n")

    if start_step > cfg.max_steps:
        print(f"[DONE] Checkpoint already completed step {cfg.max_steps}.")
        return

    # Register clean SIGINT / SIGTERM handler to checkpoint before exiting.
    stop_requested = False

    def _handle_stop_signal(signum, _frame):
        nonlocal stop_requested
        stop_requested = True
        print(f"\n[SIGNAL] Caught signal {signum}; will checkpoint cleanly after current step.")

    signal.signal(signal.SIGINT, _handle_stop_signal)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, _handle_stop_signal)

    # Check 3: Training loop with gradient accumulation, validation, and atomic checkpointing.
    print(f"=== Stage 1 Training Loop ({cfg.profile}) ===")
    print(
        f"{'Step':>4} | {'Tokens':>9} | {'TrainLoss':>9} | {'LR':>10} | "
        f"{'GradNorm':>8} | {'Elapsed':>7}"
    )
    print("-" * 62)

    t0 = time.perf_counter()
    model.train()

    for step in range(start_step, cfg.max_steps + 1):
        # 0-indexed step for get_cosine_lr so step=1 gets warmup slot 0.
        lr = get_cosine_lr(
            step=step - 1,
            total_steps=cfg.max_steps,
            max_lr=cfg.max_lr,
            min_lr=cfg.min_lr,
            warmup_steps=cfg.warmup_steps,
        )
        for group in optimizer.param_groups:
            group["lr"] = lr

        optimizer.zero_grad(set_to_none=True)
        accum_loss = 0.0

        for _ in range(cfg.grad_accum_steps):
            xb, yb = get_batch(train_bin, cfg.max_seq_len, cfg.micro_batch_size, device)
            amp_ctx = (
                torch.amp.autocast("cuda", dtype=amp_dtype)
                if (device.type == "cuda" and amp_dtype is not None)
                else contextlib.nullcontext()
            )
            with amp_ctx:
                logits = model(xb)
                micro_loss = F.cross_entropy(
                    logits.float().reshape(-1, cfg.vocab_size),
                    yb.reshape(-1),
                )
                scaled_loss = micro_loss / cfg.grad_accum_steps

            accum_loss += float(micro_loss.item()) / cfg.grad_accum_steps
            if scaler is not None:
                scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()

        if scaler is not None:
            scaler.unscale_(optimizer)
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            optimizer.step()

        tokens_seen += cfg.tokens_per_step
        elapsed = time.perf_counter() - t0
        print(
            f"{step:4d} | {tokens_seen:9,d} | {accum_loss:9.4f} | {lr:10.6f} | "
            f"{float(grad_norm):8.4f} | {elapsed:6.2f}s"
        )

        # Validation evaluation on eval_interval (and on final step).
        if step % cfg.eval_interval == 0 or step == cfg.max_steps:
            val_loss, ppl = estimate_val_loss(model, val_bin, cfg, device, amp_dtype)
            improved = val_loss < best_val_loss
            if improved:
                best_val_loss = val_loss
            marker = " *NEW BEST*" if improved else ""
            print(
                f"     -> EVAL step {step:4d} | ValLoss={val_loss:.4f} | "
                f"Perplexity={ppl:.2f} | BestValLoss={best_val_loss:.4f}{marker}"
            )

        # Check whether we should save a checkpoint on this step.
        should_stop_early = (
            stop_requested
            or (args.stop_after_step is not None and step >= args.stop_after_step)
        )
        should_save = (
            step % cfg.ckpt_interval == 0
            or step == cfg.max_steps
            or should_stop_early
        )
        if should_save:
            meta = save_checkpoint(
                profile_ckpt_dir,
                model,
                optimizer,
                scaler,
                cfg,
                step=step,
                tokens_seen=tokens_seen,
                best_val_loss=best_val_loss,
            )
            print(
                f"     -> CKPT saved step {step:4d} | sha256={str(meta['sha256'])[:16]}... | "
                f"dir={profile_ckpt_dir}"
            )

        if should_stop_early:
            reason = "signal" if stop_requested else f"--stop-after-step={args.stop_after_step}"
            print(f"\n[STOP] Exited cleanly after step {step} ({reason}).")
            return

    print(f"\n[DONE] Completed training through step {cfg.max_steps} (best_val_loss={best_val_loss:.4f}).")


if __name__ == "__main__":
    main()
