"""
06_sft_think.py - Stage 2 Reasoning SFT, Special-Token Resizing, & Prompt Loss Masking

Part of ReasonLM (Project 3): a Reasoning LLM built from absolute scratch.

Key ideas implemented explicitly from first principles:
  1. SFTTokenizer: wraps Step 1's BPETokenizer and appends 8 atomic special tokens
     (`len(encode(tok)) == 1`) so tags like `<think>` and `<|eos|>` never fragment.
  2. Embedding resizing: copies Stage 1 learned rows `[:old_vocab_size]`, initializes
     new special-token rows near `old_weight.mean(dim=0)` + small Gaussian noise,
     and re-ties `lm_head.weight = tok_emb.weight`.
  3. Off-by-one SFT collation with `IGNORE_INDEX = -100`: masks every user-prompt
     slot and `<|pad|>` slot so `<think>` is the FIRST supervised target and `<|eos|>`
     is the FINAL supervised target.
  4. `masked_cross_entropy_from_scratch`: pure float32 log-sum-exp cross-entropy
     without `F.cross_entropy`, normalizing strictly by active (`label != -100`) tokens.
  5. Atomic SHA-256 checkpoint saving into `checkpoints/sft_<profile>/` plus clean
     `<|eos|>` stopping in `generate()`.
"""

import argparse
import contextlib
import dataclasses
import hashlib
import importlib
import json
import math
import os
import random
import re
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

# Keep CPU execution fast and reproducible.
torch.set_num_threads(8)

# Ensure Steps 1–5 in this directory can be imported via importlib.
_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

tokenizer_module = importlib.import_module("01_tokenizer")
BPETokenizer = tokenizer_module.BPETokenizer

micro_module = importlib.import_module("04_local_micro_llm")
ReasonLM = micro_module.ReasonLM
get_cosine_lr = micro_module.get_cosine_lr

pretrain_module = importlib.import_module("05_pretrain_125m")
compute_sha256 = pretrain_module.compute_sha256
select_precision = pretrain_module.select_precision

SPECIAL_TOKENS: list[str] = [
    "<|pad|>",
    "<|eos|>",
    "<|user|>",
    "<|assistant|>",
    "<think>",
    "</think>",
    "<answer>",
    "</answer>",
]
HIDDEN_ON_SKIP_SPECIAL: set[str] = {"<|pad|>", "<|eos|>"}
IGNORE_INDEX: int = -100


class SFTTokenizer:
    """Wraps `BPETokenizer` and appends 8 atomic special tokens after base IDs."""

    def __init__(
        self,
        base_tokenizer: BPETokenizer | None = None,
        special_tokens: list[str] | None = None,
    ) -> None:
        self.base_tokenizer = base_tokenizer if base_tokenizer is not None else BPETokenizer()
        self.special_tokens: list[str] = list(
            special_tokens if special_tokens is not None else SPECIAL_TOKENS
        )
        self.base_vocab_size: int = max(self.base_tokenizer.vocab.keys()) + 1
        self.special_to_id: dict[str, int] = {}
        self.id_to_special: dict[int, str] = {}
        self._special_pattern: re.Pattern[str] | None = None
        self._rebuild_special_maps()

    def _rebuild_special_maps(self) -> None:
        self.base_vocab_size = max(self.base_tokenizer.vocab.keys()) + 1
        self.special_to_id = {
            tok: self.base_vocab_size + idx for idx, tok in enumerate(self.special_tokens)
        }
        self.id_to_special = {tid: tok for tok, tid in self.special_to_id.items()}
        if self.special_tokens:
            # Sort longest-first so overlapping delimiters always match atomically.
            ordered = sorted(self.special_tokens, key=len, reverse=True)
            self._special_pattern = re.compile(
                "(" + "|".join(re.escape(tok) for tok in ordered) + ")"
            )
        else:
            self._special_pattern = None

    @property
    def vocab_size(self) -> int:
        return self.base_vocab_size + len(self.special_tokens)

    @property
    def pad_id(self) -> int:
        return self.special_to_id["<|pad|>"]

    @property
    def eos_id(self) -> int:
        return self.special_to_id["<|eos|>"]

    @property
    def user_id(self) -> int:
        return self.special_to_id["<|user|>"]

    @property
    def assistant_id(self) -> int:
        return self.special_to_id["<|assistant|>"]

    @property
    def think_start_id(self) -> int:
        return self.special_to_id["<think>"]

    @property
    def think_end_id(self) -> int:
        return self.special_to_id["</think>"]

    @property
    def answer_start_id(self) -> int:
        return self.special_to_id["<answer>"]

    @property
    def answer_end_id(self) -> int:
        return self.special_to_id["</answer>"]

    def encode(self, text: str) -> list[int]:
        """Split on exact special tokens first, then BPE-encode normal text spans."""
        if not text:
            return []
        if self._special_pattern is None:
            return self.base_tokenizer.encode(text)

        ids: list[int] = []
        for chunk in self._special_pattern.split(text):
            if not chunk:
                continue
            if chunk in self.special_to_id:
                ids.append(self.special_to_id[chunk])
            else:
                ids.extend(self.base_tokenizer.encode(chunk))
        return ids

    def decode(self, ids: list[int], skip_special: bool = False) -> str:
        """Decode token IDs back into text; optionally hide `<|pad|>` and `<|eos|>`."""
        pieces: list[str] = []
        bpe_buffer: list[int] = []

        def _flush_bpe() -> None:
            if bpe_buffer:
                pieces.append(self.base_tokenizer.decode(bpe_buffer))
                bpe_buffer.clear()

        for token_id in ids:
            if token_id in self.id_to_special:
                _flush_bpe()
                tok_str = self.id_to_special[token_id]
                if skip_special and tok_str in HIDDEN_ON_SKIP_SPECIAL:
                    continue
                pieces.append(tok_str)
            else:
                bpe_buffer.append(token_id)

        _flush_bpe()
        return "".join(pieces)

    def token_label(self, token_id: int) -> str:
        """Return a compact printable label for alignment diagnostics."""
        if token_id in self.id_to_special:
            return self.id_to_special[token_id]
        return repr(self.base_tokenizer.decode([token_id]))

    def save(self, path: str | Path = "sft_tokenizer.json") -> None:
        """Save base BPE merge table + atomic special-token table as JSON."""
        output_path = Path(path)
        ordered_merges = sorted(self.base_tokenizer.merges.items(), key=lambda item: item[1])
        payload = {
            "base_vocab_size": self.base_tokenizer.BASE_VOCAB_SIZE,
            "bpe_vocab_size": self.base_vocab_size,
            "vocab_size": self.vocab_size,
            "merges": [
                {
                    "pair": [left_id, right_id],
                    "new_id": new_id,
                    "token": self.base_tokenizer.vocab[new_id].decode("utf-8", errors="replace"),
                }
                for (left_id, right_id), new_id in ordered_merges
            ],
            "special_tokens": [
                {"token": tok, "id": self.special_to_id[tok]}
                for tok in self.special_tokens
            ],
        }
        output_path.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    def load(self, path: str | Path = "sft_tokenizer.json") -> None:
        """Load both the base BPE merges and special tokens from JSON."""
        input_path = Path(path)
        payload = json.loads(input_path.read_text(encoding="utf-8"))

        if payload.get("base_vocab_size", BPETokenizer.BASE_VOCAB_SIZE) != BPETokenizer.BASE_VOCAB_SIZE:
            raise ValueError(
                f"Expected base_vocab_size={BPETokenizer.BASE_VOCAB_SIZE}, "
                f"got {payload.get('base_vocab_size')}"
            )

        merges_list = sorted(payload.get("merges", []), key=lambda entry: entry["new_id"])
        self.base_tokenizer = BPETokenizer()
        self.base_tokenizer.merges = {
            (int(entry["pair"][0]), int(entry["pair"][1])): int(entry["new_id"])
            for entry in merges_list
        }
        self.base_tokenizer._rebuild_vocab()

        special_entries = sorted(payload.get("special_tokens", []), key=lambda e: e["id"])
        self.special_tokens = [entry["token"] for entry in special_entries]
        self._rebuild_special_maps()

        # Verify loaded special IDs match exactly.
        for entry in special_entries:
            tok, expected_id = entry["token"], int(entry["id"])
            if self.special_to_id[tok] != expected_id:
                raise ValueError(
                    f"Special token {tok!r} expected ID {expected_id}, "
                    f"got {self.special_to_id[tok]}"
                )


def resize_token_embeddings(model: ReasonLM, new_vocab_size: int) -> tuple[int, int]:
    """Expand `tok_emb.weight` and re-tied `lm_head` while preserving Stage 1 rows."""
    old_weight = model.tok_emb.weight.data
    old_vocab_size, d_model = old_weight.shape
    if new_vocab_size < old_vocab_size:
        raise ValueError(
            f"new_vocab_size ({new_vocab_size}) must be >= old_vocab_size ({old_vocab_size})"
        )

    num_new = new_vocab_size - old_vocab_size
    new_weight = torch.empty(
        (new_vocab_size, d_model),
        dtype=old_weight.dtype,
        device=old_weight.device,
    )
    # 1. Preserve every pretrained Stage 1 row byte-for-byte.
    new_weight[:old_vocab_size].copy_(old_weight)

    # 2. Initialize new special-token rows near the mean embedding + small 0.02 noise.
    if num_new > 0:
        old_mean = old_weight.mean(dim=0, keepdim=True)
        noise = torch.randn(
            (num_new, d_model),
            dtype=old_weight.dtype,
            device=old_weight.device,
        ) * 0.02
        new_weight[old_vocab_size:].copy_(old_mean + noise)

    model.tok_emb.weight = torch.nn.Parameter(new_weight)
    model.tok_emb.vocab_size = new_vocab_size

    # Rebuild bias-free lm_head at the new size and re-tie directly to tok_emb.weight.
    model.lm_head = torch.nn.Linear(d_model, new_vocab_size, bias=False).to(
        device=old_weight.device,
        dtype=old_weight.dtype,
    )
    model.lm_head.weight = model.tok_emb.weight
    model.vocab_size = new_vocab_size
    return old_vocab_size, new_vocab_size


def format_sft_example(a: int, op: str, b: int) -> tuple[str, str]:
    """Format one 2-digit `+`/`-` problem into exact (prompt, response) strings."""
    a_tens, a_ones = (a // 10) * 10, a % 10
    b_tens, b_ones = (b // 10) * 10, b % 10

    if op == "+":
        tens_part = a_tens + b_tens
        ones_part = a_ones + b_ones
        ans = a + b
        reasoning = (
            f"{a_tens}+{b_tens}={tens_part}, "
            f"{a_ones}+{b_ones}={ones_part}, "
            f"{tens_part}+{ones_part}={ans}"
        )
    elif op == "-":
        if a < b:
            raise ValueError(f"Expected a >= b for non-negative subtraction, got {a}-{b}")
        tens_part = a_tens - b_tens
        ones_part = a_ones - b_ones
        ans = a - b
        if ones_part >= 0:
            reasoning = (
                f"{a_tens}-{b_tens}={tens_part}, "
                f"{a_ones}-{b_ones}={ones_part}, "
                f"{tens_part}+{ones_part}={ans}"
            )
        else:
            borrow = -ones_part
            reasoning = (
                f"{a_tens}-{b_tens}={tens_part}, "
                f"{a_ones}-{b_ones}=-{borrow}, "
                f"{tens_part}-{borrow}={ans}"
            )
    else:
        raise ValueError(f"Unsupported operator: {op}")

    prompt = f"<|user|>\nQuestion: What is {a} {op} {b}?\n<|assistant|>\n"
    response = f"<think> {reasoning} </think>\n<answer> {ans} </answer><|eos|>"
    return prompt, response


def build_arithmetic_splits(
    seed: int = 42,
    n_train: int = 100,
    n_val: int = 20,
) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    """Generate disjoint procedural 2-digit `+`/`-` train and unseen val splits."""
    rng = random.Random(seed)
    candidates: list[tuple[int, str, int]] = []
    seen: set[tuple[int, str, int]] = set()
    needed = n_train + n_val

    while len(candidates) < needed:
        op = "+" if len(candidates) % 2 == 0 else "-"
        if op == "+":
            a = rng.randint(10, 59)
            b = rng.randint(10, 39)
        else:
            a = rng.randint(25, 89)
            b = rng.randint(10, a - 10)
        key = (a, op, b)
        if key in seen:
            continue
        seen.add(key)
        candidates.append(key)

    rng.shuffle(candidates)
    formatted = [format_sft_example(a, op, b) for (a, op, b) in candidates]
    return formatted[:n_train], formatted[n_train : n_train + n_val]


def tokenize_and_mask_example(
    tokenizer: SFTTokenizer,
    prompt: str,
    response: str,
    max_seq_len: int,
    ignore_index: int = IGNORE_INDEX,
) -> tuple[list[int], list[int], int, int]:
    """Build right-padded `(input_ids, labels)` with prompt & pad masked to `-100`.

    Layout before shift (length = max_seq_len + 1):
        full = [prompt_ids (len P)] + [response_ids (len R)] + [pad_id ...]
    After shifting:
        input_ids = full[:-1]
        labels    = full[1:]
    Thus:
        - `labels[: P - 1]`        -> `-100` (predicting inside user prompt)
        - `labels[P - 1]`          -> `<think>` (FIRST supervised token!)
        - `labels[P + R - 2]`      -> `<|eos|>` (FINAL supervised token!)
        - `labels[P + R - 1 :]`    -> `-100` (predicting `<|pad|>`)
    """
    prompt_ids = tokenizer.encode(prompt)
    response_ids = tokenizer.encode(response)
    full = prompt_ids + response_ids
    target_len = max_seq_len + 1
    if len(full) > target_len:
        raise ValueError(
            f"Example length {len(full)} exceeds max_seq_len + 1 ({target_len})"
        )

    pad_len = target_len - len(full)
    padded = full + [tokenizer.pad_id] * pad_len

    input_ids = padded[:-1]
    labels = padded[1:]

    prompt_len = len(prompt_ids)
    resp_len = len(response_ids)

    # Mask every prompt prediction slot (indices 0 .. prompt_len - 2).
    for i in range(prompt_len - 1):
        labels[i] = ignore_index
    # Mask every padding prediction slot (indices prompt_len + resp_len - 1 .. end).
    for i in range(prompt_len + resp_len - 1, max_seq_len):
        labels[i] = ignore_index

    return input_ids, labels, prompt_len, resp_len


def collate_sft_batch(
    examples: list[tuple[str, str]],
    tokenizer: SFTTokenizer,
    max_seq_len: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Encode, pad to `max_seq_len + 1`, shift, and mask a batch of SFT examples."""
    inputs_list: list[list[int]] = []
    labels_list: list[list[int]] = []
    for prompt, response in examples:
        inp, lbl, _, _ = tokenize_and_mask_example(
            tokenizer, prompt, response, max_seq_len=max_seq_len
        )
        inputs_list.append(inp)
        labels_list.append(lbl)

    input_ids = torch.tensor(inputs_list, dtype=torch.long, device=device)
    labels = torch.tensor(labels_list, dtype=torch.long, device=device)
    return input_ids, labels


def masked_cross_entropy_from_scratch(
    logits: torch.Tensor,
    labels: torch.Tensor,
    ignore_index: int = IGNORE_INDEX,
) -> torch.Tensor:
    """Pure float32 masked cross-entropy WITHOUT `F.cross_entropy`.

    Computes max-shifted log-probabilities, zeros ignored positions (`-100`),
    and averages strictly over active (`labels != ignore_index`) tokens.
    """
    logits_flat = logits.float().reshape(-1, logits.size(-1))
    labels_flat = labels.reshape(-1).long()

    active_mask = labels_flat != ignore_index
    # Replace ignored labels with 0 solely so row indexing stays in-bounds;
    # their contribution is zeroed out right after gathering.
    safe_targets = torch.where(
        active_mask, labels_flat, torch.zeros_like(labels_flat)
    )

    row_max = logits_flat.max(dim=-1, keepdim=True).values
    shifted = logits_flat - row_max
    log_probs = shifted - torch.log(torch.exp(shifted).sum(dim=-1, keepdim=True))

    n = labels_flat.size(0)
    token_nll = -log_probs[torch.arange(n, device=logits.device), safe_targets]
    masked_nll = token_nll * active_mask.float()
    active_count = active_mask.sum().clamp(min=1)
    return masked_nll.sum() / active_count


@dataclasses.dataclass
class SFTConfig:
    profile: str
    max_seq_len: int
    micro_batch_size: int
    grad_accum_steps: int
    max_steps: int
    max_lr: float
    min_lr: float
    warmup_steps: int
    weight_decay: float = 0.01
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0
    eval_interval: int = 20


def build_sft_profile(profile_name: str) -> SFTConfig:
    if profile_name == "local_smoke":
        return SFTConfig(
            profile="local_smoke",
            max_seq_len=128,
            micro_batch_size=8,
            grad_accum_steps=1,
            max_steps=160,
            max_lr=1e-3,
            min_lr=1e-4,
            warmup_steps=15,
            weight_decay=0.01,
            eval_interval=20,
        )
    if profile_name == "cloud_125m":
        return SFTConfig(
            profile="cloud_125m",
            max_seq_len=1024,
            micro_batch_size=4,
            grad_accum_steps=8,
            max_steps=1000,
            max_lr=5e-5,
            min_lr=5e-6,
            warmup_steps=50,
            weight_decay=0.01,
            eval_interval=100,
        )
    raise ValueError(f"Unknown profile: {profile_name}")


def load_stage1_model(
    stage1_ckpt_dir: Path,
    device: torch.device,
) -> tuple[ReasonLM, dict[str, object], int]:
    """Verify Stage 1 SHA-256 and load model weights from `ckpt_latest.pt`."""
    latest_path = stage1_ckpt_dir / "ckpt_latest.pt"
    meta_path = stage1_ckpt_dir / "checkpoint_meta.json"
    if not latest_path.exists():
        raise FileNotFoundError(f"Stage 1 checkpoint not found: {latest_path}")

    actual_sha = compute_sha256(latest_path)
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        expected_sha = meta.get("sha256")
        if isinstance(expected_sha, str) and actual_sha != expected_sha:
            raise RuntimeError(
                f"SHA-256 mismatch on {latest_path}: expected {expected_sha}, got {actual_sha}"
            )
    else:
        meta = {}

    ckpt = torch.load(latest_path, map_location=device, weights_only=False)
    cfg_dict = ckpt["config"]
    model = ReasonLM(
        vocab_size=int(cfg_dict["vocab_size"]),
        d_model=int(cfg_dict["d_model"]),
        n_layers=int(cfg_dict["n_layers"]),
        n_heads=int(cfg_dict["n_heads"]),
        n_kv_heads=int(cfg_dict["n_kv_heads"]),
        hidden_dim=int(cfg_dict["hidden_dim"]),
        max_seq_len=int(cfg_dict["max_seq_len"]),
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    meta["verified_sha256"] = actual_sha
    return model, meta, int(cfg_dict["vocab_size"])


def save_sft_checkpoint(
    ckpt_dir: Path,
    model: ReasonLM,
    optimizer: torch.optim.Optimizer,
    cfg: SFTConfig,
    step: int,
    best_val_loss: float,
) -> dict[str, object]:
    """Atomically write SFT checkpoint + backup + SHA-256 `checkpoint_meta.json`."""
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    latest_path = ckpt_dir / "ckpt_latest.pt"
    backup_path = ckpt_dir / "ckpt_backup.pt"
    meta_path = ckpt_dir / "checkpoint_meta.json"
    tmp_path = ckpt_dir / "ckpt_latest.pt.tmp"
    backup_tmp = ckpt_dir / "ckpt_backup.pt.tmp"
    meta_tmp = ckpt_dir / "checkpoint_meta.json.tmp"

    payload = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "step": int(step),
        "best_val_loss": float(best_val_loss),
        "profile": f"sft_{cfg.profile}",
        "config": {
            "vocab_size": model.vocab_size,
            "d_model": model.d_model,
            "n_layers": model.n_layers,
            "n_heads": model.n_heads,
            "n_kv_heads": model.n_kv_heads,
            "hidden_dim": model.hidden_dim,
            "max_seq_len": model.max_seq_len,
        },
        "sft_config": dataclasses.asdict(cfg),
    }

    torch.save(payload, tmp_path)
    new_sha = compute_sha256(tmp_path)

    backup_sha: str | None = None
    if latest_path.exists():
        shutil.copy2(latest_path, backup_tmp)
        backup_sha = compute_sha256(backup_tmp)
        os.replace(backup_tmp, backup_path)

    os.replace(tmp_path, latest_path)

    meta: dict[str, object] = {
        "sha256": new_sha,
        "backup_sha256": backup_sha,
        "step": int(step),
        "best_val_loss": float(best_val_loss) if math.isfinite(best_val_loss) else None,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "profile": f"sft_{cfg.profile}",
        "vocab_size": int(model.vocab_size),
    }
    meta_tmp.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    os.replace(meta_tmp, meta_path)
    return meta


@torch.no_grad()
def evaluate_sft_val(
    model: ReasonLM,
    val_examples: list[tuple[str, str]],
    tokenizer: SFTTokenizer,
    cfg: SFTConfig,
    device: torch.device,
    amp_dtype: torch.dtype | None,
) -> float:
    """Compute exact masked validation loss over all held-out unseen problems."""
    was_training = model.training
    model.eval()
    try:
        total_nll_sum = 0.0
        total_active = 0
        for start in range(0, len(val_examples), cfg.micro_batch_size):
            batch = val_examples[start : start + cfg.micro_batch_size]
            input_ids, labels = collate_sft_batch(
                batch, tokenizer, max_seq_len=cfg.max_seq_len, device=device
            )
            amp_ctx = (
                torch.amp.autocast("cuda", dtype=amp_dtype)
                if (device.type == "cuda" and amp_dtype is not None)
                else contextlib.nullcontext()
            )
            with amp_ctx:
                logits = model(input_ids)
                batch_loss = masked_cross_entropy_from_scratch(logits, labels)
            active = int((labels != IGNORE_INDEX).sum().item())
            total_nll_sum += float(batch_loss.item()) * active
            total_active += active
        return total_nll_sum / max(1, total_active)
    finally:
        if was_training:
            model.train()


@torch.no_grad()
def generate(
    model: ReasonLM,
    tokenizer: SFTTokenizer,
    prompt: str,
    max_new_tokens: int = 96,
    temperature: float = 0.0,
    top_k: int = 5,
    skip_special: bool = False,
) -> tuple[str, bool]:
    """Autoregressively generate from `prompt`, stopping cleanly on `<|eos|>`."""
    was_training = model.training
    model.eval()
    try:
        device = next(model.parameters()).device
        ids = list(tokenizer.encode(prompt))
        stopped_on_eos = False

        for _ in range(max_new_tokens):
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
                    slot = int(torch.multinomial(probs, num_samples=1).item())
                    next_id = int(top_idx[slot].item())
                else:
                    probs = torch.softmax(scaled, dim=-1)
                    next_id = int(torch.multinomial(probs, num_samples=1).item())

            ids.append(next_id)
            if next_id == tokenizer.eos_id:
                stopped_on_eos = True
                break

        return tokenizer.decode(ids, skip_special=skip_special), stopped_on_eos
    finally:
        if was_training:
            model.train()


def collate_sft_batch_dynamic(
    examples: list[tuple[str, str]],
    tokenizer: SFTTokenizer,
    max_seq_len: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Dynamic right-padding SFT batch collation (capped at max_seq_len + 1)."""
    encoded = []
    max_full_len = 0
    for prompt, response in examples:
        p_ids = tokenizer.encode(prompt)
        r_ids = tokenizer.encode(response)
        full = p_ids + r_ids
        if len(full) > max_seq_len + 1:
            raise ValueError(f"Example len {len(full)} exceeds max_seq_len + 1 ({max_seq_len + 1})")
        encoded.append((len(p_ids), len(r_ids), full))
        if len(full) > max_full_len:
            max_full_len = len(full)

    inputs_list: list[list[int]] = []
    labels_list: list[list[int]] = []
    for p_len, r_len, full in encoded:
        padded = full + [tokenizer.pad_id] * (max_full_len - len(full))
        inp = padded[:-1]
        lbl = padded[1:]
        for i in range(p_len - 1):
            lbl[i] = IGNORE_INDEX
        for i in range(p_len + r_len - 1, max_full_len - 1):
            lbl[i] = IGNORE_INDEX
        inputs_list.append(inp)
        labels_list.append(lbl)

    return (
        torch.tensor(inputs_list, dtype=torch.long, device=device),
        torch.tensor(labels_list, dtype=torch.long, device=device),
    )


def load_sft_jsonl(
    path: Path,
    tokenizer: SFTTokenizer,
    max_seq_len: int,
) -> tuple[list[tuple[str, str]], int]:
    """Load `(prompt, response)` pairs from JSONL, skipping examples > `max_seq_len + 1`."""
    kept: list[tuple[str, str]] = []
    skipped = 0
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            prompt, response = row["prompt"], row["response"]
            if len(tokenizer.encode(prompt)) + len(tokenizer.encode(response)) > max_seq_len + 1:
                skipped += 1
                continue
            kept.append((prompt, response))
    return kept, skipped


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="ReasonLM Stage 2 Reasoning SFT (local_smoke / cloud_125m)"
    )
    parser.add_argument(
        "--profile",
        choices=["local_smoke", "cloud_125m"],
        default="local_smoke",
        help="SFT training profile (default: local_smoke).",
    )
    parser.add_argument("--data-dir", type=str, default=None, help="Directory with cloud JSONL files & tokenizers.")
    parser.add_argument("--ckpt-dir", type=str, default="checkpoints", help="Root checkpoint directory.")
    parser.add_argument("--stage1-ckpt-dir", type=str, default=None, help="Override Stage 1 checkpoint folder.")
    parser.add_argument("--tokenizer-path", type=str, default=None, help="Override SFT tokenizer JSON path.")
    parser.add_argument("--max-steps", type=int, default=None, help="Override preset max_steps.")
    parser.add_argument("--max-seq-len", type=int, default=None, help="Override preset max_seq_len.")
    parser.add_argument("--micro-batch-size", type=int, default=None, help="Override preset micro_batch_size.")
    parser.add_argument("--grad-accum-steps", type=int, default=None, help="Override preset grad_accum_steps.")
    parser.add_argument("--eval-interval", type=int, default=None, help="Override preset eval_interval.")
    parser.add_argument("--allow-cpu-dryrun", action="store_true", help="Allow tiny cloud_125m dry run on CPU.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = build_sft_profile(args.profile)

    for attr in ("max_steps", "max_seq_len", "micro_batch_size", "grad_accum_steps", "eval_interval"):
        val = getattr(args, attr)
        if val is not None:
            setattr(cfg, attr, val)
    if cfg.warmup_steps >= cfg.max_steps:
        cfg.warmup_steps = max(1, cfg.max_steps // 2)

    if cfg.profile == "cloud_125m" and device.type != "cuda" and not args.allow_cpu_dryrun:
        raise RuntimeError(
            "Refusing to run `cloud_125m` SFT on CPU. Run on a CUDA GPU or use `--profile local_smoke`."
        )

    precision_label, amp_dtype, scaler = select_precision(device)

    ckpt_root = Path(args.ckpt_dir)
    if not ckpt_root.is_absolute():
        ckpt_root = _SCRIPT_DIR / ckpt_root

    data_dir = (
        Path(args.data_dir)
        if args.data_dir is not None
        else (_SCRIPT_DIR / "data" / "cloud_125m")
    )
    if not data_dir.is_absolute():
        data_dir = _SCRIPT_DIR / data_dir

    # ------------------------------------------------------------------
    # Check 1: Atomic Special Tokens & Save/Reload sft_tokenizer.json
    # ------------------------------------------------------------------
    if cfg.profile == "cloud_125m":
        sft_tok_path = Path(args.tokenizer_path) if args.tokenizer_path else (data_dir / "cloud_sft_tokenizer.json")
        if not sft_tok_path.is_absolute():
            sft_tok_path = _SCRIPT_DIR / sft_tok_path
        reloaded_tok = SFTTokenizer()
        reloaded_tok.load(sft_tok_path)
    else:
        base_tok = BPETokenizer()
        base_tok.load(_SCRIPT_DIR / "tokenizer.json")
        sft_tok = SFTTokenizer(base_tok, SPECIAL_TOKENS)
        sft_tok_path = _SCRIPT_DIR / "sft_tokenizer.json"
        sft_tok.save(sft_tok_path)
        reloaded_tok = SFTTokenizer()
        reloaded_tok.load(sft_tok_path)

    print("=== Check 1: Atomic Special Tokens ===")
    print(f"Base BPE vocab_size : {reloaded_tok.base_vocab_size}")
    print(f"SFT total vocab_size: {reloaded_tok.vocab_size}")
    for tok_str in SPECIAL_TOKENS:
        encoded = reloaded_tok.encode(tok_str)
        decoded = reloaded_tok.decode(encoded, skip_special=False)
        assert len(encoded) == 1, f"{tok_str!r} fragmented into {encoded}"
        assert decoded == tok_str, f"Roundtrip failed for {tok_str!r}: {decoded!r}"
        print(f"  {tok_str:<14} -> id={encoded[0]:5d} | len={len(encoded)} | roundtrip={decoded!r}")
    assert reloaded_tok.decode([reloaded_tok.pad_id, reloaded_tok.eos_id], skip_special=True) == ""
    print(f"Loaded/verified     : {sft_tok_path}")
    print("Result: PASS\n")

    # ------------------------------------------------------------------
    # Check 2: Stage 1 Weight Transfer & Tied Embedding Resize
    # ------------------------------------------------------------------
    stage1_dir = (
        Path(args.stage1_ckpt_dir)
        if args.stage1_ckpt_dir is not None
        else (ckpt_root / cfg.profile)
    )
    if not stage1_dir.is_absolute():
        stage1_dir = _SCRIPT_DIR / stage1_dir
    model, stage1_meta, old_vocab_size = load_stage1_model(stage1_dir, device)
    old_rows_snapshot = model.tok_emb.weight.detach()[:old_vocab_size].clone()

    old_v, new_v = resize_token_embeddings(model, reloaded_tok.vocab_size)
    rows_preserved = torch.equal(model.tok_emb.weight.detach()[:old_v], old_rows_snapshot)
    is_tied = model.tok_emb.weight is model.lm_head.weight
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    print("=== Check 2: Stage 1 Weight Transfer & Tied Resize ===")
    print(f"Loaded Stage 1 ckpt : {stage1_dir / 'ckpt_latest.pt'}")
    print(f"Verified SHA-256    : {str(stage1_meta.get('verified_sha256', ''))[:16]}... (step={stage1_meta.get('step')})")
    print(f"Vocab resize        : {old_v} -> {new_v} (+{new_v - old_v} special tokens)")
    print(f"Old rows preserved  : {rows_preserved}")
    print(f"Weight tying intact : {is_tied} (tok_emb.weight is lm_head.weight)")
    print(f"Trainable params    : {total_params:,} ({total_params / 1e6:.2f}M)")
    assert rows_preserved and is_tied and new_v == reloaded_tok.vocab_size
    print("Result: PASS\n")

    # Build/load dataset splits matching the active profile.
    if cfg.profile == "cloud_125m":
        eff_max_seq_len = min(cfg.max_seq_len, model.max_seq_len)
        train_examples, skip_tr = load_sft_jsonl(data_dir / "sft_train.jsonl", reloaded_tok, eff_max_seq_len)
        val_examples, skip_va = load_sft_jsonl(data_dir / "sft_val.jsonl", reloaded_tok, eff_max_seq_len)
        cfg.max_seq_len = eff_max_seq_len
        print(
            f"Loaded cloud JSONL splits from {data_dir}: "
            f"train={len(train_examples)} (skipped={skip_tr}), val={len(val_examples)} (skipped={skip_va})\n"
        )
        batch_fn = collate_sft_batch_dynamic
    else:
        train_examples, val_examples = build_arithmetic_splits(seed=42, n_train=100, n_val=20)
        print(f"Dataset splits: train={len(train_examples)} problems, val={len(val_examples)} unseen problems\n")
        batch_fn = collate_sft_batch

    # ------------------------------------------------------------------
    # Check 3: Off-by-One Alignment & -100 Masking Proof
    # ------------------------------------------------------------------
    print("=== Check 3: Off-by-One Alignment & -100 Masking Proof ===")
    ex_prompt, ex_response = train_examples[0]
    inp0, lbl0, prompt_len, resp_len = tokenize_and_mask_example(
        reloaded_tok, ex_prompt, ex_response, max_seq_len=cfg.max_seq_len
    )
    active_positions = [i for i, v in enumerate(lbl0) if v != IGNORE_INDEX]
    first_active, last_active = active_positions[0], active_positions[-1]

    print(f"Example prompt  : {ex_prompt!r} (prompt_len={prompt_len})")
    print(f"Example response: {ex_response!r} (resp_len={resp_len})")
    print("Boundary token-by-token alignment (index | input_id -> label_id):")
    preview_indices = sorted(
        set(
            list(range(0, 3))
            + list(range(max(0, prompt_len - 3), min(cfg.max_seq_len, prompt_len + 2)))
            + list(range(max(0, last_active - 2), min(cfg.max_seq_len, last_active + 3)))
        )
    )
    for idx in preview_indices:
        in_str = reloaded_tok.token_label(inp0[idx])
        lbl_val = lbl0[idx]
        lbl_str = "MASK(-100)" if lbl_val == IGNORE_INDEX else reloaded_tok.token_label(lbl_val)
        print(f"  pos {idx:3d} | in={inp0[idx]:3d} ({in_str:<14}) -> label={lbl_val:4d} ({lbl_str})")

    assert lbl0[first_active] == reloaded_tok.think_start_id, "First supervised token must be <think>!"
    assert lbl0[last_active] == reloaded_tok.eos_id, "Last supervised token must be <|eos|>!"
    assert all(v == IGNORE_INDEX for v in lbl0[:first_active]), "Prompt slots must all be -100!"
    assert all(v == IGNORE_INDEX for v in lbl0[last_active + 1 :]), "Pad slots must all be -100!"
    assert len(active_positions) == resp_len

    # Verify masked_cross_entropy_from_scratch matches F.cross_entropy(..., ignore_index=-100).
    x_chk, y_chk = batch_fn(
        train_examples[: cfg.micro_batch_size], reloaded_tok, cfg.max_seq_len, device
    )
    with torch.no_grad():
        logits_chk = model(x_chk)
        loss_scratch = masked_cross_entropy_from_scratch(logits_chk, y_chk, IGNORE_INDEX)
        loss_ref = F.cross_entropy(
            logits_chk.float().reshape(-1, model.vocab_size),
            y_chk.reshape(-1),
            ignore_index=IGNORE_INDEX,
        )
        loss_diff = (loss_scratch - loss_ref).abs().item()
        matches_ref = torch.allclose(loss_scratch, loss_ref, atol=1e-6, rtol=1e-5)

        # Inject +999.0 noise strictly at masked prompt/pad positions and verify delta == 0.0.
        logits_noisy = logits_chk.clone()
        mask_ignored = y_chk == IGNORE_INDEX
        logits_noisy[mask_ignored] = logits_noisy[mask_ignored] + 999.0
        loss_noisy = masked_cross_entropy_from_scratch(logits_noisy, y_chk, IGNORE_INDEX)
        noise_delta = (loss_noisy - loss_scratch).abs().item()

    print(f"\nFirst active label @ pos {first_active}: {reloaded_tok.token_label(lbl0[first_active])}")
    print(f"Last  active label @ pos {last_active}: {reloaded_tok.token_label(lbl0[last_active])}")
    print(f"Active target count           : {len(active_positions)} (== resp_len={resp_len})")
    print(f"masked_CE (from scratch)      : {loss_scratch.item():.8f}")
    print(f"F.cross_entropy(ignore=-100)  : {loss_ref.item():.8f}")
    print(f"Abs diff / torch.allclose     : {loss_diff:.10e} / {matches_ref}")
    print(f"+999.0 masked-slot noise delta: {noise_delta:.10e}")
    assert matches_ref and noise_delta == 0.0
    print("Result: PASS\n")

    # ------------------------------------------------------------------
    # Check 4: 160-Step SFT Run & Atomic SHA-256 Save
    # ------------------------------------------------------------------
    print(f"=== Check 4: {cfg.max_steps}-Step SFT Run ({cfg.profile}, {precision_label}) ===")
    # Separate 2D+ weight decay from 1D RMSNorm scales.
    seen_ids: set[int] = set()
    decay_params: list[torch.nn.Parameter] = []
    nodecay_params: list[torch.nn.Parameter] = []
    for p in model.parameters():
        if not p.requires_grad or id(p) in seen_ids:
            continue
        seen_ids.add(id(p))
        (decay_params if p.ndim >= 2 else nodecay_params).append(p)

    optimizer = torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": cfg.weight_decay},
            {"params": nodecay_params, "weight_decay": 0.0},
        ],
        lr=cfg.max_lr,
        betas=(cfg.beta1, cfg.beta2),
    )

    init_val_loss = evaluate_sft_val(model, val_examples, reloaded_tok, cfg, device, amp_dtype)
    print(f"Initial unseen ValLoss (before SFT): {init_val_loss:.4f}")
    print(f"{'Step':>4} | {'TrainLoss':>9} | {'ValLoss':>9} | {'ActiveTokens':>12} | {'LR':>9} | {'Elapsed':>7}")
    print("-" * 68)

    sft_ckpt_dir = ckpt_root / f"sft_{cfg.profile}"
    best_val_loss = init_val_loss
    rng = random.Random(42)
    t0 = time.perf_counter()

    model.train()
    for step in range(1, cfg.max_steps + 1):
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
        active_tokens_step = 0

        for _ in range(cfg.grad_accum_steps):
            batch_examples = rng.sample(train_examples, k=min(cfg.micro_batch_size, len(train_examples)))
            xb, yb = batch_fn(
                batch_examples, reloaded_tok, max_seq_len=cfg.max_seq_len, device=device
            )
            active_tokens_step += int((yb != IGNORE_INDEX).sum().item())

            amp_ctx = (
                torch.amp.autocast("cuda", dtype=amp_dtype)
                if (device.type == "cuda" and amp_dtype is not None)
                else contextlib.nullcontext()
            )
            with amp_ctx:
                logits = model(xb)
                micro_loss = masked_cross_entropy_from_scratch(logits, yb, IGNORE_INDEX)
                scaled_loss = micro_loss / cfg.grad_accum_steps

            accum_loss += float(micro_loss.item()) / cfg.grad_accum_steps
            if scaler is not None:
                scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()

        if scaler is not None:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            optimizer.step()

        if step == 1 or step % cfg.eval_interval == 0 or step == cfg.max_steps:
            val_loss = evaluate_sft_val(model, val_examples, reloaded_tok, cfg, device, amp_dtype)
            if val_loss < best_val_loss:
                best_val_loss = val_loss
            elapsed = time.perf_counter() - t0
            print(
                f"{step:4d} | {accum_loss:9.4f} | {val_loss:9.4f} | "
                f"{active_tokens_step:12d} | {lr:9.6f} | {elapsed:6.2f}s"
            )

    sft_meta = save_sft_checkpoint(
        sft_ckpt_dir, model, optimizer, cfg, step=cfg.max_steps, best_val_loss=best_val_loss
    )
    print(f"\nSaved SFT checkpoint : {sft_ckpt_dir / 'ckpt_latest.pt'}")
    print(f"Verified SHA-256     : {str(sft_meta['sha256'])[:16]}... | best_val_loss={best_val_loss:.4f}")
    print("Result: PASS\n")

    # ------------------------------------------------------------------
    # Check 5: Unseen Prompt & <|eos|> Clean-Stop Test
    # ------------------------------------------------------------------
    print("=== Check 5: Unseen Prompt & <|eos|> Clean-Stop Test ===")
    for idx in range(2):
        unseen_prompt, expected_resp = val_examples[idx]
        raw_out, stopped_eos = generate(
            model,
            reloaded_tok,
            prompt=unseen_prompt,
            max_new_tokens=96,
            temperature=0.0,
            skip_special=False,
        )
        completion = raw_out[len(unseen_prompt) :] if raw_out.startswith(unseen_prompt) else raw_out
        has_tags = (
            "<think>" in completion
            and "</think>" in completion
            and "<answer>" in completion
            and "</answer>" in completion
        )
        no_ramble = ("<|user|>" not in completion) and ("Question:" not in completion)
        print(f"\n--- Held-out unseen problem {idx + 1} ---")
        print(f"Prompt         : {unseen_prompt!r}")
        print(f"Expected       : {expected_resp!r}")
        print(f"Generated      : {completion!r}")
        print(f"Tags present   : {has_tags} | Stopped on <|eos|>: {stopped_eos} | No ramble: {no_ramble}")
        if not args.allow_cpu_dryrun:
            assert has_tags and stopped_eos and no_ramble

    print("\nResult: PASS")


if __name__ == "__main__":
    main()
