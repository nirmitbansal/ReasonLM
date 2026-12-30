"""
07_grpo_rl.py - Stage 3 GRPO Reinforcement Learning with Verifiable Math Rewards

Part of ReasonLM (Project 3): a Reasoning LLM built from absolute scratch.

Implements Group Relative Policy Optimization (GRPO, DeepSeekMath / DeepSeek-R1 style):
  - Two models loaded from Stage 2 SFT: trainable policy `pi_theta` and frozen `pi_ref`.
  - No critic / value network needed: each prompt spawns a group of `G` rollouts whose
    rewards are standardized within the group (`A_i = (r_i - mean) / (std + eps)`).
  - Pure-Python verifiable reward: structural `<think>...</think><answer>...</answer>`
    format + `<|eos|>` stop bonus + exact integer math match (`+1.0`).
  - PPO clipped surrogate objective + unbiased non-negative Schulman k3 KL penalty:
      KL(pi_theta || pi_ref) ~= (pi_ref / pi_theta) - log(pi_ref / pi_theta) - 1
  - Per-sequence length normalization so short and long rollouts contribute equally.
  - Atomic SHA-256 checkpointing into `checkpoints/grpo_<profile>/`.
"""

import argparse
import contextlib
import dataclasses
import importlib
import json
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

# Keep CPU execution fast and reproducible.
torch.set_num_threads(8)

# Ensure Steps 1–6 in this directory can be imported via importlib.
_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

micro_module = importlib.import_module("04_local_micro_llm")
ReasonLM = micro_module.ReasonLM

pretrain_module = importlib.import_module("05_pretrain_125m")
compute_sha256 = pretrain_module.compute_sha256
select_precision = pretrain_module.select_precision

sft_module = importlib.import_module("06_sft_think")
SFTTokenizer = sft_module.SFTTokenizer
format_sft_example = sft_module.format_sft_example

ANSWER_INT_RE = re.compile(r"^\s*([-+]?\d+)\s*$")


@dataclasses.dataclass
class GRPOConfig:
    profile: str
    sft_ckpt_dir: str
    group_size: int
    prompts_per_step: int
    inner_epochs: int
    grpo_steps: int
    lr: float
    clip_eps: float
    kl_beta: float
    temperature: float
    top_k: int
    max_new_tokens: int
    grad_clip: float = 1.0
    weight_decay: float = 0.01
    beta1: float = 0.9
    beta2: float = 0.95


def build_grpo_profile(profile_name: str) -> GRPOConfig:
    if profile_name == "local_smoke":
        return GRPOConfig(
            profile="local_smoke",
            sft_ckpt_dir="checkpoints/sft_local_smoke",
            group_size=6,
            prompts_per_step=3,
            inner_epochs=2,
            grpo_steps=30,
            lr=8e-5,
            clip_eps=0.2,
            kl_beta=0.02,
            temperature=0.8,
            top_k=12,
            max_new_tokens=72,
        )
    if profile_name == "cloud_125m":
        return GRPOConfig(
            profile="cloud_125m",
            sft_ckpt_dir="checkpoints/sft_cloud_125m",
            group_size=8,
            prompts_per_step=4,
            inner_epochs=2,
            grpo_steps=300,
            lr=1e-5,
            clip_eps=0.2,
            kl_beta=0.04,
            temperature=0.8,
            top_k=24,
            max_new_tokens=256,
        )
    raise ValueError(f"Unknown profile: {profile_name}")


def compute_verifiable_reward(
    completion_text: str,
    ended_on_eos: bool,
    expected_answer: int,
) -> dict[str, object]:
    """Score one assistant completion purely deterministically (no reward model).

    Format reward (0.0 to 0.25):
      - +0.15 if `<think>`, `</think>`, `<answer>`, `</answer>` each appear once
        in strict valid order AND the thinking text inside `<think>...</think>`
        is non-empty.
      - +0.10 if generation stopped cleanly on `<|eos|>`.

    Math correctness reward (0.0 or 1.0):
      - +1.0 if the text inside `<answer>...</answer>` parses as an exact integer
        equal to `expected_answer`.
    """
    has_single_tags = (
        completion_text.count("<think>") == 1
        and completion_text.count("</think>") == 1
        and completion_text.count("<answer>") == 1
        and completion_text.count("</answer>") == 1
    )

    format_ok = False
    parsed_answer: int | None = None

    if has_single_tags:
        t_start = completion_text.index("<think>")
        t_end = completion_text.index("</think>")
        a_start = completion_text.index("<answer>")
        a_end = completion_text.index("</answer>")

        if t_start < t_end < a_start < a_end:
            think_body = completion_text[t_start + len("<think>") : t_end].strip()
            answer_body = completion_text[a_start + len("<answer>") : a_end]
            if think_body:
                format_ok = True
            match = ANSWER_INT_RE.match(answer_body)
            if match is not None:
                parsed_answer = int(match.group(1))
    elif completion_text.count("<answer>") == 1 and completion_text.count("</answer>") == 1:
        a_start = completion_text.index("<answer>")
        a_end = completion_text.index("</answer>")
        if a_start < a_end:
            answer_body = completion_text[a_start + len("<answer>") : a_end]
            match = ANSWER_INT_RE.match(answer_body)
            if match is not None:
                parsed_answer = int(match.group(1))

    exact_match = parsed_answer is not None and parsed_answer == expected_answer
    format_reward = (0.15 if format_ok else 0.0) + (0.10 if ended_on_eos else 0.0)
    math_reward = 1.0 if exact_match else 0.0
    total_reward = format_reward + math_reward

    return {
        "total_reward": float(total_reward),
        "format_reward": float(format_reward),
        "math_reward": float(math_reward),
        "format_ok": bool(format_ok),
        "exact_match": bool(exact_match),
        "parsed_answer": parsed_answer,
    }


def compute_group_advantages(
    rewards: torch.Tensor,
    eps: float = 1e-4,
) -> torch.Tensor:
    """Standardize rewards within each prompt's group of G rollouts.

    Args:
        rewards: Tensor of shape `(num_prompts, G)`.
        eps: Small denominator stabilizer.

    Returns:
        Advantages tensor of shape `(num_prompts, G)`. Groups with `std < 1e-6`
        (all rollouts scored identically) receive strictly zero advantages so
        they contribute zero noisy policy gradient.
    """
    rewards_f = rewards.float()
    mean = rewards_f.mean(dim=-1, keepdim=True)
    std = rewards_f.std(dim=-1, unbiased=False, keepdim=True)
    centered = rewards_f - mean
    return torch.where(
        std < 1e-6,
        torch.zeros_like(centered),
        centered / (std + eps),
    )


def compute_response_logprobs(
    model: ReasonLM,
    full_ids: torch.Tensor,
    response_mask: torch.Tensor,
) -> torch.Tensor:
    """Compute token-level log-probabilities strictly over shifted assistant response tokens.

    Args:
        model: `ReasonLM` instance.
        full_ids: Integer tensor `(N, L)` containing `[prompt_ids, response_ids, pad_ids]`.
        response_mask: Float/bool tensor `(N, L - 1)` aligned with `target_ids = full_ids[:, 1:]`,
            with `1.0` strictly on generated assistant tokens (`<think>` .. `<|eos|>`)
            and `0.0` on all prompt and `<|pad|>` positions.

    Returns:
        Float32 tensor `(N, L - 1)` with log-probabilities masked to `0.0` outside response.
    """
    input_ids = full_ids[:, :-1]
    target_ids = full_ids[:, 1:]
    logits = model(input_ids)
    log_probs = torch.log_softmax(logits.float(), dim=-1)
    token_logp = log_probs.gather(dim=-1, index=target_ids.unsqueeze(-1)).squeeze(-1)
    return token_logp * response_mask.float()


def grpo_loss_from_scratch(
    curr_logp: torch.Tensor,
    old_logp: torch.Tensor,
    ref_logp: torch.Tensor,
    advantages: torch.Tensor,
    response_mask: torch.Tensor,
    clip_eps: float = 0.2,
    kl_beta: float = 0.02,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute clipped GRPO surrogate loss + Schulman k3 KL penalty in pure float32 math.

    Returns:
        `(loss, mean_kl, clip_fraction)` scalar tensors.
    """
    mask = response_mask.float()
    adv = advantages.float().unsqueeze(-1)  # (N, 1) broadcasts across token axis

    # PPO importance-sampling probability ratio pi_theta / pi_old.
    ratio = torch.exp(curr_logp.float() - old_logp.float())
    surr1 = ratio * adv
    surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv
    policy_term = torch.minimum(surr1, surr2)

    # Unbiased non-negative Schulman k3 KL estimator: exp(log_r) - log_r - 1 >= 0.
    log_ref_ratio = ref_logp.float() - curr_logp.float()
    ref_ratio = torch.exp(log_ref_ratio)
    kl_per_token = ref_ratio - log_ref_ratio - 1.0

    # Combine objective (negated for gradient descent) and mask out prompt/pad tokens.
    per_token_loss = -(policy_term - kl_beta * kl_per_token) * mask

    # Normalize each completion by its own active response length, then average across rollouts.
    seq_lengths = mask.sum(dim=-1).clamp(min=1.0)
    seq_losses = per_token_loss.sum(dim=-1) / seq_lengths
    loss = seq_losses.mean()

    # Diagnostics over active response tokens only.
    total_active = mask.sum().clamp(min=1.0)
    mean_kl = (kl_per_token * mask).sum() / total_active
    is_clipped = ((ratio < 1.0 - clip_eps) | (ratio > 1.0 + clip_eps)).float() * mask
    clip_fraction = is_clipped.sum() / total_active
    return loss, mean_kl, clip_fraction


def build_problem_records(seed: int = 42, n_train: int = 100, n_val: int = 20):
    """Recreate Step 6's exact disjoint 2-digit `+`/`-` problem split with metadata."""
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
    records = []
    for a, op, b in candidates:
        prompt, _ = format_sft_example(a, op, b)
        expected = a + b if op == "+" else a - b
        records.append(
            {
                "a": a,
                "op": op,
                "b": b,
                "expected": expected,
                "prompt": prompt,
            }
        )
    return records[:n_train], records[n_train : n_train + n_val]


def load_sft_model(
    ckpt_dir: Path,
    device: torch.device,
) -> tuple[ReasonLM, dict[str, object]]:
    """Verify Stage 2 SFT SHA-256 and instantiate a fresh `ReasonLM`."""
    latest_path = ckpt_dir / "ckpt_latest.pt"
    meta_path = ckpt_dir / "checkpoint_meta.json"
    if not latest_path.exists():
        raise FileNotFoundError(f"SFT checkpoint not found: {latest_path}")

    actual_sha = compute_sha256(latest_path)
    meta: dict[str, object] = {}
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        expected_sha = meta.get("sha256")
        if isinstance(expected_sha, str) and actual_sha != expected_sha:
            raise RuntimeError(
                f"SHA-256 mismatch on {latest_path}: expected {expected_sha}, got {actual_sha}"
            )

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
    return model, meta


def save_grpo_checkpoint(
    ckpt_dir: Path,
    model: ReasonLM,
    optimizer: torch.optim.Optimizer,
    cfg: GRPOConfig,
    step: int,
    metrics: dict[str, float],
) -> dict[str, object]:
    """Atomically save GRPO policy checkpoint + backup + SHA-256 metadata."""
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
        "profile": f"grpo_{cfg.profile}",
        "metrics": metrics,
        "config": {
            "vocab_size": model.vocab_size,
            "d_model": model.d_model,
            "n_layers": model.n_layers,
            "n_heads": model.n_heads,
            "n_kv_heads": model.n_kv_heads,
            "hidden_dim": model.hidden_dim,
            "max_seq_len": model.max_seq_len,
        },
        "grpo_config": dataclasses.asdict(cfg),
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
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "profile": f"grpo_{cfg.profile}",
        "vocab_size": int(model.vocab_size),
        "metrics": metrics,
    }
    meta_tmp.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    os.replace(meta_tmp, meta_path)
    return meta


@torch.no_grad()
def sample_group_rollouts(
    model: ReasonLM,
    tokenizer: SFTTokenizer,
    prompts: list[dict],
    group_size: int,
    max_new_tokens: int,
    temperature: float,
    top_k: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[dict]]:
    """Sample `G` rollouts per prompt batched by prompt (zero prompt padding!).

    Returns:
        - `full_ids`      : `(num_prompts * G, max_len)` right-padded with `pad_id`
        - `response_mask` : `(num_prompts * G, max_len - 1)` aligned with `full_ids[:, 1:]`
        - `rewards`       : `(num_prompts, G)` float32 total rewards
        - `rollout_info`  : list of per-rollout dicts with text, reward breakdown, lengths
    """
    was_training = model.training
    model.eval()
    try:
        all_seqs: list[list[int]] = []
        all_meta: list[tuple[int, int, dict]] = []  # (prompt_len, resp_len, reward_info)
        rewards = torch.zeros((len(prompts), group_size), dtype=torch.float32)

        for p_idx, rec in enumerate(prompts):
            prompt_ids = tokenizer.encode(rec["prompt"])
            p_len = len(prompt_ids)
            allowed_new = min(max_new_tokens, model.max_seq_len + 1 - p_len)
            if allowed_new <= 0:
                raise ValueError(f"Prompt length {p_len} exceeds model max_seq_len={model.max_seq_len}")

            # Batch all G identical copies of this prompt together for fast CPU rollouts.
            seq = torch.tensor([prompt_ids] * group_size, dtype=torch.long, device=device)
            finished = torch.zeros(group_size, dtype=torch.bool, device=device)
            generated: list[list[int]] = [[] for _ in range(group_size)]
            ended_on_eos = [False] * group_size

            for _ in range(allowed_new):
                context = seq[:, -model.max_seq_len :]
                logits = model(context)[:, -1, :]

                if temperature <= 0.0:
                    next_ids = torch.argmax(logits, dim=-1)
                else:
                    scaled = logits.float() / temperature
                    if top_k is not None and 0 < top_k < scaled.size(-1):
                        top_vals, top_idx = torch.topk(scaled, k=top_k, dim=-1)
                        probs = torch.softmax(top_vals, dim=-1)
                        slots = torch.multinomial(probs, num_samples=1)
                        next_ids = top_idx.gather(dim=-1, index=slots).squeeze(-1)
                    else:
                        probs = torch.softmax(scaled, dim=-1)
                        next_ids = torch.multinomial(probs, num_samples=1).squeeze(-1)

                # Once a rollout hits <|eos|>, keep appending pad_id (not recorded in generated[g]).
                pad_vec = torch.full_like(next_ids, tokenizer.pad_id)
                step_tok = torch.where(finished, pad_vec, next_ids)

                for g in range(group_size):
                    if not finished[g]:
                        tok_id = int(step_tok[g].item())
                        generated[g].append(tok_id)
                        if tok_id == tokenizer.eos_id:
                            finished[g] = True
                            ended_on_eos[g] = True

                seq = torch.cat([seq, step_tok.unsqueeze(-1)], dim=1)
                if bool(finished.all().item()):
                    break

            for g in range(group_size):
                comp_ids = generated[g]
                comp_text = tokenizer.decode(comp_ids, skip_special=False)
                r_info = compute_verifiable_reward(
                    completion_text=comp_text,
                    ended_on_eos=ended_on_eos[g],
                    expected_answer=rec["expected"],
                )
                r_info["completion_text"] = comp_text
                r_info["ended_on_eos"] = ended_on_eos[g]
                r_info["prompt"] = rec["prompt"]
                r_info["expected"] = rec["expected"]
                rewards[p_idx, g] = r_info["total_reward"]
                all_seqs.append(prompt_ids + comp_ids)
                all_meta.append((p_len, len(comp_ids), r_info))

        # Dynamic batch padding (strictly capped at model.max_seq_len + 1) for fast logprob passes.
        max_len = min(max(len(s) for s in all_seqs), model.max_seq_len + 1)
        n_total = len(all_seqs)
        full_ids = torch.full((n_total, max_len), tokenizer.pad_id, dtype=torch.long, device=device)
        response_mask = torch.zeros((n_total, max_len - 1), dtype=torch.float32, device=device)

        rollout_info: list[dict] = []
        for idx, (s, (p_len, r_len, r_info)) in enumerate(zip(all_seqs, all_meta)):
            length = min(len(s), max_len)
            full_ids[idx, :length] = torch.tensor(s[:length], dtype=torch.long, device=device)
            # In shifted targets (`full_ids[:, 1:]`), response spans [p_len - 1, p_len + r_len - 1).
            start = p_len - 1
            end = min(p_len + r_len - 1, max_len - 1)
            if end > start:
                response_mask[idx, start:end] = 1.0
            rollout_info.append(r_info)

        return full_ids, response_mask, rewards.to(device), rollout_info
    finally:
        if was_training:
            model.train()


@torch.no_grad()
def evaluate_greedy_benchmark(
    model: ReasonLM,
    tokenizer: SFTTokenizer,
    eval_records: list[dict],
    max_new_tokens: int,
    device: torch.device,
) -> dict[str, object]:
    """Evaluate greedy (`temperature=0.0`) format pass rate & exact-match accuracy."""
    was_training = model.training
    model.eval()
    try:
        # Bucket by exact prompt length so each bucket generates in one zero-pad batch.
        buckets: dict[int, list[tuple[int, dict, list[int]]]] = {}
        for idx, rec in enumerate(eval_records):
            p_ids = tokenizer.encode(rec["prompt"])
            buckets.setdefault(len(p_ids), []).append((idx, rec, p_ids))

        results: list[dict] = [{}] * len(eval_records)
        for p_len, items in buckets.items():
            b = len(items)
            seq = torch.tensor([it[2] for it in items], dtype=torch.long, device=device)
            finished = torch.zeros(b, dtype=torch.bool, device=device)
            generated: list[list[int]] = [[] for _ in range(b)]
            ended_on_eos = [False] * b
            allowed_new = min(max_new_tokens, model.max_seq_len + 1 - p_len)

            for _ in range(allowed_new):
                context = seq[:, -model.max_seq_len :]
                logits = model(context)[:, -1, :]
                next_ids = torch.argmax(logits, dim=-1)
                pad_vec = torch.full_like(next_ids, tokenizer.pad_id)
                step_tok = torch.where(finished, pad_vec, next_ids)

                for j in range(b):
                    if not finished[j]:
                        tid = int(step_tok[j].item())
                        generated[j].append(tid)
                        if tid == tokenizer.eos_id:
                            finished[j] = True
                            ended_on_eos[j] = True

                seq = torch.cat([seq, step_tok.unsqueeze(-1)], dim=1)
                if bool(finished.all().item()):
                    break

            for j, (orig_idx, rec, _) in enumerate(items):
                comp_text = tokenizer.decode(generated[j], skip_special=False)
                r_info = compute_verifiable_reward(
                    completion_text=comp_text,
                    ended_on_eos=ended_on_eos[j],
                    expected_answer=rec["expected"],
                )
                results[orig_idx] = {
                    **rec,
                    **r_info,
                    "ended_on_eos": ended_on_eos[j],
                    "completion_text": comp_text,
                }

        total = len(results)
        working = results[:20]
        unseen = results[20:]
        return {
            "results": results,
            "total_count": total,
            "working_total": len(working),
            "unseen_total": len(unseen),
            "format_rate": sum(r["format_ok"] for r in results) / total,
            "eos_rate": sum(r["ended_on_eos"] for r in results) / total,
            "exact_rate": sum(r["exact_match"] for r in results) / total,
            "exact_count": sum(r["exact_match"] for r in results),
            "working_exact": sum(r["exact_match"] for r in working) / max(1, len(working)),
            "working_count": sum(r["exact_match"] for r in working),
            "unseen_exact": sum(r["exact_match"] for r in unseen) / max(1, len(unseen)),
            "unseen_count": sum(r["exact_match"] for r in unseen),
            "mean_reward": sum(r["total_reward"] for r in results) / total,
        }
    finally:
        if was_training:
            model.train()


def run_check1_unit_tests() -> None:
    """Verify reward scoring, group advantage normalization, and Schulman KL math."""
    print("=== Check 1: Reward & Advantage Math Proof ===")
    r_correct = compute_verifiable_reward(
        "<think> 10+10=20, 2+5=7, 20+7=27 </think>\n<answer> 27 </answer><|eos|>",
        ended_on_eos=True,
        expected_answer=27,
    )
    r_wrong = compute_verifiable_reward(
        "<think> 10+10=20, 2+5=8, 20+8=28 </think>\n<answer> 28 </answer><|eos|>",
        ended_on_eos=True,
        expected_answer=27,
    )
    r_bad = compute_verifiable_reward(
        "<think>   </think> oops no closing answer tag",
        ended_on_eos=False,
        expected_answer=27,
    )
    print(f"Correct trace   : {r_correct}")
    print(f"Wrong math trace: {r_wrong}")
    print(f"Malformed trace : {r_bad}")
    assert abs(r_correct["total_reward"] - 1.25) < 1e-6 and r_correct["exact_match"]
    assert abs(r_wrong["total_reward"] - 0.25) < 1e-6 and r_wrong["format_ok"] and not r_wrong["exact_match"]
    assert abs(r_bad["total_reward"] - 0.0) < 1e-6 and not r_bad["format_ok"] and not r_bad["exact_match"]

    # Mixed group and uniform group advantage check.
    mixed = torch.tensor([[1.25, 0.25, 0.25, 1.25, 0.0, 0.25], [0.25, 0.25, 0.25, 0.25, 0.25, 0.25]])
    adv = compute_group_advantages(mixed, eps=1e-4)
    mixed_mean = float(adv[0].mean().item())
    mixed_std = float(adv[0].std(unbiased=False).item())
    uniform_max = float(adv[1].abs().max().item())
    print(f"Mixed group adv   : mean={mixed_mean:.8f}, std={mixed_std:.6f}")
    print(f"Uniform group adv : max_abs={uniform_max:.8f}")
    assert abs(mixed_mean) < 1e-6 and abs(mixed_std - 1.0) < 1e-3 and uniform_max == 0.0

    # Schulman k3 KL non-negativity proof.
    base_lp = torch.tensor([[-1.2, -0.5, -2.0]])
    pert_lp = torch.tensor([[-1.0, -0.9, -1.5]])
    mask = torch.ones_like(base_lp)
    zero_adv = torch.zeros(1)
    _, kl_same, _ = grpo_loss_from_scratch(base_lp, base_lp, base_lp, zero_adv, mask)
    _, kl_diff, _ = grpo_loss_from_scratch(pert_lp, base_lp, base_lp, zero_adv, mask)
    print(f"Schulman k3 KL (curr == ref) : {kl_same.item():.10e}")
    print(f"Schulman k3 KL (perturbed)   : {kl_diff.item():.8f} (> 0)")
    assert kl_same.item() == 0.0 and kl_diff.item() > 0.0
    print("Result: PASS\n")


def load_prompt_jsonl(
    path: Path,
    tokenizer: SFTTokenizer,
    max_prompt_len: int,
) -> tuple[list[dict], int]:
    """Load GRPO/eval prompt records from JSONL, filtering prompts exceeding context budget."""
    kept: list[dict] = []
    skipped = 0
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if len(tokenizer.encode(row["prompt"])) > max_prompt_len:
                skipped += 1
                continue
            kept.append(row)
    return kept, skipped


def write_cloud_scorecard(
    scorecard_path: Path,
    cfg: GRPOConfig,
    before_bench: dict[str, object],
    after_bench: dict[str, object],
    max_ref_diff: float,
    grpo_meta: dict[str, object],
    fixed_pair: tuple[dict, dict] | None,
) -> None:
    """Write Before-GRPO vs. After-GRPO markdown scorecard (`CLOUD_TRAINING_RESULTS.md`)."""
    lines = [
        "# ReasonLM 125M Cloud Training Results",
        "",
        f"- **Profile**: `{cfg.profile}`",
        f"- **GRPO Steps**: `{cfg.grpo_steps}` (`G={cfg.group_size}`, `prompts/step={cfg.prompts_per_step}`, `kl_beta={cfg.kl_beta}`)",
        f"- **Checkpoint SHA-256**: `{grpo_meta.get('sha256')}`",
        f"- **Frozen Reference Max Diff**: `{max_ref_diff:.10e}`",
        f"- **Timestamp (UTC)**: `{grpo_meta.get('timestamp')}`",
        "",
        "## Before-GRPO (SFT) vs. After-GRPO Evaluation",
        "",
        "| Metric | Before GRPO (SFT) | After GRPO | Delta |",
        "| :--- | ---: | ---: | ---: |",
        f"| Format Pass Rate | {before_bench['format_rate'] * 100:.1f}% | {after_bench['format_rate'] * 100:.1f}% | {(after_bench['format_rate'] - before_bench['format_rate']) * 100:+.1f}% |",
        f"| EOS Clean-Stop Rate | {before_bench['eos_rate'] * 100:.1f}% | {after_bench['eos_rate'] * 100:.1f}% | {(after_bench['eos_rate'] - before_bench['eos_rate']) * 100:+.1f}% |",
        f"| Mean Verifiable Reward | {before_bench['mean_reward']:.4f} | {after_bench['mean_reward']:.4f} | {after_bench['mean_reward'] - before_bench['mean_reward']:+.4f} |",
        f"| Exact Match Accuracy | {before_bench['exact_count']}/{len(before_bench['results'])} ({before_bench['exact_rate'] * 100:.1f}%) | {after_bench['exact_count']}/{len(after_bench['results'])} ({after_bench['exact_rate'] * 100:.1f}%) | {(after_bench['exact_rate'] - before_bench['exact_rate']) * 100:+.1f}% |",
        "",
    ]
    if fixed_pair is not None:
        b_res, a_res = fixed_pair
        lines.extend([
            "## Sample Arithmetic / Math Slip Fixed by GRPO",
            "",
            f"**Prompt**: `{b_res['prompt'].strip()}` (expected `{b_res['expected']}`)",
            "",
            f"- **Before (SFT)** (`reward={b_res['total_reward']:.2f}`): `{b_res['completion_text']}`",
            f"- **After (GRPO)** (`reward={a_res['total_reward']:.2f}`): `{a_res['completion_text']}`",
            "",
        ])
    scorecard_path.parent.mkdir(parents=True, exist_ok=True)
    scorecard_path.write_text("\n".join(lines), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="ReasonLM Stage 3 GRPO RL (local_smoke / cloud_125m)"
    )
    parser.add_argument(
        "--profile",
        choices=["local_smoke", "cloud_125m"],
        default="local_smoke",
        help="GRPO profile preset (default: local_smoke).",
    )
    parser.add_argument("--data-dir", type=str, default=None, help="Directory holding cloud JSONL files & tokenizer.")
    parser.add_argument("--ckpt-dir", type=str, default="checkpoints", help="Root checkpoint directory.")
    parser.add_argument("--sft-ckpt-dir", type=str, default=None, help="Override Stage 2 SFT checkpoint folder.")
    parser.add_argument("--tokenizer-path", type=str, default=None, help="Override SFT tokenizer JSON path.")
    parser.add_argument("--max-steps", type=int, default=None, help="Override preset grpo_steps.")
    parser.add_argument("--group-size", type=int, default=None, help="Override preset group_size.")
    parser.add_argument("--prompts-per-step", type=int, default=None, help="Override preset prompts_per_step.")
    parser.add_argument("--max-new-tokens", type=int, default=None, help="Override preset max_new_tokens.")
    parser.add_argument("--scorecard-path", type=str, default=None, help="Path to write CLOUD_TRAINING_RESULTS.md.")
    parser.add_argument("--allow-cpu-dryrun", action="store_true", help="Allow tiny cloud_125m dry run on CPU.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = build_grpo_profile(args.profile)

    if args.max_steps is not None:
        cfg.grpo_steps = args.max_steps
    if args.group_size is not None:
        cfg.group_size = args.group_size
    if args.prompts_per_step is not None:
        cfg.prompts_per_step = args.prompts_per_step
    if args.max_new_tokens is not None:
        cfg.max_new_tokens = args.max_new_tokens

    if cfg.profile == "cloud_125m" and device.type != "cuda" and not args.allow_cpu_dryrun:
        raise RuntimeError(
            "Refusing to run `cloud_125m` GRPO on CPU. Run on a CUDA GPU or use `--profile local_smoke`."
        )

    precision_label, amp_dtype, _ = select_precision(device)

    # Check 1: Pure-Python & PyTorch unit tests before loading heavy weights.
    run_check1_unit_tests()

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

    # Load extended SFT tokenizer (`cloud_sft_tokenizer.json` on cloud, `sft_tokenizer.json` locally).
    if args.tokenizer_path is not None:
        sft_tok_path = Path(args.tokenizer_path)
    elif cfg.profile == "cloud_125m":
        sft_tok_path = data_dir / "cloud_sft_tokenizer.json"
    else:
        sft_tok_path = _SCRIPT_DIR / "sft_tokenizer.json"
    if not sft_tok_path.is_absolute():
        sft_tok_path = _SCRIPT_DIR / sft_tok_path
    tokenizer = SFTTokenizer()
    tokenizer.load(sft_tok_path)

    sft_ckpt_dir = (
        Path(args.sft_ckpt_dir)
        if args.sft_ckpt_dir is not None
        else (ckpt_root / f"sft_{cfg.profile}")
    )
    if not sft_ckpt_dir.is_absolute():
        sft_ckpt_dir = _SCRIPT_DIR / sft_ckpt_dir
    policy_model, sft_meta = load_sft_model(sft_ckpt_dir, device)
    ref_model, _ = load_sft_model(sft_ckpt_dir, device)
    ref_model.eval()
    for param in ref_model.parameters():
        param.requires_grad_(False)

    # Snapshot reference weights to prove they remain strictly frozen at the end.
    ref_snapshot = {
        name: param.detach().clone()
        for name, param in ref_model.named_parameters()
    }

    print(
        f"Loaded SFT checkpoint: {sft_ckpt_dir / 'ckpt_latest.pt'} "
        f"(sha256={str(sft_meta.get('verified_sha256', ''))[:16]}..., "
        f"vocab={tokenizer.vocab_size}, precision={precision_label})\n"
    )

    if cfg.profile == "cloud_125m":
        max_prompt_len = max(8, policy_model.max_seq_len - 8)
        train_problems, skip_p = load_prompt_jsonl(data_dir / "grpo_prompts.jsonl", tokenizer, max_prompt_len)
        eval_40, skip_e = load_prompt_jsonl(data_dir / "eval_benchmark.jsonl", tokenizer, max_prompt_len)
        print(
            f"Loaded cloud GRPO/eval JSONL from {data_dir}: "
            f"prompts={len(train_problems)} (skipped={skip_p}), eval={len(eval_40)} (skipped={skip_e})\n"
        )
    else:
        # Exact disjoint problem split matching Step 6.
        train_problems, val_problems = build_problem_records(seed=42, n_train=100, n_val=20)
        eval_40 = train_problems[:20] + val_problems  # 20 working-set + 20 held-out unseen

    # ------------------------------------------------------------------
    # Check 2: Step-0 Ratio, KL, & Mask Invariance Proof
    # ------------------------------------------------------------------
    print("=== Check 2: Step-0 Ratio & Mask Invariance ===")
    probe_ids, probe_mask, probe_rewards, _ = sample_group_rollouts(
        policy_model,
        tokenizer,
        prompts=train_problems[:2],
        group_size=cfg.group_size,
        max_new_tokens=cfg.max_new_tokens,
        temperature=cfg.temperature,
        top_k=cfg.top_k,
        device=device,
    )
    with torch.no_grad():
        lp_curr = compute_response_logprobs(policy_model, probe_ids, probe_mask)
        lp_old = lp_curr.detach().clone()
        lp_ref = compute_response_logprobs(ref_model, probe_ids, probe_mask)
        probe_adv = compute_group_advantages(probe_rewards).reshape(-1)
        _, probe_kl, probe_clip = grpo_loss_from_scratch(
            lp_curr, lp_old, lp_ref, probe_adv, probe_mask, cfg.clip_eps, cfg.kl_beta
        )
        ratio = torch.exp(lp_curr - lp_old)
        ratio_all_one = torch.allclose(ratio, torch.ones_like(ratio), atol=1e-6)
        kl_is_zero = torch.allclose(probe_kl, torch.tensor(0.0, device=device), atol=1e-6)

        # Verify every prompt and <|pad|> target slot has response_mask == 0.
        prompt_len_0 = len(tokenizer.encode(train_problems[0]["prompt"]))
        prompt_masked = bool((probe_mask[0, : prompt_len_0 - 1] == 0).all().item())
        pad_target_mask = probe_ids[:, 1:] == tokenizer.pad_id
        pad_masked = bool((probe_mask[pad_target_mask] == 0).all().item())

    print(f"Probe rollout tensor shape : {tuple(probe_ids.shape)} (mask={tuple(probe_mask.shape)})")
    print(f"Ratio == 1.0 (allclose)    : {ratio_all_one} (max_err={(ratio - 1.0).abs().max().item():.2e})")
    print(f"Mean KL == 0.0 (allclose)  : {kl_is_zero} (mean_kl={probe_kl.item():.2e}, clip_frac={probe_clip.item():.4f})")
    print(f"Prompt slots mask == 0     : {prompt_masked}")
    print(f"<|pad|> target mask == 0   : {pad_masked}")
    assert ratio_all_one and kl_is_zero and prompt_masked and pad_masked
    print("Result: PASS\n")

    # ------------------------------------------------------------------
    # Check 3: Pre-GRPO SFT Baseline Benchmark (Greedy)
    # ------------------------------------------------------------------
    n_eval = len(eval_40)
    print(f"=== Check 3: Pre-GRPO SFT Baseline Benchmark ({n_eval} Problems, Greedy) ===")
    t_eval = time.perf_counter()
    before_bench = evaluate_greedy_benchmark(
        policy_model, tokenizer, eval_40, max_new_tokens=cfg.max_new_tokens, device=device
    )
    n_total = before_bench["total_count"]
    n_work = before_bench["working_total"]
    n_unseen = before_bench["unseen_total"]
    print(
        f"Format pass : {before_bench['format_rate'] * 100:5.1f}% | "
        f"EOS stop : {before_bench['eos_rate'] * 100:5.1f}% | "
        f"MeanReward : {before_bench['mean_reward']:.3f}"
    )
    split_summary = f"Working-{n_work}: {before_bench['working_count']:2d}/{n_work} ({before_bench['working_exact'] * 100:5.1f}%)"
    if n_unseen > 0:
        split_summary += f" | Unseen-{n_unseen}: {before_bench['unseen_count']:2d}/{n_unseen} ({before_bench['unseen_exact'] * 100:5.1f}%)"
    print(
        f"Exact match : {before_bench['exact_count']:2d}/{n_total} ({before_bench['exact_rate'] * 100:5.1f}%) | "
        f"{split_summary} "
        f"[{time.perf_counter() - t_eval:.1f}s]"
    )
    print("Result: PASS\n")

    # ------------------------------------------------------------------
    # Check 4: 30-Step Local GRPO Training & Atomic SHA-256 Save
    # ------------------------------------------------------------------
    print(f"=== Check 4: {cfg.grpo_steps}-Step GRPO Training ({cfg.profile}) ===")
    print(
        f"Hyperparams: G={cfg.group_size}, prompts/step={cfg.prompts_per_step}, "
        f"inner_epochs={cfg.inner_epochs}, lr={cfg.lr}, clip_eps={cfg.clip_eps}, "
        f"kl_beta={cfg.kl_beta}, temp={cfg.temperature}, top_k={cfg.top_k}"
    )
    optimizer = torch.optim.AdamW(
        policy_model.parameters(),
        lr=cfg.lr,
        betas=(cfg.beta1, cfg.beta2),
        weight_decay=cfg.weight_decay,
    )

    print(
        f"{'Step':>4} | {'MeanReward':>10} | {'GroupExactMatch%':>16} | "
        f"{'Loss':>9} | {'KL':>9} | {'ClipFrac':>8} | {'Elapsed':>7}"
    )
    print("-" * 80)

    rng = random.Random(42)
    t0 = time.perf_counter()
    last_metrics: dict[str, float] = {}

    for step in range(1, cfg.grpo_steps + 1):
        batch_prompts = rng.sample(train_problems, k=cfg.prompts_per_step)
        full_ids, resp_mask, rewards, rollout_info = sample_group_rollouts(
            policy_model,
            tokenizer,
            prompts=batch_prompts,
            group_size=cfg.group_size,
            max_new_tokens=cfg.max_new_tokens,
            temperature=cfg.temperature,
            top_k=cfg.top_k,
            device=device,
        )

        advantages = compute_group_advantages(rewards).reshape(-1)

        # Compute frozen old & reference log-probs once per rollout batch.
        with torch.no_grad():
            policy_model.eval()
            old_logp = compute_response_logprobs(policy_model, full_ids, resp_mask).detach()
            ref_logp = compute_response_logprobs(ref_model, full_ids, resp_mask).detach()

        policy_model.train()
        step_loss = 0.0
        step_kl = 0.0
        step_clip = 0.0

        for _ in range(cfg.inner_epochs):
            optimizer.zero_grad(set_to_none=True)
            amp_ctx = (
                torch.amp.autocast("cuda", dtype=amp_dtype)
                if (device.type == "cuda" and amp_dtype is not None)
                else contextlib.nullcontext()
            )
            with amp_ctx:
                curr_logp = compute_response_logprobs(policy_model, full_ids, resp_mask)
                loss, mean_kl, clip_frac = grpo_loss_from_scratch(
                    curr_logp=curr_logp,
                    old_logp=old_logp,
                    ref_logp=ref_logp,
                    advantages=advantages,
                    response_mask=resp_mask,
                    clip_eps=cfg.clip_eps,
                    kl_beta=cfg.kl_beta,
                )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy_model.parameters(), cfg.grad_clip)
            optimizer.step()

            step_loss += float(loss.item()) / cfg.inner_epochs
            step_kl += float(mean_kl.item()) / cfg.inner_epochs
            step_clip += float(clip_frac.item()) / cfg.inner_epochs

        mean_reward = float(rewards.mean().item())
        exact_pct = 100.0 * sum(r["exact_match"] for r in rollout_info) / len(rollout_info)
        elapsed = time.perf_counter() - t0
        last_metrics = {
            "mean_reward": mean_reward,
            "group_exact_match_pct": exact_pct,
            "loss": step_loss,
            "kl": step_kl,
            "clip_frac": step_clip,
        }
        print(
            f"{step:4d} | {mean_reward:10.4f} | {exact_pct:15.1f}% | "
            f"{step_loss:9.4f} | {step_kl:9.5f} | {step_clip:8.4f} | {elapsed:6.1f}s"
        )

    grpo_ckpt_dir = ckpt_root / f"grpo_{cfg.profile}"
    grpo_meta = save_grpo_checkpoint(
        grpo_ckpt_dir, policy_model, optimizer, cfg, step=cfg.grpo_steps, metrics=last_metrics
    )
    print(f"\nSaved GRPO checkpoint : {grpo_ckpt_dir / 'ckpt_latest.pt'}")
    print(f"Verified SHA-256      : {str(grpo_meta['sha256'])[:16]}...")
    print("Result: PASS\n")

    # ------------------------------------------------------------------
    # Check 5: Post-GRPO Benchmark, Frozen Ref Proof & Slip Fix Example
    # ------------------------------------------------------------------
    print("=== Check 5: Post-GRPO Benchmark & Side-by-Side Slip Fix ===")
    after_bench = evaluate_greedy_benchmark(
        policy_model, tokenizer, eval_40, max_new_tokens=cfg.max_new_tokens, device=device
    )

    # Confirm reference model remained completely frozen byte-for-byte.
    max_ref_diff = max(
        float((param.detach() - ref_snapshot[name]).abs().max().item())
        for name, param in ref_model.named_parameters()
    )

    print(f"{'Metric':<22} | {'Before GRPO (SFT)':>18} | {'After GRPO':>18} | {'Delta':>10}")
    print("-" * 76)
    print(
        f"{'Format pass rate':<22} | {before_bench['format_rate'] * 100:17.1f}% | "
        f"{after_bench['format_rate'] * 100:17.1f}% | "
        f"{(after_bench['format_rate'] - before_bench['format_rate']) * 100:+9.1f}%"
    )
    print(
        f"{'EOS clean-stop rate':<22} | {before_bench['eos_rate'] * 100:17.1f}% | "
        f"{after_bench['eos_rate'] * 100:17.1f}% | "
        f"{(after_bench['eos_rate'] - before_bench['eos_rate']) * 100:+9.1f}%"
    )
    print(
        f"{'Mean reward':<22} | {before_bench['mean_reward']:18.4f} | "
        f"{after_bench['mean_reward']:18.4f} | "
        f"{after_bench['mean_reward'] - before_bench['mean_reward']:+10.4f}"
    )
    print(
        f"{f'Exact match (All {n_total})':<24} | "
        f"{before_bench['exact_count']:2d}/{n_total} ({before_bench['exact_rate'] * 100:5.1f}%)   | "
        f"{after_bench['exact_count']:2d}/{n_total} ({after_bench['exact_rate'] * 100:5.1f}%)   | "
        f"{(after_bench['exact_rate'] - before_bench['exact_rate']) * 100:+9.1f}%"
    )
    print(
        f"{f'Exact match (Work {n_work})':<24} | "
        f"{before_bench['working_count']:2d}/{n_work} ({before_bench['working_exact'] * 100:5.1f}%)   | "
        f"{after_bench['working_count']:2d}/{n_work} ({after_bench['working_exact'] * 100:5.1f}%)   | "
        f"{(after_bench['working_exact'] - before_bench['working_exact']) * 100:+9.1f}%"
    )
    if n_unseen > 0:
        print(
            f"{f'Exact match (Unseen {n_unseen})':<24} | "
            f"{before_bench['unseen_count']:2d}/{n_unseen} ({before_bench['unseen_exact'] * 100:5.1f}%)   | "
            f"{after_bench['unseen_count']:2d}/{n_unseen} ({after_bench['unseen_exact'] * 100:5.1f}%)   | "
            f"{(after_bench['unseen_exact'] - before_bench['unseen_exact']) * 100:+9.1f}%"
        )

    print(f"\nFrozen ref_model max abs weight diff : {max_ref_diff:.10e}")
    assert max_ref_diff == 0.0, "Reference model weights mutated!"

    # Search for a problem where SFT made an arithmetic slip and GRPO fixed it.
    fixed_pair = None
    for b_res, a_res in zip(before_bench["results"], after_bench["results"]):
        if (not b_res["exact_match"]) and a_res["exact_match"]:
            fixed_pair = (b_res, a_res)
            break

    if fixed_pair is not None:
        b_res, a_res = fixed_pair
        print("\n--- Side-by-Side Arithmetic Slip Fixed by GRPO ---")
        print(f"Prompt      : {b_res['prompt'].strip()!r} (expected={b_res['expected']})")
        print(f"Before (SFT): {b_res['completion_text']!r}  [parsed={b_res['parsed_answer']}, reward={b_res['total_reward']:.2f}]")
        print(f"After (GRPO): {a_res['completion_text']!r}  [parsed={a_res['parsed_answer']}, reward={a_res['total_reward']:.2f}]")
    else:
        # Transparently show the first remaining example side-by-side if zero flips occurred.
        b_res = before_bench["results"][0]
        a_res = after_bench["results"][0]
        print("\n--- Side-by-Side Sample (no exact-match flip observed in this run) ---")
        print(f"Prompt      : {b_res['prompt'].strip()!r} (expected={b_res['expected']})")
        print(f"Before (SFT): {b_res['completion_text']!r}  [parsed={b_res['parsed_answer']}, reward={b_res['total_reward']:.2f}]")
        print(f"After (GRPO): {a_res['completion_text']!r}  [parsed={a_res['parsed_answer']}, reward={a_res['total_reward']:.2f}]")

    if cfg.profile == "cloud_125m" or args.scorecard_path is not None:
        scorecard_path = (
            Path(args.scorecard_path)
            if args.scorecard_path is not None
            else (_SCRIPT_DIR / "CLOUD_TRAINING_RESULTS.md")
        )
        if not scorecard_path.is_absolute():
            scorecard_path = _SCRIPT_DIR / scorecard_path
        write_cloud_scorecard(
            scorecard_path, cfg, before_bench, after_bench, max_ref_diff, grpo_meta, fixed_pair
        )
        print(f"\nWrote markdown scorecard: {scorecard_path}")

    print("\nResult: PASS")


if __name__ == "__main__":
    main()
