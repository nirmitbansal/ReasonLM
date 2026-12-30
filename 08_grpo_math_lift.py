"""
08_grpo_math_lift.py - Cold-Start SFT + Grounded Verifiable Reward GRPO Lift

Part of ReasonLM (Project 3): a Reasoning LLM built from absolute scratch.

Why Step 8?
In Step 7 `local_smoke`, 160 SFT steps on 100 static problems mastered format
(97.5% -> 100.0%) but hadn't yet formed reliable prompt-operand copying circuits,
leaving 24/30 GRPO steps with zero reward variance across G=6 rollouts.

This experiment ($0 local CPU) closes that loop in two phases:
  - Phase A (Cold-Start SFT): Continue from `checkpoints/sft_local_smoke` on fresh
    procedural 2-digit `+`/`-` batches (strictly excluding the 50 held-out eval
    problems) until greedy exact-match lands inside the 25%–65% Cold-Start window.
  - Phase B (Grounded GRPO): Upgrade to a grounded verifiable reward (max = 1.40)
    that checks format + `<|eos|>`, true tens/ones operand grounding inside `<think>`,
    and exact integer math match (blocking lucky guesses with hallucinated scratchpads).
    Run 45 GRPO steps on fresh procedural prompts and benchmark all 3 checkpoints
    side-by-side on the exact same 50 strictly held-out unseen problems.
"""

import importlib
import random
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

# Keep CPU execution fast and reproducible.
torch.set_num_threads(8)

# Ensure Steps 1–7 in this directory can be imported via importlib.
_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

micro_module = importlib.import_module("04_local_micro_llm")
ReasonLM = micro_module.ReasonLM
get_cosine_lr = micro_module.get_cosine_lr

sft_module = importlib.import_module("06_sft_think")
SFTTokenizer = sft_module.SFTTokenizer
SFTConfig = sft_module.SFTConfig
IGNORE_INDEX = sft_module.IGNORE_INDEX
format_sft_example = sft_module.format_sft_example
tokenize_and_mask_example = sft_module.tokenize_and_mask_example
save_sft_checkpoint = sft_module.save_sft_checkpoint
build_arithmetic_splits = sft_module.build_arithmetic_splits

grpo_module = importlib.import_module("07_grpo_rl")
GRPOConfig = grpo_module.GRPOConfig
ANSWER_INT_RE = grpo_module.ANSWER_INT_RE
compute_group_advantages = grpo_module.compute_group_advantages
compute_response_logprobs = grpo_module.compute_response_logprobs
grpo_loss_from_scratch = grpo_module.grpo_loss_from_scratch
load_sft_model = grpo_module.load_sft_model
save_grpo_checkpoint = grpo_module.save_grpo_checkpoint
build_problem_records = grpo_module.build_problem_records


def build_eval_benchmark(seed: int = 999, total: int = 50) -> list[dict]:
    """Build fixed 50-problem held-out eval set (a, b in 10..49, a >= b for '-')."""
    rng = random.Random(seed)
    records: list[dict] = []
    seen: set[tuple[int, str, int]] = set()

    while len(records) < total:
        op = "+" if len(records) % 2 == 0 else "-"
        if op == "+":
            a = rng.randint(10, 49)
            b = rng.randint(10, 49)
        else:
            a = rng.randint(10, 49)
            b = rng.randint(10, a)
        key = (a, op, b)
        if key in seen:
            continue
        seen.add(key)
        prompt, response = format_sft_example(a, op, b)
        expected = a + b if op == "+" else a - b
        records.append(
            {
                "a": a,
                "op": op,
                "b": b,
                "expected": expected,
                "prompt": prompt,
                "expected_response": response,
                "key": key,
            }
        )
    return records


def sample_procedural_problems(
    rng: random.Random,
    batch_size: int,
    excluded_keys: set[tuple[int, str, int]],
) -> list[dict]:
    """Sample fresh 2-digit `+`/`-` problems (a, b in 10..49, a >= b for '-'), excluding eval."""
    problems: list[dict] = []
    while len(problems) < batch_size:
        op = rng.choice(["+", "-"])
        if op == "+":
            a = rng.randint(10, 49)
            b = rng.randint(10, 49)
        else:
            a = rng.randint(10, 49)
            b = rng.randint(10, a)
        key = (a, op, b)
        if key in excluded_keys:
            continue
        prompt, response = format_sft_example(a, op, b)
        expected = a + b if op == "+" else a - b
        problems.append(
            {
                "a": a,
                "op": op,
                "b": b,
                "expected": expected,
                "prompt": prompt,
                "response": response,
            }
        )
    return problems


def collate_sft_dynamic_batch(
    problems: list[dict],
    tokenizer: SFTTokenizer,
    max_seq_len: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Dynamic-padded SFT batch collation (mathematically identical to fixed 129, ~3x faster on CPU)."""
    encoded = []
    max_full_len = 0
    for prob in problems:
        p_ids = tokenizer.encode(prob["prompt"])
        r_ids = tokenizer.encode(prob["response"])
        full = p_ids + r_ids
        if len(full) > max_seq_len + 1:
            raise ValueError(f"Sequence length {len(full)} exceeds max_seq_len + 1 ({max_seq_len + 1})")
        encoded.append((p_ids, r_ids, full))
        if len(full) > max_full_len:
            max_full_len = len(full)

    inputs_list: list[list[int]] = []
    labels_list: list[list[int]] = []
    for p_ids, r_ids, full in encoded:
        padded = full + [tokenizer.pad_id] * (max_full_len - len(full))
        inp = padded[:-1]
        lbl = padded[1:]
        p_len = len(p_ids)
        r_len = len(r_ids)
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


def compute_grounded_verifiable_reward(
    completion_text: str,
    ended_on_eos: bool,
    a: int,
    op: str,
    b: int,
    expected_answer: int,
) -> dict[str, object]:
    """Grounded verifiable reward (max = 1.40):

      - Format + EOS reward (0.00 to 0.25):
          +0.15 if `<think>`, `</think>`, `<answer>`, `</answer>` appear once in strict
                valid order with non-empty thinking text.
          +0.10 if generation stopped cleanly on `<|eos|>`.
      - Operand-grounding reward (0.00 or 0.15):
          +0.15 if `format_ok` AND `<think>...</think>` contains the true tens/ones
                decomposition expressions derived from prompt operands `a` and `b`
                (e.g., `40+20` and `5+3` for `45 + 23`, or `40-20` and `5-3` for `45 - 23`).
      - Math exact-match reward (0.00 or 1.00):
          +1.00 ONLY if `format_ok` AND `grounded_ok` AND `<answer>` equals `expected_answer`.
    """
    has_single_tags = (
        completion_text.count("<think>") == 1
        and completion_text.count("</think>") == 1
        and completion_text.count("<answer>") == 1
        and completion_text.count("</answer>") == 1
    )

    format_ok = False
    grounded_ok = False
    parsed_answer: int | None = None

    a_tens, a_ones = (a // 10) * 10, a % 10
    b_tens, b_ones = (b // 10) * 10, b % 10
    op_esc = re.escape(op)
    tens_re = re.compile(rf"(?<!\d){a_tens}{op_esc}{b_tens}(?!\d)")
    ones_re = re.compile(rf"(?<!\d){a_ones}{op_esc}{b_ones}(?!\d)")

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
                # Strip spaces so spacing differences don't penalize valid decompositions.
                compact_think = think_body.replace(" ", "")
                if tens_re.search(compact_think) and ones_re.search(compact_think):
                    grounded_ok = True

            match = ANSWER_INT_RE.match(answer_body)
            if match is not None:
                parsed_answer = int(match.group(1))

    raw_answer_match = parsed_answer is not None and parsed_answer == expected_answer
    exact_match = bool(format_ok and grounded_ok and raw_answer_match)

    format_reward = (0.15 if format_ok else 0.0) + (0.10 if ended_on_eos else 0.0)
    grounding_reward = 0.15 if grounded_ok else 0.0
    math_reward = 1.00 if exact_match else 0.0
    total_reward = format_reward + grounding_reward + math_reward

    return {
        "total_reward": float(total_reward),
        "format_reward": float(format_reward),
        "grounding_reward": float(grounding_reward),
        "math_reward": float(math_reward),
        "format_ok": bool(format_ok),
        "grounded_ok": bool(grounded_ok),
        "raw_answer_match": bool(raw_answer_match),
        "exact_match": bool(exact_match),
        "parsed_answer": parsed_answer,
    }


@torch.no_grad()
def evaluate_grounded_greedy(
    model: ReasonLM,
    tokenizer: SFTTokenizer,
    eval_records: list[dict],
    max_new_tokens: int,
    device: torch.device,
) -> dict[str, object]:
    """Evaluate greedy decoding on all 50 held-out problems with grounded rewards."""
    was_training = model.training
    model.eval()
    try:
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
                r_info = compute_grounded_verifiable_reward(
                    completion_text=comp_text,
                    ended_on_eos=ended_on_eos[j],
                    a=rec["a"],
                    op=rec["op"],
                    b=rec["b"],
                    expected_answer=rec["expected"],
                )
                results[orig_idx] = {
                    **rec,
                    **r_info,
                    "ended_on_eos": ended_on_eos[j],
                    "completion_text": comp_text,
                }

        total = len(results)
        return {
            "results": results,
            "format_count": sum(r["format_ok"] for r in results),
            "format_rate": sum(r["format_ok"] for r in results) / total,
            "eos_rate": sum(r["ended_on_eos"] for r in results) / total,
            "grounded_count": sum(r["grounded_ok"] for r in results),
            "grounded_rate": sum(r["grounded_ok"] for r in results) / total,
            "exact_count": sum(r["exact_match"] for r in results),
            "exact_rate": sum(r["exact_match"] for r in results) / total,
            "raw_match_count": sum(r["raw_answer_match"] for r in results),
            "mean_reward": sum(r["total_reward"] for r in results) / total,
        }
    finally:
        if was_training:
            model.train()


@torch.no_grad()
def sample_grounded_group_rollouts(
    model: ReasonLM,
    tokenizer: SFTTokenizer,
    prompts: list[dict],
    group_size: int,
    max_new_tokens: int,
    temperature: float,
    top_k: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[dict]]:
    """Sample G rollouts per prompt batched by prompt, scored with grounded reward (max 1.40)."""
    was_training = model.training
    model.eval()
    try:
        all_seqs: list[list[int]] = []
        all_meta: list[tuple[int, int, dict]] = []
        rewards = torch.zeros((len(prompts), group_size), dtype=torch.float32)

        for p_idx, rec in enumerate(prompts):
            prompt_ids = tokenizer.encode(rec["prompt"])
            p_len = len(prompt_ids)
            allowed_new = min(max_new_tokens, model.max_seq_len + 1 - p_len)
            seq = torch.tensor([prompt_ids] * group_size, dtype=torch.long, device=device)
            finished = torch.zeros(group_size, dtype=torch.bool, device=device)
            generated: list[list[int]] = [[] for _ in range(group_size)]
            ended_on_eos = [False] * group_size

            for _ in range(allowed_new):
                context = seq[:, -model.max_seq_len :]
                logits = model(context)[:, -1, :]
                scaled = logits.float() / temperature
                if top_k is not None and 0 < top_k < scaled.size(-1):
                    top_vals, top_idx = torch.topk(scaled, k=top_k, dim=-1)
                    probs = torch.softmax(top_vals, dim=-1)
                    slots = torch.multinomial(probs, num_samples=1)
                    next_ids = top_idx.gather(dim=-1, index=slots).squeeze(-1)
                else:
                    probs = torch.softmax(scaled, dim=-1)
                    next_ids = torch.multinomial(probs, num_samples=1).squeeze(-1)

                pad_vec = torch.full_like(next_ids, tokenizer.pad_id)
                step_tok = torch.where(finished, pad_vec, next_ids)

                for g in range(group_size):
                    if not finished[g]:
                        tid = int(step_tok[g].item())
                        generated[g].append(tid)
                        if tid == tokenizer.eos_id:
                            finished[g] = True
                            ended_on_eos[g] = True

                seq = torch.cat([seq, step_tok.unsqueeze(-1)], dim=1)
                if bool(finished.all().item()):
                    break

            for g in range(group_size):
                comp_ids = generated[g]
                comp_text = tokenizer.decode(comp_ids, skip_special=False)
                r_info = compute_grounded_verifiable_reward(
                    completion_text=comp_text,
                    ended_on_eos=ended_on_eos[g],
                    a=rec["a"],
                    op=rec["op"],
                    b=rec["b"],
                    expected_answer=rec["expected"],
                )
                r_info["completion_text"] = comp_text
                r_info["ended_on_eos"] = ended_on_eos[g]
                r_info["prompt"] = rec["prompt"]
                r_info["a"] = rec["a"]
                r_info["op"] = rec["op"]
                r_info["b"] = rec["b"]
                r_info["expected"] = rec["expected"]
                rewards[p_idx, g] = r_info["total_reward"]
                all_seqs.append(prompt_ids + comp_ids)
                all_meta.append((p_len, len(comp_ids), r_info))

        max_len = min(max(len(s) for s in all_seqs), model.max_seq_len + 1)
        n_total = len(all_seqs)
        full_ids = torch.full((n_total, max_len), tokenizer.pad_id, dtype=torch.long, device=device)
        response_mask = torch.zeros((n_total, max_len - 1), dtype=torch.float32, device=device)
        rollout_info: list[dict] = []

        for idx, (s, (p_len, r_len, r_info)) in enumerate(zip(all_seqs, all_meta)):
            length = min(len(s), max_len)
            full_ids[idx, :length] = torch.tensor(s[:length], dtype=torch.long, device=device)
            start = p_len - 1
            end = min(p_len + r_len - 1, max_len - 1)
            if end > start:
                response_mask[idx, start:end] = 1.0
            rollout_info.append(r_info)

        return full_ids, response_mask, rewards.to(device), rollout_info
    finally:
        if was_training:
            model.train()


def make_separated_adamw(
    model: ReasonLM,
    lr: float,
    weight_decay: float = 0.01,
) -> torch.optim.AdamW:
    """Create AdamW with weight decay on 2D+ matrices only (deduplicating tied weights)."""
    seen_ids: set[int] = set()
    decay_params: list[torch.nn.Parameter] = []
    nodecay_params: list[torch.nn.Parameter] = []
    for p in model.parameters():
        if not p.requires_grad or id(p) in seen_ids:
            continue
        seen_ids.add(id(p))
        (decay_params if p.ndim >= 2 else nodecay_params).append(p)
    return torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": weight_decay},
            {"params": nodecay_params, "weight_decay": 0.0},
        ],
        lr=lr,
        betas=(0.9, 0.95),
    )


def unit_test_grounded_reward() -> None:
    """Sanity-check grounded verifiable reward scoring (max 1.40)."""
    print("=== Unit Test: Grounded Verifiable Reward (max=1.40) ===")
    r_full = compute_grounded_verifiable_reward(
        "<think> 40+20=60, 5+3=8, 60+8=68 </think>\n<answer> 68 </answer><|eos|>",
        ended_on_eos=True,
        a=45,
        op="+",
        b=23,
        expected_answer=68,
    )
    r_grounded_slip = compute_grounded_verifiable_reward(
        "<think> 40+20=50, 5+3=8, 50+8=58 </think>\n<answer> 58 </answer><|eos|>",
        ended_on_eos=True,
        a=45,
        op="+",
        b=23,
        expected_answer=68,
    )
    r_lucky_guess = compute_grounded_verifiable_reward(
        "<think> 10+10=20, 1+1=2, 20+2=22 </think>\n<answer> 68 </answer><|eos|>",
        ended_on_eos=True,
        a=45,
        op="+",
        b=23,
        expected_answer=68,
    )
    r_sub_borrow = compute_grounded_verifiable_reward(
        "<think> 40-20=20, 2-7=-5, 20-5=15 </think>\n<answer> 15 </answer><|eos|>",
        ended_on_eos=True,
        a=42,
        op="-",
        b=27,
        expected_answer=15,
    )
    print(f"Grounded correct (+)  : total={r_full['total_reward']:.2f} (exact={r_full['exact_match']})")
    print(f"Grounded arith slip   : total={r_grounded_slip['total_reward']:.2f} (grounded={r_grounded_slip['grounded_ok']}, exact={r_grounded_slip['exact_match']})")
    print(f"Lucky guess blocked   : total={r_lucky_guess['total_reward']:.2f} (raw_ans={r_lucky_guess['raw_answer_match']}, grounded={r_lucky_guess['grounded_ok']}, exact={r_lucky_guess['exact_match']})")
    print(f"Grounded borrow (-)   : total={r_sub_borrow['total_reward']:.2f} (exact={r_sub_borrow['exact_match']})")
    assert abs(r_full["total_reward"] - 1.40) < 1e-6 and r_full["exact_match"]
    assert abs(r_grounded_slip["total_reward"] - 0.40) < 1e-6 and not r_grounded_slip["exact_match"]
    assert abs(r_lucky_guess["total_reward"] - 0.25) < 1e-6 and not r_lucky_guess["exact_match"]
    assert abs(r_sub_borrow["total_reward"] - 1.40) < 1e-6 and r_sub_borrow["exact_match"]
    print("Result: PASS\n")


def main() -> None:
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    device = torch.device("cpu")

    unit_test_grounded_reward()

    # Load extended SFT tokenizer (`sft_tokenizer.json`, vocab_size=284).
    tokenizer = SFTTokenizer()
    tokenizer.load(_SCRIPT_DIR / "sft_tokenizer.json")

    # Build fixed 50-problem strictly held-out evaluation benchmark (seed=999).
    eval_problems = build_eval_benchmark(seed=999, total=50)
    eval_keys: set[tuple[int, str, int]] = {r["key"] for r in eval_problems}

    # Check accidental overlap with Step 6's prior static 100-problem seed=42 set (transparency).
    step6_train, _ = build_problem_records(seed=42, n_train=100, n_val=20)
    step6_overlap = sum(1 for r in step6_train if (r["a"], r["op"], r["b"]) in eval_keys)
    print(
        f"Held-out eval benchmark: {len(eval_problems)} problems (seed=999, a,b in 10..49, a>=b for '-')\n"
        f"Strictly excluded from Phase A & Phase B sampling. "
        f"(Prior Step-6 static overlap: {step6_overlap}/50)\n"
    )

    # Load Step-6 Static SFT checkpoint (`checkpoints/sft_local_smoke/ckpt_latest.pt`).
    sft_init_dir = _SCRIPT_DIR / "checkpoints" / "sft_local_smoke"
    model, init_meta = load_sft_model(sft_init_dir, device)
    print(
        f"Loaded Step-6 SFT baseline: {sft_init_dir / 'ckpt_latest.pt'} "
        f"(sha256={str(init_meta.get('verified_sha256', ''))[:16]}..., vocab={model.vocab_size})"
    )

    # Baseline Evaluation: Step-6 Static SFT on the 50 held-out problems.
    t_b0 = time.perf_counter()
    step6_eval = evaluate_grounded_greedy(
        model, tokenizer, eval_problems, max_new_tokens=56, device=device
    )
    print(
        f"Step-6 Static SFT @ 50 eval | Format={step6_eval['format_rate'] * 100:5.1f}% | "
        f"Grounded={step6_eval['grounded_rate'] * 100:5.1f}% | "
        f"Exact={step6_eval['exact_count']:2d}/50 ({step6_eval['exact_rate'] * 100:5.1f}%) "
        f"[{time.perf_counter() - t_b0:.1f}s]\n"
    )

    # ==================================================================
    # Phase A: Procedural Cold-Start SFT (Target Window: 25% - 65% Exact)
    # ==================================================================
    print("=== Phase A: Procedural Cold-Start SFT ===")
    sft_max_steps = 700
    sft_batch_size = 16
    sft_max_lr = 1.2e-3
    sft_min_lr = 1.5e-4
    sft_warmup = 20
    sft_eval_every = 100
    target_low, target_high = 0.25, 0.65

    sft_opt = make_separated_adamw(model, lr=sft_max_lr, weight_decay=0.01)
    sft_rng = random.Random(101)
    t_phase_a = time.perf_counter()
    coldstart_eval = step6_eval
    coldstart_step = 0

    print(
        f"{'Step':>4} | {'TrainLoss':>9} | {'Format%':>8} | {'Grounded%':>9} | "
        f"{'Exact% (n/50)':>14} | {'LR':>9} | {'Elapsed':>7}"
    )
    print("-" * 76)

    model.train()
    for step in range(1, sft_max_steps + 1):
        lr = get_cosine_lr(
            step=step - 1,
            total_steps=sft_max_steps,
            max_lr=sft_max_lr,
            min_lr=sft_min_lr,
            warmup_steps=sft_warmup,
        )
        for group in sft_opt.param_groups:
            group["lr"] = lr

        batch_probs = sample_procedural_problems(sft_rng, sft_batch_size, eval_keys)
        xb, yb = collate_sft_dynamic_batch(
            batch_probs, tokenizer, max_seq_len=model.max_seq_len, device=device
        )

        sft_opt.zero_grad(set_to_none=True)
        logits = model(xb)
        loss = F.cross_entropy(
            logits.float().reshape(-1, model.vocab_size),
            yb.reshape(-1),
            ignore_index=IGNORE_INDEX,
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        sft_opt.step()
        coldstart_step = step

        if step == 1 or step % sft_eval_every == 0 or step == sft_max_steps:
            elapsed = time.perf_counter() - t_phase_a
            if step % sft_eval_every == 0 or step == sft_max_steps:
                coldstart_eval = evaluate_grounded_greedy(
                    model, tokenizer, eval_problems, max_new_tokens=56, device=device
                )
                print(
                    f"{step:4d} | {loss.item():9.4f} | "
                    f"{coldstart_eval['format_rate'] * 100:7.1f}% | "
                    f"{coldstart_eval['grounded_rate'] * 100:8.1f}% | "
                    f"{coldstart_eval['exact_rate'] * 100:5.1f}% ({coldstart_eval['exact_count']:2d}/50) | "
                    f"{lr:9.6f} | {elapsed:6.1f}s"
                )
                if target_low <= coldstart_eval["exact_rate"] <= target_high:
                    print(
                        f"\n[EARLY STOP] Reached Cold-Start target window (25%–65%) at step {step}: "
                        f"{coldstart_eval['exact_count']}/50 ({coldstart_eval['exact_rate'] * 100:.1f}%)"
                    )
                    break
                if coldstart_eval["exact_rate"] > target_high:
                    print(
                        f"\n[EARLY STOP] Exceeded 65% ceiling at step {step}: "
                        f"{coldstart_eval['exact_count']}/50 ({coldstart_eval['exact_rate'] * 100:.1f}%)"
                    )
                    break
            else:
                print(
                    f"{step:4d} | {loss.item():9.4f} | {'--':>8} | {'--':>9} | "
                    f"{'--':>14} | {lr:9.6f} | {elapsed:6.1f}s"
                )

    coldstart_cfg = SFTConfig(
        profile="coldstart_ready",
        max_seq_len=model.max_seq_len,
        micro_batch_size=sft_batch_size,
        grad_accum_steps=1,
        max_steps=coldstart_step,
        max_lr=sft_max_lr,
        min_lr=sft_min_lr,
        warmup_steps=sft_warmup,
        eval_interval=sft_eval_every,
    )
    coldstart_dir = _SCRIPT_DIR / "checkpoints" / "sft_coldstart_ready"
    cs_meta = save_sft_checkpoint(
        coldstart_dir,
        model,
        sft_opt,
        coldstart_cfg,
        step=coldstart_step,
        best_val_loss=float(1.40 - coldstart_eval["mean_reward"]),
    )
    print(
        f"Saved Phase-A checkpoint: {coldstart_dir / 'ckpt_latest.pt'} "
        f"(sha256={str(cs_meta['sha256'])[:16]}..., step={coldstart_step})\n"
    )

    # Free Phase-A optimizer memory before spinning up dual GRPO models.
    del sft_opt, model

    # ==================================================================
    # Phase B: Grounded Verifiable Reward & 45-Step GRPO Run
    # ==================================================================
    print("=== Phase B: Grounded Verifiable Reward & 45-Step GRPO ===")
    grpo_cfg = GRPOConfig(
        profile="math_lift",
        sft_ckpt_dir="checkpoints/sft_coldstart_ready",
        group_size=6,
        prompts_per_step=4,
        inner_epochs=2,
        grpo_steps=45,
        lr=6e-5,
        clip_eps=0.2,
        kl_beta=0.02,
        temperature=0.8,
        top_k=12,
        max_new_tokens=56,
        grad_clip=1.0,
        weight_decay=0.01,
    )

    policy_model, _ = load_sft_model(coldstart_dir, device)
    ref_model, _ = load_sft_model(coldstart_dir, device)
    ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)

    ref_snapshot = {name: p.detach().clone() for name, p in ref_model.named_parameters()}
    grpo_opt = make_separated_adamw(policy_model, lr=grpo_cfg.lr, weight_decay=grpo_cfg.weight_decay)
    grpo_rng = random.Random(2026)

    print(
        f"Hyperparams: G={grpo_cfg.group_size}, prompts/step={grpo_cfg.prompts_per_step}, "
        f"inner_epochs={grpo_cfg.inner_epochs}, lr={grpo_cfg.lr}, clip_eps={grpo_cfg.clip_eps}, "
        f"kl_beta={grpo_cfg.kl_beta}, temp={grpo_cfg.temperature}, top_k={grpo_cfg.top_k}, "
        f"max_new_tokens={grpo_cfg.max_new_tokens}"
    )
    print(
        f"{'Step':>4} | {'MeanReward':>10} | {'NonZeroVarGroups%':>17} | "
        f"{'GroupExactMatch%':>16} | {'KL':>9} | {'ClipFrac':>8} | {'Elapsed':>7}"
    )
    print("-" * 89)

    t_phase_b = time.perf_counter()
    last_metrics: dict[str, float] = {}

    for step in range(1, grpo_cfg.grpo_steps + 1):
        batch_prompts = sample_procedural_problems(
            grpo_rng, grpo_cfg.prompts_per_step, eval_keys
        )
        full_ids, resp_mask, rewards, rollout_info = sample_grounded_group_rollouts(
            policy_model,
            tokenizer,
            prompts=batch_prompts,
            group_size=grpo_cfg.group_size,
            max_new_tokens=grpo_cfg.max_new_tokens,
            temperature=grpo_cfg.temperature,
            top_k=grpo_cfg.top_k,
            device=device,
        )

        # Measure fraction of groups with informative non-zero reward variance.
        group_stds = rewards.std(dim=-1, unbiased=False)
        nonzero_var_pct = 100.0 * float((group_stds >= 1e-6).float().mean().item())
        advantages = compute_group_advantages(rewards).reshape(-1)

        with torch.no_grad():
            policy_model.eval()
            old_logp = compute_response_logprobs(policy_model, full_ids, resp_mask).detach()
            ref_logp = compute_response_logprobs(ref_model, full_ids, resp_mask).detach()

        policy_model.train()
        step_loss = 0.0
        step_kl = 0.0
        step_clip = 0.0

        for _ in range(grpo_cfg.inner_epochs):
            grpo_opt.zero_grad(set_to_none=True)
            curr_logp = compute_response_logprobs(policy_model, full_ids, resp_mask)
            loss, mean_kl, clip_frac = grpo_loss_from_scratch(
                curr_logp=curr_logp,
                old_logp=old_logp,
                ref_logp=ref_logp,
                advantages=advantages,
                response_mask=resp_mask,
                clip_eps=grpo_cfg.clip_eps,
                kl_beta=grpo_cfg.kl_beta,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy_model.parameters(), grpo_cfg.grad_clip)
            grpo_opt.step()

            step_loss += float(loss.item()) / grpo_cfg.inner_epochs
            step_kl += float(mean_kl.item()) / grpo_cfg.inner_epochs
            step_clip += float(clip_frac.item()) / grpo_cfg.inner_epochs

        mean_reward = float(rewards.mean().item())
        exact_pct = 100.0 * sum(r["exact_match"] for r in rollout_info) / len(rollout_info)
        last_metrics = {
            "mean_reward": mean_reward,
            "nonzero_var_groups_pct": nonzero_var_pct,
            "group_exact_match_pct": exact_pct,
            "loss": step_loss,
            "kl": step_kl,
            "clip_frac": step_clip,
        }

        if step == 1 or step % 3 == 0 or step == grpo_cfg.grpo_steps:
            elapsed = time.perf_counter() - t_phase_b
            print(
                f"{step:4d} | {mean_reward:10.4f} | {nonzero_var_pct:16.1f}% | "
                f"{exact_pct:15.1f}% | {step_kl:9.5f} | {step_clip:8.4f} | {elapsed:6.1f}s"
            )

    grpo_dir = _SCRIPT_DIR / "checkpoints" / "grpo_math_lift"
    grpo_meta = save_grpo_checkpoint(
        grpo_dir, policy_model, grpo_opt, grpo_cfg, step=grpo_cfg.grpo_steps, metrics=last_metrics
    )
    print(
        f"\nSaved Phase-B checkpoint: {grpo_dir / 'ckpt_latest.pt'} "
        f"(sha256={str(grpo_meta['sha256'])[:16]}...)\n"
    )

    # ==================================================================
    # Final Proof Report (50 Strictly Held-Out Unseen Problems)
    # ==================================================================
    post_grpo_eval = evaluate_grounded_greedy(
        policy_model, tokenizer, eval_problems, max_new_tokens=56, device=device
    )
    max_ref_diff = max(
        float((p.detach() - ref_snapshot[name]).abs().max().item())
        for name, p in ref_model.named_parameters()
    )

    print("=== Final Proof Report (50 Held-Out Unseen Problems, Greedy) ===")
    print(
        f"{'Metric':<28} | {'Step-6 Static SFT':>17} | {'Phase-A Cold-Start':>18} | "
        f"{'Phase-B Post-GRPO':>17} | {'GRPO Lift':>10}"
    )
    print("-" * 102)
    print(
        f"{'Format Pass %':<28} | "
        f"{step6_eval['format_rate'] * 100:16.1f}% | "
        f"{coldstart_eval['format_rate'] * 100:17.1f}% | "
        f"{post_grpo_eval['format_rate'] * 100:16.1f}% | "
        f"{(post_grpo_eval['format_rate'] - coldstart_eval['format_rate']) * 100:+9.1f}%"
    )
    print(
        f"{'EOS Clean-Stop %':<28} | "
        f"{step6_eval['eos_rate'] * 100:16.1f}% | "
        f"{coldstart_eval['eos_rate'] * 100:17.1f}% | "
        f"{post_grpo_eval['eos_rate'] * 100:16.1f}% | "
        f"{(post_grpo_eval['eos_rate'] - coldstart_eval['eos_rate']) * 100:+9.1f}%"
    )
    print(
        f"{'Operand-Grounded <think> %':<28} | "
        f"{step6_eval['grounded_rate'] * 100:16.1f}% | "
        f"{coldstart_eval['grounded_rate'] * 100:17.1f}% | "
        f"{post_grpo_eval['grounded_rate'] * 100:16.1f}% | "
        f"{(post_grpo_eval['grounded_rate'] - coldstart_eval['grounded_rate']) * 100:+9.1f}%"
    )
    print(
        f"{'Greedy Exact-Match Math %':<28} | "
        f"{step6_eval['exact_rate'] * 100:5.1f}% ({step6_eval['exact_count']:2d}/50)   | "
        f"{coldstart_eval['exact_rate'] * 100:5.1f}% ({coldstart_eval['exact_count']:2d}/50)    | "
        f"{post_grpo_eval['exact_rate'] * 100:5.1f}% ({post_grpo_eval['exact_count']:2d}/50)   | "
        f"{(post_grpo_eval['exact_rate'] - coldstart_eval['exact_rate']) * 100:+9.1f}%"
    )
    print(
        f"{'Mean Grounded Reward (/1.40)':<28} | "
        f"{step6_eval['mean_reward']:17.4f} | "
        f"{coldstart_eval['mean_reward']:18.4f} | "
        f"{post_grpo_eval['mean_reward']:17.4f} | "
        f"{post_grpo_eval['mean_reward'] - coldstart_eval['mean_reward']:+10.4f}"
    )
    print(f"\nFrozen ref_model max abs weight diff : {max_ref_diff:.10e}")
    assert max_ref_diff == 0.0

    # Find real held-out problems where Phase-A slipped (< 1.40) and Phase-B fixed it (== 1.40).
    fixed_pairs = [
        (a_res, b_res)
        for a_res, b_res in zip(coldstart_eval["results"], post_grpo_eval["results"])
        if (not a_res["exact_match"]) and b_res["exact_match"]
    ]
    regressed_count = sum(
        1
        for a_res, b_res in zip(coldstart_eval["results"], post_grpo_eval["results"])
        if a_res["exact_match"] and (not b_res["exact_match"])
    )
    print(f"Held-out flips: +{len(fixed_pairs)} fixed, -{regressed_count} regressed")

    print("\n=== Side-by-Side Held-Out Arithmetic Slip Fixes ===")
    if fixed_pairs:
        for idx, (a_res, b_res) in enumerate(fixed_pairs[:2], start=1):
            print(
                f"\n--- Fixed Problem {idx}: What is {a_res['a']} {a_res['op']} {a_res['b']}? "
                f"(expected={a_res['expected']}) ---"
            )
            print(
                f"Phase-A (Cold-Start SFT): {a_res['completion_text']!r} "
                f"[parsed={a_res['parsed_answer']}, grounded={a_res['grounded_ok']}, reward={a_res['total_reward']:.2f}]"
            )
            print(
                f"Phase-B (Post-GRPO)     : {b_res['completion_text']!r} "
                f"[parsed={b_res['parsed_answer']}, grounded={b_res['grounded_ok']}, reward={b_res['total_reward']:.2f}]"
            )
        if len(fixed_pairs) < 2:
            print(f"\n(Note: only {len(fixed_pairs)} exact-match slip fix occurred on the 50 held-out problems.)")
    else:
        print("No exact-match flips occurred on the 50 held-out problems.")


if __name__ == "__main__":
    main()
