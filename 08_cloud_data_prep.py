"""
08_cloud_data_prep.py - Fast Word-Cached 32K BPE + Streaming Parquet Shard & Math Builder

Part of ReasonLM (Project 3): a Reasoning LLM built from absolute scratch.

Prepares the full Stage 1 / Stage 2 / Stage 3 dataset bundle inside `data/cloud_125m/`:
  1. `cloud_tokenizer.json`     : Base byte-level BPE (32,768 tokens on cloud; exact Step 1 JSON format).
  2. `cloud_sft_tokenizer.json` : Extended tokenizer (+8 atomic special tokens = 32,776 on cloud).
  3. `train.bin`, `val.bin`     : `uint16` pretraining shards (FineWeb-Edu + ~10% procedural math).
  4. `sft_train.jsonl`, `sft_val.jsonl`, `grpo_prompts.jsonl`, `eval_benchmark.jsonl`:
                                  GSM8K converted to `<think>...</think>\\n<answer>...</answer><|eos|>`
                                  combined with procedural multi-digit `+`, `-`, `*` problems.

Use `--mock-local` to run an offline 200-document synthetic smoke test in seconds with zero downloads.
"""

import argparse
import heapq
import json
import multiprocessing as mp
import random
import re
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

# GPT-2-style pre-tokenization with single-digit splitting (` ?[0-9]`) so arithmetic
# digits never fuse into arbitrary multi-digit tokens.
CHUNK_RE = re.compile(
    r"'s|'t|'re|'ve|'m|'ll|'d| ?[A-Za-z]+| ?[0-9]| ?[^\sA-Za-z0-9]+|\s+(?!\S)|\s+"
)
GSM8K_CALC_RE = re.compile(r"<<[^>]*>>")
INT_RE = re.compile(r"^[-+]?\d+$")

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
BASE_VOCAB_SIZE = 256

# Worker globals for fast multiprocessing encoding of 500M+ tokens.
_WORKER_MERGES: dict[tuple[int, int], int] = {}
_WORKER_CACHE: dict[bytes, list[int]] = {}


def _merge_seq(seq: list[int], pair: tuple[int, int], new_id: int) -> list[int]:
    """Replace non-overlapping occurrences of `pair` with `new_id` left-to-right."""
    out: list[int] = []
    i = 0
    n = len(seq)
    p0, p1 = pair
    while i < n:
        if i < n - 1 and seq[i] == p0 and seq[i + 1] == p1:
            out.append(new_id)
            i += 2
        else:
            out.append(seq[i])
            i += 1
    return out


def _pair_counts_single(seq: list[int]) -> Counter[tuple[int, int]]:
    counts: Counter[tuple[int, int]] = Counter()
    for i in range(len(seq) - 1):
        counts[(seq[i], seq[i + 1])] += 1
    return counts


def train_fast_word_bpe(
    texts: list[str],
    vocab_size: int = 32768,
    verbose: bool = True,
) -> tuple[dict[tuple[int, int], int], dict[int, bytes]]:
    """Train byte-level BPE via word-frequency compression + max-heap + inverted index."""
    if vocab_size < BASE_VOCAB_SIZE:
        raise ValueError(f"vocab_size must be >= {BASE_VOCAB_SIZE}, got {vocab_size}")

    t0 = time.perf_counter()
    chunk_counter: Counter[bytes] = Counter()
    for text in texts:
        for chunk in CHUNK_RE.findall(text):
            chunk_counter[chunk.encode("utf-8")] += 1

    # Unique chunks of length >= 2 (single bytes have no adjacent pairs to merge).
    word_seqs: list[list[int]] = []
    word_freqs: list[int] = []
    for raw, freq in chunk_counter.items():
        if len(raw) >= 2:
            word_seqs.append(list(raw))
            word_freqs.append(freq)

    pair_counts: dict[tuple[int, int], int] = defaultdict(int)
    pair_to_words: dict[tuple[int, int], set[int]] = defaultdict(set)

    for wid, seq in enumerate(word_seqs):
        freq = word_freqs[wid]
        for pair, c in _pair_counts_single(seq).items():
            pair_counts[pair] += c * freq
            pair_to_words[pair].add(wid)

    # Max-heap storing (-count, pair); stale entries are skipped lazily on pop.
    heap: list[tuple[int, tuple[int, int]]] = [
        (-cnt, pair) for pair, cnt in pair_counts.items() if cnt > 0
    ]
    heapq.heapify(heap)

    vocab: dict[int, bytes] = {i: bytes([i]) for i in range(BASE_VOCAB_SIZE)}
    merges: dict[tuple[int, int], int] = {}
    num_merges = vocab_size - BASE_VOCAB_SIZE

    if verbose:
        print(
            f"[BPE] Unique multi-byte chunks: {len(word_seqs):,} | "
            f"Initial unique pairs: {len(pair_counts):,} | Target merges: {num_merges:,}"
        )

    for step in range(num_merges):
        best_pair: tuple[int, int] | None = None
        best_count = 0

        while heap:
            neg_cnt, cand = heapq.heappop(heap)
            real_cnt = pair_counts.get(cand, 0)
            if real_cnt > 0 and real_cnt == -neg_cnt:
                best_pair = cand
                best_count = real_cnt
                break

        if best_pair is None or best_count < 2:
            if verbose:
                print(
                    f"[BPE] Stopped early at merge {step:,}/{num_merges:,} "
                    f"(no pair with count >= 2 remaining)."
                )
            break

        new_id = BASE_VOCAB_SIZE + step
        merges[best_pair] = new_id
        vocab[new_id] = vocab[best_pair[0]] + vocab[best_pair[1]]

        affected_words = list(pair_to_words.pop(best_pair, ()))
        touched_pairs: set[tuple[int, int]] = set()

        for wid in affected_words:
            old_seq = word_seqs[wid]
            freq = word_freqs[wid]
            if len(old_seq) < 2:
                continue

            old_c = _pair_counts_single(old_seq)
            if best_pair not in old_c:
                continue

            # Remove old weighted pair counts for this word.
            for p, c in old_c.items():
                new_val = pair_counts.get(p, 0) - c * freq
                if new_val <= 0:
                    pair_counts.pop(p, None)
                else:
                    pair_counts[p] = new_val
                    touched_pairs.add(p)

            # Merge non-overlapping occurrences and add new weighted pair counts.
            new_seq = _merge_seq(old_seq, best_pair, new_id)
            word_seqs[wid] = new_seq
            if len(new_seq) >= 2:
                new_c = _pair_counts_single(new_seq)
                for p, c in new_c.items():
                    pair_counts[p] = pair_counts.get(p, 0) + c * freq
                    pair_to_words[p].add(wid)
                    touched_pairs.add(p)

        for p in touched_pairs:
            cnt = pair_counts.get(p, 0)
            if cnt > 0:
                heapq.heappush(heap, (-cnt, p))

        if verbose and ((step + 1) % 2000 == 0 or step == 0 or step + 1 == num_merges):
            elapsed = time.perf_counter() - t0
            print(
                f"[BPE] Merge {step + 1:5d}/{num_merges} | "
                f"pair={best_pair} -> {new_id} | count={best_count:,} | {elapsed:.1f}s"
            )

    if verbose:
        print(
            f"[BPE] Finished training: vocab_size={len(vocab):,} "
            f"({len(merges):,} merges) in {time.perf_counter() - t0:.1f}s"
        )
    return merges, vocab


def _encode_word_bytes(raw: bytes, merges: dict[tuple[int, int], int]) -> list[int]:
    """Encode one pre-tokenized UTF-8 byte chunk using priority-ordered merges."""
    ids = list(raw)
    if len(ids) < 2:
        return ids
    while len(ids) >= 2:
        best_pair: tuple[int, int] | None = None
        best_rank = 1 << 30
        for i in range(len(ids) - 1):
            pair = (ids[i], ids[i + 1])
            rank = merges.get(pair)
            if rank is not None and rank < best_rank:
                best_rank = rank
                best_pair = pair
        if best_pair is None:
            break
        ids = _merge_seq(ids, best_pair, best_rank)
    return ids


def _init_encode_worker(merges: dict[tuple[int, int], int]) -> None:
    global _WORKER_MERGES, _WORKER_CACHE
    _WORKER_MERGES = merges
    _WORKER_CACHE = {}


def _encode_doc_worker(text: str) -> list[int]:
    """Encode one document using the worker-local word-to-IDs cache."""
    out: list[int] = []
    merges = _WORKER_MERGES
    cache = _WORKER_CACHE
    for chunk in CHUNK_RE.findall(text):
        raw = chunk.encode("utf-8")
        cached = cache.get(raw)
        if cached is None:
            cached = _encode_word_bytes(raw, merges)
            if len(cache) < 200_000:
                cache[raw] = cached
        out.extend(cached)
    return out


def encode_texts_cached(
    texts: list[str],
    merges: dict[tuple[int, int], int],
    cache: dict[bytes, list[int]],
) -> list[int]:
    """Single-process cached encoding (fast for small/medium batches)."""
    out: list[int] = []
    for text in texts:
        for chunk in CHUNK_RE.findall(text):
            raw = chunk.encode("utf-8")
            cached = cache.get(raw)
            if cached is None:
                cached = _encode_word_bytes(raw, merges)
                if len(cache) < 200_000:
                    cache[raw] = cached
            out.extend(cached)
    return out


def save_tokenizers(
    out_dir: Path,
    merges: dict[tuple[int, int], int],
    vocab: dict[int, bytes],
) -> tuple[Path, Path]:
    """Write `cloud_tokenizer.json` and `cloud_sft_tokenizer.json` matching Step 1 & 6 schemas."""
    out_dir.mkdir(parents=True, exist_ok=True)
    ordered_merges = sorted(merges.items(), key=lambda item: item[1])
    bpe_vocab_size = max(vocab.keys()) + 1

    merges_payload = [
        {
            "pair": [left_id, right_id],
            "new_id": new_id,
            "token": vocab[new_id].decode("utf-8", errors="replace"),
        }
        for (left_id, right_id), new_id in ordered_merges
    ]

    base_path = out_dir / "cloud_tokenizer.json"
    base_payload = {
        "base_vocab_size": BASE_VOCAB_SIZE,
        "vocab_size": bpe_vocab_size,
        "merges": merges_payload,
    }
    base_path.write_text(json.dumps(base_payload, indent=2, ensure_ascii=False), encoding="utf-8")

    sft_path = out_dir / "cloud_sft_tokenizer.json"
    sft_payload = {
        "base_vocab_size": BASE_VOCAB_SIZE,
        "bpe_vocab_size": bpe_vocab_size,
        "vocab_size": bpe_vocab_size + len(SPECIAL_TOKENS),
        "merges": merges_payload,
        "special_tokens": [
            {"token": tok, "id": bpe_vocab_size + idx}
            for idx, tok in enumerate(SPECIAL_TOKENS)
        ],
    }
    sft_path.write_text(json.dumps(sft_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return base_path, sft_path


def make_procedural_math_problem(rng: random.Random) -> dict[str, object]:
    """Generate a worked multi-digit `+`, `-`, or `*` problem with exact scratchpad."""
    op = rng.choice(["+", "-", "*"])
    if op == "+":
        a = rng.randint(10, 99)
        b = rng.randint(10, 99)
        a_t, a_o = (a // 10) * 10, a % 10
        b_t, b_o = (b // 10) * 10, b % 10
        t_sum = a_t + b_t
        o_sum = a_o + b_o
        ans = a + b
        reasoning = f"{a_t}+{b_t}={t_sum}, {a_o}+{b_o}={o_sum}, {t_sum}+{o_sum}={ans}"
    elif op == "-":
        a = rng.randint(15, 99)
        b = rng.randint(10, a)
        a_t, a_o = (a // 10) * 10, a % 10
        b_t, b_o = (b // 10) * 10, b % 10
        t_diff = a_t - b_t
        o_diff = a_o - b_o
        ans = a - b
        if o_diff >= 0:
            reasoning = f"{a_t}-{b_t}={t_diff}, {a_o}-{b_o}={o_diff}, {t_diff}+{o_diff}={ans}"
        else:
            borrow = -o_diff
            reasoning = f"{a_t}-{b_t}={t_diff}, {a_o}-{b_o}=-{borrow}, {t_diff}-{borrow}={ans}"
    else:
        a = rng.randint(11, 49)
        b = rng.randint(2, 19)
        if b < 10:
            a_t, a_o = (a // 10) * 10, a % 10
            p1, p2 = a_t * b, a_o * b
            ans = a * b
            reasoning = f"{a_t}*{b}={p1}, {a_o}*{b}={p2}, {p1}+{p2}={ans}"
        else:
            b_t, b_o = (b // 10) * 10, b % 10
            p1, p2 = a * b_t, a * b_o
            ans = a * b
            reasoning = f"{a}*{b_t}={p1}, {a}*{b_o}={p2}, {p1}+{p2}={ans}"

    prompt = f"<|user|>\nQuestion: What is {a} {op} {b}?\n<|assistant|>\n"
    response = f"<think> {reasoning} </think>\n<answer> {ans} </answer><|eos|>"
    pretrain_doc = f"Question: What is {a} {op} {b}? Steps: {reasoning}. Answer: {ans}.\n"
    return {
        "a": a,
        "op": op,
        "b": b,
        "expected": ans,
        "prompt": prompt,
        "response": response,
        "pretrain_doc": pretrain_doc,
        "source": "procedural",
    }


def parse_gsm8k_row(question: str, answer_field: str) -> dict[str, object] | None:
    """Convert a GSM8K `reasoning #### integer` entry into ReasonLM `<think>/<answer>` format."""
    if "####" not in answer_field:
        return None
    reasoning_raw, final_raw = answer_field.rsplit("####", 1)
    ans_clean = final_raw.strip().replace(",", "")
    if not INT_RE.match(ans_clean):
        return None
    reasoning = GSM8K_CALC_RE.sub("", reasoning_raw).strip()
    if not reasoning:
        return None
    expected = int(ans_clean)
    q_clean = question.strip()
    return {
        "a": None,
        "op": None,
        "b": None,
        "expected": expected,
        "prompt": f"<|user|>\nQuestion: {q_clean}\n<|assistant|>\n",
        "response": f"<think> {reasoning} </think>\n<answer> {expected} </answer><|eos|>",
        "source": "gsm8k",
    }


def write_jsonl(path: Path, records: list[dict[str, object]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for rec in records:
            handle.write(json.dumps(rec, ensure_ascii=False) + "\n")


def build_synthetic_mock_corpus(n_docs: int = 200, seed: int = 42) -> list[str]:
    """Generate a tiny offline educational + arithmetic corpus for `--mock-local`."""
    rng = random.Random(seed)
    templates = [
        "Mathematics breaks complex problems into clear sequential steps that anyone can verify.",
        "Place value separates two-digit numbers into tens and ones before summing partial results.",
        "Transformers attend across prior tokens using scaled dot-product attention and causal masks.",
        "Rotary position embeddings preserve vector norms while encoding relative token distances.",
        "Careful step-by-step reasoning makes arithmetic addition, subtraction, and multiplication reliable.",
        "Reinforcement learning with verifiable rewards strengthens exact answers without guessing.",
        "Gradient accumulation trades extra micro-batches for larger effective optimization step sizes.",
        "Byte-pair encoding compresses frequent text chunks while remaining lossless on arbitrary UTF-8.",
    ]
    docs: list[str] = []
    for i in range(n_docs):
        if i % 5 == 0:
            docs.append(str(make_procedural_math_problem(rng)["pretrain_doc"]))
        else:
            s1 = rng.choice(templates)
            s2 = rng.choice(templates)
            prob = make_procedural_math_problem(rng)
            docs.append(f"{s1} {s2} Example: {prob['pretrain_doc']}")
    return docs


def stream_pretrain_shards(
    doc_iter,
    merges: dict[tuple[int, int], int],
    out_dir: Path,
    target_tokens: int,
    val_tokens: int,
    math_ratio: float = 0.10,
    use_multiprocessing: bool = False,
) -> tuple[Path, Path, int, int]:
    """Stream encoded `uint16` tokens into `train.bin` and `val.bin` with ~10% math interleaved."""
    out_dir.mkdir(parents=True, exist_ok=True)
    train_path = out_dir / "train.bin"
    val_path = out_dir / "val.bin"
    math_rng = random.Random(777)

    total_written = 0
    val_written = 0
    train_written = 0
    cache: dict[bytes, list[int]] = {}
    batch_docs: list[str] = []
    t0 = time.perf_counter()

    pool = None
    if use_multiprocessing:
        n_workers = max(1, min((mp.cpu_count() or 2) - 1, 8))
        pool = mp.Pool(processes=n_workers, initializer=_init_encode_worker, initargs=(merges,))

    try:
        with train_path.open("wb") as f_train, val_path.open("wb") as f_val:

            def _flush(docs: list[str]) -> bool:
                nonlocal total_written, val_written, train_written
                if not docs:
                    return total_written >= target_tokens

                # Interleave ~10% procedural step-by-step math docs into the stream.
                mixed_docs: list[str] = []
                for doc in docs:
                    mixed_docs.append(doc)
                    if math_rng.random() < math_ratio:
                        mixed_docs.append(str(make_procedural_math_problem(math_rng)["pretrain_doc"]))

                if pool is not None:
                    encoded_lists = pool.map(_encode_doc_worker, mixed_docs, chunksize=16)
                    ids = [tid for sub in encoded_lists for tid in sub]
                else:
                    ids = encode_texts_cached(mixed_docs, merges, cache)

                if not ids:
                    return False

                remaining = target_tokens - total_written
                if len(ids) > remaining:
                    ids = ids[:remaining]

                arr = np.asarray(ids, dtype=np.uint16)
                # Fill `val.bin` first so held-out validation shard is always exact size.
                if val_written < val_tokens:
                    need_val = val_tokens - val_written
                    if len(arr) <= need_val:
                        arr.tofile(f_val)
                        val_written += len(arr)
                    else:
                        arr[:need_val].tofile(f_val)
                        val_written += need_val
                        arr[need_val:].tofile(f_train)
                        train_written += len(arr) - need_val
                else:
                    arr.tofile(f_train)
                    train_written += len(arr)

                total_written += len(arr)
                if total_written % 25_000_000 < len(arr) and total_written >= 25_000_000:
                    elapsed = time.perf_counter() - t0
                    tps = total_written / max(1e-6, elapsed)
                    print(
                        f"[SHARD] {total_written:,}/{target_tokens:,} tokens "
                        f"({tps:,.0f} tok/s, elapsed={elapsed:.1f}s)"
                    )
                return total_written >= target_tokens

            for doc in doc_iter:
                if not doc:
                    continue
                batch_docs.append(doc + "\n")
                if len(batch_docs) >= 256:
                    if _flush(batch_docs):
                        batch_docs.clear()
                        break
                    batch_docs.clear()

            if batch_docs and total_written < target_tokens:
                _flush(batch_docs)
    finally:
        if pool is not None:
            pool.close()
            pool.join()

    return train_path, val_path, train_written, val_written


def build_sft_grpo_jsonl_mock(out_dir: Path) -> None:
    """Build tiny disjoint offline SFT, GRPO, and eval JSONL datasets for `--mock-local`."""
    rng = random.Random(123)
    eval_records: list[dict[str, object]] = []
    eval_keys: set[tuple[int, str, int]] = set()
    while len(eval_records) < 12:
        rec = make_procedural_math_problem(rng)
        key = (int(rec["a"]), str(rec["op"]), int(rec["b"]))
        if key in eval_keys:
            continue
        eval_keys.add(key)
        eval_records.append({k: v for k, v in rec.items() if k != "pretrain_doc"})

    def _sample_disjoint(count: int) -> list[dict[str, object]]:
        items: list[dict[str, object]] = []
        while len(items) < count:
            rec = make_procedural_math_problem(rng)
            key = (int(rec["a"]), str(rec["op"]), int(rec["b"]))
            if key in eval_keys:
                continue
            items.append({k: v for k, v in rec.items() if k != "pretrain_doc"})
        return items

    sft_train = _sample_disjoint(48)
    sft_val = _sample_disjoint(12)
    grpo_prompts = [
        {k: v for k, v in rec.items() if k != "response"}
        for rec in _sample_disjoint(24)
    ]
    eval_benchmark = [
        {k: v for k, v in rec.items() if k != "response"}
        for rec in eval_records
    ]

    write_jsonl(out_dir / "sft_train.jsonl", sft_train)
    write_jsonl(out_dir / "sft_val.jsonl", sft_val)
    write_jsonl(out_dir / "grpo_prompts.jsonl", grpo_prompts)
    write_jsonl(out_dir / "eval_benchmark.jsonl", eval_benchmark)
    print(
        f"[JSONL] Wrote mock datasets: sft_train={len(sft_train)}, sft_val={len(sft_val)}, "
        f"grpo_prompts={len(grpo_prompts)}, eval_benchmark={len(eval_benchmark)}"
    )


def build_sft_grpo_jsonl_cloud(out_dir: Path) -> None:
    """Download GSM8K parquets and merge with procedural multi-digit `+`/`-`/`*` traces."""
    from huggingface_hub import hf_hub_download
    import pyarrow.parquet as pq

    print("[GSM8K] Downloading openai/gsm8k train and test parquet shards...")
    gsm_train_path = hf_hub_download(
        repo_id="openai/gsm8k",
        filename="main/train-00000-of-00001.parquet",
        repo_type="dataset",
    )
    gsm_test_path = hf_hub_download(
        repo_id="openai/gsm8k",
        filename="main/test-00000-of-00001.parquet",
        repo_type="dataset",
    )

    gsm_train: list[dict[str, object]] = []
    for batch in pq.ParquetFile(gsm_train_path).iter_batches(batch_size=512):
        qs = batch.column("question").to_pylist()
        ans = batch.column("answer").to_pylist()
        for q, a in zip(qs, ans):
            parsed = parse_gsm8k_row(q, a)
            if parsed is not None:
                gsm_train.append(parsed)

    gsm_test: list[dict[str, object]] = []
    for batch in pq.ParquetFile(gsm_test_path).iter_batches(batch_size=512):
        qs = batch.column("question").to_pylist()
        ans = batch.column("answer").to_pylist()
        for q, a in zip(qs, ans):
            parsed = parse_gsm8k_row(q, a)
            if parsed is not None:
                gsm_test.append(parsed)

    rng = random.Random(42)
    # Build held-out procedural eval set first so procedural train never leaks into eval.
    eval_proc: list[dict[str, object]] = []
    eval_proc_keys: set[tuple[int, str, int]] = set()
    while len(eval_proc) < 100:
        rec = make_procedural_math_problem(rng)
        key = (int(rec["a"]), str(rec["op"]), int(rec["b"]))
        if key in eval_proc_keys:
            continue
        eval_proc_keys.add(key)
        eval_proc.append({k: v for k, v in rec.items() if k not in ("pretrain_doc", "response")})

    def _sample_proc(n: int) -> list[dict[str, object]]:
        items: list[dict[str, object]] = []
        while len(items) < n:
            rec = make_procedural_math_problem(rng)
            key = (int(rec["a"]), str(rec["op"]), int(rec["b"]))
            if key in eval_proc_keys:
                continue
            items.append({k: v for k, v in rec.items() if k != "pretrain_doc"})
        return items

    proc_train = _sample_proc(12_000)
    proc_val = _sample_proc(500)
    sft_train = gsm_train + proc_train
    rng.shuffle(sft_train)

    gsm_val_slice = gsm_test[:200]
    sft_val = gsm_val_slice + proc_val

    # GRPO prompt pool draws from GSM8K train + fresh disjoint procedural math.
    grpo_prompts = [
        {k: v for k, v in r.items() if k != "response"}
        for r in (gsm_train + _sample_proc(4_000))
    ]
    rng.shuffle(grpo_prompts)

    # Final held-out benchmark: 100 unseen GSM8K test + 100 unseen procedural math problems.
    eval_gsm_holdout = [
        {k: v for k, v in r.items() if k != "response"}
        for r in gsm_test[200:300]
    ]
    eval_benchmark = eval_gsm_holdout + eval_proc

    write_jsonl(out_dir / "sft_train.jsonl", sft_train)
    write_jsonl(out_dir / "sft_val.jsonl", sft_val)
    write_jsonl(out_dir / "grpo_prompts.jsonl", grpo_prompts)
    write_jsonl(out_dir / "eval_benchmark.jsonl", eval_benchmark)
    print(
        f"[JSONL] Wrote cloud datasets: sft_train={len(sft_train):,} "
        f"(gsm8k={len(gsm_train):,} + proc={len(proc_train):,}), "
        f"sft_val={len(sft_val):,}, grpo_prompts={len(grpo_prompts):,}, "
        f"eval_benchmark={len(eval_benchmark):,}"
    )


def _iter_fineweb_docs(parquet_paths: list[str]):
    """Stream text documents row-group by row-group from FineWeb-Edu parquet shards."""
    import pyarrow.parquet as pq

    for pq_path in parquet_paths:
        pf = pq.ParquetFile(pq_path)
        for batch in pf.iter_batches(batch_size=512, columns=["text"]):
            for text in batch.column("text").to_pylist():
                if isinstance(text, str) and text.strip():
                    yield text


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="ReasonLM Cloud Data Prep (32K Word-Cached BPE + Parquet Streaming + GSM8K)"
    )
    parser.add_argument("--out-dir", type=str, default="data/cloud_125m")
    parser.add_argument("--target-tokens", type=int, default=500_000_000)
    parser.add_argument("--val-tokens", type=int, default=2_000_000)
    parser.add_argument("--vocab-size", type=int, default=None)
    parser.add_argument("--bpe-sample-mb", type=int, default=30)
    parser.add_argument("--mock-local", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = Path(__file__).resolve().parent / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.mock_local:
        vocab_size = args.vocab_size if args.vocab_size is not None else 320
        target_tokens = 25_000 if args.target_tokens == 500_000_000 else args.target_tokens
        val_tokens = 2_000 if args.val_tokens == 2_000_000 else args.val_tokens

        print("=== 08_cloud_data_prep.py (--mock-local offline dry run) ===")
        mock_docs = build_synthetic_mock_corpus(n_docs=200, seed=42)
        merges, vocab = train_fast_word_bpe(mock_docs, vocab_size=vocab_size, verbose=True)
        base_tok_path, sft_tok_path = save_tokenizers(out_dir, merges, vocab)
        print(f"[SAVE] {base_tok_path} & {sft_tok_path}")

        # Cycle the 200 mock documents until reaching `target_tokens`.
        def _cycled_mock_iter():
            idx = 0
            while True:
                yield mock_docs[idx % len(mock_docs)]
                idx += 1

        train_bin, val_bin, n_train, n_val = stream_pretrain_shards(
            _cycled_mock_iter(),
            merges=merges,
            out_dir=out_dir,
            target_tokens=target_tokens,
            val_tokens=val_tokens,
            math_ratio=0.10,
            use_multiprocessing=False,
        )
        print(
            f"[SHARD] Wrote {train_bin.name} ({n_train:,} tokens, {train_bin.stat().st_size / 1024:.1f} KB) "
            f"and {val_bin.name} ({n_val:,} tokens, {val_bin.stat().st_size / 1024:.1f} KB)"
        )
        build_sft_grpo_jsonl_mock(out_dir)
        print("=== Mock Local Data Prep COMPLETE ===")
        return

    # Cloud execution path: HuggingFaceFW/fineweb-edu + openai/gsm8k.
    from huggingface_hub import hf_hub_download

    vocab_size = args.vocab_size if args.vocab_size is not None else 32768
    target_tokens = args.target_tokens
    val_tokens = args.val_tokens

    print(f"=== 08_cloud_data_prep.py (cloud mode, target_tokens={target_tokens:,}) ===")
    shard_names = ["sample/10BT/000_00000.parquet"]
    if target_tokens > 550_000_000:
        shard_names.append("sample/10BT/001_00000.parquet")

    parquet_paths: list[str] = []
    for fname in shard_names:
        print(f"[HF] Downloading HuggingFaceFW/fineweb-edu :: {fname} ...")
        parquet_paths.append(
            hf_hub_download(
                repo_id="HuggingFaceFW/fineweb-edu",
                filename=fname,
                repo_type="dataset",
            )
        )

    # Sample ~30 MB of text (+ math lines) to train the 32,768-token BPE tokenizer fast.
    sample_limit = args.bpe_sample_mb * 1024 * 1024
    sample_texts: list[str] = []
    bytes_collected = 0
    rng_sample = random.Random(42)
    for doc in _iter_fineweb_docs(parquet_paths):
        sample_texts.append(doc)
        bytes_collected += len(doc.encode("utf-8"))
        if len(sample_texts) % 10 == 0:
            sample_texts.append(str(make_procedural_math_problem(rng_sample)["pretrain_doc"]))
        if bytes_collected >= sample_limit:
            break
    print(f"[BPE] Collected {bytes_collected / (1024 * 1024):.1f} MB ({len(sample_texts):,} docs) for BPE training.")

    merges, vocab = train_fast_word_bpe(sample_texts, vocab_size=vocab_size, verbose=True)
    del sample_texts
    base_tok_path, sft_tok_path = save_tokenizers(out_dir, merges, vocab)
    print(f"[SAVE] {base_tok_path} & {sft_tok_path}")

    train_bin, val_bin, n_train, n_val = stream_pretrain_shards(
        _iter_fineweb_docs(parquet_paths),
        merges=merges,
        out_dir=out_dir,
        target_tokens=target_tokens,
        val_tokens=val_tokens,
        math_ratio=0.10,
        use_multiprocessing=True,
    )
    print(
        f"[SHARD] Wrote {train_bin.name} ({n_train:,} tokens, {train_bin.stat().st_size / (1024**2):.1f} MB) "
        f"and {val_bin.name} ({n_val:,} tokens, {val_bin.stat().st_size / (1024**2):.1f} MB)"
    )

    build_sft_grpo_jsonl_cloud(out_dir)
    print("=== Cloud Data Prep COMPLETE ===")


if __name__ == "__main__":
    main()
