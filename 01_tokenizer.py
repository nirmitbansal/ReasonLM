"""
01_tokenizer.py - From-Scratch Byte-Pair Encoding (BPE) Tokenizer

Part of ReasonLM (Project 3): a Reasoning LLM built from absolute scratch.

Why byte-level BPE?
- Neural networks operate on integer token IDs, not raw characters.
- Starting from raw UTF-8 bytes gives a complete base vocabulary of 256 tokens
  (IDs 0..255), so ANY Unicode string can be represented with zero <unk> tokens.
- BPE iteratively compresses frequent adjacent token pairs into new single
  token IDs (256, 257, ..., vocab_size - 1), shortening sequences while keeping
  encoding and decoding completely lossless.
"""

import json
from pathlib import Path


def get_pair_counts(ids: list[int]) -> dict[tuple[int, int], int]:
    """Count occurrences of every adjacent (left_id, right_id) pair in `ids`.

    Example:
        ids = [10, 20, 10, 20, 30]
        -> {(10, 20): 2, (20, 10): 1, (20, 30): 1}
    """
    counts: dict[tuple[int, int], int] = {}
    # Iterate up to len(ids) - 1 so ids[i + 1] stays in bounds.
    for i in range(len(ids) - 1):
        pair = (ids[i], ids[i + 1])
        counts[pair] = counts.get(pair, 0) + 1
    return counts


def merge_pair(ids: list[int], target_pair: tuple[int, int], new_id: int) -> list[int]:
    """Replace all non-overlapping occurrences of `target_pair` with `new_id`.

    Scanning strictly left-to-right and advancing by 2 on a match prevents
    overlapping replacements (e.g., [65, 65, 65] with (65, 65) -> [256, 65]).
    """
    merged: list[int] = []
    i = 0
    n = len(ids)

    while i < n:
        # Check that a neighbor exists and matches target_pair.
        if i < n - 1 and ids[i] == target_pair[0] and ids[i + 1] == target_pair[1]:
            merged.append(new_id)
            i += 2  # Skip both consumed tokens to avoid overlap.
        else:
            merged.append(ids[i])
            i += 1

    return merged


class BPETokenizer:
    """Minimal, pure-Python Byte-Pair Encoding tokenizer over raw UTF-8 bytes."""

    BASE_VOCAB_SIZE = 256

    def __init__(self) -> None:
        # Maps each learned merge rule (left_id, right_id) -> new_id.
        # Ordered by training step from lowest new_id (256) to highest.
        self.merges: dict[tuple[int, int], int] = {}

        # Maps every token ID -> its exact sequence of raw UTF-8 bytes.
        # IDs 0..255 represent the 256 possible single byte values.
        self.vocab: dict[int, bytes] = self._build_base_vocab()

    def _build_base_vocab(self) -> dict[int, bytes]:
        """Create the initial 256 single-byte vocabulary entries (0..255)."""
        return {token_id: bytes([token_id]) for token_id in range(self.BASE_VOCAB_SIZE)}

    def _rebuild_vocab(self) -> None:
        """Reconstruct `self.vocab` deterministically from base bytes and `self.merges`."""
        vocab = self._build_base_vocab()
        # Apply merges in ascending new_id order so every dependency already exists.
        for (left_id, right_id), new_id in sorted(
            self.merges.items(), key=lambda item: item[1]
        ):
            vocab[new_id] = vocab[left_id] + vocab[right_id]
        self.vocab = vocab

    def _format_token(self, token_id: int) -> str:
        """Format a token's raw bytes as a readable string for logging/debugging."""
        raw_bytes = self.vocab[token_id]
        return repr(raw_bytes.decode("utf-8", errors="replace"))

    def train(self, text: str, vocab_size: int, verbose: bool = True) -> None:
        """Learn BPE merge rules from `text` until reaching `vocab_size` tokens.

        Args:
            text: Training corpus string.
            vocab_size: Target total vocabulary size (must be >= 256).
            verbose: If True, print each learned merge step as it happens.
        """
        if vocab_size < self.BASE_VOCAB_SIZE:
            raise ValueError(
                f"vocab_size must be at least {self.BASE_VOCAB_SIZE}, got {vocab_size}"
            )

        # Reset any previously learned rules so train() always starts cleanly.
        self.merges = {}
        self.vocab = self._build_base_vocab()

        # Start with raw UTF-8 byte values (each element is an int in 0..255).
        ids: list[int] = list(text.encode("utf-8"))
        num_merges = vocab_size - self.BASE_VOCAB_SIZE

        if verbose:
            print(
                f"Training BPE tokenizer: base_vocab={self.BASE_VOCAB_SIZE}, "
                f"target_vocab={vocab_size} ({num_merges} merges)"
            )
            print(f"Initial corpus size: {len(ids)} UTF-8 bytes\n")

        for step in range(num_merges):
            counts = get_pair_counts(ids)
            if not counts:
                # Corpus has been compressed to 0 or 1 tokens; no pairs remain.
                if verbose:
                    print(f"Stopping early at step {step + 1}: no adjacent pairs left.")
                break

            # Select the most frequent adjacent pair.
            # On ties, Python's max() deterministically picks the first-seen pair.
            best_pair = max(counts, key=counts.get)  # type: ignore[arg-type]
            pair_count = counts[best_pair]
            new_id = self.BASE_VOCAB_SIZE + step

            # Replace all non-overlapping occurrences of best_pair with new_id.
            ids = merge_pair(ids, best_pair, new_id)

            # Record the merge rule and materialize the new token's byte sequence.
            self.merges[best_pair] = new_id
            self.vocab[new_id] = self.vocab[best_pair[0]] + self.vocab[best_pair[1]]

            if verbose:
                left_str = self._format_token(best_pair[0])
                right_str = self._format_token(best_pair[1])
                merged_str = self._format_token(new_id)
                print(
                    f"Merge {step + 1:2d}/{num_merges}: "
                    f"{best_pair} -> {new_id} | "
                    f"{left_str} + {right_str} -> {merged_str} "
                    f"(count={pair_count}, seq_len={len(ids)})"
                )

    def encode(self, text: str) -> list[int]:
        """Encode a string into BPE token IDs using learned merge priority order.

        Merges are applied strictly from the lowest `new_id` (earliest learned
        and highest priority during training) to the highest `new_id`. Because
        later merges can depend on earlier ones—but earlier merges can never
        depend on later ones—this reproduces the exact training merge hierarchy.
        """
        ids: list[int] = list(text.encode("utf-8"))

        # Sort by new_id ascending (priority order: 256, 257, 258, ...).
        for pair, new_id in sorted(self.merges.items(), key=lambda item: item[1]):
            if len(ids) < 2:
                break
            ids = merge_pair(ids, pair, new_id)

        return ids

    def decode(self, ids: list[int]) -> str:
        """Decode a sequence of BPE token IDs back into a UTF-8 string.

        Concatenating raw byte chunks BEFORE decoding UTF-8 is essential:
        a multi-byte UTF-8 character may be split across multiple tokens.
        """
        byte_chunks: list[bytes] = []
        for token_id in ids:
            if token_id not in self.vocab:
                raise ValueError(f"Unknown token ID: {token_id}")
            byte_chunks.append(self.vocab[token_id])

        raw_bytes = b"".join(byte_chunks)
        # errors="replace" prevents crashes on invalid byte sequences that an
        # untrained/early LLM might generate, while keeping valid UTF-8 lossless.
        return raw_bytes.decode("utf-8", errors="replace")

    def save(self, path: str | Path = "tokenizer.json") -> None:
        """Save the learned merge table to a human-readable JSON file."""
        output_path = Path(path)
        ordered_merges = sorted(self.merges.items(), key=lambda item: item[1])

        payload = {
            "base_vocab_size": self.BASE_VOCAB_SIZE,
            "vocab_size": len(self.vocab),
            "merges": [
                {
                    "pair": [left_id, right_id],
                    "new_id": new_id,
                    "token": self.vocab[new_id].decode("utf-8", errors="replace"),
                }
                for (left_id, right_id), new_id in ordered_merges
            ],
        }

        output_path.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    def load(self, path: str | Path = "tokenizer.json") -> None:
        """Load a previously saved merge table from JSON and rebuild `self.vocab`."""
        input_path = Path(path)
        payload = json.loads(input_path.read_text(encoding="utf-8"))

        if payload.get("base_vocab_size", self.BASE_VOCAB_SIZE) != self.BASE_VOCAB_SIZE:
            raise ValueError(
                f"Expected base_vocab_size={self.BASE_VOCAB_SIZE}, "
                f"got {payload.get('base_vocab_size')}"
            )

        merges_list = payload.get("merges", [])
        # Re-sort by new_id to guarantee priority order even if edited externally.
        merges_list = sorted(merges_list, key=lambda entry: entry["new_id"])

        self.merges = {
            (int(entry["pair"][0]), int(entry["pair"][1])): int(entry["new_id"])
            for entry in merges_list
        }
        self._rebuild_vocab()


if __name__ == "__main__":
    # Small multi-line sample of structured reasoning traces for addition.
    sample_text = (
        "12+34=<think>10+30=40,2+4=6,40+6=46</think><answer>46</answer>\n"
        "25+13=<think>20+10=30,5+3=8,30+8=38</think><answer>38</answer>\n"
        "41+27=<think>40+20=60,1+7=8,60+8=68</think><answer>68</answer>\n"
        "53+16=<think>50+10=60,3+6=9,60+9=69</think><answer>69</answer>\n"
        "32+45=<think>30+40=70,2+5=7,70+7=77</think><answer>77</answer>\n"
        "14+23=<think>10+20=30,4+3=7,30+7=37</think><answer>37</answer>"
    )

    vocab_size = 276  # 256 base bytes + 20 learned merges
    save_path = Path("tokenizer.json")

    # 1. Train the tokenizer from scratch.
    tokenizer = BPETokenizer()
    tokenizer.train(sample_text, vocab_size=vocab_size, verbose=True)

    # 2. Save the merge table and reload it into a fresh instance to verify persistence.
    tokenizer.save(save_path)
    reloaded = BPETokenizer()
    reloaded.load(save_path)

    # 3. Encode and decode the original sample using the reloaded tokenizer.
    original_bytes = sample_text.encode("utf-8")
    encoded_ids = reloaded.encode(sample_text)
    decoded_text = reloaded.decode(encoded_ids)

    compression_ratio = len(original_bytes) / len(encoded_ids)
    is_lossless = decoded_text == sample_text

    # 4. Print verification summary.
    print("\n--- Verification Summary ---")
    print(f"Original UTF-8 byte length : {len(original_bytes)}")
    print(f"Compressed BPE token count : {len(encoded_ids)}")
    print(f"Compression ratio          : {compression_ratio:.2f}x")
    print(f"Compressed BPE token IDs   : {encoded_ids}")
    print(f"Lossless roundtrip check   : {is_lossless} (decoded == original)")
    print(f"Saved merge table          : {save_path.resolve()} (exists={save_path.exists()})")
