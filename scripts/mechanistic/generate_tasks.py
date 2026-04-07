"""Generate synthetic mechanistic probe datasets as .npy memmap files.

Tasks:
  1. copy           – Copy a prefix after a separator token.
  2. induction      – "A B … A → B" induction-head pattern.
  3. associative    – Key-value lookup: given pairs then a query key, predict value.
  4. selective_copy – Copy only tokens preceded by a marker.
  5. needle         – Retrieve a single "needle" token placed at a controlled distance.
  6. counting       – Count occurrences of a query token in a sequence.
  7. parity         – Compute parity (even/odd count) of a query token.
  8. state_tracking – Simulate a finite automaton and predict the final state.

Each task produces train + eval .npy files compatible with MemMapSequenceDataset.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------------------
# Token conventions (vocab_size = 64)
# ---------------------------------------------------------------------------
PAD = 0
BOS = 1
SEP = 2
QUERY = 3
MARKER = 4
CONTENT_LO = 5
CONTENT_HI = 63  # inclusive
VOCAB_SIZE = 64
NUM_CONTENT = CONTENT_HI - CONTENT_LO + 1


def _rand_content(rng: np.random.Generator, shape) -> np.ndarray:
    return rng.integers(CONTENT_LO, CONTENT_HI + 1, size=shape, dtype=np.uint16)


# ---------------------------------------------------------------------------
# Task generators – each returns (num_records, record_length) uint16 array
# where record_length = seq_len + 1 (input + 1 shifted label).
# Positions where the label is "don't care" are filled with PAD (0);
# the trainer's ignore_index=-100 doesn't apply here because we set
# ignore_index=0 in the configs so PAD labels are ignored in loss.
# ---------------------------------------------------------------------------


def generate_copy(rng: np.random.Generator, num: int, seq_len: int) -> tuple[np.ndarray, np.ndarray]:
    """[BOS] a1 a2 … ak [SEP] a1 a2 … ak [PAD…]
    k = seq_len // 3  (copy region fits comfortably)
    """
    k = seq_len // 3
    records = np.full((num, seq_len + 1), PAD, dtype=np.uint16)
    payload = _rand_content(rng, (num, k))
    records[:, 0] = BOS
    records[:, 1 : k + 1] = payload
    records[:, k + 1] = SEP
    records[:, k + 2 : 2 * k + 2] = payload
    loss_mask = np.zeros((num, seq_len), dtype=np.uint8)
    loss_mask[:, k + 1 : 2 * k + 1] = 1
    return records, loss_mask


def generate_induction(rng: np.random.Generator, num: int, seq_len: int) -> tuple[np.ndarray, np.ndarray]:
    """Random tokens with one induction trigger: place (A, B) early, then A
    again later; the token after the second A should be B.

    Layout: [BOS] <random…> A B <random…> A B [PAD…]
    The trigger pair is placed at pos ~seq_len//4 and repeated at ~3*seq_len//4.
    Everything else is random content (which also trains general LM loss).
    """
    records = np.full((num, seq_len + 1), PAD, dtype=np.uint16)
    body_len = seq_len - 1  # after BOS
    filler = _rand_content(rng, (num, body_len))
    records[:, 0] = BOS
    records[:, 1 : body_len + 1] = filler

    # Trigger positions
    pos1 = seq_len // 4
    pos2 = 3 * seq_len // 4
    A = _rand_content(rng, (num,))
    B = _rand_content(rng, (num,))
    records[:, pos1] = A
    records[:, pos1 + 1] = B
    records[:, pos2] = A
    records[:, pos2 + 1] = B
    loss_mask = np.zeros((num, seq_len), dtype=np.uint8)
    loss_mask[:, pos2] = 1
    return records, loss_mask


def generate_associative(rng: np.random.Generator, num: int, seq_len: int) -> tuple[np.ndarray, np.ndarray]:
    """Key-value associative recall.
    [BOS] k1 v1 k2 v2 … kn vn [SEP] kq vq [PAD…]
    n_pairs = seq_len // 6  (keep it manageable)
    Query key kq is one of k1…kn, and the model must predict vq.
    """
    n_pairs = max(4, seq_len // 6)
    records = np.full((num, seq_len + 1), PAD, dtype=np.uint16)
    records[:, 0] = BOS

    keys = _rand_content(rng, (num, n_pairs))
    values = _rand_content(rng, (num, n_pairs))

    for i in range(n_pairs):
        records[:, 1 + 2 * i] = keys[:, i]
        records[:, 2 + 2 * i] = values[:, i]

    sep_pos = 1 + 2 * n_pairs
    records[:, sep_pos] = SEP

    # Pick a random pair to query
    query_idx = rng.integers(0, n_pairs, size=num)
    records[:, sep_pos + 1] = keys[np.arange(num), query_idx]
    records[:, sep_pos + 2] = values[np.arange(num), query_idx]
    loss_mask = np.zeros((num, seq_len), dtype=np.uint8)
    loss_mask[:, sep_pos + 1] = 1
    return records, loss_mask


def generate_selective_copy(rng: np.random.Generator, num: int, seq_len: int) -> tuple[np.ndarray, np.ndarray]:
    """Copy only MARKER-preceded tokens.
    [BOS] x1 [M] x2 x3 [M] x4 x5 x6 [M] x7 … [SEP] x2 x4 x7 … [PAD]
    ~1/3 of tokens are marked.
    """
    # Source region length
    src_len = seq_len // 2
    n_marked = src_len // 3

    records = np.full((num, seq_len + 1), PAD, dtype=np.uint16)
    loss_mask = np.zeros((num, seq_len), dtype=np.uint8)
    records[:, 0] = BOS

    for row in range(num):
        # Generate source tokens
        src = _rand_content(rng, (src_len,))
        # Choose positions to mark (not position 0)
        mark_positions = np.sort(rng.choice(np.arange(1, src_len), size=n_marked, replace=False))

        # Write source with markers
        write_pos = 1
        marked_values = []
        for i in range(src_len):
            if i in mark_positions:
                records[row, write_pos] = MARKER
                write_pos += 1
                if write_pos >= seq_len:
                    break
            records[row, write_pos] = src[i]
            if i in mark_positions:
                marked_values.append(src[i])
            write_pos += 1
            if write_pos >= seq_len:
                break

        # Separator
        if write_pos < seq_len:
            records[row, write_pos] = SEP
            write_pos += 1

        # Write marked values as targets
        target_start = write_pos
        for val in marked_values:
            if write_pos >= seq_len + 1:
                break
            records[row, write_pos] = val
            write_pos += 1

        if target_start > 0:
            start_idx = target_start - 1
            end_idx = max(start_idx, write_pos - 1)
            loss_mask[row, start_idx:end_idx] = 1

    return records, loss_mask


def generate_needle(rng: np.random.Generator, num: int, seq_len: int) -> tuple[np.ndarray, np.ndarray]:
    """Needle-in-a-haystack retrieval.
    [BOS] <random…> NEEDLE_TOKEN <random…> [QUERY] NEEDLE_TOKEN [PAD…]
    The needle is placed at a uniformly random position in [5, seq_len//2].
    The query appears near the end. Model must predict the needle token after QUERY.
    """
    records = np.full((num, seq_len + 1), PAD, dtype=np.uint16)
    filler = _rand_content(rng, (num, seq_len))
    records[:, 0] = BOS
    records[:, 1:seq_len] = filler[:, : seq_len - 1]

    needle_tokens = _rand_content(rng, (num,))
    # Place needle at varying distances
    needle_positions = rng.integers(5, seq_len // 2, size=num)

    query_pos = seq_len - 3  # near end

    for i in range(num):
        npos = int(needle_positions[i])
        records[i, npos] = needle_tokens[i]
        records[i, query_pos] = QUERY
        records[i, query_pos + 1] = needle_tokens[i]  # answer

    loss_mask = np.zeros((num, seq_len), dtype=np.uint8)
    loss_mask[:, query_pos] = 1
    return records, loss_mask


def generate_counting(rng: np.random.Generator, num: int, seq_len: int) -> tuple[np.ndarray, np.ndarray]:
    """Count occurrences of a query token in a random sequence.
    [BOS] x1 x2 … xn [SEP] query_token count_token [PAD…]

    count is encoded as CONTENT_LO + count (capped at NUM_CONTENT-1).
    Uses a shorter body so counts stay in the content token range.
    """
    body_len = seq_len // 2
    records = np.full((num, seq_len + 1), PAD, dtype=np.uint16)
    loss_mask = np.zeros((num, seq_len), dtype=np.uint8)
    records[:, 0] = BOS

    body = _rand_content(rng, (num, body_len))
    records[:, 1 : body_len + 1] = body

    sep_pos = body_len + 1
    records[:, sep_pos] = SEP

    # Pick a random content token to query
    query_tokens = _rand_content(rng, (num,))
    records[:, sep_pos + 1] = query_tokens

    # Count occurrences and encode as content token
    for i in range(num):
        count = int(np.sum(body[i] == query_tokens[i]))
        records[i, sep_pos + 2] = CONTENT_LO + min(count, NUM_CONTENT - 1)

    # Loss on the count position
    loss_mask[:, sep_pos + 1] = 1
    return records, loss_mask


def generate_parity(rng: np.random.Generator, num: int, seq_len: int) -> tuple[np.ndarray, np.ndarray]:
    """Parity of a query token's occurrences in a sequence.
    [BOS] x1 x2 … xn [SEP] query_token parity_token [PAD…]

    parity_token = CONTENT_LO (even) or CONTENT_LO+1 (odd).
    """
    body_len = seq_len // 2
    records = np.full((num, seq_len + 1), PAD, dtype=np.uint16)
    loss_mask = np.zeros((num, seq_len), dtype=np.uint8)
    records[:, 0] = BOS

    body = _rand_content(rng, (num, body_len))
    records[:, 1 : body_len + 1] = body

    sep_pos = body_len + 1
    records[:, sep_pos] = SEP

    query_tokens = _rand_content(rng, (num,))
    records[:, sep_pos + 1] = query_tokens

    for i in range(num):
        count = int(np.sum(body[i] == query_tokens[i]))
        records[i, sep_pos + 2] = CONTENT_LO + (count % 2)

    loss_mask[:, sep_pos + 1] = 1
    return records, loss_mask


def generate_state_tracking(rng: np.random.Generator, num: int, seq_len: int) -> tuple[np.ndarray, np.ndarray]:
    """Simulate a fixed finite automaton over a sequence of inputs.
    [BOS] input1 input2 … inputN [QUERY] final_state [PAD…]

    Uses a 4-state automaton with 4 input symbols (CONTENT_LO..CONTENT_LO+3).
    Transition table is fixed (deterministic, randomly generated once).
    The model must track state transitions and predict the final state.
    """
    n_states = 4
    n_inputs = 4
    input_lo = CONTENT_LO
    input_hi = CONTENT_LO + n_inputs  # exclusive
    state_tokens = [CONTENT_LO + n_inputs + s for s in range(n_states)]

    # Fixed transition table: transitions[state][input] -> next_state
    # Use a seeded rng so the table is the same across train/eval
    table_rng = np.random.default_rng(12345)
    transitions = table_rng.integers(0, n_states, size=(n_states, n_inputs))

    body_len = seq_len - 4  # leave room for BOS, QUERY, answer, padding
    records = np.full((num, seq_len + 1), PAD, dtype=np.uint16)
    loss_mask = np.zeros((num, seq_len), dtype=np.uint8)
    records[:, 0] = BOS

    # Generate random input sequences (using only 4 input symbols)
    inputs = rng.integers(input_lo, input_hi, size=(num, body_len), dtype=np.uint16)
    records[:, 1 : body_len + 1] = inputs

    query_pos = body_len + 1
    records[:, query_pos] = QUERY

    # Simulate automaton for each sample
    for i in range(num):
        state = 0  # start state
        for t in range(body_len):
            inp = int(inputs[i, t]) - input_lo
            state = int(transitions[state, inp])
        records[i, query_pos + 1] = state_tokens[state]

    loss_mask[:, query_pos] = 1
    return records, loss_mask


# ---------------------------------------------------------------------------
TASKS = {
    "copy": generate_copy,
    "induction": generate_induction,
    "associative": generate_associative,
    "selective_copy": generate_selective_copy,
    "needle": generate_needle,
    "counting": generate_counting,
    "parity": generate_parity,
    "state_tracking": generate_state_tracking,
}


def main():
    parser = argparse.ArgumentParser(description="Generate mechanistic probe datasets")
    parser.add_argument("--output-dir", type=str, default="/scratch/gpfs/EHAZAN/tharuntk/mechanistic-probes")
    parser.add_argument("--seq-len", type=int, default=256)
    parser.add_argument("--train-samples", type=int, default=50_000)
    parser.add_argument("--eval-samples", type=int, default=5_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--tasks", nargs="*", default=list(TASKS.keys()))
    args = parser.parse_args()

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(args.seed)

    for task_name in args.tasks:
        gen_fn = TASKS[task_name]
        task_dir = out / task_name
        task_dir.mkdir(parents=True, exist_ok=True)

        print(f"Generating {task_name}  train={args.train_samples}  eval={args.eval_samples}  seq_len={args.seq_len}")

        train_data, train_mask = gen_fn(rng, args.train_samples, args.seq_len)
        eval_data, eval_mask = gen_fn(rng, args.eval_samples, args.seq_len)

        train_path = task_dir / "train.npy"
        eval_path = task_dir / "eval.npy"

        # Save as raw memmap-compatible binary (uint16, C-contiguous)
        np.save(str(train_path), train_data)
        np.save(str(eval_path), eval_data)

        # Also save as raw memmap for MemMapSequenceDataset
        for name, data in [("train_raw.npy", train_data), ("eval_raw.npy", eval_data)]:
            p = task_dir / name
            mm = np.memmap(str(p), dtype=np.uint16, mode="w+", shape=data.shape)
            mm[:] = data
            mm.flush()
            del mm

        for name, data in [("train_loss_mask.npy", train_mask), ("eval_loss_mask.npy", eval_mask)]:
            p = task_dir / name
            mm = np.memmap(str(p), dtype=np.uint8, mode="w+", shape=data.shape)
            mm[:] = data
            mm.flush()
            del mm

        print(f"  -> {train_path} shape={train_data.shape}")
        print(f"  -> {eval_path} shape={eval_data.shape}")

    print("\nDone! Raw memmap files (*_raw.npy) are ready for MemMapSequenceDataset.")


if __name__ == "__main__":
    main()
