"""Generate parameterized variants of mechanistic probe tasks.

Sweeps parameters (prefix length, gap size, state count, etc.) across
our best differentiating task families to produce ~100-150 distinct tasks.

Each generator returns (records, loss_mask) matching the conventions in
generate_tasks.py.

Usage:
    uv run python scripts/mechanistic/generate_parameterized_tasks.py \
        --output-dir /scratch/gpfs/EHAZAN/tharuntk/mechanistic-probes-param \
        --seq-len 256
"""
from __future__ import annotations

import argparse
from functools import partial
from pathlib import Path

import numpy as np

import sys as _sys, os as _os
_sys.path.insert(0, _os.path.join(_os.path.dirname(__file__)))
from generate_tasks import (
    PAD, BOS, SEP, QUERY, MARKER,
    CONTENT_LO, CONTENT_HI, VOCAB_SIZE, NUM_CONTENT,
    _rand_content,
)


# ============================================================================
# Family 1: Copy variants
# ============================================================================


def generate_copy_k(rng: np.random.Generator, num: int, seq_len: int,
                    *, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Copy prefix of exactly K tokens.
    [BOS] a1..aK [SEP] a1..aK [PAD...]
    """
    records = np.full((num, seq_len + 1), PAD, dtype=np.uint16)
    payload = _rand_content(rng, (num, k))
    records[:, 0] = BOS
    records[:, 1: k + 1] = payload
    records[:, k + 1] = SEP
    records[:, k + 2: 2 * k + 2] = payload
    loss_mask = np.zeros((num, seq_len), dtype=np.uint8)
    loss_mask[:, k + 1: 2 * k + 1] = 1
    return records, loss_mask


def generate_reverse_copy_k(rng: np.random.Generator, num: int, seq_len: int,
                             *, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Reverse copy prefix of exactly K tokens.
    [BOS] a1..aK [SEP] aK..a1 [PAD...]
    """
    records = np.full((num, seq_len + 1), PAD, dtype=np.uint16)
    payload = _rand_content(rng, (num, k))
    records[:, 0] = BOS
    records[:, 1: k + 1] = payload
    records[:, k + 1] = SEP
    records[:, k + 2: 2 * k + 2] = payload[:, ::-1]
    loss_mask = np.zeros((num, seq_len), dtype=np.uint8)
    loss_mask[:, k + 1: 2 * k + 1] = 1
    return records, loss_mask


def generate_copy_every_n(rng: np.random.Generator, num: int, seq_len: int,
                           *, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Copy every Nth token from a body sequence.
    [BOS] x1 x2 ... xL [SEP] x_n x_2n x_3n ... [PAD...]
    """
    body_len = seq_len // 2
    records = np.full((num, seq_len + 1), PAD, dtype=np.uint16)
    loss_mask = np.zeros((num, seq_len), dtype=np.uint8)
    records[:, 0] = BOS

    body = _rand_content(rng, (num, body_len))
    records[:, 1: body_len + 1] = body

    sep_pos = body_len + 1
    records[:, sep_pos] = SEP

    # Extract every Nth token (0-indexed: positions n-1, 2n-1, ...)
    selected_indices = np.arange(n - 1, body_len, n)
    out_len = len(selected_indices)
    for j, idx in enumerate(selected_indices):
        if sep_pos + 1 + j >= seq_len + 1:
            break
        records[:, sep_pos + 1 + j] = body[:, idx]

    out_len = min(out_len, seq_len - sep_pos - 1)
    loss_mask[:, sep_pos: sep_pos + out_len] = 1
    return records, loss_mask


def generate_copy_offset(rng: np.random.Generator, num: int, seq_len: int,
                          *, d: int) -> tuple[np.ndarray, np.ndarray]:
    """Copy prefix shifted by D positions (each output token = input token D positions later).
    [BOS] a1 a2 ... aK [SEP] a(1+D) a(2+D) ... a(K) [PAD...]
    K = seq_len // 3. Output length = K - D.
    """
    k = seq_len // 3
    out_len = max(1, k - d)
    records = np.full((num, seq_len + 1), PAD, dtype=np.uint16)
    payload = _rand_content(rng, (num, k))
    records[:, 0] = BOS
    records[:, 1: k + 1] = payload
    records[:, k + 1] = SEP
    records[:, k + 2: k + 2 + out_len] = payload[:, d: d + out_len]
    loss_mask = np.zeros((num, seq_len), dtype=np.uint8)
    loss_mask[:, k + 1: k + 1 + out_len] = 1
    return records, loss_mask


# ============================================================================
# Family 2: Induction variants
# ============================================================================


def generate_induction_gap(rng: np.random.Generator, num: int, seq_len: int,
                            *, gap: int) -> tuple[np.ndarray, np.ndarray]:
    """Standard induction with variable trigger-to-repeat gap.
    [BOS] <random> A B <random of length gap> A B [PAD...]
    """
    records = np.full((num, seq_len + 1), PAD, dtype=np.uint16)
    body_len = seq_len - 1
    filler = _rand_content(rng, (num, body_len))
    records[:, 0] = BOS
    records[:, 1: body_len + 1] = filler

    # Place first (A,B) early, second (A,B) at first_pos + gap
    pos1 = max(1, seq_len // 8)
    pos2 = pos1 + gap
    # Ensure pos2 + 1 fits
    if pos2 + 1 >= seq_len:
        pos2 = seq_len - 3
        pos1 = max(1, pos2 - gap)

    A = _rand_content(rng, (num,))
    B = _rand_content(rng, (num,))
    records[:, pos1] = A
    records[:, pos1 + 1] = B
    records[:, pos2] = A
    records[:, pos2 + 1] = B

    loss_mask = np.zeros((num, seq_len), dtype=np.uint8)
    loss_mask[:, pos2] = 1
    return records, loss_mask


def generate_multi_induction_n(rng: np.random.Generator, num: int, seq_len: int,
                                *, n: int) -> tuple[np.ndarray, np.ndarray]:
    """N-gram trigger induction: place N trigger tokens then a target, repeat trigger, predict target.
    [BOS] <random> T1 T2 ... TN C <random> T1 T2 ... TN [target=C] [PAD...]
    """
    records = np.full((num, seq_len + 1), PAD, dtype=np.uint16)
    body_len = seq_len - 1
    filler = _rand_content(rng, (num, body_len))
    records[:, 0] = BOS
    records[:, 1: body_len + 1] = filler

    pos1 = seq_len // 4
    pos2 = 3 * seq_len // 4

    # Generate N trigger tokens + 1 target
    triggers = [_rand_content(rng, (num,)) for _ in range(n)]
    target = _rand_content(rng, (num,))

    # First occurrence
    for j, t in enumerate(triggers):
        records[:, pos1 + j] = t
    records[:, pos1 + n] = target

    # Second occurrence
    for j, t in enumerate(triggers):
        records[:, pos2 + j] = t
    records[:, pos2 + n] = target

    loss_mask = np.zeros((num, seq_len), dtype=np.uint8)
    # Predict target after seeing N trigger tokens
    loss_mask[:, pos2 + n - 1] = 1
    return records, loss_mask


def generate_skip_induction_gap(rng: np.random.Generator, num: int, seq_len: int,
                                 *, gap: int) -> tuple[np.ndarray, np.ndarray]:
    """Skip-gram induction with G filler tokens between A and B.
    [BOS] <random> A X1..XG B <random> A Y1..YG [target=B] [PAD...]
    """
    records = np.full((num, seq_len + 1), PAD, dtype=np.uint16)
    body_len = seq_len - 1
    filler = _rand_content(rng, (num, body_len))
    records[:, 0] = BOS
    records[:, 1: body_len + 1] = filler

    pos1 = seq_len // 4
    pos2 = 3 * seq_len // 4

    A = _rand_content(rng, (num,))
    B = _rand_content(rng, (num,))

    # First occurrence: A, gap fillers, B
    records[:, pos1] = A
    # positions pos1+1 .. pos1+gap are random filler (already there)
    records[:, pos1 + gap + 1] = B

    # Second occurrence: A, gap fillers, B (target)
    records[:, pos2] = A
    records[:, pos2 + gap + 1] = B

    loss_mask = np.zeros((num, seq_len), dtype=np.uint8)
    loss_mask[:, pos2 + gap] = 1
    return records, loss_mask


# ============================================================================
# Family 3: State tracking variants
# ============================================================================


def generate_state_tracking_s(rng: np.random.Generator, num: int, seq_len: int,
                               *, n_states: int) -> tuple[np.ndarray, np.ndarray]:
    """Automaton with S states and 4 inputs, predict final state.
    [BOS] input1 ... inputN [QUERY] final_state [PAD...]
    """
    n_inputs = 4
    input_lo = CONTENT_LO
    input_hi = CONTENT_LO + n_inputs
    state_tokens = [CONTENT_LO + n_inputs + s for s in range(n_states)]

    table_rng = np.random.default_rng(12345 + n_states)
    transitions = table_rng.integers(0, n_states, size=(n_states, n_inputs))

    body_len = seq_len - 4
    records = np.full((num, seq_len + 1), PAD, dtype=np.uint16)
    loss_mask = np.zeros((num, seq_len), dtype=np.uint8)
    records[:, 0] = BOS

    inputs = rng.integers(input_lo, input_hi, size=(num, body_len), dtype=np.uint16)
    records[:, 1: body_len + 1] = inputs

    query_pos = body_len + 1
    records[:, query_pos] = QUERY

    for i in range(num):
        state = 0
        for t in range(body_len):
            inp = int(inputs[i, t]) - input_lo
            state = int(transitions[state, inp])
        records[i, query_pos + 1] = state_tokens[state]

    loss_mask[:, query_pos] = 1
    return records, loss_mask


def generate_state_tracking_len(rng: np.random.Generator, num: int, seq_len: int,
                                 *, body_len: int) -> tuple[np.ndarray, np.ndarray]:
    """4-state automaton with variable body length.
    [BOS] input1 ... input_L [QUERY] final_state [PAD...]
    """
    n_states = 4
    n_inputs = 4
    input_lo = CONTENT_LO
    input_hi = CONTENT_LO + n_inputs
    state_tokens = [CONTENT_LO + n_inputs + s for s in range(n_states)]

    table_rng = np.random.default_rng(12345)
    transitions = table_rng.integers(0, n_states, size=(n_states, n_inputs))

    bl = min(body_len, seq_len - 4)
    records = np.full((num, seq_len + 1), PAD, dtype=np.uint16)
    loss_mask = np.zeros((num, seq_len), dtype=np.uint8)
    records[:, 0] = BOS

    inputs = rng.integers(input_lo, input_hi, size=(num, bl), dtype=np.uint16)
    records[:, 1: bl + 1] = inputs

    query_pos = bl + 1
    records[:, query_pos] = QUERY

    for i in range(num):
        state = 0
        for t in range(bl):
            inp = int(inputs[i, t]) - input_lo
            state = int(transitions[state, inp])
        records[i, query_pos + 1] = state_tokens[state]

    loss_mask[:, query_pos] = 1
    return records, loss_mask


# ============================================================================
# Family 4: Compress/Dedup variants
# ============================================================================


def generate_compress_alpha(rng: np.random.Generator, num: int, seq_len: int,
                             *, alpha: int) -> tuple[np.ndarray, np.ndarray]:
    """Deduplicate with alphabet of size A.
    [BOS] body [SEP] deduped [PAD...]
    """
    body_len = seq_len // 3
    records = np.full((num, seq_len + 1), PAD, dtype=np.uint16)
    loss_mask = np.zeros((num, seq_len), dtype=np.uint8)
    records[:, 0] = BOS

    for i in range(num):
        alphabet = rng.choice(
            np.arange(CONTENT_LO, CONTENT_HI + 1), size=min(alpha, NUM_CONTENT), replace=False
        ).astype(np.uint16)
        body = alphabet[rng.integers(0, len(alphabet), size=body_len)]
        records[i, 1: body_len + 1] = body

        sep_pos = body_len + 1
        records[i, sep_pos] = SEP

        seen = set()
        deduped = []
        for tok in body:
            t = int(tok)
            if t not in seen:
                seen.add(t)
                deduped.append(t)

        for j, val in enumerate(deduped):
            if sep_pos + 1 + j >= seq_len + 1:
                break
            records[i, sep_pos + 1 + j] = val

        out_len = min(len(deduped), seq_len - sep_pos - 1)
        loss_mask[i, sep_pos: sep_pos + out_len] = 1

    return records, loss_mask


def generate_compress_len(rng: np.random.Generator, num: int, seq_len: int,
                           *, body_len: int) -> tuple[np.ndarray, np.ndarray]:
    """Deduplicate with variable body length, alphabet=10.
    [BOS] body [SEP] deduped [PAD...]
    """
    n_unique = 10
    bl = min(body_len, seq_len - 4)
    records = np.full((num, seq_len + 1), PAD, dtype=np.uint16)
    loss_mask = np.zeros((num, seq_len), dtype=np.uint8)
    records[:, 0] = BOS

    for i in range(num):
        alphabet = rng.choice(
            np.arange(CONTENT_LO, CONTENT_HI + 1), size=n_unique, replace=False
        ).astype(np.uint16)
        body = alphabet[rng.integers(0, n_unique, size=bl)]
        records[i, 1: bl + 1] = body

        sep_pos = bl + 1
        records[i, sep_pos] = SEP

        seen = set()
        deduped = []
        for tok in body:
            t = int(tok)
            if t not in seen:
                seen.add(t)
                deduped.append(t)

        for j, val in enumerate(deduped):
            if sep_pos + 1 + j >= seq_len + 1:
                break
            records[i, sep_pos + 1 + j] = val

        out_len = min(len(deduped), seq_len - sep_pos - 1)
        loss_mask[i, sep_pos: sep_pos + out_len] = 1

    return records, loss_mask


# ============================================================================
# Family 5: Interleave variants
# ============================================================================


def generate_interleave_k(rng: np.random.Generator, num: int, seq_len: int,
                           *, k: int) -> tuple[np.ndarray, np.ndarray]:
    """De-interleave two streams of K tokens each.
    [BOS] a1 b1 a2 b2 ... [SEP] a1 a2 ... b1 b2 ... [PAD...]
    """
    records = np.full((num, seq_len + 1), PAD, dtype=np.uint16)
    loss_mask = np.zeros((num, seq_len), dtype=np.uint8)

    seq_a = _rand_content(rng, (num, k))
    seq_b = _rand_content(rng, (num, k))

    records[:, 0] = BOS
    for j in range(k):
        records[:, 1 + 2 * j] = seq_a[:, j]
        records[:, 1 + 2 * j + 1] = seq_b[:, j]

    sep_pos = 1 + 2 * k
    records[:, sep_pos] = SEP
    records[:, sep_pos + 1: sep_pos + 1 + k] = seq_a
    records[:, sep_pos + 1 + k: sep_pos + 1 + 2 * k] = seq_b

    loss_mask[:, sep_pos: sep_pos + 2 * k] = 1
    return records, loss_mask


def generate_interleave_n(rng: np.random.Generator, num: int, seq_len: int,
                           *, n_streams: int) -> tuple[np.ndarray, np.ndarray]:
    """De-interleave N streams.
    [BOS] a1 b1 c1 a2 b2 c2 ... [SEP] a1 a2 ... b1 b2 ... c1 c2 ... [PAD...]
    k per stream chosen to fit.
    """
    # k tokens per stream, n_streams interleaved
    k = seq_len // (3 * n_streams)
    k = max(2, k)
    records = np.full((num, seq_len + 1), PAD, dtype=np.uint16)
    loss_mask = np.zeros((num, seq_len), dtype=np.uint8)

    streams = [_rand_content(rng, (num, k)) for _ in range(n_streams)]

    records[:, 0] = BOS
    # Interleave
    for j in range(k):
        for s in range(n_streams):
            pos = 1 + j * n_streams + s
            if pos < seq_len:
                records[:, pos] = streams[s][:, j]

    sep_pos = 1 + k * n_streams
    if sep_pos >= seq_len:
        sep_pos = seq_len - 1
    records[:, sep_pos] = SEP

    # Output: stream 0 then stream 1 etc.
    out_start = sep_pos + 1
    for s in range(n_streams):
        for j in range(k):
            pos = out_start + s * k + j
            if pos < seq_len + 1:
                records[:, pos] = streams[s][:, j]

    total_out = n_streams * k
    actual_out = min(total_out, seq_len - sep_pos)
    loss_mask[:, sep_pos: sep_pos + actual_out] = 1
    return records, loss_mask


# ============================================================================
# Family 6: Aggregation variants
# ============================================================================


def generate_counting_mod(rng: np.random.Generator, num: int, seq_len: int,
                           *, mod: int) -> tuple[np.ndarray, np.ndarray]:
    """Count occurrences of query token mod M.
    [BOS] x1 x2 ... xn [SEP] query_token count_mod_token [PAD...]
    """
    body_len = seq_len // 2
    records = np.full((num, seq_len + 1), PAD, dtype=np.uint16)
    loss_mask = np.zeros((num, seq_len), dtype=np.uint8)
    records[:, 0] = BOS

    body = _rand_content(rng, (num, body_len))
    records[:, 1: body_len + 1] = body

    sep_pos = body_len + 1
    records[:, sep_pos] = SEP

    query_tokens = _rand_content(rng, (num,))
    records[:, sep_pos + 1] = query_tokens

    for i in range(num):
        count = int(np.sum(body[i] == query_tokens[i]))
        records[i, sep_pos + 2] = CONTENT_LO + (count % mod)

    loss_mask[:, sep_pos + 1] = 1
    return records, loss_mask


def generate_threshold_n(rng: np.random.Generator, num: int, seq_len: int,
                          *, threshold: int) -> tuple[np.ndarray, np.ndarray]:
    """Does query token appear more than N times? Binary output.
    [BOS] x1 x2 ... xn [SEP] query_token answer_token [PAD...]
    """
    n_symbols = 8
    body_len = seq_len // 2
    records = np.full((num, seq_len + 1), PAD, dtype=np.uint16)
    loss_mask = np.zeros((num, seq_len), dtype=np.uint8)
    records[:, 0] = BOS

    symbols = np.arange(CONTENT_LO, CONTENT_LO + n_symbols, dtype=np.uint16)

    for i in range(num):
        body = symbols[rng.integers(0, n_symbols, size=body_len)]
        records[i, 1: body_len + 1] = body

        sep_pos = body_len + 1
        records[i, sep_pos] = SEP

        query_tok = symbols[int(rng.integers(0, n_symbols))]
        records[i, sep_pos + 1] = query_tok

        count = int(np.sum(body == query_tok))
        answer = CONTENT_LO + 1 if count > threshold else CONTENT_LO
        records[i, sep_pos + 2] = answer

        loss_mask[i, sep_pos + 1] = 1

    return records, loss_mask


# ============================================================================
# Build the PARAMETERIZED_TASKS dict
# ============================================================================

PARAMETERIZED_TASKS: dict[str, tuple] = {}

# Family 1: Copy variants (22 tasks)
for K in [5, 10, 15, 20, 30, 40, 60, 80, 100, 120]:
    PARAMETERIZED_TASKS[f"copy_k{K}"] = (
        partial(generate_copy_k, k=K), "copy_k"
    )
    PARAMETERIZED_TASKS[f"reverse_copy_k{K}"] = (
        partial(generate_reverse_copy_k, k=K), "reverse_copy_k"
    )

for N in [2, 3, 4, 5, 6]:
    PARAMETERIZED_TASKS[f"copy_every_n{N}"] = (
        partial(generate_copy_every_n, n=N), "copy_every_n"
    )

for D in [1, 2, 3, 5, 8, 10, 15, 20]:
    PARAMETERIZED_TASKS[f"copy_offset{D}"] = (
        partial(generate_copy_offset, d=D), "copy_offset"
    )

# Family 2: Induction variants (19 tasks)
for G in [8, 16, 32, 48, 64, 96, 128, 160, 192]:
    PARAMETERIZED_TASKS[f"induction_gap{G}"] = (
        partial(generate_induction_gap, gap=G), "induction_gap"
    )

for N in [2, 3, 4, 5]:
    PARAMETERIZED_TASKS[f"multi_induction_n{N}"] = (
        partial(generate_multi_induction_n, n=N), "multi_induction_n"
    )

for G in [1, 2, 3, 4, 5, 6]:
    PARAMETERIZED_TASKS[f"skip_induction_gap{G}"] = (
        partial(generate_skip_induction_gap, gap=G), "skip_induction_gap"
    )

# Family 3: State tracking variants (16 tasks)
for S in [2, 3, 4, 6, 8, 10, 12, 16]:
    PARAMETERIZED_TASKS[f"state_tracking_s{S}"] = (
        partial(generate_state_tracking_s, n_states=S), "state_tracking_s"
    )

for L in [16, 32, 48, 64, 96, 128, 160, 200]:
    PARAMETERIZED_TASKS[f"state_tracking_len{L}"] = (
        partial(generate_state_tracking_len, body_len=L), "state_tracking_len"
    )

# Family 4: Compress/Dedup variants (12 tasks)
for A in [3, 4, 6, 8, 12, 16, 24, 32]:
    PARAMETERIZED_TASKS[f"compress_alpha{A}"] = (
        partial(generate_compress_alpha, alpha=A), "compress_alpha"
    )

for L in [10, 20, 40, 80]:
    PARAMETERIZED_TASKS[f"compress_len{L}"] = (
        partial(generate_compress_len, body_len=L), "compress_len"
    )

# Family 5: Interleave variants (11 tasks)
for K in [5, 10, 15, 20, 30, 40, 50]:
    PARAMETERIZED_TASKS[f"interleave_k{K}"] = (
        partial(generate_interleave_k, k=K), "interleave_k"
    )

for N in [2, 3, 4, 5]:
    PARAMETERIZED_TASKS[f"interleave_n{N}"] = (
        partial(generate_interleave_n, n_streams=N), "interleave_n"
    )

# Family 6: Aggregation variants (13 tasks)
for M in [2, 3, 4, 6, 8, 12, 16]:
    PARAMETERIZED_TASKS[f"counting_mod{M}"] = (
        partial(generate_counting_mod, mod=M), "counting_mod"
    )

for N in [1, 2, 3, 4, 5, 8]:
    PARAMETERIZED_TASKS[f"threshold_n{N}"] = (
        partial(generate_threshold_n, threshold=N), "threshold_n"
    )


def main():
    parser = argparse.ArgumentParser(description="Generate parameterized mechanistic probe datasets")
    parser.add_argument("--output-dir", type=str,
                        default="/scratch/gpfs/EHAZAN/tharuntk/mechanistic-probes-param")
    parser.add_argument("--seq-len", type=int, default=256)
    parser.add_argument("--train-samples", type=int, default=50_000)
    parser.add_argument("--eval-samples", type=int, default=5_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--tasks", nargs="*", default=None,
                        help="Subset of tasks to generate (default: all)")
    args = parser.parse_args()

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(args.seed)

    task_names = args.tasks or list(PARAMETERIZED_TASKS.keys())
    print(f"Generating {len(task_names)} parameterized tasks...")

    for task_name in task_names:
        gen_fn, _acc_key = PARAMETERIZED_TASKS[task_name]
        task_dir = out / task_name
        task_dir.mkdir(parents=True, exist_ok=True)

        print(f"  {task_name}  train={args.train_samples}  eval={args.eval_samples}  seq_len={args.seq_len}")

        train_data, train_mask = gen_fn(rng, args.train_samples, args.seq_len)
        eval_data, eval_mask = gen_fn(rng, args.eval_samples, args.seq_len)

        # Save as .npy
        train_path = task_dir / "train.npy"
        eval_path = task_dir / "eval.npy"
        np.save(str(train_path), train_data)
        np.save(str(eval_path), eval_data)

        # Save as raw memmap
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

    print(f"\nDone! Generated {len(task_names)} parameterized task variants.")


if __name__ == "__main__":
    main()
