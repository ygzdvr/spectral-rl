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
# Compound tasks – require *both* retrieval and aggregation primitives.
# ---------------------------------------------------------------------------


def generate_copy_count(rng: np.random.Generator, num: int, seq_len: int) -> tuple[np.ndarray, np.ndarray]:
    """Copy a prefix, then count occurrences of a query token in that prefix.

    [BOS] a1 a2 … ak [SEP] a1 a2 … ak [SEP] query_token count_token [PAD…]

    The copy region tests verbatim recall (attention).
    The count region tests aggregation over the prefix (SSM).
    k = seq_len // 4  (leave room for copy + count suffix)
    """
    k = seq_len // 4
    records = np.full((num, seq_len + 1), PAD, dtype=np.uint16)
    loss_mask = np.zeros((num, seq_len), dtype=np.uint8)

    payload = _rand_content(rng, (num, k))
    records[:, 0] = BOS
    records[:, 1 : k + 1] = payload
    records[:, k + 1] = SEP
    records[:, k + 2 : 2 * k + 2] = payload  # copy target

    sep2_pos = 2 * k + 2
    records[:, sep2_pos] = SEP

    query_tokens = _rand_content(rng, (num,))
    records[:, sep2_pos + 1] = query_tokens

    for i in range(num):
        count = int(np.sum(payload[i] == query_tokens[i]))
        records[i, sep2_pos + 2] = CONTENT_LO + min(count, NUM_CONTENT - 1)

    # Loss on copy region AND count position
    loss_mask[:, k + 1 : 2 * k + 1] = 1   # copy targets
    loss_mask[:, sep2_pos + 1] = 1          # count target
    return records, loss_mask


def generate_state_retrieve(rng: np.random.Generator, num: int, seq_len: int) -> tuple[np.ndarray, np.ndarray]:
    """Track automaton state, then retrieve the input that first caused a target state.

    [BOS] i1 i2 … iN [SEP] target_state_token first_input_token [PAD…]

    State tracking requires a running recurrence (SSM).
    Retrieving the causal input requires positional recall (attention).
    Uses the same 4-state, 4-input automaton as state_tracking.
    """
    n_states = 4
    n_inputs = 4
    input_lo = CONTENT_LO
    input_hi = CONTENT_LO + n_inputs  # exclusive
    state_tokens = [CONTENT_LO + n_inputs + s for s in range(n_states)]

    # Fixed transition table (same seed as state_tracking)
    table_rng = np.random.default_rng(12345)
    transitions = table_rng.integers(0, n_states, size=(n_states, n_inputs))

    body_len = seq_len // 2
    records = np.full((num, seq_len + 1), PAD, dtype=np.uint16)
    loss_mask = np.zeros((num, seq_len), dtype=np.uint8)
    records[:, 0] = BOS

    inputs = rng.integers(input_lo, input_hi, size=(num, body_len), dtype=np.uint16)
    records[:, 1 : body_len + 1] = inputs

    sep_pos = body_len + 1
    records[:, sep_pos] = SEP

    for i in range(num):
        state = 0
        # Track which states were visited and which input caused the first visit
        first_visit_input = {}  # state -> input token that first caused entry
        for t in range(body_len):
            inp_idx = int(inputs[i, t]) - input_lo
            next_state = int(transitions[state, inp_idx])
            if next_state != 0 and next_state not in first_visit_input:
                first_visit_input[next_state] = int(inputs[i, t])
            state = next_state

        # Pick a target state that was actually visited (not state 0, which is initial)
        visited = [s for s in first_visit_input.keys()]
        if len(visited) == 0:
            # Rare edge case: automaton never left state 0 — use state 0 with input 0
            target_state = 0
            answer_input = int(inputs[i, 0])
        else:
            target_state = visited[rng.integers(0, len(visited))]
            answer_input = first_visit_input[target_state]

        records[i, sep_pos + 1] = state_tokens[target_state]
        records[i, sep_pos + 2] = answer_input

    # Loss on the answer position (the retrieved input)
    loss_mask[:, sep_pos + 1] = 1
    return records, loss_mask


def generate_selective_parity(rng: np.random.Generator, num: int, seq_len: int) -> tuple[np.ndarray, np.ndarray]:
    """Selective copy of marked tokens, then report how many tokens were marked (parity).

    [BOS] x1 [M] x2 x3 [M] x4 … [SEP] x2 x4 … [SEP] parity_token [PAD…]

    Selective copy requires selective attention (attention).
    Counting marked tokens and computing parity requires global aggregation (SSM).
    parity_token = CONTENT_LO (even) or CONTENT_LO+1 (odd).
    """
    src_len = seq_len // 3
    n_marked = src_len // 3

    records = np.full((num, seq_len + 1), PAD, dtype=np.uint16)
    loss_mask = np.zeros((num, seq_len), dtype=np.uint8)
    records[:, 0] = BOS

    for row in range(num):
        src = _rand_content(rng, (src_len,))
        mark_positions = np.sort(rng.choice(np.arange(1, src_len), size=n_marked, replace=False))

        write_pos = 1
        marked_values = []
        for idx in range(src_len):
            if idx in mark_positions:
                records[row, write_pos] = MARKER
                write_pos += 1
                if write_pos >= seq_len:
                    break
            records[row, write_pos] = src[idx]
            if idx in mark_positions:
                marked_values.append(src[idx])
            write_pos += 1
            if write_pos >= seq_len:
                break

        # First SEP: start of copy region
        if write_pos < seq_len:
            records[row, write_pos] = SEP
            write_pos += 1

        target_start = write_pos
        for val in marked_values:
            if write_pos >= seq_len + 1:
                break
            records[row, write_pos] = val
            write_pos += 1

        # Second SEP: parity suffix
        if write_pos < seq_len + 1:
            records[row, write_pos] = SEP
            sep2_pos = write_pos
            write_pos += 1

            # Parity of n_marked (number of marked tokens actually written)
            parity = len(marked_values) % 2
            records[row, write_pos] = CONTENT_LO + parity
            write_pos += 1

            # Loss on copy region AND parity position
            if target_start > 0:
                start_idx = target_start - 1
                end_idx = max(start_idx, sep2_pos - 1)
                loss_mask[row, start_idx:end_idx] = 1
            loss_mask[row, sep2_pos] = 1  # parity target

    return records, loss_mask


# ---------------------------------------------------------------------------
# New diagnostic tasks – designed to differentiate architectures
# ---------------------------------------------------------------------------


def generate_pattern_completion(rng: np.random.Generator, num: int, seq_len: int) -> tuple[np.ndarray, np.ndarray]:
    """Repeat a short pattern several times, then predict the next tokens.

    [BOS] A B C A B C A B C [SEP] A B C [PAD…]

    Period k is sampled from [2, 6]. The model sees ~3-5 full repetitions,
    then must continue the pattern after SEP.  Tests periodic/spectral structure
    recognition — should favor STU and recurrent models.
    """
    records = np.full((num, seq_len + 1), PAD, dtype=np.uint16)
    loss_mask = np.zeros((num, seq_len), dtype=np.uint8)
    records[:, 0] = BOS

    for i in range(num):
        k = int(rng.integers(2, 7))  # period 2-6
        pattern = _rand_content(rng, (k,))
        # Fill repetitions after BOS
        body_len = seq_len // 2
        for t in range(body_len):
            records[i, 1 + t] = pattern[t % k]
        # SEP
        sep_pos = 1 + body_len
        records[i, sep_pos] = SEP
        # Target: one full period after SEP
        target_len = min(k, seq_len - sep_pos - 1)
        for t in range(target_len):
            records[i, sep_pos + 1 + t] = pattern[t]
        # Loss on the target region
        loss_mask[i, sep_pos: sep_pos + target_len] = 1

    return records, loss_mask


def generate_mode(rng: np.random.Generator, num: int, seq_len: int) -> tuple[np.ndarray, np.ndarray]:
    """Find the most frequent token in a sequence (majority element).

    [BOS] x1 x2 … xn [SEP] mode_token [PAD…]

    Uses a small alphabet (8 tokens) so the mode is well-defined at this
    sequence length.  The mode is guaranteed unique by construction.
    Tests global aggregation — should favor SSMs/STU.
    """
    n_symbols = 8
    body_len = seq_len // 2
    records = np.full((num, seq_len + 1), PAD, dtype=np.uint16)
    loss_mask = np.zeros((num, seq_len), dtype=np.uint8)
    records[:, 0] = BOS

    for i in range(num):
        symbols = np.arange(CONTENT_LO, CONTENT_LO + n_symbols, dtype=np.uint16)
        # Generate counts that guarantee a unique mode
        counts = rng.integers(1, body_len // n_symbols + 1, size=n_symbols)
        winner = int(rng.integers(0, n_symbols))
        counts[winner] = max(counts) + rng.integers(2, 5)  # ensure unique winner
        # Build sequence from counts
        body = []
        for s_idx in range(n_symbols):
            body.extend([symbols[s_idx]] * int(counts[s_idx]))
        # Truncate or pad to body_len
        if len(body) > body_len:
            body = body[:body_len]
        while len(body) < body_len:
            body.append(symbols[winner])
        body_arr = np.array(body, dtype=np.uint16)
        rng.shuffle(body_arr)
        records[i, 1: body_len + 1] = body_arr

        sep_pos = body_len + 1
        records[i, sep_pos] = SEP
        records[i, sep_pos + 1] = symbols[winner]
        loss_mask[i, sep_pos] = 1

    return records, loss_mask


def generate_sort(rng: np.random.Generator, num: int, seq_len: int) -> tuple[np.ndarray, np.ndarray]:
    """Sort a short sequence in ascending order.

    [BOS] x1 x2 … xk [SEP] sorted_x1 sorted_x2 … sorted_xk [PAD…]

    k = seq_len // 3 to keep it tractable.  Uses a small range of values
    (CONTENT_LO to CONTENT_LO+15) so comparisons are easier.
    Tests both global structure (what values exist) and precise ordering.
    From the RASP paper: sort has a one-line RASP-L program, so attention
    models should handle it well.
    """
    k = seq_len // 3
    val_range = 16  # use tokens CONTENT_LO to CONTENT_LO+15
    records = np.full((num, seq_len + 1), PAD, dtype=np.uint16)
    loss_mask = np.zeros((num, seq_len), dtype=np.uint8)

    for i in range(num):
        vals = rng.integers(CONTENT_LO, CONTENT_LO + val_range, size=k, dtype=np.uint16)
        records[i, 0] = BOS
        records[i, 1: k + 1] = vals
        records[i, k + 1] = SEP
        sorted_vals = np.sort(vals)
        records[i, k + 2: 2 * k + 2] = sorted_vals
        # Loss on the sorted output region
        loss_mask[i, k + 1: 2 * k + 1] = 1

    return records, loss_mask


def generate_reverse_copy(rng: np.random.Generator, num: int, seq_len: int) -> tuple[np.ndarray, np.ndarray]:
    """Copy a prefix in reverse order.

    [BOS] a1 a2 … ak [SEP] ak … a2 a1 [PAD…]

    k = seq_len // 3.  Tests whether the model can reorder tokens — attention
    should handle this via position-dependent retrieval, but SSMs process
    left-to-right and can't easily reverse.
    """
    k = seq_len // 3
    records = np.full((num, seq_len + 1), PAD, dtype=np.uint16)
    loss_mask = np.zeros((num, seq_len), dtype=np.uint8)

    payload = _rand_content(rng, (num, k))
    records[:, 0] = BOS
    records[:, 1: k + 1] = payload
    records[:, k + 1] = SEP
    records[:, k + 2: 2 * k + 2] = payload[:, ::-1]
    loss_mask[:, k + 1: 2 * k + 1] = 1

    return records, loss_mask


def generate_short_associative(rng: np.random.Generator, num: int, seq_len: int) -> tuple[np.ndarray, np.ndarray]:
    """Key-value associative recall with fewer pairs (6 pairs).

    [BOS] k1 v1 k2 v2 … k6 v6 [SEP] kq vq [PAD…]

    Same as associative but with only 6 pairs instead of 42, making it
    actually solvable.  Keys are guaranteed unique.
    """
    n_pairs = 6
    records = np.full((num, seq_len + 1), PAD, dtype=np.uint16)
    loss_mask = np.zeros((num, seq_len), dtype=np.uint8)
    records[:, 0] = BOS

    for i in range(num):
        # Unique keys from content range
        keys = rng.choice(np.arange(CONTENT_LO, CONTENT_HI + 1), size=n_pairs, replace=False).astype(np.uint16)
        values = _rand_content(rng, (n_pairs,))
        for p in range(n_pairs):
            records[i, 1 + 2 * p] = keys[p]
            records[i, 2 + 2 * p] = values[p]
        sep_pos = 1 + 2 * n_pairs
        records[i, sep_pos] = SEP
        query_idx = int(rng.integers(0, n_pairs))
        records[i, sep_pos + 1] = keys[query_idx]
        records[i, sep_pos + 2] = values[query_idx]
        loss_mask[i, sep_pos + 1] = 1

    return records, loss_mask


def generate_compress(rng: np.random.Generator, num: int, seq_len: int) -> tuple[np.ndarray, np.ndarray]:
    """Deduplicate a sequence preserving order of first appearance.

    [BOS] A B A C B D A [SEP] A B C D [PAD…]

    Uses only 10 unique content tokens per sample so the output is short.
    Body length = seq_len // 3.  Tests running state (tracking what's been
    seen) — should favor SSMs/STU.
    """
    body_len = seq_len // 3
    n_unique = 10
    records = np.full((num, seq_len + 1), PAD, dtype=np.uint16)
    loss_mask = np.zeros((num, seq_len), dtype=np.uint8)
    records[:, 0] = BOS

    for i in range(num):
        # Pick 10 unique content tokens for this sample
        alphabet = rng.choice(
            np.arange(CONTENT_LO, CONTENT_HI + 1), size=n_unique, replace=False
        ).astype(np.uint16)
        # Build body by sampling from this alphabet
        body = alphabet[rng.integers(0, n_unique, size=body_len)]
        records[i, 1 : body_len + 1] = body

        sep_pos = body_len + 1
        records[i, sep_pos] = SEP

        # Deduplicated output preserving first-appearance order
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

        # Loss mask on output region after SEP
        out_len = min(len(deduped), seq_len - sep_pos - 1)
        loss_mask[i, sep_pos : sep_pos + out_len] = 1

    return records, loss_mask


def generate_interleave(rng: np.random.Generator, num: int, seq_len: int) -> tuple[np.ndarray, np.ndarray]:
    """De-interleave two interleaved sequences.

    [BOS] a1 b1 a2 b2 a3 b3 [SEP] a1 a2 a3 b1 b2 b3 [PAD…]

    k = seq_len // 5 (so 2k interleaved input, 2k output).
    Tests selective positional retrieval — should favor attention.
    """
    k = seq_len // 5
    records = np.full((num, seq_len + 1), PAD, dtype=np.uint16)
    loss_mask = np.zeros((num, seq_len), dtype=np.uint8)

    seq_a = _rand_content(rng, (num, k))
    seq_b = _rand_content(rng, (num, k))

    records[:, 0] = BOS
    # Interleave: a1 b1 a2 b2 ...
    for j in range(k):
        records[:, 1 + 2 * j] = seq_a[:, j]
        records[:, 1 + 2 * j + 1] = seq_b[:, j]

    sep_pos = 1 + 2 * k
    records[:, sep_pos] = SEP
    # Output: a1 a2 ... ak b1 b2 ... bk
    records[:, sep_pos + 1 : sep_pos + 1 + k] = seq_a
    records[:, sep_pos + 1 + k : sep_pos + 1 + 2 * k] = seq_b

    # Loss mask on the 2k output positions after SEP
    loss_mask[:, sep_pos : sep_pos + 2 * k] = 1

    return records, loss_mask


def generate_multi_induction(rng: np.random.Generator, num: int, seq_len: int) -> tuple[np.ndarray, np.ndarray]:
    """Like induction but with a 2-token trigger.

    [BOS] <random> A B C <random> A B [target=C] [PAD…]

    Trigger at pos ~seq_len//4, repeat at ~3*seq_len//4.
    Loss mask only on the prediction position.
    Tests harder pattern matching — attention should still do well but SSMs
    may struggle more than with simple induction.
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
    C = _rand_content(rng, (num,))

    # First occurrence: A B C at pos1, pos1+1, pos1+2
    records[:, pos1] = A
    records[:, pos1 + 1] = B
    records[:, pos1 + 2] = C

    # Second occurrence: A B at pos2, pos2+1, then C at pos2+2
    records[:, pos2] = A
    records[:, pos2 + 1] = B
    records[:, pos2 + 2] = C  # target

    # Loss mask only on the prediction position
    # preds[:, pos2+1] should predict records[:, pos2+2] = C
    loss_mask = np.zeros((num, seq_len), dtype=np.uint8)
    loss_mask[:, pos2 + 1] = 1

    return records, loss_mask


def generate_longest_run(rng: np.random.Generator, num: int, seq_len: int) -> tuple[np.ndarray, np.ndarray]:
    """Find the token with the longest consecutive run and report it.

    [BOS] x1 x2 ... xn [SEP] run_token [PAD…]

    Uses 8 content tokens.  Body length = seq_len // 2.  Guarantees a unique
    longest run of length 4-8 by construction.
    Tests sequential scanning — should favor SSMs/recurrent models.
    """
    n_symbols = 8
    body_len = seq_len // 2
    records = np.full((num, seq_len + 1), PAD, dtype=np.uint16)
    loss_mask = np.zeros((num, seq_len), dtype=np.uint8)
    records[:, 0] = BOS

    for i in range(num):
        symbols = np.arange(CONTENT_LO, CONTENT_LO + n_symbols, dtype=np.uint16)
        # Generate random body from the alphabet
        body = symbols[rng.integers(0, n_symbols, size=body_len)]

        # Pick a winner symbol and a run length 4-8
        winner_idx = int(rng.integers(0, n_symbols))
        winner = symbols[winner_idx]
        run_len = int(rng.integers(4, 9))  # 4-8

        # Place the winning run at a random position
        max_start = body_len - run_len
        run_start = int(rng.integers(0, max(1, max_start + 1)))

        # First, break any existing runs of length >= 3 in the body by
        # ensuring no symbol repeats more than 2 times in a row
        # (except where we'll place the winner run)
        for t in range(2, body_len):
            if body[t] == body[t - 1] == body[t - 2]:
                # Replace with a different symbol
                alt = symbols[(np.where(symbols == body[t])[0][0] + 1) % n_symbols]
                body[t] = alt

        # Now place the guaranteed longest run
        body[run_start : run_start + run_len] = winner

        # Make sure the run doesn't extend beyond its boundaries
        if run_start > 0 and body[run_start - 1] == winner:
            alt = symbols[(winner_idx + 1) % n_symbols]
            body[run_start - 1] = alt
        if run_start + run_len < body_len and body[run_start + run_len] == winner:
            alt = symbols[(winner_idx + 1) % n_symbols]
            body[run_start + run_len] = alt

        records[i, 1 : body_len + 1] = body

        sep_pos = body_len + 1
        records[i, sep_pos] = SEP
        records[i, sep_pos + 1] = winner

        loss_mask[i, sep_pos] = 1

    return records, loss_mask


def generate_noisy_copy(rng: np.random.Generator, num: int, seq_len: int) -> tuple[np.ndarray, np.ndarray]:
    """Copy a prefix, but one random token is corrupted. Model must output the original.

    [BOS] a1 a2 a3 ... ak [SEP] a1 a2 a3' ... ak [QUERY] a3 [PAD...]

    Where a3' != a3 (corrupted at a random position). k = seq_len // 4.
    Loss mask on the answer position (after QUERY).
    Tests comparison/mismatch detection across two copies — attention should excel.
    """
    k = seq_len // 4
    records = np.full((num, seq_len + 1), PAD, dtype=np.uint16)
    loss_mask = np.zeros((num, seq_len), dtype=np.uint8)

    payload = _rand_content(rng, (num, k))
    records[:, 0] = BOS
    records[:, 1 : k + 1] = payload
    records[:, k + 1] = SEP

    # Create corrupted copy
    corrupted = payload.copy()
    corrupt_pos = rng.integers(0, k, size=num)
    for i in range(num):
        orig = corrupted[i, corrupt_pos[i]]
        # Pick a different token
        replacement = int(rng.integers(CONTENT_LO, CONTENT_HI))
        if replacement >= orig:
            replacement += 1
        corrupted[i, corrupt_pos[i]] = replacement

    records[:, k + 2 : 2 * k + 2] = corrupted

    # QUERY token then the original (uncorrupted) value
    query_pos = 2 * k + 2
    records[:, query_pos] = QUERY
    for i in range(num):
        records[i, query_pos + 1] = payload[i, corrupt_pos[i]]

    # Loss mask on the answer position (pred at query_pos predicts record[query_pos+1])
    loss_mask[:, query_pos] = 1

    return records, loss_mask


def generate_threshold(rng: np.random.Generator, num: int, seq_len: int) -> tuple[np.ndarray, np.ndarray]:
    """Does a query token appear more than N times in the body? Binary output.

    [BOS] x1 x2 ... xn [SEP] query_token answer_token [PAD...]

    body_len = seq_len // 2. Uses 8 content tokens. threshold N=3.
    answer_token = CONTENT_LO if count <= 3, CONTENT_LO+1 if count > 3.
    Loss mask on the answer position.
    Easier than exact counting but still tests aggregation.
    """
    n_symbols = 8
    body_len = seq_len // 2
    threshold_n = 3
    records = np.full((num, seq_len + 1), PAD, dtype=np.uint16)
    loss_mask = np.zeros((num, seq_len), dtype=np.uint8)
    records[:, 0] = BOS

    symbols = np.arange(CONTENT_LO, CONTENT_LO + n_symbols, dtype=np.uint16)

    for i in range(num):
        body = symbols[rng.integers(0, n_symbols, size=body_len)]
        records[i, 1 : body_len + 1] = body

        sep_pos = body_len + 1
        records[i, sep_pos] = SEP

        # Pick a query token from the symbol set
        query_tok = symbols[int(rng.integers(0, n_symbols))]
        records[i, sep_pos + 1] = query_tok

        count = int(np.sum(body == query_tok))
        answer = CONTENT_LO + 1 if count > threshold_n else CONTENT_LO
        records[i, sep_pos + 2] = answer

        # Loss mask: pred at sep_pos+1 predicts records[sep_pos+2]
        loss_mask[i, sep_pos + 1] = 1

    return records, loss_mask


def generate_skip_induction(rng: np.random.Generator, num: int, seq_len: int) -> tuple[np.ndarray, np.ndarray]:
    """Like induction but with a 1-token gap.

    [BOS] <random> A X B <random> A Y [target=B] [PAD...]

    Place (A, X, B) early at pos ~seq_len//4, then (A, Y) at ~3*seq_len//4;
    predict B (the token 2 positions after the first A). X and Y are random filler.
    Loss mask only on the prediction position.
    Tests skip-gram pattern matching — harder than basic induction.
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
    X = _rand_content(rng, (num,))
    B = _rand_content(rng, (num,))
    Y = _rand_content(rng, (num,))

    # First occurrence: A X B at pos1, pos1+1, pos1+2
    records[:, pos1] = A
    records[:, pos1 + 1] = X
    records[:, pos1 + 2] = B

    # Second occurrence: A Y at pos2, pos2+1, then B at pos2+2 (target)
    records[:, pos2] = A
    records[:, pos2 + 1] = Y
    records[:, pos2 + 2] = B  # target

    # Loss mask: preds[:, pos2+1] should predict records[:, pos2+2] = B
    loss_mask = np.zeros((num, seq_len), dtype=np.uint8)
    loss_mask[:, pos2 + 1] = 1

    return records, loss_mask


# ---------------------------------------------------------------------------
# SSM-favoring tasks – require sequential / recurrent state tracking.
# ---------------------------------------------------------------------------


def generate_running_max(rng: np.random.Generator, num: int, seq_len: int) -> tuple[np.ndarray, np.ndarray]:
    """Track the running maximum of a sequence and report it.

    [BOS] x1 x2 ... xn [SEP] max_token [PAD…]

    Body length = seq_len // 2.  Uses 32 content tokens (CONTENT_LO to CONTENT_LO+31).
    The model must maintain a running max across the entire body — inherently sequential.
    """
    n_values = 32
    body_len = seq_len // 2
    records = np.full((num, seq_len + 1), PAD, dtype=np.uint16)
    loss_mask = np.zeros((num, seq_len), dtype=np.uint8)
    records[:, 0] = BOS

    # Generate random body from 32 values
    body = rng.integers(CONTENT_LO, CONTENT_LO + n_values, size=(num, body_len), dtype=np.uint16)
    records[:, 1 : body_len + 1] = body

    sep_pos = body_len + 1
    records[:, sep_pos] = SEP

    # Compute running max for each sample
    max_vals = body.max(axis=1)  # (num,)
    records[:, sep_pos + 1] = max_vals.astype(np.uint16)

    loss_mask[:, sep_pos] = 1
    return records, loss_mask


def generate_token_transition(rng: np.random.Generator, num: int, seq_len: int) -> tuple[np.ndarray, np.ndarray]:
    """Track automaton state and report the state right after a query token's first occurrence.

    [BOS] s1 s2 s3 ... sn [SEP] query_input answer_state [PAD…]

    Body length = seq_len // 2.  Uses 4 input tokens and 4 state tokens.
    Same fixed transition table as state_tracking (seed 12345).
    The query asks: "what was the automaton state right after you first saw input token X?"
    Requires BOTH sequential state tracking AND retrieval of a specific moment.
    """
    n_states = 4
    n_inputs = 4
    input_lo = CONTENT_LO
    input_hi = CONTENT_LO + n_inputs  # exclusive
    state_tokens = [CONTENT_LO + n_inputs + s for s in range(n_states)]

    # Same fixed transition table as state_tracking
    table_rng = np.random.default_rng(12345)
    transitions = table_rng.integers(0, n_states, size=(n_states, n_inputs))

    body_len = seq_len // 2
    records = np.full((num, seq_len + 1), PAD, dtype=np.uint16)
    loss_mask = np.zeros((num, seq_len), dtype=np.uint8)
    records[:, 0] = BOS

    # Generate random input sequences
    inputs = rng.integers(input_lo, input_hi, size=(num, body_len), dtype=np.uint16)
    records[:, 1 : body_len + 1] = inputs

    sep_pos = body_len + 1
    records[:, sep_pos] = SEP

    for i in range(num):
        # Simulate automaton, tracking state after each step
        state = 0
        # Track the state right AFTER first occurrence of each input token
        first_seen_state = {}  # input_token -> state after processing it
        for t in range(body_len):
            inp_tok = int(inputs[i, t])
            inp_idx = inp_tok - input_lo
            state = int(transitions[state, inp_idx])
            if inp_tok not in first_seen_state:
                first_seen_state[inp_tok] = state

        # Pick a query token that actually appears in the sequence
        unique_inputs = list(first_seen_state.keys())
        query_tok = unique_inputs[int(rng.integers(0, len(unique_inputs)))]
        answer_state = first_seen_state[query_tok]

        records[i, sep_pos + 1] = query_tok
        records[i, sep_pos + 2] = state_tokens[answer_state]

    loss_mask[:, sep_pos + 1] = 1
    return records, loss_mask


def generate_cumulative_sum(rng: np.random.Generator, num: int, seq_len: int) -> tuple[np.ndarray, np.ndarray]:
    """Compute the cumulative sum mod 8 of a sequence of small numbers.

    [BOS] x1 x2 ... xn [SEP] result [PAD…]

    Body length = seq_len // 2.  Input tokens CONTENT_LO to CONTENT_LO+3 represent values 0-3.
    result = (sum of all values) mod 8, encoded as CONTENT_LO + result.
    Requires accumulating a running sum — inherently sequential.
    """
    n_inputs = 4
    body_len = seq_len // 2
    records = np.full((num, seq_len + 1), PAD, dtype=np.uint16)
    loss_mask = np.zeros((num, seq_len), dtype=np.uint8)
    records[:, 0] = BOS

    # Generate random body from 4 values (representing 0-3)
    inputs = rng.integers(CONTENT_LO, CONTENT_LO + n_inputs, size=(num, body_len), dtype=np.uint16)
    records[:, 1 : body_len + 1] = inputs

    sep_pos = body_len + 1
    records[:, sep_pos] = SEP

    # Compute cumulative sum mod 8
    values = inputs.astype(np.int64) - CONTENT_LO  # map to 0-3
    total = values.sum(axis=1) % 8  # (num,)
    records[:, sep_pos + 1] = (CONTENT_LO + total).astype(np.uint16)

    loss_mask[:, sep_pos] = 1
    return records, loss_mask


def generate_multi_state_tracking(rng: np.random.Generator, num: int, seq_len: int) -> tuple[np.ndarray, np.ndarray]:
    """Like state_tracking but with 8 states and 4 inputs — harder version.

    [BOS] input1 input2 ... inputN [QUERY] final_state [PAD…]

    Uses 4 input tokens (CONTENT_LO..CONTENT_LO+3) and 8 state tokens
    (CONTENT_LO+4..CONTENT_LO+11).
    Fixed transition table with seed 54321 (different from state_tracking).
    More states means attention needs more capacity to simulate the automaton.
    """
    n_states = 8
    n_inputs = 4
    input_lo = CONTENT_LO
    input_hi = CONTENT_LO + n_inputs  # exclusive
    state_tokens = [CONTENT_LO + n_inputs + s for s in range(n_states)]

    # Fixed transition table with different seed
    table_rng = np.random.default_rng(54321)
    transitions = table_rng.integers(0, n_states, size=(n_states, n_inputs))

    body_len = seq_len - 4  # leave room for BOS, QUERY, answer, padding
    records = np.full((num, seq_len + 1), PAD, dtype=np.uint16)
    loss_mask = np.zeros((num, seq_len), dtype=np.uint8)
    records[:, 0] = BOS

    # Generate random input sequences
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
    "copy_count": generate_copy_count,
    "state_retrieve": generate_state_retrieve,
    "selective_parity": generate_selective_parity,
    "pattern_completion": generate_pattern_completion,
    "mode": generate_mode,
    "sort": generate_sort,
    "reverse_copy": generate_reverse_copy,
    "short_associative": generate_short_associative,
    "compress": generate_compress,
    "interleave": generate_interleave,
    "multi_induction": generate_multi_induction,
    "longest_run": generate_longest_run,
    "noisy_copy": generate_noisy_copy,
    "threshold": generate_threshold,
    "skip_induction": generate_skip_induction,
    "running_max": generate_running_max,
    "token_transition": generate_token_transition,
    "cumulative_sum": generate_cumulative_sum,
    "multi_state_tracking": generate_multi_state_tracking,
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
