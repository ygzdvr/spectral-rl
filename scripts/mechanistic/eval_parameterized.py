"""Accuracy functions for parameterized mechanistic probe tasks.

Maps each parameterized task name to the correct accuracy function with
adjusted parameters. Reuses patterns from eval_accuracy.py where possible.

Usage:
    from scripts.mechanistic.eval_parameterized import PARAMETERIZED_ACCURACY_FNS
    acc_fn = PARAMETERIZED_ACCURACY_FNS["copy_k40"]
    result = acc_fn(records, preds, seq_len)
"""
from __future__ import annotations

import re
from functools import partial

import numpy as np

import sys as _sys, os as _os
_sys.path.insert(0, _os.path.join(_os.path.dirname(__file__)))
from eval_accuracy import PAD, SEP, QUERY

from generate_parameterized_tasks import PARAMETERIZED_TASKS


# ============================================================================
# Generic accuracy helpers (parameterized versions)
# ============================================================================


def accuracy_copy_region(records: np.ndarray, preds: np.ndarray, seq_len: int,
                         *, k: int) -> dict:
    """Accuracy on copy region of length k. Layout: [BOS] a1..ak [SEP] a1..ak [PAD]"""
    target = records[:, k + 2: 2 * k + 2].astype(np.int32)
    pred_region = preds[:, k + 1: 2 * k + 1]
    correct = (pred_region == target)
    return {
        "seq_accuracy": float(correct.all(axis=1).mean()),
        "token_accuracy": float(correct.mean()),
        "region": "copy",
    }


def accuracy_reverse_copy_region(records: np.ndarray, preds: np.ndarray, seq_len: int,
                                  *, k: int) -> dict:
    """Accuracy on reverse copy region of length k."""
    target = records[:, k + 2: 2 * k + 2].astype(np.int32)
    pred_region = preds[:, k + 1: 2 * k + 1]
    correct = (pred_region == target)
    return {
        "seq_accuracy": float(correct.all(axis=1).mean()),
        "token_accuracy": float(correct.mean()),
        "region": "reverse_copy",
    }


def accuracy_copy_every_n(records: np.ndarray, preds: np.ndarray, seq_len: int,
                           *, n: int) -> dict:
    """Accuracy on copy-every-N output region."""
    body_len = seq_len // 2
    sep_pos = body_len + 1
    # Count how many output tokens there are
    out_len = len(range(n - 1, body_len, n))
    out_len = min(out_len, seq_len - sep_pos - 1)

    target = records[:, sep_pos + 1: sep_pos + 1 + out_len].astype(np.int32)
    pred_region = preds[:, sep_pos: sep_pos + out_len]
    correct = (pred_region == target)
    return {
        "seq_accuracy": float(correct.all(axis=1).mean()),
        "token_accuracy": float(correct.mean()),
        "region": "copy_every_n",
    }


def accuracy_copy_offset(records: np.ndarray, preds: np.ndarray, seq_len: int,
                          *, d: int) -> dict:
    """Accuracy on offset copy region."""
    k = seq_len // 3
    out_len = max(1, k - d)
    target = records[:, k + 2: k + 2 + out_len].astype(np.int32)
    pred_region = preds[:, k + 1: k + 1 + out_len]
    correct = (pred_region == target)
    return {
        "seq_accuracy": float(correct.all(axis=1).mean()),
        "token_accuracy": float(correct.mean()),
        "region": "copy_offset",
    }


def accuracy_induction_gap(records: np.ndarray, preds: np.ndarray, seq_len: int,
                            *, gap: int) -> dict:
    """Accuracy at the induction target with variable gap."""
    pos1 = max(1, seq_len // 8)
    pos2 = pos1 + gap
    if pos2 + 1 >= seq_len:
        pos2 = seq_len - 3
    target = records[:, pos2 + 1].astype(np.int32)
    pred_at = preds[:, pos2]
    correct = (pred_at == target)
    return {"token_accuracy": float(correct.mean()), "region": "induction_gap"}


def accuracy_multi_induction_n(records: np.ndarray, preds: np.ndarray, seq_len: int,
                                *, n: int) -> dict:
    """Accuracy at multi-induction target (N-gram trigger)."""
    pos2 = 3 * seq_len // 4
    # Target is at pos2 + n
    target = records[:, pos2 + n].astype(np.int32)
    pred_at = preds[:, pos2 + n - 1]
    correct = (pred_at == target)
    return {"token_accuracy": float(correct.mean()), "region": "multi_induction_n"}


def accuracy_skip_induction_gap(records: np.ndarray, preds: np.ndarray, seq_len: int,
                                 *, gap: int) -> dict:
    """Accuracy at skip-induction target with variable gap."""
    pos2 = 3 * seq_len // 4
    target = records[:, pos2 + gap + 1].astype(np.int32)
    pred_at = preds[:, pos2 + gap]
    correct = (pred_at == target)
    return {"token_accuracy": float(correct.mean()), "region": "skip_induction_gap"}


def accuracy_state_tracking_param(records: np.ndarray, preds: np.ndarray, seq_len: int,
                                   *, body_len: int) -> dict:
    """Accuracy at final state prediction for state tracking tasks."""
    query_pos = body_len + 1
    target = records[:, query_pos + 1].astype(np.int32)
    pred_at = preds[:, query_pos]
    correct = (pred_at == target)
    return {"token_accuracy": float(correct.mean()), "region": "state_tracking"}


def accuracy_state_tracking_s(records: np.ndarray, preds: np.ndarray, seq_len: int,
                               *, n_states: int) -> dict:
    """Accuracy for state_tracking_s{S} -- uses standard layout with body_len = seq_len - 4."""
    body_len = seq_len - 4
    return accuracy_state_tracking_param(records, preds, seq_len, body_len=body_len)


def accuracy_state_tracking_len(records: np.ndarray, preds: np.ndarray, seq_len: int,
                                 *, body_len: int) -> dict:
    """Accuracy for state_tracking_len{L}."""
    bl = min(body_len, seq_len - 4)
    return accuracy_state_tracking_param(records, preds, seq_len, body_len=bl)


def accuracy_compress_param(records: np.ndarray, preds: np.ndarray, seq_len: int,
                             *, body_len: int) -> dict:
    """Accuracy on deduplicated output for compress variants."""
    sep_pos = body_len + 1
    correct_tokens = 0
    total_tokens = 0
    correct_seqs = 0

    for i in range(records.shape[0]):
        row = records[i]
        targets = []
        for j in range(sep_pos + 1, len(row)):
            if row[j] == PAD:
                break
            targets.append(int(row[j]))
        if not targets:
            continue
        seq_ok = True
        for k, t in enumerate(targets):
            pred_pos = sep_pos + k
            if pred_pos < preds.shape[1]:
                if preds[i, pred_pos] == t:
                    correct_tokens += 1
                else:
                    seq_ok = False
            total_tokens += 1
        if seq_ok:
            correct_seqs += 1

    n = records.shape[0]
    return {
        "seq_accuracy": correct_seqs / n if n > 0 else 0.0,
        "token_accuracy": correct_tokens / total_tokens if total_tokens > 0 else 0.0,
        "region": "compress",
    }


def accuracy_compress_alpha(records: np.ndarray, preds: np.ndarray, seq_len: int,
                             *, alpha: int) -> dict:
    body_len = seq_len // 3
    return accuracy_compress_param(records, preds, seq_len, body_len=body_len)


def accuracy_compress_len(records: np.ndarray, preds: np.ndarray, seq_len: int,
                           *, body_len: int) -> dict:
    bl = min(body_len, seq_len - 4)
    return accuracy_compress_param(records, preds, seq_len, body_len=bl)


def accuracy_interleave_k(records: np.ndarray, preds: np.ndarray, seq_len: int,
                           *, k: int) -> dict:
    """Accuracy on de-interleaved output (2 streams, k tokens each)."""
    sep_pos = 1 + 2 * k
    target = records[:, sep_pos + 1: sep_pos + 1 + 2 * k].astype(np.int32)
    pred_region = preds[:, sep_pos: sep_pos + 2 * k]
    correct = (pred_region == target)
    return {
        "seq_accuracy": float(correct.all(axis=1).mean()),
        "token_accuracy": float(correct.mean()),
        "region": "interleave",
    }


def accuracy_interleave_n(records: np.ndarray, preds: np.ndarray, seq_len: int,
                           *, n_streams: int) -> dict:
    """Accuracy on de-interleaved output (N streams)."""
    k = seq_len // (3 * n_streams)
    k = max(2, k)
    sep_pos = 1 + k * n_streams
    if sep_pos >= seq_len:
        sep_pos = seq_len - 1
    total_out = n_streams * k
    actual_out = min(total_out, seq_len - sep_pos)
    target = records[:, sep_pos + 1: sep_pos + 1 + actual_out].astype(np.int32)
    pred_region = preds[:, sep_pos: sep_pos + actual_out]
    correct = (pred_region == target)
    return {
        "seq_accuracy": float(correct.all(axis=1).mean()),
        "token_accuracy": float(correct.mean()),
        "region": "interleave",
    }


def accuracy_counting_mod(records: np.ndarray, preds: np.ndarray, seq_len: int,
                           *, mod: int) -> dict:
    """Accuracy at the count-mod answer position."""
    body_len = seq_len // 2
    sep_pos = body_len + 1
    target = records[:, sep_pos + 2].astype(np.int32)
    pred_at = preds[:, sep_pos + 1]
    correct = (pred_at == target)
    return {"token_accuracy": float(correct.mean()), "region": "counting_mod"}


def accuracy_threshold_n(records: np.ndarray, preds: np.ndarray, seq_len: int,
                          *, threshold: int) -> dict:
    """Accuracy at the threshold answer position."""
    body_len = seq_len // 2
    sep_pos = body_len + 1
    target = records[:, sep_pos + 2].astype(np.int32)
    pred_at = preds[:, sep_pos + 1]
    correct = (pred_at == target)
    return {"token_accuracy": float(correct.mean()), "region": "threshold"}


# ============================================================================
# Build the PARAMETERIZED_ACCURACY_FNS dict
# ============================================================================

PARAMETERIZED_ACCURACY_FNS: dict[str, callable] = {}

# Family 1: Copy variants
for K in [5, 10, 15, 20, 30, 40, 60, 80, 100, 120]:
    PARAMETERIZED_ACCURACY_FNS[f"copy_k{K}"] = partial(accuracy_copy_region, k=K)
    PARAMETERIZED_ACCURACY_FNS[f"reverse_copy_k{K}"] = partial(accuracy_reverse_copy_region, k=K)

for N in [2, 3, 4, 5, 6]:
    PARAMETERIZED_ACCURACY_FNS[f"copy_every_n{N}"] = partial(accuracy_copy_every_n, n=N)

for D in [1, 2, 3, 5, 8, 10, 15, 20]:
    PARAMETERIZED_ACCURACY_FNS[f"copy_offset{D}"] = partial(accuracy_copy_offset, d=D)

# Family 2: Induction variants
for G in [8, 16, 32, 48, 64, 96, 128, 160, 192]:
    PARAMETERIZED_ACCURACY_FNS[f"induction_gap{G}"] = partial(accuracy_induction_gap, gap=G)

for N in [2, 3, 4, 5]:
    PARAMETERIZED_ACCURACY_FNS[f"multi_induction_n{N}"] = partial(accuracy_multi_induction_n, n=N)

for G in [1, 2, 3, 4, 5, 6]:
    PARAMETERIZED_ACCURACY_FNS[f"skip_induction_gap{G}"] = partial(accuracy_skip_induction_gap, gap=G)

# Family 3: State tracking variants
for S in [2, 3, 4, 6, 8, 10, 12, 16]:
    PARAMETERIZED_ACCURACY_FNS[f"state_tracking_s{S}"] = partial(accuracy_state_tracking_s, n_states=S)

for L in [16, 32, 48, 64, 96, 128, 160, 200]:
    PARAMETERIZED_ACCURACY_FNS[f"state_tracking_len{L}"] = partial(accuracy_state_tracking_len, body_len=L)

# Family 4: Compress/Dedup variants
for A in [3, 4, 6, 8, 12, 16, 24, 32]:
    PARAMETERIZED_ACCURACY_FNS[f"compress_alpha{A}"] = partial(accuracy_compress_alpha, alpha=A)

for L in [10, 20, 40, 80]:
    PARAMETERIZED_ACCURACY_FNS[f"compress_len{L}"] = partial(accuracy_compress_len, body_len=L)

# Family 5: Interleave variants
for K in [5, 10, 15, 20, 30, 40, 50]:
    PARAMETERIZED_ACCURACY_FNS[f"interleave_k{K}"] = partial(accuracy_interleave_k, k=K)

for N in [2, 3, 4, 5]:
    PARAMETERIZED_ACCURACY_FNS[f"interleave_n{N}"] = partial(accuracy_interleave_n, n_streams=N)

# Family 6: Aggregation variants
for M in [2, 3, 4, 6, 8, 12, 16]:
    PARAMETERIZED_ACCURACY_FNS[f"counting_mod{M}"] = partial(accuracy_counting_mod, mod=M)

for N in [1, 2, 3, 4, 5, 8]:
    PARAMETERIZED_ACCURACY_FNS[f"threshold_n{N}"] = partial(accuracy_threshold_n, threshold=N)


def detect_parameterized_task(config_path: str) -> str | None:
    """Try to detect a parameterized task name from a config path."""
    from pathlib import Path
    name = Path(config_path).stem
    for task in PARAMETERIZED_ACCURACY_FNS:
        if task in name:
            return task
    return None
