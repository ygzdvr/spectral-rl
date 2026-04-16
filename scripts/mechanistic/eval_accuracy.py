"""Evaluate task-specific accuracy for mechanistic probe experiments.

For each task, measures accuracy only at the "critical" positions where the
model must demonstrate the target capability (e.g., the copy region, the
induction target, the associative recall answer, etc.).

Usage:
    uv run python scripts/mechanistic/eval_accuracy.py \\
        --config configs/mechanistic/copy-attn.yaml \\
        --checkpoint /scratch/gpfs/EHAZAN/tharuntk/mechanistic-runs/mech-copy-attn/checkpoint_3000
"""
from __future__ import annotations

import argparse
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx

from stj.config import TrainConfig
from stj.models import OLMoJax
from stj.checkpoint import OrbaxManager

# Token conventions (must match generate_tasks.py)
PAD = 0
BOS = 1
SEP = 2
QUERY = 3
MARKER = 4
CONTENT_LO = 5


def load_model(cfg: TrainConfig, checkpoint_path: str) -> OLMoJax:
    model = OLMoJax(cfg.model, rngs=nnx.Rngs(cfg.seed))
    manager = OrbaxManager(cfg.checkpoint.save_dir, keep_last=1)

    from stj.train.optim import build_optimizer
    from stj.train.state import TrainLoopState

    optimizer, _ = build_optimizer(model, cfg)
    _, nnx_state = nnx.split((model, optimizer))
    loop_state = TrainLoopState.create(nnx_state=nnx_state, seed=cfg.seed)
    loop_state = manager.restore(
        path=checkpoint_path,
        model=model,
        optimizer=optimizer,
        loop_state=loop_state,
    )
    return model


def predict_tokens(model: OLMoJax, input_ids: np.ndarray) -> np.ndarray:
    """Run model forward and return argmax predictions at every position."""
    input_jax = jnp.array(input_ids, dtype=jnp.int32)
    output = model(input_jax, deterministic=True)
    logits = output["logits"]  # (batch, seq_len, vocab)
    preds = jnp.argmax(logits, axis=-1)  # (batch, seq_len)
    return np.array(preds)


# ---------------------------------------------------------------------------
# Task-specific accuracy functions
# ---------------------------------------------------------------------------

def accuracy_copy(records: np.ndarray, preds: np.ndarray, seq_len: int) -> dict:
    """Accuracy on the copy region (after SEP)."""
    k = seq_len // 3
    # In the record: positions k+2 to 2k+1 are the copy targets.
    # For next-token prediction: input[t] predicts label[t] = record[t+1].
    # The copy region in labels starts at position k+1 (predicting record[k+2]).
    # So preds[:, k+1 : 2*k+1] should match records[:, k+2 : 2*k+2].
    target = records[:, k + 2 : 2 * k + 2].astype(np.int32)
    pred_region = preds[:, k + 1 : 2 * k + 1]
    correct = (pred_region == target)
    per_seq = correct.all(axis=1).mean()
    per_token = correct.mean()
    return {"seq_accuracy": float(per_seq), "token_accuracy": float(per_token), "region": "copy"}


def accuracy_induction(records: np.ndarray, preds: np.ndarray, seq_len: int) -> dict:
    """Accuracy at the induction target position (after second A, predict B)."""
    pos2 = 3 * seq_len // 4
    # Label at position pos2 is record[pos2+1] = B
    target = records[:, pos2 + 1].astype(np.int32)
    pred_at = preds[:, pos2]
    correct = (pred_at == target)
    return {"token_accuracy": float(correct.mean()), "region": "induction_target"}


def accuracy_associative(records: np.ndarray, preds: np.ndarray, seq_len: int) -> dict:
    """Accuracy at the query answer position."""
    n_pairs = max(4, seq_len // 6)
    sep_pos = 1 + 2 * n_pairs
    # Label at sep_pos+1 is records[sep_pos+2] = value
    target = records[:, sep_pos + 2].astype(np.int32)
    pred_at = preds[:, sep_pos + 1]
    correct = (pred_at == target)
    return {"token_accuracy": float(correct.mean()), "region": "assoc_recall"}


def accuracy_selective_copy(records: np.ndarray, preds: np.ndarray, seq_len: int) -> dict:
    """Accuracy on the selective copy output region (after SEP)."""
    correct_tokens = 0
    total_tokens = 0
    correct_seqs = 0

    for i in range(records.shape[0]):
        row = records[i]
        # Find SEP position
        sep_positions = np.where(row == SEP)[0]
        if len(sep_positions) == 0:
            continue
        sep_pos = sep_positions[0]

        # Target tokens after SEP (non-PAD)
        target_start = sep_pos + 1
        targets = []
        for j in range(target_start, len(row)):
            if row[j] == PAD:
                break
            targets.append(int(row[j]))

        if not targets:
            continue

        # Predictions at corresponding positions (shifted by -1 for next-token)
        seq_correct = True
        for k, t in enumerate(targets):
            pred_pos = sep_pos + k  # pred at pos p predicts label at pos p = record[p+1]
            if pred_pos < preds.shape[1]:
                if preds[i, pred_pos] == t:
                    correct_tokens += 1
                else:
                    seq_correct = False
            total_tokens += 1

        if seq_correct:
            correct_seqs += 1

    n = records.shape[0]
    return {
        "seq_accuracy": correct_seqs / n if n > 0 else 0.0,
        "token_accuracy": correct_tokens / total_tokens if total_tokens > 0 else 0.0,
        "region": "selective_copy",
    }


def accuracy_needle(records: np.ndarray, preds: np.ndarray, seq_len: int) -> dict:
    """Accuracy at the needle retrieval position (after QUERY)."""
    query_pos = seq_len - 3
    # Label at query_pos is records[query_pos+1] = needle_token
    target = records[:, query_pos + 1].astype(np.int32)
    pred_at = preds[:, query_pos]
    correct = (pred_at == target)
    return {"token_accuracy": float(correct.mean()), "region": "needle_retrieval"}


def accuracy_copy_count(records: np.ndarray, preds: np.ndarray, seq_len: int) -> dict:
    """Accuracy on both the copy region and the count position."""
    k = seq_len // 4
    # Copy region: preds[:, k+1 : 2*k+1] should match records[:, k+2 : 2*k+2]
    copy_target = records[:, k + 2 : 2 * k + 2].astype(np.int32)
    copy_pred = preds[:, k + 1 : 2 * k + 1]
    copy_correct = (copy_pred == copy_target)
    copy_token_acc = float(copy_correct.mean())
    copy_seq_acc = float(copy_correct.all(axis=1).mean())

    # Count position: sep2_pos = 2*k+2, answer at sep2_pos+2
    sep2_pos = 2 * k + 2
    count_target = records[:, sep2_pos + 2].astype(np.int32)
    count_pred = preds[:, sep2_pos + 1]
    count_acc = float((count_pred == count_target).mean())

    return {
        "token_accuracy": (copy_token_acc + count_acc) / 2.0,
        "copy_token_accuracy": copy_token_acc,
        "copy_seq_accuracy": copy_seq_acc,
        "count_accuracy": count_acc,
        "region": "copy_count",
    }


def accuracy_state_retrieve(records: np.ndarray, preds: np.ndarray, seq_len: int) -> dict:
    """Accuracy on the retrieved input token (given target state query)."""
    body_len = seq_len // 2
    sep_pos = body_len + 1
    # Answer at sep_pos+2, predicted at sep_pos+1
    target = records[:, sep_pos + 2].astype(np.int32)
    pred_at = preds[:, sep_pos + 1]
    correct = (pred_at == target)
    return {"token_accuracy": float(correct.mean()), "region": "state_retrieve"}


def accuracy_selective_parity(records: np.ndarray, preds: np.ndarray, seq_len: int) -> dict:
    """Accuracy on selective copy region and parity token."""
    correct_copy_tokens = 0
    total_copy_tokens = 0
    correct_seqs = 0
    parity_correct = 0
    parity_total = 0

    for i in range(records.shape[0]):
        row = records[i]
        # Find both SEP positions
        sep_positions = np.where(row == SEP)[0]
        if len(sep_positions) < 2:
            continue
        sep1_pos = sep_positions[0]
        sep2_pos = sep_positions[1]

        # Copy region: between sep1 and sep2
        targets = []
        for j in range(sep1_pos + 1, sep2_pos):
            if row[j] == PAD:
                break
            targets.append(int(row[j]))

        seq_correct = True
        for k_idx, t in enumerate(targets):
            pred_pos = sep1_pos + k_idx
            if pred_pos < preds.shape[1]:
                if preds[i, pred_pos] == t:
                    correct_copy_tokens += 1
                else:
                    seq_correct = False
            total_copy_tokens += 1

        if seq_correct and len(targets) > 0:
            correct_seqs += 1

        # Parity: answer at sep2_pos+1, predicted at sep2_pos
        if sep2_pos + 1 < len(row) and row[sep2_pos + 1] != PAD:
            parity_total += 1
            if sep2_pos < preds.shape[1] and preds[i, sep2_pos] == int(row[sep2_pos + 1]):
                parity_correct += 1

    n = records.shape[0]
    copy_token_acc = correct_copy_tokens / total_copy_tokens if total_copy_tokens > 0 else 0.0
    parity_acc = parity_correct / parity_total if parity_total > 0 else 0.0
    return {
        "token_accuracy": (copy_token_acc + parity_acc) / 2.0,
        "copy_token_accuracy": copy_token_acc,
        "copy_seq_accuracy": correct_seqs / n if n > 0 else 0.0,
        "parity_accuracy": parity_acc,
        "region": "selective_parity",
    }


def accuracy_counting(records: np.ndarray, preds: np.ndarray, seq_len: int) -> dict:
    """Accuracy at the count answer position."""
    body_len = seq_len // 2
    sep_pos = body_len + 1
    # Label at sep_pos+1 is records[sep_pos+2] = count token
    target = records[:, sep_pos + 2].astype(np.int32)
    pred_at = preds[:, sep_pos + 1]
    correct = (pred_at == target)
    return {"token_accuracy": float(correct.mean()), "region": "counting"}


def accuracy_parity(records: np.ndarray, preds: np.ndarray, seq_len: int) -> dict:
    """Accuracy at the parity answer position."""
    body_len = seq_len // 2
    sep_pos = body_len + 1
    # Label at sep_pos+1 is records[sep_pos+2] = parity token
    target = records[:, sep_pos + 2].astype(np.int32)
    pred_at = preds[:, sep_pos + 1]
    correct = (pred_at == target)
    return {"token_accuracy": float(correct.mean()), "region": "parity"}


def accuracy_state_tracking(records: np.ndarray, preds: np.ndarray, seq_len: int) -> dict:
    """Accuracy at the final state prediction position."""
    body_len = seq_len - 4
    query_pos = body_len + 1
    # Label at query_pos is records[query_pos+1] = final_state token
    target = records[:, query_pos + 1].astype(np.int32)
    pred_at = preds[:, query_pos]
    correct = (pred_at == target)
    return {"token_accuracy": float(correct.mean()), "region": "state_tracking"}


def accuracy_pattern_completion(records: np.ndarray, preds: np.ndarray, seq_len: int) -> dict:
    """Accuracy on the pattern continuation region (after SEP)."""
    body_len = seq_len // 2
    sep_pos = 1 + body_len
    correct_tokens = 0
    total_tokens = 0
    correct_seqs = 0

    for i in range(records.shape[0]):
        row = records[i]
        # Find target tokens after SEP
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
        "region": "pattern_completion",
    }


def accuracy_mode(records: np.ndarray, preds: np.ndarray, seq_len: int) -> dict:
    """Accuracy at the mode answer position."""
    body_len = seq_len // 2
    sep_pos = body_len + 1
    target = records[:, sep_pos + 1].astype(np.int32)
    pred_at = preds[:, sep_pos]
    correct = (pred_at == target)
    return {"token_accuracy": float(correct.mean()), "region": "mode"}


def accuracy_sort(records: np.ndarray, preds: np.ndarray, seq_len: int) -> dict:
    """Accuracy on the sorted output region (after SEP)."""
    k = seq_len // 3
    target = records[:, k + 2: 2 * k + 2].astype(np.int32)
    pred_region = preds[:, k + 1: 2 * k + 1]
    correct = (pred_region == target)
    per_seq = correct.all(axis=1).mean()
    per_token = correct.mean()
    return {"seq_accuracy": float(per_seq), "token_accuracy": float(per_token), "region": "sort"}


def accuracy_reverse_copy(records: np.ndarray, preds: np.ndarray, seq_len: int) -> dict:
    """Accuracy on the reverse copy region (after SEP)."""
    k = seq_len // 3
    target = records[:, k + 2: 2 * k + 2].astype(np.int32)
    pred_region = preds[:, k + 1: 2 * k + 1]
    correct = (pred_region == target)
    per_seq = correct.all(axis=1).mean()
    per_token = correct.mean()
    return {"seq_accuracy": float(per_seq), "token_accuracy": float(per_token), "region": "reverse_copy"}


def accuracy_short_associative(records: np.ndarray, preds: np.ndarray, seq_len: int) -> dict:
    """Accuracy at the query answer position (6-pair version)."""
    n_pairs = 6
    sep_pos = 1 + 2 * n_pairs
    target = records[:, sep_pos + 2].astype(np.int32)
    pred_at = preds[:, sep_pos + 1]
    correct = (pred_at == target)
    return {"token_accuracy": float(correct.mean()), "region": "short_associative"}


def accuracy_compress(records: np.ndarray, preds: np.ndarray, seq_len: int) -> dict:
    """Accuracy on the deduplicated output region (after SEP)."""
    body_len = seq_len // 3
    sep_pos = body_len + 1
    correct_tokens = 0
    total_tokens = 0
    correct_seqs = 0

    for i in range(records.shape[0]):
        row = records[i]
        # Find target tokens after SEP (non-PAD)
        targets = []
        for j in range(sep_pos + 1, len(row)):
            if row[j] == PAD:
                break
            targets.append(int(row[j]))
        if not targets:
            continue
        seq_ok = True
        for k, t in enumerate(targets):
            pred_pos = sep_pos + k  # pred at pos p predicts record[p+1]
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


def accuracy_interleave(records: np.ndarray, preds: np.ndarray, seq_len: int) -> dict:
    """Accuracy on the de-interleaved output region (after SEP)."""
    k = seq_len // 5
    sep_pos = 1 + 2 * k
    # Output is 2k tokens: records[:, sep_pos+1 : sep_pos+1+2k]
    # preds[:, sep_pos : sep_pos+2k] should match records[:, sep_pos+1 : sep_pos+1+2k]
    target = records[:, sep_pos + 1 : sep_pos + 1 + 2 * k].astype(np.int32)
    pred_region = preds[:, sep_pos : sep_pos + 2 * k]
    correct = (pred_region == target)
    per_seq = correct.all(axis=1).mean()
    per_token = correct.mean()
    return {"seq_accuracy": float(per_seq), "token_accuracy": float(per_token), "region": "interleave"}


def accuracy_multi_induction(records: np.ndarray, preds: np.ndarray, seq_len: int) -> dict:
    """Accuracy at the multi-induction target position (after A B, predict C)."""
    pos2 = 3 * seq_len // 4
    # preds[:, pos2+1] should predict records[:, pos2+2] = C
    target = records[:, pos2 + 2].astype(np.int32)
    pred_at = preds[:, pos2 + 1]
    correct = (pred_at == target)
    return {"token_accuracy": float(correct.mean()), "region": "multi_induction"}


def accuracy_longest_run(records: np.ndarray, preds: np.ndarray, seq_len: int) -> dict:
    """Accuracy at the longest-run answer position."""
    body_len = seq_len // 2
    sep_pos = body_len + 1
    # Answer at sep_pos+1, predicted at sep_pos
    target = records[:, sep_pos + 1].astype(np.int32)
    pred_at = preds[:, sep_pos]
    correct = (pred_at == target)
    return {"token_accuracy": float(correct.mean()), "region": "longest_run"}


def accuracy_noisy_copy(records: np.ndarray, preds: np.ndarray, seq_len: int) -> dict:
    """Accuracy at the answer position (after QUERY) — predict the original uncorrupted token."""
    k = seq_len // 4
    query_pos = 2 * k + 2
    # Label at query_pos is records[query_pos+1] = original token
    target = records[:, query_pos + 1].astype(np.int32)
    pred_at = preds[:, query_pos]
    correct = (pred_at == target)
    return {"token_accuracy": float(correct.mean()), "region": "noisy_copy"}


def accuracy_threshold(records: np.ndarray, preds: np.ndarray, seq_len: int) -> dict:
    """Accuracy at the threshold answer position."""
    body_len = seq_len // 2
    sep_pos = body_len + 1
    # Label at sep_pos+1 is records[sep_pos+2] = answer token
    target = records[:, sep_pos + 2].astype(np.int32)
    pred_at = preds[:, sep_pos + 1]
    correct = (pred_at == target)
    return {"token_accuracy": float(correct.mean()), "region": "threshold"}


def accuracy_skip_induction(records: np.ndarray, preds: np.ndarray, seq_len: int) -> dict:
    """Accuracy at the skip-induction target position (after A Y, predict B)."""
    pos2 = 3 * seq_len // 4
    # preds[:, pos2+1] should predict records[:, pos2+2] = B
    target = records[:, pos2 + 2].astype(np.int32)
    pred_at = preds[:, pos2 + 1]
    correct = (pred_at == target)
    return {"token_accuracy": float(correct.mean()), "region": "skip_induction"}


def accuracy_running_max(records: np.ndarray, preds: np.ndarray, seq_len: int) -> dict:
    """Accuracy at the running max answer position."""
    body_len = seq_len // 2
    sep_pos = body_len + 1
    # Label at sep_pos is records[sep_pos+1] = max token
    target = records[:, sep_pos + 1].astype(np.int32)
    pred_at = preds[:, sep_pos]
    correct = (pred_at == target)
    return {"token_accuracy": float(correct.mean()), "region": "running_max"}


def accuracy_token_transition(records: np.ndarray, preds: np.ndarray, seq_len: int) -> dict:
    """Accuracy at the token transition answer position."""
    body_len = seq_len // 2
    sep_pos = body_len + 1
    # Layout: ... [SEP] query_input answer_state ...
    # Label at sep_pos+1 is records[sep_pos+2] = answer state
    target = records[:, sep_pos + 2].astype(np.int32)
    pred_at = preds[:, sep_pos + 1]
    correct = (pred_at == target)
    return {"token_accuracy": float(correct.mean()), "region": "token_transition"}


def accuracy_cumulative_sum(records: np.ndarray, preds: np.ndarray, seq_len: int) -> dict:
    """Accuracy at the cumulative sum answer position."""
    body_len = seq_len // 2
    sep_pos = body_len + 1
    # Label at sep_pos is records[sep_pos+1] = result
    target = records[:, sep_pos + 1].astype(np.int32)
    pred_at = preds[:, sep_pos]
    correct = (pred_at == target)
    return {"token_accuracy": float(correct.mean()), "region": "cumulative_sum"}


def accuracy_multi_state_tracking(records: np.ndarray, preds: np.ndarray, seq_len: int) -> dict:
    """Accuracy at the final state prediction position (8-state version)."""
    body_len = seq_len - 4
    query_pos = body_len + 1
    # Label at query_pos is records[query_pos+1] = final_state token
    target = records[:, query_pos + 1].astype(np.int32)
    pred_at = preds[:, query_pos]
    correct = (pred_at == target)
    return {"token_accuracy": float(correct.mean()), "region": "multi_state_tracking"}


ACCURACY_FNS = {
    "copy": accuracy_copy,
    "induction": accuracy_induction,
    "associative": accuracy_associative,
    "selective_copy": accuracy_selective_copy,
    "needle": accuracy_needle,
    "counting": accuracy_counting,
    "parity": accuracy_parity,
    "state_tracking": accuracy_state_tracking,
    "copy_count": accuracy_copy_count,
    "state_retrieve": accuracy_state_retrieve,
    "selective_parity": accuracy_selective_parity,
    "pattern_completion": accuracy_pattern_completion,
    "mode": accuracy_mode,
    "sort": accuracy_sort,
    "reverse_copy": accuracy_reverse_copy,
    "short_associative": accuracy_short_associative,
    "compress": accuracy_compress,
    "interleave": accuracy_interleave,
    "multi_induction": accuracy_multi_induction,
    "longest_run": accuracy_longest_run,
    "noisy_copy": accuracy_noisy_copy,
    "threshold": accuracy_threshold,
    "skip_induction": accuracy_skip_induction,
    "running_max": accuracy_running_max,
    "token_transition": accuracy_token_transition,
    "cumulative_sum": accuracy_cumulative_sum,
    "multi_state_tracking": accuracy_multi_state_tracking,
}


def detect_task(config_path: str) -> str:
    name = Path(config_path).stem
    for task in ACCURACY_FNS:
        if task in name:
            return task
    raise ValueError(f"Cannot detect task from config name: {name}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--checkpoint", type=str, default=None, help="Path to checkpoint (default: latest)")
    parser.add_argument("--task", type=str, default=None, help="Task name (auto-detected from config name)")
    parser.add_argument("--num-batches", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()

    cfg = TrainConfig.load(args.config)
    task = args.task or detect_task(args.config)
    acc_fn = ACCURACY_FNS[task]

    print(f"Task: {task}")
    print(f"Config: {args.config}")

    # Load checkpoint
    ckpt_path = args.checkpoint
    if ckpt_path is None:
        manager = OrbaxManager(cfg.checkpoint.save_dir, keep_last=1)
        ckpt_path = manager.latest_checkpoint()
        if ckpt_path is None:
            raise RuntimeError(f"No checkpoint found in {cfg.checkpoint.save_dir}")
    print(f"Checkpoint: {ckpt_path}")

    model = load_model(cfg, ckpt_path)
    print("Model loaded.")

    # Load eval data
    eval_path = cfg.data.eval_paths[0]
    record_length = cfg.model.max_sequence_length + 1
    mm = np.memmap(eval_path, dtype=np.uint16, mode="r")
    mm = mm.reshape(-1, record_length)
    print(f"Eval data: {mm.shape[0]} records")

    # Evaluate
    all_results = []
    for batch_idx in range(args.num_batches):
        start = batch_idx * args.batch_size
        end = min(start + args.batch_size, mm.shape[0])
        if start >= mm.shape[0]:
            break

        records = np.array(mm[start:end])
        input_ids = records[:, :-1].astype(np.int32)
        preds = predict_tokens(model, input_ids)
        result = acc_fn(records, preds, cfg.model.max_sequence_length)
        all_results.append(result)

        if batch_idx == 0:
            print(f"  Batch 0 result: {result}")

    # Aggregate
    agg = {}
    for key in all_results[0]:
        if key == "region":
            agg["region"] = all_results[0]["region"]
        else:
            agg[key] = np.mean([r[key] for r in all_results])

    print(f"\n{'='*50}")
    print(f"Task: {task} | Mixer: {cfg.model.block_type}")
    print(f"Region: {agg.get('region', 'N/A')}")
    for key, val in agg.items():
        if key != "region":
            print(f"  {key}: {val:.4f}")
    print(f"{'='*50}")


if __name__ == "__main__":
    main()
