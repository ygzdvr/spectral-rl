"""Self-contained mechanistic probe runner.

Generates data, trains tiny models, evaluates accuracy — all in one script.
Skips checkpoint/distributed/wandb overhead for fast iteration.

Usage:
    uv run python scripts/mechanistic/run_probes.py
    uv run python scripts/mechanistic/run_probes.py --tasks copy induction --mixers attn stu
    uv run python scripts/mechanistic/run_probes.py --scale large --max-steps 5000
"""
from __future__ import annotations

import argparse
import time

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import nnx

from stj.config import ModelConfig
from stj.models import OLMoJax

# ── Token conventions ──────────────────────────────────────────────
PAD = 0; BOS = 1; SEP = 2; QUERY = 3; MARKER = 4
CONTENT_LO = 5; CONTENT_HI = 63; VOCAB = 64

def _rc(rng, shape):
    return rng.integers(CONTENT_LO, CONTENT_HI + 1, size=shape, dtype=np.int32)

# ── Data generators (return (n, seq_len) int32 arrays) ─────────────

def gen_copy(rng, n, sl):
    k = sl // 3
    r = np.full((n, sl), PAD, np.int32)
    p = _rc(rng, (n, k))
    r[:, 0] = BOS; r[:, 1:k+1] = p; r[:, k+1] = SEP; r[:, k+2:2*k+2] = p
    return r

def gen_induction(rng, n, sl):
    r = _rc(rng, (n, sl))
    r[:, 0] = BOS
    p1, p2 = sl // 4, 3 * sl // 4
    A, B = _rc(rng, (n,)), _rc(rng, (n,))
    r[:, p1] = A; r[:, p1+1] = B; r[:, p2] = A; r[:, p2+1] = B
    return r

def gen_associative(rng, n, sl):
    np_ = max(4, sl // 6)
    r = np.full((n, sl), PAD, np.int32)
    r[:, 0] = BOS
    keys, vals = _rc(rng, (n, np_)), _rc(rng, (n, np_))
    for i in range(np_):
        r[:, 1+2*i] = keys[:, i]; r[:, 2+2*i] = vals[:, i]
    sp = 1 + 2 * np_
    r[:, sp] = SEP
    qi = rng.integers(0, np_, size=n)
    r[:, sp+1] = keys[np.arange(n), qi]
    r[:, sp+2] = vals[np.arange(n), qi]
    return r

def gen_needle(rng, n, sl):
    r = _rc(rng, (n, sl))
    r[:, 0] = BOS
    needles = _rc(rng, (n,))
    npos = rng.integers(5, sl // 2, size=n)
    qpos = sl - 3
    for i in range(n):
        r[i, int(npos[i])] = needles[i]
        r[i, qpos] = QUERY
        r[i, qpos + 1] = needles[i]
    return r

TASKS = {"copy": gen_copy, "induction": gen_induction,
         "associative": gen_associative, "needle": gen_needle}

# ── Accuracy evaluators ───────────────────────────────────────────

def acc_copy(data, preds, sl):
    k = sl // 3
    tgt = data[:, k+2:2*k+2]; pred = preds[:, k+1:2*k+1]
    return {"tok_acc": float((pred == tgt).mean()), "seq_acc": float((pred == tgt).all(1).mean())}

def acc_induction(data, preds, sl):
    p2 = 3 * sl // 4
    return {"tok_acc": float((preds[:, p2] == data[:, p2+1]).mean())}

def acc_associative(data, preds, sl):
    np_ = max(4, sl // 6); sp = 1 + 2 * np_
    return {"tok_acc": float((preds[:, sp+1] == data[:, sp+2]).mean())}

def acc_needle(data, preds, sl):
    qpos = sl - 3
    return {"tok_acc": float((preds[:, qpos] == data[:, qpos+1]).mean())}

ACC_FNS = {"copy": acc_copy, "induction": acc_induction,
           "associative": acc_associative, "needle": acc_needle}

# ── Parameter-matched model configs ──────────────────────────────
# d_model chosen per mixer to target ~1M params at 6 layers
# (pre-computed via parameter sweep)

PARAM_MATCHED_CONFIGS = {
    # ~1M param target, 6 layers, n_heads=4|6|8
    "small": {
        # ~125-130K params, 3 layers (original quick test)
        "attn":           {"d_model": 64,  "n_layers": 3, "n_heads": 4},
        "stu":            {"d_model": 64,  "n_layers": 3, "n_heads": 4},
        "mamba":          {"d_model": 48,  "n_layers": 3, "n_heads": 4},
        "attn_stu":       {"d_model": 56,  "n_layers": 3, "n_heads": 4},
        "attn_mamba":     {"d_model": 48,  "n_layers": 3, "n_heads": 4},
        "attn_stu_mamba": {"d_model": 48,  "n_layers": 3, "n_heads": 4},
    },
    "medium": {
        # ~1M params, 6 layers, d_model divisible by 8 (2*n_heads)
        "attn":           {"d_model": 128, "n_layers": 6, "n_heads": 4},
        "stu":            {"d_model": 136, "n_layers": 6, "n_heads": 4},
        "mamba":          {"d_model": 96,  "n_layers": 6, "n_heads": 4},
        "attn_stu":       {"d_model": 120, "n_layers": 6, "n_heads": 4},
        "attn_mamba":     {"d_model": 88,  "n_layers": 6, "n_heads": 4},
        "attn_stu_mamba": {"d_model": 88,  "n_layers": 6, "n_heads": 4},
    },
    "large": {
        # ~2.8M params, 8 layers, d_model divisible by 16 (2*n_heads)
        "attn":           {"d_model": 192, "n_layers": 8, "n_heads": 8},
        "stu":            {"d_model": 208, "n_layers": 8, "n_heads": 8},
        "mamba":          {"d_model": 144, "n_layers": 8, "n_heads": 8},
        "attn_stu":       {"d_model": 176, "n_layers": 8, "n_heads": 8},
        "attn_mamba":     {"d_model": 128, "n_layers": 8, "n_heads": 8},
        "attn_stu_mamba": {"d_model": 128, "n_layers": 8, "n_heads": 8},
    },
}


def make_config(block_type: str, seq_len: int = 128, scale: str = "small") -> ModelConfig:
    overrides = PARAM_MATCHED_CONFIGS[scale].get(block_type, {"d_model": 128, "n_layers": 6, "n_heads": 4})
    d_model = overrides["d_model"]
    n_layers = overrides["n_layers"]
    n_heads = overrides["n_heads"]
    return ModelConfig.new(
        vocab_size=VOCAB, d_model=d_model, n_layers=n_layers, n_heads=n_heads,
        max_sequence_length=seq_len, mlp_ratio=2.0,
        block_type=block_type, rope=("attn" in block_type), alibi=False,
        tie_embeddings=True, stu_num_eigh=min(16, d_model // 4), stu_use_approx=True,
        mamba_d_state=min(64, d_model), mamba_expand=2, mamba_d_conv=4, mamba_version=1,
        compute_dtype="bf16", attention_dropout=0.0, residual_dropout=0.0,
        embedding_dropout=0.0,
    )

# ── Training ──────────────────────────────────────────────────────

def train_and_eval(task_name, block_type, gen_fn, acc_fn,
                   seq_len=128, max_steps=500, batch_size=32, lr=1e-3,
                   seed=42, log_every=100, scale="small"):
    rng = np.random.default_rng(seed)
    cfg = make_config(block_type, seq_len, scale)
    model = OLMoJax(cfg, rngs=nnx.Rngs(seed))

    n_params = sum(p.size for p in jax.tree.leaves(nnx.state(model, nnx.Param)))

    tx = optax.adam(lr)
    graphdef, state = nnx.split(model)
    opt_state = tx.init(state)

    train_data = gen_fn(rng, max(batch_size * max_steps // 10, 10000), seq_len)
    eval_data = gen_fn(rng, 2000, seq_len)

    @jax.jit
    def step_fn(state, opt_state, input_ids, labels):
        def loss_fn(s):
            m = nnx.merge(graphdef, s)
            out = m(input_ids, deterministic=True)
            logits = out["logits"]
            valid = labels != PAD
            safe = jnp.where(valid, labels, 0)
            lp = jax.nn.log_softmax(logits.astype(jnp.float32), axis=-1)
            nll = -jnp.take_along_axis(lp, safe[..., None], axis=-1)[..., 0]
            return (nll * valid).sum() / jnp.maximum(valid.sum(), 1)

        loss, grads = jax.value_and_grad(loss_fn)(state)
        updates, new_opt = tx.update(grads, opt_state, state)
        new_state = optax.apply_updates(state, updates)
        return loss, new_state, new_opt

    print(f"  {task_name:20s} | {block_type:18s} | params={n_params:,d} | d={cfg.d_model} L={cfg.n_layers}")

    t0 = time.time()
    n_train = train_data.shape[0]
    loss_val = float("nan")
    for step in range(max_steps):
        idx = rng.integers(0, n_train, size=batch_size)
        batch = train_data[idx]
        inp = jnp.array(batch[:, :-1], dtype=jnp.int32)
        lbl = jnp.array(batch[:, 1:], dtype=jnp.int32)
        loss, state, opt_state = step_fn(state, opt_state, inp, lbl)
        if step % log_every == 0 or step == max_steps - 1:
            loss_val = float(loss)
            print(f"    step={step:4d}  loss={loss_val:.4f}  [{time.time()-t0:.1f}s]")

    # Eval
    model = nnx.merge(graphdef, state)
    # Eval in chunks to avoid OOM
    all_preds = []
    chunk = 256
    for i in range(0, eval_data.shape[0], chunk):
        ei = jnp.array(eval_data[i:i+chunk, :-1], dtype=jnp.int32)
        out = model(ei, deterministic=True)
        all_preds.append(np.array(jnp.argmax(out["logits"], axis=-1)))
    preds = np.concatenate(all_preds, axis=0)
    acc = acc_fn(eval_data, preds, seq_len)
    return {**acc, "final_loss": loss_val, "time": time.time() - t0, "params": n_params}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tasks", nargs="*", default=list(TASKS.keys()))
    p.add_argument("--mixers", nargs="*", default=["attn", "stu", "mamba", "attn_stu", "attn_mamba", "attn_stu_mamba"])
    p.add_argument("--seq-len", type=int, default=128)
    p.add_argument("--max-steps", type=int, default=500)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--scale", choices=["small", "medium", "large"], default="small")
    args = p.parse_args()

    results = {}
    for task in args.tasks:
        for mixer in args.mixers:
            print(f"\n{'='*70}")
            r = train_and_eval(task, mixer, TASKS[task], ACC_FNS[task],
                               seq_len=args.seq_len, max_steps=args.max_steps,
                               batch_size=args.batch_size, lr=args.lr, seed=args.seed,
                               scale=args.scale)
            results[(task, mixer)] = r
            print(f"    => {r}")

    # Summary
    print(f"\n\n{'='*90}")
    print(f"{'TASK':>20s} | {'MIXER':>18s} | {'PARAMS':>8s} | {'TOK_ACC':>8s} | {'SEQ_ACC':>8s} | {'LOSS':>7s} | {'TIME':>6s}")
    print(f"{'-'*20}-+-{'-'*18}-+-{'-'*8}-+-{'-'*8}-+-{'-'*8}-+-{'-'*7}-+-{'-'*6}")
    for (task, mixer), r in results.items():
        tok = f"{r['tok_acc']:.4f}" if 'tok_acc' in r else '   -  '
        seq = f"{r['seq_acc']:.4f}" if 'seq_acc' in r else '   -  '
        par = f"{r['params']//1000}K"
        print(f"{task:>20s} | {mixer:>18s} | {par:>8s} | {tok:>8s} | {seq:>8s} | {r['final_loss']:7.4f} | {r['time']:5.1f}s")
    print(f"{'='*90}")
    print(f"\nScale={args.scale}  Random baseline tok_acc = 1/{CONTENT_HI - CONTENT_LO + 1} = {1/(CONTENT_HI-CONTENT_LO+1):.4f}")


if __name__ == "__main__":
    main()
