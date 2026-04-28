# PLAN.md — Primitive Decomposition in Continuous Control

**Working title**: *Scaling Laws and Primitive Niches for Sequence-Mixer Policies in Online RL*

**Target venue**: NeurIPS 2026 (abstract ~mid-May 2026; paper ~late-May 2026). Fallback: ICLR 2027.

**Owner**: hd0216 / ygzdvr. **Compute**: H100 + H200 batch cluster access (plus A100 login nodes for short jobs). Compute is not a bottleneck; the binding constraint is a 5-week wall-clock to submission.

**Repo context**: this plan lives in the root of `spectral-transformer-jax`. It depends on the existing STJ codebase (Attention/STU/Mamba mixers, BlockFactory, flax.nnx training loops, 27-task mechanistic probe suite) and the `JaxGCRL/` sibling directory (Brax/MJX environments; we ignore their agent code).

---

## 0. TL;DR

We will write a NeurIPS paper establishing **per-mixer scaling laws and a primitive-niche map for online RL**. The paper has **five interlocking claims**: (H1) a mixer-niche map across 18 continuous-control envs at matched scale; (H2) a quantitative composition law that predicts compound-env performance from primitive-env performance per mixer; (H3) zero-shot compositional transfer with hybrid-mixer policies; (H4) mechanistic specialization of branches in trained hybrid policies; and (H5, new) **per-mixer scaling laws**: each mixer family (attention, STU, Mamba) has a distinct width-vs-depth Pareto frontier and a distinct critical-depth profile, and the niche map is approximately stable across scales `n_layers ∈ {4, 8, 16}`. The experimental engine is a new `src/stj/rl/` module implementing PPO and CRL in flax.nnx with K-step history policies backed by `BlockFactory`. We position as **a generalization of Wang et al. 2025** (depth scaling of CRL on JaxGCRL): they showed one scaling law for MLP policies; we show *distinct* scaling laws per mixer family and tie them to an environment-primitive taxonomy. We run the full niche map at three depths under PPO *and* run the CRL variant on Wang et al.'s 10-env set to demonstrate that our findings transfer to the algorithm known to scale on this benchmark. The paper also ties the RL composition law back to the existing LM mechanistic probes — a universal claim across modalities.

---

## 1. Research question and thesis

**Question.** (a) Do continuous-control RL tasks decompose into the same primitive capabilities (retrieval, spectral, sequential-state) that organize sequence mixing in language and vision, and does a task's primitive profile predict the Pareto-optimal mixer architecture? (b) Does each mixer family have a *distinct* scaling law — width-vs-depth preference, critical depth, and scaling exponent — that explains *why* it is Pareto-optimal on its niche?

**Thesis.** Yes to both. Each RL environment has a dominant primitive structure, and each mixer family has a distinct scaling profile that aligns it with a subset of primitives. Single-mixer policies specialize; hybrid-mixer policies compose. Given a new environment, cheap primitive-level probes suffice to predict which mixer or hybrid will dominate, and a small scan along one scale axis suffices to predict the asymptote. The payoff is prescriptive: instead of grid-searching backbones per task, practitioners probe capabilities, read off the mixer family, and scale along its preferred axis.

**Why this is a NeurIPS paper (and a prior "mamba-in-RL" paper isn't).** Decision Mamba, Trajectory Transformer, Gated Transformer-XL, and the Hymba/Jamba/Zamba line show that architectures X or Y work in some setting. Wang et al. 2025 show depth scaling works for MLP policies in CRL. Neither line provides *per-mixer predictive laws*. We do. The paper's core artifacts are (i) the composition law that predicts compound-env performance from primitive-env performance and (ii) the per-mixer width-vs-depth Pareto frontiers that predict which mixer wins and *how to scale it*.

---

## 2. Hypotheses

- **H1 — Niche map (at default scale).** On 18 continuous-control environments at matched parameter count and **matched depth `n_layers = 8` (default)**, the highest-reward mixer aligns with the environment's dominant primitive:
  - Locomotion (Ant, Humanoid, Cheetah) → STU wins (gait is periodic / spectral).
  - Navigation (mazes) → attention wins (landmark / goal retrieval).
  - Contact-rich manipulation (grasp, push, binpick) → Mamba wins (sequential state integration).
  - Compound (ant_ball_big_maze, arm_binpick_hard) → hybrid (e.g. 4a4s4m) wins.
  - Falsifiable form: the argmax mixer per env-category matches the prediction on ≥ 75 % of envs, with non-overlapping 95 % bootstrap CIs on the top-1 vs top-2 gap.

- **H2 — RL composition law.** Define primitive-env performance for each (mixer, primitive) pair. For compound envs, fit `reward(env, mixer) ≈ f(primitive_profile(env), fingerprint(mixer))`. The law `compound_reward ≈ weighted_min(primitive_rewards_of_constituents)` should fit with R² ≥ 0.75 on held-out envs.

- **H3 — Compositional transfer.** Train policies on *primitive* envs only; hybrid policies transfer to *compound* envs significantly better than single-mixer policies at matched training budget. Quantitative target: on at least 2 of 3 compound test envs, the gap `(hybrid_transfer − best_single_transfer) / (oracle_compound_reward − best_single_transfer)` ≥ 0.3.

- **H4 — Mechanistic specialization.** In trained hybrid policies, branches specialize as predicted:
  - STU learned filters on Humanoid concentrate in the 1–3 Hz gait band (measured by FFT of `self.phi` weighted by learned `filter_proj`).
  - Attention maps on AntMaze show peaked attention at landmark-proximal history frames.
  - Single-branch ablation degrades performance more when the primitive matches (e.g. zero-out STU hurts locomotion more than manipulation).

- **H5 — Per-mixer scaling laws (NEW).** Each mixer family has a *distinct* scaling profile along the depth, width, and param-budget axes:
  - **H5a (width-vs-depth Pareto per mixer).** At fixed Tier-A parameter budget (~500 K), sweeping (d_model, n_layers) along an iso-param contour produces *different* Pareto optima per mixer. Quantitative target: for at least 2 of 3 mixers × ≥ 1 env, the argmax (d_model, n_layers) allocation differs, and the reward gap at the wrong allocation exceeds 1.5× seed-noise (≥ 2 σ).
  - **H5b (cross-scale niche stability).** The per-env argmax mixer is preserved as `n_layers ∈ {4, 8, 16}` varies on ≥ 70 % of envs. Instabilities (envs where the argmax flips with depth) are themselves interpretable — we predict these are the envs closest to a boundary between primitive categories.
  - **H5c (critical-depth differentiation).** Each mixer family has an env-specific critical depth (following Wang et al. 2025's observation for MLP+CRL). Different mixers have *different* critical depths on the same env; specifically, STU's critical depth on S-envs (locomotion) is smaller than attention's, and attention's critical depth on R-envs (navigation) is smaller than STU's. Falsifiable form: the within-env depth gap at which the argmax flips between mixers is within 1.5× our grid resolution on ≥ 2 of 3 measured envs.

---

## 3. Related work and positioning

| Line | Representative works | Why not this paper |
|---|---|---|
| Decision Transformer variants | Chen et al. 2021; Janner Trajectory Transformer; Decision Mamba 2024; Decision ConvFormer 2024 | Offline backbone swap; no primitive decomposition; no online compositional claim. |
| Transformers for online RL | Gated Transformer-XL (Parisotto 2020); Gato; AdA; Working Memory Graphs | Single mixer family; no decomposition theory. |
| Hybrid sequence mixers (LM) | Flash STU (Liu 2024); Hymba; Jamba; Zamba; Based; Zoology | Propose architectures; do not explain *when* each primitive is required or produce a predictive law. |
| Compositional RL | BabyAI; BRIAR; Soft MoE for RL; Task-compositionality benchmarks | Task-level composition, not *architecture-level* primitive composition. |
| Mechanistic interpretability | Olsson induction heads; Zoology / MQAR; circuit analysis | Restricted to LM. We extend into continuous control and cross-verify the LM composition law on RL. |
| JaxGCRL / fast RL infra | Bortkiewicz et al. 2025 (JaxGCRL); PureJaxRL; Brax | Benchmark / infrastructure papers. We are an architectural-science paper using the benchmark. |
| **Depth scaling in self-supervised RL** | **Wang et al. 2025 — *1000 Layer Networks for Self-Supervised RL* (NeurIPS 2025 Oral)** | **Scales MLP depth (4 → 1024) inside a single algorithm (CRL) with a single "stack of identical residual blocks" architecture. Addresses depth-at-fixed-architecture; we address architecture-at-fixed-depth. Orthogonal axes; we explicitly build on top of their recipe and env set.** |

**Our differentiator**: first systematic primitive map for continuous control + quantitative composition law + prescriptive recipe + cross-modal unification (LM mechanistic probes fingerprint mixers, RL envs validate predictions). **Orthogonal to Wang et al. 2025's depth-scaling axis:** they ask "how deep can a single-mixer-family policy go?", we ask "at matched depth, which mixer family is Pareto-optimal per env primitive?" Both build on JaxGCRL.

### 3.1 Relationship to Wang et al. 2025 (critical framing)

Wang et al. 2025 (arXiv 2503.14858) is the canonical scaling result on JaxGCRL and will be the strongest comparison point for any NeurIPS 2026 submission using this benchmark. Three facts from their paper shape our positioning:

1. **Only CRL scales with depth on JaxGCRL.** SAC, SAC+HER, TD3+HER, GCBC, GCSL all saturate by depth 4. The self-supervised InfoNCE objective is load-bearing for their story. *Implication for us:* online PPO (our default) is an unvalidated scaling axis on this benchmark. We address this in §5.2 by running PPO as the main body algorithm (for a clean mixer comparison at one scale) and adding a CRL path in the appendix to demonstrate that our niche-map findings carry over to the scalable algorithm.
2. **Critical-depth emergence.** Performance jumps at environment-specific depths (8 for Ant Big Maze, 64 for Humanoid U-Maze). Qualitatively distinct policies appear at these thresholds. Our H1 per-env niche claim is *compatible with and complementary to* this: different envs activate different primitives → different mixers win, *and* each env has its own critical scale. We add a depth sweep (§6.5) to confirm this doesn't invalidate our mixer niches.
3. **LayerNorm + Swish + residual-block-of-4 is jointly essential for depth scaling.** Our BlockFactory already uses RMSNorm + SwiGLU + per-block residuals, which should compose. We cite their ablations when motivating the block recipe.

We cite and build on Wang et al. 2025 rather than treat them as competition. The niche-map axis has not been explored at any depth; we are not in the same scaling regime as their paper.

---

## 4. Environment primitive taxonomy

We categorize 18 JaxGCRL envs into six primitive structures (S = spectral/periodic, R = retrieval, Q = sequential state integration). These labels are hypotheses; experiments will validate and may revise them.

| Category | Envs |
|---|---|
| Pure S (locomotion) | `ant`, `cheetah`, `humanoid` |
| Pure R (retrieval / short horizon) | `arm_reach`, `reacher`, `simple_u_maze` |
| Pure Q (sequential integration) | `arm_grasp`, `pusher_easy` |
| S + R (locomotion + navigation) | `ant_u_maze`, `ant_big_maze`, `humanoid_u_maze` |
| R + Q (manipulation with goal) | `arm_push_easy`, `arm_push_hard`, `arm_binpick_easy`, `pusher_hard` |
| S + R + Q (triple compound) | `ant_push`, `ant_ball_big_maze`, `arm_binpick_hard` |

Five envs serve as held-out compound tests for the composition law: `ant_hardest_maze`, `humanoid_big_maze`, `humanoid_hardest_maze`, `ant_ball`, `pusher2`.

---

## 5. Technical architecture

### 5.1 Directory layout (to be added)

```
src/stj/rl/
├── __init__.py
├── config.py          # RLTrainConfig, PPOConfig, RLDataConfig dataclasses
├── env_bridge.py      # Import JaxGCRL + Brax native env classes (dispatch on prefix)
├── history.py         # History buffer + env wrapper producing (B, K, obs)
├── policy.py          # Mixer-backed Actor and Critic using BlockFactory
├── rollout.py         # Vectorized rollout via lax.scan; GAE computation
├── ppo_trainer.py     # PPO loop in flax.nnx (main body algorithm)
├── crl_trainer.py     # CRL loop (new — appendix algorithm; Wang et al. 2025-style)
├── losses.py          # Clipped surrogate, value loss, entropy, InfoNCE; early-stopping KL
├── evaluator.py       # Deterministic eval, rendering via brax.io.html
└── normalizer.py      # Running-statistics obs normalization

scripts/rl/
├── train_ppo.py
├── train_crl.py                # new: CRL trainer entry point
├── eval_policy.py
├── run_niche_map.py           # Launches the 18×7×10 sweep
├── run_compositional.py       # Compositional transfer harness
├── run_primitive_probes.py    # Synthetic RL probe envs
├── run_depth_sweep.py          # new: 3-depth niche map + critical-depth sweep (§6.1, §6.5)
├── run_width_depth_pareto.py   # new: iso-param (d_model, n_layers) sweep for H5a (§6.5)
├── run_crl_niche.py            # new: CRL-with-mixers appendix sweep
├── fit_composition_law.py     # Regression; evaluates on held-out envs
├── analyze_filters.py         # STU filter FFT analysis (H4)
├── analyze_attention.py       # Attention pattern visualization (H4)
├── ablate_branch.py           # Branch-ablation evaluator (H4)
└── slurm/                     # SLURM submission scripts

configs/rl-ablations/          # {env}-{mixer}.yaml — ~126 YAMLs after sweep setup
configs/rl-compositional/      # compound-transfer configs
configs/rl-probes/             # synthetic primitive probe configs
configs/rl-depth/              # new: n_layers depth-sweep configs
configs/rl-crl/                # new: CRL appendix configs (matches Wang et al. 2025 pins)

tests/
├── test_rl_config.py
├── test_history_buffer.py
├── test_rl_policy.py
├── test_ppo_loss.py
└── test_ppo_smoke.py          # end-to-end 1000-step run on synthetic env
```

### 5.2 PPO algorithmic details

**Algorithm choice.** Main body: **online PPO** on Brax native envs (dense reward, published baselines). Appendix: **CRL** on JaxGCRL sparse-reward envs — the algorithm Wang et al. 2025 showed is the only one that scales with depth on this benchmark. Rationale: PPO gives a clean, fast, well-understood mixer comparison at a single fixed scale (our core niche-map contribution). CRL validates that the niche ordering carries over to the scalable self-supervised setting and keeps us comparable to Wang et al. 2025's numbers.

Reference implementation: PureJaxRL-style PPO. Exact variant:

- **Rollout**: `num_envs=1024` parallel Brax envs, `rollout_len=128` per actor step. Uses `jax.vmap(env.step)` inside `lax.scan`.
- **Advantages**: Generalized Advantage Estimation with `gamma=0.99`, `lambda=0.95`. Bootstrap from critic at rollout tail. Episode-termination-aware (zero-out advantage propagation across `done`).
- **Normalization**: per-minibatch advantage standardization. Observations normalized via running-mean/std (Brax `running_statistics` equivalent, ported to nnx).
- **Surrogate objective** (clipped):
  ```
  ratio = exp(log_pi_new - log_pi_old)
  surr1 = ratio * advantage
  surr2 = clip(ratio, 1 - eps, 1 + eps) * advantage
  policy_loss = -mean(min(surr1, surr2))
  ```
  with `eps=0.2`.
- **Value loss**: clipped value loss (TD3-style):
  ```
  v_clipped = v_old + clip(v_new - v_old, -eps_v, eps_v)
  value_loss = 0.5 * max((v_new - returns)^2, (v_clipped - returns)^2)
  ```
  with `eps_v=0.2`, coefficient `0.5`.
- **Entropy bonus**: `entropy_coef=0.01` initially, linearly annealed to `0.001` over training.
- **Early stopping**: if mean approximate KL (`mean(log_pi_old - log_pi_new)`) exceeds `target_kl=0.015` during an epoch, break the inner loop for that minibatch group.
- **Optimizer**: Adam with `lr=3e-4`, linear LR anneal to `1e-5` over full training. Global gradient norm clipped at `0.5`.
- **Epochs**: `K_epochs=4` per rollout, `num_minibatches=8`.
- **Training length**: 100 M env steps default; 200 M for compound envs.

### 5.3 Actor/critic design

The *critical* shape decision: observation passed to the policy is `(B, K, obs_dim)` where K is the history length. This is what makes sequence mixers non-trivial — with K=1 they trivialize to linear layers. We default K=32; sweep K ∈ {8, 32, 128} on two envs to pick the final value.

**Depth policy.** Wang et al. 2025 demonstrated that JaxGCRL performance improves monotonically with depth up to 1024 Dense layers for CRL, with critical-depth emergent behaviors at env-specific thresholds (8 for Ant Big Maze, 64 for Humanoid U-Maze). Their baseline is 4 Dense layers; their main results are at depth 64. Our STJ block is structurally richer than their Dense-block: each of our blocks contains `(norm → mixer → residual) + (norm → SwiGLU FFN → residual)`, corresponding to roughly 4 Dense-layer equivalents in their accounting. The mapping is:

| Our `n_layers` | Wang et al. equivalent depth | Critical-threshold context |
|---|---|---|
| 2 | ~8 | pre-critical for most envs |
| **4** | **~16** | critical for Ant Big Maze; pre-critical for Humanoid |
| **8 (our default)** | **~32** | past critical for most envs except Humanoid family |
| **16** | **~64** | their sweet spot; past critical for Humanoid |
| 32 | ~128 | beyond their main results |

We use **`n_layers = 8` as our Tier-A default** (past critical for most envs at published thresholds) and run the full niche map at **three depths `{4, 8, 16}`** to test cross-scale niche stability (H5b). We run a narrower depth sweep `n_layers ∈ {2, 4, 8, 16, 32}` on 3 envs × 7 mixers × 3 seeds to locate per-mixer critical depths (H5c).

**Width-vs-depth Pareto** (H5a, §6.5). At fixed Tier-A params (~500 K per actor, per critic), we sweep `(d_model, n_layers)` along an iso-param contour:

| Allocation | d_model | n_layers | Rough params (attn mixer) |
|---|---|---|---|
| Wide | 256 | 2 | ~530 K |
| Default | 128 | 4 | ~535 K |
| Balanced | 96 | 8 | ~500 K |
| Deep | 72 | 16 | ~520 K |
| Very deep | 48 | 32 | ~470 K |

Per mixer we fit a Pareto frontier across these 5 allocations. *Prediction:* STU — a linear-in-time spectral filter — benefits from extra blocks more than extra width (each block applies a different learned projection of the fixed Hankel basis); attention — quadratic in sequence length at fixed d_model — benefits from width because each head's key/query/value dim scales with d_model; mamba — state-mixing — sits between.

**Architectural components** (aligned with Wang et al. 2025 ablations):
- **LayerNorm / RMSNorm** inside every block — they show this is jointly necessary for depth scaling.
- **Swish / SwiGLU** activation — they show ReLU fails to scale; our default SwiGLU is strictly stronger.
- **Residual connections** after each block's final activation (already our default via `ResidualBlock`).

```python
class MixerActor(nnx.Module):
    def __init__(self, obs_dim, action_dim, model_cfg: ModelConfig, *, rngs):
        self.input_proj = Dense(obs_dim, model_cfg.d_model, use_bias=False, rngs=rngs)
        self.pos_embed = LearnedPositionEmbedding(K_max, model_cfg.d_model, rngs=rngs)
        self.blocks = nnx.List(
            [BlockFactory.build(model_cfg, rngs=rngs, block_type=bt)
             for bt in model_cfg.resolved_block_types()]
        )
        self.ln_f = RMSNorm(model_cfg.d_model, eps=model_cfg.rms_norm_eps)
        self.mean_head = Dense(model_cfg.d_model, action_dim, rngs=rngs)
        self.log_std_head = Dense(model_cfg.d_model, action_dim, rngs=rngs)
        # Or a single log_std parameter (state-independent) — decide in pilot

    def __call__(self, obs_history, deterministic=True):
        # obs_history: (B, K, obs_dim)
        x = self.input_proj(obs_history)
        positions = jnp.arange(obs_history.shape[1])[None, :]
        x = x + self.pos_embed(positions)
        # attention_bias: bidirectional (we can see whole history)
        bias = build_bidirectional_attention_bias(K, dtype=x.dtype)
        for block in self.blocks:
            x = block(x, attention_bias_base=bias, deterministic=deterministic)
        x = self.ln_f(x)
        # Pool: last-token readout (causally the "current" observation)
        x = x[:, -1, :]
        mean = jnp.tanh(self.mean_head(x))
        log_std = jnp.clip(self.log_std_head(x), -5.0, 2.0)
        return mean, log_std
```

`MixerCritic` is identical but the final head is `Dense(d_model, 1)` and there's no tanh or log_std.

**Param budgets**: two tiers. Tier-A ("small") = ~500 K params per policy, for the main niche-map sweep. Tier-B ("large") = ~5 M params, for a scaling appendix. Param matching across mixer types follows the same methodology as `scripts/mechanistic/make_configs.py`: hand-tuned `d_model` per mixer to land within ±5 % of target param count.

**Action distribution**: squashed Gaussian (tanh of Gaussian), matching JaxGCRL's SAC convention. Log-prob correction includes the tanh Jacobian `log(1 - tanh(x)^2 + 1e-6)` per action dim.

### 5.4 History buffer design

The Brax/MJX env yields a single observation per step. We maintain an external ring buffer of shape `(num_envs, K, obs_dim)`:

```python
@flax.struct.dataclass
class HistoryState:
    buffer: jnp.ndarray        # (num_envs, K, obs_dim)
    write_idx: jnp.ndarray     # (num_envs,) int32 — circular write pointer
    step_count: jnp.ndarray    # (num_envs,) int32 — clamped to K for initial fill

def history_step(hist: HistoryState, new_obs, done):
    # On done: zero the buffer, reset write_idx and step_count
    buffer = jnp.where(done[:, None, None], 0.0, hist.buffer)
    write_idx = jnp.where(done, 0, hist.write_idx)
    step_count = jnp.where(done, 0, hist.step_count)
    # Write new obs at write_idx
    buffer = buffer.at[jnp.arange(buffer.shape[0]), write_idx].set(new_obs)
    write_idx = (write_idx + 1) % K
    step_count = jnp.minimum(step_count + 1, K)
    # Roll to produce a "chronological" view: oldest first, newest last
    ...
    return HistoryState(buffer, write_idx, step_count), buffer_chronological
```

Design choices:
- On episode termination, buffer is zeroed. Position embedding tells the policy how many valid history frames there are (via step_count).
- Alternative: keep a causal mask in the attention branch rather than zero-padding. We'll pilot both; zero-padding is simpler.
- Stored obs are post-normalization to avoid replaying normalization drift through the history.

### 5.5 Env bridge and version strategy

JaxGCRL pins `jax==0.4.25` and `flax>=0.8.3` for its agent code. STJ requires `jax>=0.5` and `flax>=0.11` (nnx). We avoid the conflict by importing only JaxGCRL's env classes, which depend on Brax+MJX+MuJoCo, not on the pinned flax/jax versions.

**Week-1 verification task**: a smoke test that, inside the STJ venv (JAX ≥ 0.5), instantiates every env we need via `from jaxgcrl.envs.X import Y; env = Y(backend='mjx'); env.reset(jax.random.PRNGKey(0))`. If MJX throws under JAX 0.5.x, fallback strategies in priority:

1. Upgrade Brax to the latest release supporting JAX 0.5.x and re-test.
2. Use `backend='spring'` for envs that support it (Ant, AntMaze, Humanoid, Cheetah, Pusher, Reacher — enough to tell the S and S+R parts of the story).
3. Vendor the env XMLs + environment classes into `src/stj/rl/envs/` and strip MJX-only dependencies.
4. As last resort, run data-collection in a separate venv and serialize trajectories; this is an offline fallback that loses the online-RL narrative.

Assets: JaxGCRL ships MJX XMLs in `JaxGCRL/jaxgcrl/envs/assets/`. Our `env_bridge.py` exposes `JAXGCRL_ASSET_DIR` so wrappers find them when instantiated from outside the JaxGCRL package.

### 5.6 Config system

New dataclasses mirror the existing `TrainConfig` / `VisionTrainConfig` pattern, OmegaConf-compatible for CLI overrides:

```python
@dataclass
class RLDataConfig(BaseConfig):
    env_name: str = "ant"
    backend: Optional[str] = None          # mjx / spring / generalized
    num_envs: int = 1024
    history_len: int = 32
    episode_length: int = 1001
    action_repeat: int = 1
    normalize_obs: bool = True
    obs_clip: float = 10.0
    reward_scaling: float = 1.0

@dataclass
class PPOConfig(BaseConfig):
    rollout_len: int = 128
    num_minibatches: int = 8
    k_epochs: int = 4
    clip_epsilon: float = 0.2
    value_clip_epsilon: float = 0.2
    value_coef: float = 0.5
    entropy_coef: float = 0.01
    entropy_coef_end: float = 0.001
    gae_lambda: float = 0.95
    gamma: float = 0.99
    target_kl: float = 0.015
    max_grad_norm: float = 0.5

@dataclass
class RLTrainConfig(BaseConfig):
    run_name: str = "rl-run"
    seed: int = 0
    total_env_steps: int = 100_000_000
    log_every: int = 10
    eval_every_env_steps: int = 1_000_000
    num_eval_episodes: int = 32
    compute_dtype: str = "bf16"
    param_dtype: str = "fp32"
    model: ModelConfig = field(default_factory=ModelConfig)
    optimizer: OptimizerConfig = field(default_factory=OptimizerConfig)
    scheduler: SchedulerConfig = field(default_factory=SchedulerConfig)
    ppo: PPOConfig = field(default_factory=PPOConfig)
    data: RLDataConfig = field(default_factory=RLDataConfig)
    checkpoint: CheckpointConfig = field(default_factory=CheckpointConfig)
    wandb: WandbConfig = field(default_factory=WandbConfig)
```

### 5.7 Integration with existing STJ code — zero-delta constraint

- **Models**: `BlockFactory.build(ModelConfig, rngs=rngs, block_type=...)` is reused verbatim. No edits to `src/stj/models/`.
- **Config base**: `BaseConfig.new / load / save` reused verbatim. No edits to `src/stj/config/`.
- **Checkpoint**: reuse `OrbaxManager` with a new payload schema (actor+critic nnx state + loop state). No edits to `src/stj/checkpoint/`.
- **Mechanistic probes**: reused as the "mixer capability fingerprint" for the cross-modal composition-law experiment. No changes to `scripts/mechanistic/`.

---

## 6. Experimental program

### 6.1 Experiment 1 — Primitive niche map at three scales (validates H1 and H5b)

**Variables**: env ∈ (18 envs from §4), mixer ∈ {attn, stu, mamba, attn_stu (6a6s), attn_mamba (6a6m), stu_mamba (6s6m), attn_stu_mamba (4a4s4m)}, depth ∈ {`n_layers=4`, `n_layers=8 (default)`, `n_layers=16`}.

**Fixed**: 100 M env steps (200 M on triple-compound envs), K=32 history, 5 seeds, Tier-A param budget (~500 K actor + 500 K critic) with per-(mixer, depth) d_model calibrated to hit the target.

**Output artifacts**:
1. **Primary**: 18 × 7 heatmap of IQM final return **at `n_layers=8` default** (main body figure; validates H1).
2. **Scaling stability**: a 3 × (18 × 7) panel showing niche argmax at each depth; compute per-env "argmax stability" across depths (validates H5b). Highlight envs where argmax flips with depth.
3. **Per-env depth curves**: for each (env, mixer), reward vs depth (supports H5c critical-depth claim; complementary to the focused depth sweep in §6.5).

**Metric**: IQM (inter-quartile mean) of the last 10 % of training env-steps' episode returns, with bootstrapped 95 % CI (rliable conventions).

**Runs**: 18 envs × 7 mixers × 3 depths × 5 seeds = **1890 runs**.

### 6.2 Experiment 2 — Compositional transfer (validates H3)

**Setup A — joint-primitive pretrain, compound eval**:
- Train on a primitive-env mixture (sampled per-episode) for 100 M steps.
- Evaluate zero-shot on the compound env (same episode length).
- Also fine-tune for 10 M steps on the compound env.

Three pair→compound transfers:
1. `{ant, simple_u_maze}` → `ant_u_maze` (S + R)
2. `{arm_reach, arm_grasp}` → `arm_push_hard` (R + Q)
3. `{ant, simple_u_maze, arm_grasp}` → `ant_ball_big_maze` (S + R + Q)

**Setup B — compound oracle**: train directly on the compound env for 100 M steps. Provides the upper bound for each mixer.

**Transfer gap metric**: `(compound_reward_transferred − compound_reward_random) / (compound_reward_oracle − compound_reward_random)`.

**Hypothesis to test**: hybrid mixers close ≥ 30 % more of the transfer gap than the best single mixer on ≥ 2 of 3 transfer tasks.

**Runs**: (3 pairs × 7 mixers × 5 seeds × 2 settings [A, B]) + (3 joint-pretrain × 7 × 5) + (3 compound oracles × 7 × 5) = 315 runs. (Reduced from 630 in earlier draft; seeds dropped from 10 to 5 to fit the expanded scaling program in timeline.)

### 6.3 Experiment 3 — Predictive composition law (validates H2)

Three-step protocol:

**Step 1 — Mixer capability fingerprint.** Two fingerprints per mixer:
- **RL fingerprint**: train the mixer as a PPO policy on each of 6 synthetic primitive probe envs (§6.3a below). Record final reward per probe. Yields a 6-dim vector per mixer.
- **LM fingerprint**: the mixer's accuracies on the existing 27 STJ mechanistic probes (already computed; results in `mechanistic_accuracy.csv`). Yields a 27-dim vector per mixer.

**Step 2 — Env primitive profile.** For each main JaxGCRL env, assign a 3-dim (S, R, Q) primitive weight vector manually (from §4 taxonomy). Cross-check by regressing `reward(env, mixer)` against hand-labels to estimate weights empirically; compare hand vs. fitted labels.

**Step 3 — Composition law regression.** Fit

```
reward(env, mixer) = g( sum_p env_profile[p] * mixer_fingerprint[p] )
```

where `g` is a simple MLP (two hidden layers) or a power-law. Train on 13 envs, evaluate on the 5 held-out compound envs. Target R² ≥ 0.75 on held-out.

**Step 4 — Prescription test.** For each held-out env, predict the argmax mixer from fingerprint + profile only. Compare to empirical argmax. Target: ≥ 60 % top-1 accuracy, ≥ 85 % top-2.

**Runs**: (6 probes × 7 mixers × 5 seeds) + regression fitting (free) = 210 runs.

#### 6.3a Synthetic RL probe envs

Six lightweight Brax envs (or pure-JAX MDPs if Brax is slow for this) isolating one primitive each:

- `probe_spectral_track`: agent outputs action = a scalar; reward = `-(action - sin(2π f t + φ))^2` with f ∈ [0.5, 3] Hz sampled per episode, φ ∼ U[0, 2π]. Tests spectral capability.
- `probe_spectral_multi`: target = sum of 2–3 sinusoids. Harder spectral.
- `probe_retrieval_cue`: 4 distinct cue observations flashed at steps {0, 10, 20, 30}; a "query" cue is re-shown at step 100; agent must replay the action taken when the query cue was first seen. Tests retrieval.
- `probe_retrieval_landmark`: a navigation toy (simple 2-D point) where the goal position is indicated by a landmark at episode start. Tests retrieval.
- `probe_state_integrate`: observation is velocity (signed scalar); reward depends on `|integrated_position − target|`. Tests sequential state.
- `probe_state_count`: observation is a random sequence of +1/−1 indicators; reward depends on correct running-count parity. Tests sequential state.

Each probe: 5 M env steps, 128 parallel envs, same Tier-A policy. Total: 6 × 7 × 5 = 210 runs × ~3 min = ~11 GPU-hours.

### 6.4 Experiment 4 — Mechanistic specialization (validates H4)

Single checkpoint analysis (no extra training). Use best 4a4s4m hybrid checkpoint per relevant env.

- **STU filter FFT** on Humanoid checkpoint. Compute the effective filter `F(t) = phi[:, :num_eigh] @ filter_proj` (shape `(seq_len, d_model)`). FFT along the time axis, average magnitude over `d_model`. Plot against frequency. Overlay empirical gait frequency histogram from rollout (FFT of foot-contact signals or joint angles). Expect peak alignment in 1–3 Hz.
- **Attention pattern** on AntMaze checkpoint. Extract attention matrices from the attention branch. For each rollout, mark timesteps where the agent is < 1 m from a wall corner. Compute mean attention-to-history-position at those timesteps. Expect peaked distributions at landmark-proximal history frames.
- **Branch ablation**. For each of the four categories {S, R, Q, compound}, evaluate the trained hybrid with each branch zeroed (output of that branch = 0). Report reward drop. Prediction: zeroing STU drops S-env reward > drop on R-env reward; zeroing attention drops R-env reward > S-env; zeroing Mamba drops Q-env reward > S-env.

**Runs**: 3 checkpoints × 3 analyses × 5 eval seeds = ~45 eval rollouts (not training).

### 6.5 Supporting experiments and scaling studies

- **History-length K sweep**: K ∈ {8, 16, 32, 64, 128} on `brax_ant` and `humanoid_u_maze` with attn and stu. 2 envs × 2 mixers × 5 K × 5 seeds = 100 runs. Fix K before launching the main sweep.
- **Per-mixer width-vs-depth Pareto (H5a, headline scaling finding)**: at fixed Tier-A params (~500 K actor), sweep 5 iso-param allocations `(d_model, n_layers) ∈ {(256,2), (128,4), (96,8), (72,16), (48,32)}` on 5 envs (brax_ant, humanoid, ant_big_maze, arm_push_hard, arm_binpick_hard) × 7 mixers × 3 seeds. Gives a per-mixer Pareto frontier. **525 runs**. Primary result: a per-mixer (d_model, n_layers) Pareto plot with distinct frontier shapes.
- **Critical-depth per mixer (H5c)**: `n_layers ∈ {2, 4, 8, 16, 32}` on 3 hard envs (humanoid_u_maze, ant_big_maze, arm_binpick_hard) × 7 mixers × 3 seeds. **315 runs**. Locates each mixer's critical depth per env and tests whether STU's critical depth on S-envs is smaller than attention's (H5c).
- **Param-budget sweep (Tier-B scaling appendix)**: Tier-B (~5 M per actor) on 3 envs × 7 mixers × 3 seeds = 63 runs. Compares scaling exponents from 500 K to 5 M; complements the width-depth Pareto.
- **CRL-with-mixers** (promoted from appendix to main body, §6.6 below).
- **Baseline-reproduction sanity check**: reproduce Wang et al. 2025's Humanoid CRL-depth-4 (~12.6 success) and CRL-depth-64 (~649 success) numbers (on their exact env pin: `brax==0.10.1`, `mjx==3.2.6`) within ±20 %. This is a **week-1 gate** and anchors our implementation to published numbers. ~30 runs (5 seeds × 2 depths × 3 envs, incl. Humanoid, Ant Big Maze, Arm Push Easy).

### 6.6 Experiment 6 — CRL with mixer families on Wang et al. 2025's env set (validates H1 and H5 under the scalable algorithm)

**Motivation.** PPO is the clean single-scale workhorse in our main body. CRL is the only algorithm Wang et al. 2025 show to scale with depth on JaxGCRL. Running the niche map under CRL demonstrates that our per-mixer findings are *not* a PPO artifact, and gives direct numerical comparability to their published results.

**Setup.** 7 mixers × 10 envs (Wang et al.'s set: ant_big_maze, ant_hardest_maze, arm_binpick_hard, arm_push_easy, arm_push_hard, humanoid, humanoid_big_maze, humanoid_u_maze, ant_u4_maze, ant_u5_maze) × 2 depths (`n_layers ∈ {4, 16}`, corresponding to their depth 16 and 64) × 3 seeds = **420 runs**. Per-env success metric = time steps near goal (Wang et al. convention).

**Output**: a 10 × 7 × 2 grid of CRL success rates. Cross-validate against PPO niche map on the 8 envs in common; compute Spearman correlation of per-env argmax rankings between algorithms.

**Falsifiable target (H1 transfer).** ≥ 50 % of shared envs have the same argmax mixer under PPO and CRL.

**Total runs across experiments**: ~3928. See §8.

---

## 7. Pilot protocol (week-1 / week-2 gate)

Before committing to the full ~3900-run program, complete this minimal pilot:

1. Build `env_bridge`, `history.py`, `policy.py` minimal path (attention only). Stand up PPO on `brax_ant`. **[Done as of day 5.]**
2. **PPO sanity**: reach 3000+ IQM reward on `brax_ant` in 10 M steps with attention + Tier-A at `n_layers=8`. Anchors our PPO infrastructure to the published Brax PPO baseline. **[Partially done: we have 3900 IQM at `n_layers=2` with Brax-matched hyperparams; re-validate at `n_layers=8`.]**
3. **CRL reproduction (week 1.5 gate)**: port a minimal CRL trainer to our codebase, reproduce Wang et al. 2025's Humanoid depth-4 CRL number (≈ 12.6 success) and depth-16 CRL number within ±20 % at their env pin (`brax==0.10.1`, `mjx==3.2.6`). Locks our CRL arm to their published numbers.
4. **Mixer coverage**: all 7 mixers × `brax_ant` × 3 seeds × 10 M steps at `n_layers=8`. Verifies full mixer set trains cleanly at default scale.
5. **Multi-env, multi-category pilot**: 3 envs spanning categories — `brax_ant` (S), `humanoid_u_maze` (S+R), `arm_grasp` (Q, dense_reward) — × 7 mixers × 3 seeds × 10 M steps. 63 runs.
6. **Single-mixer width-depth micro-sweep**: on `brax_ant` only, attn mixer, 5 iso-param (d_model, n_layers) allocations × 3 seeds. 15 runs. Sanity-check that the width-depth Pareto experiment (§6.5) can distinguish allocations within seed noise; if not, we increase seed count before committing 525 runs to H5a.

**Go criteria** (at the 3-seed level with non-overlapping 1-std intervals counting as "holds"):
- ≥ 3 of 4 directional H1 predictions hold:
  - STU ≥ attn on a locomotion env (`brax_ant` or `humanoid`).
  - Attn ≥ STU on a navigation env (`humanoid_u_maze`).
  - Mamba ≥ attn on a manipulation env (`arm_grasp`).
  - 4a4s4m hybrid within 10 % of best single-mixer on `humanoid_u_maze`.
- ≥ 1 of 3 scaling-law predictions show differential behavior:
  - At least one mixer-pair (e.g. attn vs stu) has a statistically different Pareto allocation on `brax_ant` (H5a).

**No-go action**: investigate in this order: depth too low (go to `n_layers=16`), K too small, param budget too small (try Tier-B), entropy bonus too high, log_std init wrong, obs normalization broken. Max 3 days of debugging. If unresolved, pivot to ICLR 2027 timeline (see §9 fallback) — or pivot main body from PPO to CRL (Wang et al.'s scalable algorithm, our §6.6 sweep becomes the main body).

---

## 8. Compute plan (H200)

**H200 throughput assumptions** (to be verified in week 1):
- Brax+MJX at 1024 envs in parallel, bf16 compute: ~1.0 M env-steps/sec for Ant-scale policies; ~0.6 M for Humanoid-scale (larger obs/action).
- Expect 1.3–1.6 × speedup vs H100 on typical JAX workloads.

**Per-run cost estimate**:
- 100 M env steps × 0.8 M steps/sec average ≈ 125 sec compute + JIT overhead ≈ 5–10 min per run on a single H200.
- Triple-compound 200 M-step runs: ~15–20 min each.

**Run accounting** (seeded 10 instead of 5 because compute is free):

| Experiment | Runs | Avg wall / run | Total GPU-hours |
|---|---:|---:|---:|
| Exp 1 niche map (PPO × 3 depths, §6.1) | 1890 | 20 min | 630 |
| Exp 2 compositional transfer (§6.2) | 315 | 25 min | 131 |
| Exp 3 probes (§6.3) | 210 | 5 min | 18 |
| K-length sweep (§6.5) | 100 | 15 min | 25 |
| **Width-vs-depth Pareto (H5a, §6.5)** | **525** | **25 min** | **220** |
| **Critical-depth per mixer (H5c, §6.5)** | **315** | **30 min** | **160** |
| Tier-B param-budget sweep (§6.5) | 63 | 40 min | 42 |
| **CRL-with-mixers main body (§6.6)** | **420** | **60 min** | **420** |
| Mechanistic analysis (§6.4; eval only) | ~60 | 10 min | 10 |
| Baseline repro (PPO + CRL @ d=4, d=16/64) | ~30 | 30 min | 15 |
| **Total** | **~3928** | — | **~1671 GPU-hours** |

**Cluster math.** On 10× H100/H200 in parallel (typical steady-state assumption for the ailab / PLI clusters): 1671 / 10 = ~167 wall-hours = **~7 days** to clear the sweep. Plus JIT overhead, failures, re-runs → budget **10-11 days** for experiments end-to-end. This leaves ~15 days for infra (week 1-2), writing, figures, and revisions.

**Practical sweep cadence.** SLURM per-user submit cap is ~25 concurrent jobs. We write a thin `submit_with_polling.sh` helper that keeps the queue topped up at 22-24 pending jobs, so 10 runners can stay saturated without hitting the QOS wall. See `scripts/rl/slurm/submit_with_polling.sh`.

**Storage**: checkpoints every 25 M steps + trajectories ≈ 400 MB/run × 3928 runs ≈ 1.6 TB. Fits on `/scratch/gpfs/EHAZAN/` (> 5 TB free).

**W&B organization**:
- Project: `stj-rl-compositional`.
- Groups: `niche-map`, `compositional`, `probes`, `k-sweep`, `width-depth-pareto`, `critical-depth`, `tier-b`, `crl-mixers`.
- Tags: env, mixer, seed, tier, depth, width. Full config logged per run.

---

## 9. Timeline (5 weeks to NeurIPS 2026 submission)

Assumes kickoff Monday 2026-04-20, submission target Friday 2026-05-22. Today is 2026-04-19 (pre-kickoff day 0). Aggressive parallel compute is the enabler.

### Week 1 (Apr 20–26): infrastructure bringup + pilot
- **Mostly done as of day 5 (pre-kickoff sprint):** `env_bridge` (Brax + JaxGCRL), `history`, `policy` (all 7 mixers), `ppo_trainer` (flax.nnx with KL early stop + mamba v2), config system, Tier-A param calibration, SLURM templates. 53 passing tests. Brax-ant 50M PPO hits 2870 IQM at `n_layers=2` with Brax-matched hyperparams.
- **To do this week:**
  - Re-validate PPO at `n_layers=8` default on `brax_ant` (gate: ≥ 3000 IQM at 10 M steps).
  - Port minimal CRL trainer alongside PPO. Reproduce Wang et al. 2025's Humanoid depth-4 (~12.6) and depth-16 (~150-300) success numbers ± 20 % at their env pins (`brax==0.10.1`, `mjx==3.2.6`).
  - Launch K-length sweep and width-vs-depth micro-sweep (pilot scale).
- **Gate**: PPO ≥ 3000 on brax_ant at `n_layers=8`; CRL reproduces published numbers ±20 %.

### Week 2 (Apr 27–May 3): pilot + launch main niche map
- Run 3-env × 7-mixer × 3-seed pilot at `n_layers=8` (§7). Verify 3-of-4 H1 directional predictions.
- **Go/no-go gate at day 10.**
- Immediately launch the 3-depth niche map (§6.1): 1890 runs. Budget 3-4 days of parallel SLURM wall to complete.
- Parallel: build the width-vs-depth Pareto config grid and synthetic probe envs.

### Week 3 (May 4–10): scaling experiments + compositional
- Launch width-vs-depth Pareto (525 runs, §6.5).
- Launch critical-depth-per-mixer (315 runs, §6.5).
- Launch compositional transfer (315 runs, Exp 2).
- Launch probes (210 runs, Exp 3).
- First-pass figures: niche map heatmap (H1), Pareto frontiers (H5a), depth curves (H5c).

### Week 4 (May 11–17): CRL main-body sweep + mechanistic + composition-law fit
- Launch CRL-with-mixers (420 runs, §6.6) on Wang et al.'s env set.
- Run mechanistic analyses (Exp 4): STU FFT, attention peaks, branch ablations on ~12 hybrid checkpoints.
- Fit composition-law regression on primitive-env results; evaluate on held-out compound envs.
- Second-pass figures and tables. Draft §1-§4 of the paper.

### Week 5 (May 18–22): paper writing + resubmits + submit
- Finish paper draft. Sections written in parallel: intro, related work, methods, experiments, discussion.
- Rerun any ambiguous cells with +2 seeds (budget 100 extra runs).
- Final figure polishing; all numbers into a single reproducibility JSON.
- Submit.

**Fallback to ICLR 2027 (Oct 2026 deadline)**: triggered if week-2 go/no-go fails, or week-4 niche map disagrees with H1 on > 50 % of envs at `n_layers=8`, or CRL reproduction misses published numbers by > 50 %. Fallback plan: 5 additional months = (a) larger K sweep, (b) port SAC/SAC+HER comparisons, (c) Tier-B scaling, (d) deeper mechanistic analysis, (e) audio modality as a second non-LM spectral testbed to bolster cross-modal claim.

---

## 10. Risks and mitigations

| Risk | Likelihood | Impact | Mitigation |
|---|---|---|---|
| Brax/MJX incompatible with JAX ≥ 0.5 | Medium | High | Week-1 verification; upgrade Brax; fallback to spring backend or vendored envs. |
| Mixer gap too small online (K too short, or MLP-trivialization) | Medium | High | History-length sweep first; Tier-B param budget; recurrent-style last-state readout as alternative to last-token pooling. |
| High seed variance in RL washes out niches | High | Medium | 5 seeds default; IQM + bootstrapped 95 % CI; increase to 8-10 seeds on ambiguous cells (identified post-hoc from CI overlap). |
| Compositional transfer fails for all mixers (H3) | Medium | Medium | Paper pivots to "compositional RL is open; here's a clean benchmark + taxonomy + negative result"; still publishable. |
| H1 directions disagree with hypothesis (e.g., attention beats STU on Ant) | Medium | High | Investigate mechanistically; either revise the taxonomy (data-driven primitive labels) or accept that the mapping is more nuanced and report empirical primitive categories. |
| Composition-law R² too low | Medium | Medium | Try per-env-category regression; use 27-dim LM fingerprint instead of 6-dim RL fingerprint; report both. |
| PPO hyperparameter sensitivity | Medium | Medium | Fix hyperparameters once via the Ant baseline reproduction; do not per-env tune (that's a confound). Report per-env HP sensitivity in appendix. |
| H200 / cluster contention | Low | Low | Compute is generous; plan absorbs ~2× re-run overhead. |
| Env bug or undocumented behavior in JaxGCRL | Medium | Low-medium | Cross-reference published JaxGCRL curves; test env reset/step consistency. |
| STU filter FFT analysis (H4) doesn't show peaks | Medium | Medium | Still a paper even without H4; it's the weakest claim. Alternative: show attention-pattern evidence instead. |
| **PPO doesn't scale with depth on JaxGCRL** (Wang et al. 2025 showed SAC/TD3/HER don't) | **High** | **Medium** | **3-depth niche map (§6.1) + per-mixer critical-depth sweep (§6.5) characterize scaling directly. If PPO saturates early, we document per-mixer saturation as an H5 finding (an empirical scaling-law claim), not as a PPO failure. CRL main-body sweep (§6.6) provides a side-by-side.** |
| **Our PPO numbers look weak vs Wang et al.'s CRL numbers** | **High** | **Low** | **CRL-with-mixers sweep (§6.6) puts us on their algorithm and their env pins. We never directly compare PPO-humanoid to CRL-humanoid — cross-algorithm comparability is out of scope.** |
| **Reviewer asks "why not CRL in main body?"** | **Medium** | **Low** | **CRL IS in the main body (§6.6, ≥ 1/3 of experiments section). PPO is the scale-fixed control that isolates the mixer effect from the scaling effect.** |
| **Critical-depth emergence obscures our mixer rankings** (different mixers may have different critical depths) | Medium | Medium | 3-depth niche map catches this directly. If STU's critical depth on Humanoid < attn's, that IS our H5c story. Reframe as "mixer choice determines critical depth". |
| **Per-mixer Pareto frontiers don't differ (H5a fails)** | Medium | Medium | The frontier SHAPE is the finding; if frontiers coincide across mixers, H5a becomes a null result that still constrains theory. Backup: we have H5b (cross-scale niche stability) and H5c (critical-depth differentiation) as separate scaling claims. |
| **~3900-run program won't fit in 5 weeks** | Medium | High | Cluster math has ~15 days of headroom under a 10-GPU steady-state assumption. If queue throughput falls below ~5 jobs in flight, we prioritize: niche map × 1 depth (630 runs) + CRL sweep (420 runs) + compositional (315 runs) + probes (210 runs) = 1575 core runs. The scaling experiments (H5a, H5c) are the flex budget — they can shrink to 100 pilot runs if needed. |

---

## 11. Success criteria / go-no-go gates

- **End of week 1 (two sub-gates)**:
  - (a) Attention PPO on `brax_ant` at `n_layers=8` reaches ≥ 3000 IQM at 10M env steps (published Brax PPO territory). *Gate: pass required.*
  - (b) Our CRL implementation reproduces Wang et al. 2025's reported depth-4 AND depth-16 numbers on Humanoid and Ant Big Maze within ±20 %. *Gate: pass required for §6.6 main-body CRL sweep.*
- **End of week 2**: ≥ 3/4 pilot H1 directional predictions hold + ≥ 1/3 H5a scaling predictions hold, all at 3 seeds. *Gate: pass required.*
- **End of week 3**: 3-depth niche map (Exp 1) complete; ≥ 75 % of H1 per-env predictions match empirical argmax at `n_layers=8` default; cross-scale niche stability (H5b) holds on ≥ 70 % of envs. *Gate: soft; failure triggers empirical-taxonomy pivot and reframe as "mixer-scale interaction" story.*
- **End of week 4**: Composition-law regression R² ≥ 0.60 on held-out envs; compositional-transfer H3 hits target on ≥ 2/3 pairs; CRL-with-mixers sweep (§6.6) shows same per-env mixer argmax as PPO on ≥ 50 % of shared envs; per-mixer Pareto frontiers (H5a) show at least one mixer-pair with statistically different argmax allocations. *Gate: soft; failure triggers partial-result narrative or ICLR fallback.*
- **End of week 5**: Paper submitted.

---

## 12. Deliverables

- **Paper**: ≤ 9 main-body pages + appendix, NeurIPS format.
- **Code release** under `src/stj/rl/` and `scripts/rl/`, plug-in compatible with the existing STJ codebase. Apache-2.0.
- **Trained-policy zoo**: best checkpoint per (env, mixer, seed-median) pair. Stored on HuggingFace.
- **Benchmark release**: the 6 synthetic primitive probe envs + primitive-profile labels for the 18 JaxGCRL envs.
- **Composition-law artifact**: fitted regression coefficients + reproducible evaluation script + the raw `(env, mixer, seed) → reward` table.
- **W&B public report**: interactive niche-map and transfer curves.

---

## 13. Paper outline (9 pages main)

Paper structured around **three interlocking contributions**: (I) a primitive-niche map, (II) per-mixer scaling laws, (III) a composition law that unifies them. Each supports the others.

1. **Introduction** (1.0 pages). Architecture proliferation; no predictive theory. Wang et al. 2025 gave one scaling law (for MLP + CRL); we give per-mixer scaling laws + niche map + composition law. Three contributions headline.
2. **Related work** (0.75 pages). Decision-Transformer line; transformers-for-RL; hybrid mixers in LM; compositional RL; interpretability; **depth-scaling RL (Wang et al. 2025) as the direct comparison**.
3. **Primitive decomposition and mixer families** (1.0 pages). Definitions of S/R/Q primitives; taxonomy of 18 envs (Figure 1 = env grid with primitive labels); the 7 mixer families.
4. **Methods** (1.25 pages). PPO + CRL with mixer-history policies; `BlockFactory`; history buffer; param-matched width-depth allocation (Figure 2 = architecture diagram).
5. **Experiments** (3.5 pages), structured as three contributions:
   - **5.1 Contribution I — Niche map (H1, H5b).** Figure 3: 18 × 7 heatmap at `n_layers=8`. Figure 4: niche stability across 3 depths. Table 1: per-env winners.
   - **5.2 Contribution II — Per-mixer scaling laws (H5a, H5c).** Figure 5: per-mixer width-vs-depth Pareto frontiers (4 mixers × 5 allocations × 5 envs). Figure 6: critical-depth curves per mixer on 3 hard envs. Table 2: fitted scaling exponents per mixer.
   - **5.3 Contribution III — Composition law (H2, H3).** Figure 7: compositional transfer gaps. Figure 8: composition-law predicted vs actual on held-out envs. Table 3: prescription top-1/top-2 accuracy.
   - **5.4 Mechanistic specialization (H4).** Figure 9: STU filter FFT overlaid on gait histogram. Figure 10: attention peaks on AntMaze. Table 4: branch-ablation drop matrix.
   - **5.5 CRL companion (§6.6).** Figure 11: per-mixer CRL success rate on Wang et al.'s 10 envs at two depths; PPO-vs-CRL argmax agreement.
6. **Discussion & limitations** (0.5 pages). When does the composition law hold? When does it fail? Cross-modal universality (LM probes → RL niche).
7. **Conclusion** (0.25 pages).

**Appendix** (unbounded): hyperparameter tables; per-env learning curves (1890 = 18 × 7 × 3 depths × 5 seeds — aggregated to 126 curves per depth); K-length sweep; Tier-B param scaling; full CRL results on all 10 envs × 2 depths; branch ablation matrix per env; physics-version delta (`brax==0.12.1` vs `0.10.1`); PPO and CRL implementation details; exact compute accounting; reproducibility JSON for all figures.

---

## 14. Open research decisions (to lock before week-1 kickoff)

Recommended defaults in bold; I'll proceed with these unless overridden.

1. **Algorithm**: **PPO for the main niche map and scaling experiments** (fixed-scale mixer comparison, fast) and **CRL for the companion sweep §6.6 on Wang et al.'s env set** (scalable algorithm, direct comparability to their published numbers). Both in main body.
2. **History length K**: **pilot at K=32**; sweep K ∈ {8, 32, 128} on 2 envs; lock for main sweep.
3. **Pooling**: **last-token readout**. Alternative (mean) logged as an ablation.
4. **Param budget**: **Tier-A (~500 K actor + 500 K critic)** for main; **Tier-B (~5 M) as §6.5 scaling appendix** on 3 envs × 7 mixers × 3 seeds.
5. **Network depth**: **`n_layers=8` default** (≈ Wang et al.'s depth 32, past critical for most envs). **Niche map run at 3 depths `{4, 8, 16}` (§6.1)** for cross-scale stability (H5b). **Critical-depth sweep `{2, 4, 8, 16, 32}`** on 3 hard envs (§6.5) for H5c.
6. **Width-vs-depth Pareto**: **5 iso-param allocations** `(d_model, n_layers) ∈ {(256,2), (128,4), (96,8), (72,16), (48,32)}` on 5 envs × 7 mixers × 3 seeds for H5a (§6.5).
7. **Architectural block**: **RMSNorm + SwiGLU + per-block residual** (aligned with Wang et al. 2025 ablations showing LayerNorm + Swish + residual are jointly necessary for depth scaling; SwiGLU ⊇ Swish).
8. **Goal conditioning**: **keep obs = [state, goal]** — goal retrieval is itself part of the primitive decomposition.
9. **Env set**: **18 envs** per §4, including the 10-env overlap with Wang et al. 2025 (ant_big_maze, ant_hardest_maze, arm_binpick_hard, arm_push_easy, arm_push_hard, humanoid, humanoid_big_maze, humanoid_u_maze, ant_u4_maze, ant_u5_maze). Add `ant_u4_maze` / `ant_u5_maze` to LEGAL_ENVS if not already exposed via `maze_layout_name`. Plus the Brax native envs (brax_ant, brax_humanoid, brax_halfcheetah, …) for PPO baseline comparability.
10. **Probe envs (synthetic)**: **Brax-based, 6 probes** per §6.3a.
11. **Seeds**: **5 per config default** (down from 10, to fit the 3-depth niche map in timeline); **8-10** on ambiguous cells after week-3 inspection.
12. **Episode length**: **1001** (JaxGCRL convention).
13. **Eval protocol**: **IQM + bootstrapped 95 % CI** (rliable). Mean ± std logged but not headline.
14. **LM fingerprint inclusion**: **yes** — compute the cross-modal composition-law fit using the existing mechanistic-probe CSVs. Core paper or appendix decided after the RL fit is in.
15. **Reward / obs normalization**: **running stats on obs, no reward scaling** by default; report sensitivity in appendix.
16. **Library pins**: **mirror Wang et al. 2025 (`brax==0.10.1`, `mjx==3.2.6`) for the §6.6 CRL sweep** so reproduction is apples-to-apples. For the PPO main body (§6.1, §6.5) we use newer pins (`brax==0.12.1`, `mujoco==3.2.7`) that are JAX≥0.5 compatible; report the physics-version delta explicitly per Wang et al.'s Fig. 3.

---

## 15. Reproducibility and statistics standards

- **Seeds**: report 5 independent seeds per config by default (8-10 on ambiguous cells post-hoc). Seed the (policy init, env reset, exploration noise) trio independently.
- **Statistics**: IQM of the last 10 % of training steps, bootstrap 95 % CI, per rliable (Agarwal et al. 2021). No bare "mean ± std of final reward" headlines.
- **Tie-breaking**: if two mixers' CIs overlap, the comparison is called a tie. Don't claim a winner.
- **Compute accounting**: W&B logs env-steps/sec per run; paper appendix reports total GPU-hours per table cell.
- **Checkpoints**: save final + best; keep top-3 per config.
- **Code release**: one-command reproduction via `scripts/rl/reproduce_niche_map.sh` etc.; tested on a fresh clone before submission.
- **Randomness audit**: all seeds derived deterministically from a single `base_seed` config field; config YAMLs saved per run.

---

## 16. Kickoff checklist (status as of day 5, pre-kickoff sprint)

- [x] Confirm NeurIPS 2026 target date.
- [x] Cluster account + GPU quota (ailab partition, ~25 submit-cap).
- [x] W&B project `stj-rl-compositional` (created).
- [x] `src/stj/rl/env_bridge.py` (Brax + JaxGCRL), `history`, `policy`, `ppo_trainer`, `evaluator`, `normalizer`, `losses`, `rollout`.
- [x] 53 passing tests (config, history, policy, losses, smoke).
- [x] SLURM templates + submitter helpers.
- [x] mamba_version=2 + per-epoch KL early stopping + Tier-A d_model recalibration.
- [x] Mini-pilot on 3 seeds × brax_ant × 7 mixers at `n_layers=2` (data in hand; re-run at `n_layers=8` forthcoming).
- [ ] **PR: depth bump to `n_layers=8` default + re-run arch pilot.**
- [ ] **PR: CRL trainer (port from Wang et al. 2025's approach); reproduce Humanoid depth-4 + depth-16 numbers ±20 % on their env pins.**
- [ ] **PR: add `ant_u4_maze`, `ant_u5_maze` to `env_bridge.LEGAL_ENVS`.**
- [ ] **PR: `configs/rl-depth/` (3-depth niche map), `configs/rl-width-depth/` (H5a Pareto), `configs/rl-crl/` (§6.6 configs with Wang et al. env pins).**
- [ ] **PR: `scripts/rl/slurm/submit_with_polling.sh` (keeps SLURM queue topped up at 22-24 to avoid QOS cap on the 4500-run program).**
- [ ] **PR: per-mixer d_model calibration at `n_layers=8` and at each iso-param allocation; target ±5 % of 500K actor.**
- [ ] End-of-week-1 gate review (PPO ≥ 3000 IQM + CRL repro ±20 %).
- [ ] End-of-week-2 go/no-go review (H1 pilot + H5a sanity).

---

## 17. What I need from you to kick off

1. Sign-off on **H1–H5 as the claims to pursue** (updated: H5 = per-mixer scaling laws).
2. Confirm defaults in §14 or specify overrides — in particular:
   - `n_layers=8` default (up from 4 in previous draft).
   - 5 seeds default (down from 10 in earlier draft, to fit the 3-depth niche map).
   - Width-vs-depth Pareto allocations (§5.3 table).
3. Confirm NeurIPS 2026 as the deadline (or relax to ICLR 2027 if the expanded scope looks infeasible).
4. W&B entity name for logging (if different from personal account).
5. Any envs you want to add or drop from the 18-env taxonomy or the Wang et al. 10-env overlap.

Once these are set, I'll execute the week-1 sprint: env bridge, history buffer, minimal PPO-attn, and the Ant baseline-reproduction gate. End-of-week-1 and end-of-week-2 reviews will surface any pivots before we commit compute to the 2150-run program.

— plan authored 2026-04-16
