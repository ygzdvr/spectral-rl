# 1000 Layer Networks for Self-Supervised RL: Scaling Depth Can Enable New Goal-Reaching Capabilities

**arXiv:** 2503.14858  •  **Venue:** NeurIPS 2025 (Oral)  •  **Authors:** Kevin Wang, Ishaan Javali, Michał Bortkiewicz, Tomasz Trzciński, Benjamin Eysenbach (Princeton + Warsaw UT).

Note: this is the **Eysenbach lab + Bortkiewicz (original JaxGCRL authors)** — essentially the canonical "scaling" paper on the same benchmark we use.

---

## TL;DR

Scaling **network depth** of the **Contrastive RL (CRL)** algorithm from the standard 4 MLP layers to **64–1024** layers yields **2×–50×** performance gains on JaxGCRL's goal-conditioned locomotion/navigation/manipulation tasks — with emergent, qualitatively new behaviors at specific critical depths. Performance does not scale smoothly; it jumps at critical thresholds (e.g., 8 layers for Ant Big Maze, 64 for Humanoid U-Maze). **Depth scaling does NOT work for SAC/SAC+HER/TD3+HER/GCBC/GCSL**, only for self-supervised CRL. It also does NOT transfer to the offline setting.

---

## Setting and algorithm

- **Goal-conditioned sparse-reward MDP**: policy π(a|s,g) with r=1 at goal, r=0 otherwise. Reward = probability of reaching goal next step.
- **Contrastive RL (CRL)**, Eysenbach 2022: InfoNCE objective classifies whether (s,a,g) come from same trajectory.
- Critic is an L2-distance between embeddings: `f(s,a,g) = ||φ(s,a) − ψ(g)||₂`
- Policy is trained to maximize the critic.
- Implicit hindsight relabeling is baked into the objective.

**Why CRL scales where SAC doesn't (authors' framing):** InfoNCE is a *classification* objective (cross-entropy over batch negatives), analogous to how CV/NLP scaling works. TD-based regressors face the usual instabilities. This is a second piece of evidence for the Farebrother et al. "stop regressing, start classifying" thesis.

---

## Architecture (key recipe)

Each actor and each of the two critic encoders uses:
- **Residual blocks of 4 Dense layers** (Dense → LayerNorm → Swish, repeated 4 times, then residual add)
- Residual connection applied **after** the final activation of the block (not the original He-15 style)
- Depth = total Dense layers = 4 × (number of blocks)
- Width = 256 default (hidden dim)

Ablated critical components (all jointly required):
- **LayerNorm** — without it, scaling fails
- **Swish** — ReLU fails to scale
- **Residual connections** — without them, scaling fails
- Residual block size of 4 beats 2, 3, 8 empirically

---

## Headline results (Table 1 in paper)

Depth 4 → 64 gains on 10 JaxGCRL envs:

| Task | Obs dim | D=4 | D=64 | Gain |
|---|---:|---:|---:|---:|
| Arm Binpick Hard | 17 | 38 | 219 | 5.7× |
| Arm Push Easy | 17 | 308 | 762 | 2.5× |
| Arm Push Hard | 17 | 171 | 410 | 2.4× |
| Ant U4-Maze | 29 | 11.4 | 286 | 25× |
| Ant U5-Maze | 29 | 0.97 | 61 | 63× |
| Ant Big Maze | 29 | 61 | 441 | 7.3× |
| Ant Hardest Maze | 29 | 215 | 387 | 1.8× |
| Humanoid | 268 | 12.6 | 649 | 52× |
| Humanoid U-Maze | 268 | 3.2 | 159 | 50× |
| Humanoid Big Maze | 268 | 0.06 | 59 | 1051× |

Gains scale with **observation dimensionality** — humanoid (268-dim obs) benefits most. Humanoid U-Maze continues improving even at **1024 layers** (just critics; actor capped at 512 to avoid loss explosion).

---

## Key experimental findings

1. **Width helps, but depth helps more.** At fixed compute, doubling depth to 8 (w=256) beats w=2048 (d=4) on Humanoid. Depth advantage widens with obs dim.
2. **Actor and critic both matter** (contra Lee/Nauman who said "only scale critic"). Per-env: Ant Big Maze wants actor, Arm Push Easy wants critic, Humanoid needs both.
3. **Deep nets unlock batch-size scaling.** At d=4, larger batch gives ~0 improvement. At d=64, bigger batches compound with depth.
4. **Critical depth = emergence.** Performance curves show sharp jumps (not smooth scaling), at env-specific thresholds. Qualitatively distinct policies appear: d=4 humanoid "throws itself", d=16 walks upright, d=256 vaults walls.
5. **Better representations.** Deep critics learn **topology-aware** Q-values that follow maze walls; shallow critics rely on Euclidean proxy. PCA of state-action embeddings: deep nets spread representations along successful trajectories; shallow nets cluster them.
6. **Partial "stitching" emerges.** On modified Ant U-Maze where training is restricted to ≤3-unit start-goal pairs, depth-64 partially generalizes to unseen 6-unit pairs; depth-4 fails.
7. **Exploration + expressivity are synergistic.** "Collector" experiment: train deep vs shallow learner from a shared replay buffer. Deep collector → deep learner beats shallow learner (data constant). Shallow collector → both learners tie (poor data coverage limits). Depth helps *both* the exploration and the fit.
8. **Only CRL scales.** Depth scaling explicitly fails for SAC, SAC+HER, TD3+HER, GCSL, GCBC. GCBC is the only non-CRL method with modest scaling (only on arm manipulation).
9. **Offline setting: doesn't scale.** Preliminary OGBench experiments show no benefit from depth in offline CRL. Open problem.
10. **Quasimetric (MRN) architectures also scale** with depth — scaling isn't tied to Euclidean embeddings specifically.

---

## Wall-clock costs

Depth scales wall-clock approximately linearly past a point. On a single GPU for Humanoid U-Maze:
- d=4: 3.2 hr
- d=64: 17.3 hr
- d=256: 74 hr
- d=1024: 134 hr

Per-env wall (all 10 envs, d=64): 10-50 hr each. For the full 10 envs × d ∈ {4,8,16,32,64}, that's roughly 500 GPU-hours.

---

## Hyperparameters

Uses JaxGCRL defaults: `num_envs=1024`, batch_size varies per env, `mjx==3.2.6 + brax==0.10.1` (specific pin for reproducibility — newer versions show different physics). Replay buffer, hindsight future relabeling rate β, discount γ=0.99.

---

# Connection to *our* project (PLAN.md — NeurIPS 2026 spectral mixer paper)

## The bad news

This paper is from the same lab (Eysenbach + Bortkiewicz) that built JaxGCRL. It is the **canonical scaling paper** on JaxGCRL — any NeurIPS submission using JaxGCRL will be reviewed against it.

Three direct tensions with our PLAN:

1. **Algorithm choice (§14.1):** We committed to **online PPO**. This paper shows SAC/SAC+HER/TD3+HER (all TD-based online algorithms) **do not scale with depth on JaxGCRL**. PPO is not in their test set, but the general prediction is: online RL with regression-style objectives doesn't scale. Only CRL's classification objective does. A reviewer will ask, "Why didn't you use CRL — the scaling algorithm on this benchmark?" Hard to answer.

2. **Depth (§5.3):** We use `n_layers=2`. This paper's *baseline* is 4, and they show 4 leaves most performance on the table. Our 2-layer sequence mixers are in the "too shallow" regime where mixer differences may be drowned out by under-scaling. Our mini-pilot data is consistent with this: all 7 mixers land in a tight ±2% band at 2 layers. The architectural diversity the paper's story depends on may simply not be observable until we scale depth.

3. **Reward regime:** They use **sparse goal-conditioned** rewards with CRL (which is designed for that). We pivoted to **dense reward** on JaxGCRL envs because flat PPO can't solve sparse. This is now a self-inflicted deviation from the benchmark's standard evaluation — comparability to this paper is lost.

## The good news

Our paper and this one are **orthogonal scaling axes**:
- They: depth of MLP actor/critic, fixed algorithm (CRL), fixed input (single obs)
- Us: architectural diversity of sequence mixer, fixed depth, K=32 history

Our niche-map / compositional-law framing is not addressed by this paper at all. But the paper sets the compute bar: any "does X matter on JaxGCRL?" paper now needs to show X matters on top of their depth-scaling recipe.

## Direct implications for PLAN.md

### 1. We should at least *test* depth scaling ourselves

Adding a depth sweep is cheap and defensive. Sweep `n_layers ∈ {2, 4, 8, 16}` on brax_ant with attn mixer. If we see similar depth-scaling behavior on PPO, our results extend naturally. If we don't (PPO doesn't scale), we document it as a scope note — and have an answer for reviewers.

Estimated cost: 4 depths × 5 seeds × 10M steps × 10 min = 3.3 GPU-hours. Trivial.

### 2. We should consider *combining* CRL + sequence mixers

This is a potentially paper-saving pivot. Instead of "PPO with sequence mixers on JaxGCRL", run **CRL with sequence mixers on JaxGCRL** — inheriting the only algorithm shown to scale on this benchmark. The niche map would then be:

| | Their contribution | Our contribution |
|---|---|---|
| Algorithm | CRL, MLP | CRL, mixer families |
| Depth | scale to 64-1024 | fixed at 4-16 |
| Mixer | MLP only | attn / stu / mamba / hybrids |

This directly composes with their recipe. Implementation cost: adding a CRL trainer alongside our PPO trainer. Not small (~1-2 weeks) but structural: we'd have *both* PPO and CRL paths, pilot on both, pick the stronger.

### 3. We should adopt their architectural choices inside our mixer blocks

They show LayerNorm + Swish + residual-block-of-4 are *jointly necessary* for depth scaling. Our STJ blocks use RMSNorm + SwiGLU — mostly compatible, but worth auditing:
- Confirm LayerNorm/RMSNorm is present inside every mixer block
- Consider grouping 2-4 mixer blocks into a "residual block" with residual add applied every 4
- Swish vs SwiGLU: SwiGLU is stronger; no change needed

### 4. Re-frame the paper narrative

Our H1-H4 claims don't conflict with their depth-scaling story, so we can position as:

> *"Wang et al. 2025 showed that depth unlocks CRL scaling on JaxGCRL via MLP residual stacks. We study an orthogonal question: given a fixed (scaled) depth, does sequence-mixer architectural diversity (attn/stu/mamba) predict which envs benefit most? We establish a niche map across the JaxGCRL S/R/Q taxonomy and demonstrate a compositional law relating mixer choice to env primitive structure."*

This reads as *building on* their work rather than competing with it. Reviewer-friendlier.

### 5. Their env set IS our env set

They use 10 JaxGCRL envs: ant_big_maze, ant_hardest_maze, arm_binpick_hard, arm_push_easy, arm_push_hard, humanoid, humanoid_big_maze, humanoid_u_maze, ant_u4_maze, ant_u5_maze.

Our 18-env niche map overlaps significantly. For direct comparability we should include all 10 of theirs (we already have 8). Add `ant_u4_maze`, `ant_u5_maze` to our LEGAL_ENVS if missing.

### 6. MJX/Brax version pin

They explicitly pin `mjx==3.2.6 + brax==0.10.1`. We currently pin `brax==0.12.1 + mujoco==3.2.7`. Worth either matching their pin for comparability or reporting the version delta — physics differs meaningfully between versions (they show this in Fig. 3).

---

## Summary for decision-making

**The paper makes us rethink three things:**

1. **Algorithm:** PPO may be the wrong choice for JaxGCRL-style sparse goal-reaching. CRL is the algorithm that scales on this benchmark. Switching is a real-cost / real-reward call.
2. **Depth:** n_layers=2 is too shallow. Bump to ≥4, ideally sweep {4, 8, 16}.
3. **Framing:** Pitch our paper as *orthogonal* to theirs (mixer diversity at fixed scale), not as competing.

**The paper validates two things:**

1. Our use of JaxGCRL envs — they're the canonical benchmark.
2. Our "niche map" framing — they see critical-depth emergence per env, which is analogous to our per-env niche hypothesis.

**Bottom line:** This paper raises the bar for any JaxGCRL submission. Not fatal to our plan, but we need to (a) engage with CRL/depth scaling explicitly, (b) scale at least to their baseline depth (4), (c) cite and build-on their work in the framing.
