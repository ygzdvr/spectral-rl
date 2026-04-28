# FINAL — Sequence-Mixer Niches and Hybrid Specialization in Goal-Conditioned RL

**Working title (paper):**
*Niche Structure and Sequential Specialization in Sequence-Mixer Architectures for Continuous-Control RL*

**One-sentence thesis:**
> Sequence-mixer architectures (STU, Mamba, Attention) have distinct
> inductive biases that produce a niche structure across continuous-control
> RL primitives, and a learned-gating 3-way hybrid wins on compound tasks
> by sequentially acquiring each primitive during training.

**Target:** NeurIPS 2027.

**Status:** Source of truth as of 2026-04-27. Supersedes both `PLAN.md`
and `ROADMAP.md`, which remain in the repo as historical reference only.

---

## 1. The central claim

Sequence-mixer architectures have measurable, distinct inductive biases:

  - **STU** (Hankel-spectral filters) → smooth periodic dynamics → **locomotion**
  - **Mamba** (selective state) → contact-rich state-dependent dynamics → **manipulation**
  - **Attention** (content-addressable retrieval) → discrete event lookup → **navigation / goal seeking**

On *compound* tasks combining these primitives, a **3-way hybrid** with
parallel STU+Mamba+Attention branches and learned per-token gating
outperforms every single-family architecture. Per-step branch-gate logging
during training reveals **sequential primitive acquisition**: gate values
for each branch ramp up at distinct training steps that align with the
corresponding behavioral primitive coming online (gait stability, contact
rate, goal-heading correlation).

This is the centerpiece. Everything else supports it.

---

## 2. Three contributions

| | Contribution | Type | Independence |
|---|---|---|---|
| **C1** | **Niche characterization** of sequence-mixer architectures across continuous-control RL primitives | Empirical | Stand-alone if H1+H2 hold |
| **C2** | **Hybrid superiority on compound tasks** via learned per-branch gating | Empirical + Algorithmic | Stand-alone if H3 holds |
| **C3** | **Sequential primitive acquisition** revealed by gate-dynamics × behavioral-metrics alignment | Mechanistic | The novel hook; load-bearing for the headline figure |

C1 establishes the niche map. C2 establishes the hybrid edge. C3 is the
*story*: gate traces show the hybrid learning specialists in temporal
sequence. Without C3 the paper is "hybrids work" — adequate but not strong.
With C3 it is "we can see how compositional architectures decompose
compositional tasks."

---

## 3. Why this is novel

| Axis | Prior work | This paper |
|---|---|---|
| Hybrid mixers | LM-side (Jamba, Zamba, Striped Hyena) | Continuous-control RL |
| Architecture comparison | Wang et al. 2025 (depth scaling under CRL, MLP encoders) | Sequence-mixer encoders under CRL |
| Niche claims | Mamba paper / MAD benchmark (LM tasks) | RL primitives mapped to inductive biases |
| Mechanistic story | None | Per-block gate dynamics aligned with primitive-behavior emergence |

Wang et al. 2025 scales MLP depth under CRL. Their depth axis and our
spectral-architecture axis are orthogonal — both can be cited as canonical
results that compose.

---

## 4. Algorithm: CRL with history extension

**Why CRL, not PPO.** Empirically verified in this codebase: PPO cannot
learn goal-conditioned manipulation/push tasks at the budget the
niche+hybrid paper needs. See `memory/project_arm_env_reward_shaping.md`.
Wang et al. 2025 documents the same — "only CRL scales on push." The
compound RL envs that are the centerpiece of this paper are structurally
PPO-incompatible.

**Why history is needed.** JaxGCRL's stock CRL trainer
(`JaxGCRL/jaxgcrl/agents/crl/crl.py`) uses MLP encoders on flat single-step
observations. Sequence-mixer architectures (STU, Mamba, Attention) need a
sequence dimension to be meaningful — at sequence length 1 they degenerate
to point-wise FFNs and the architecture comparison collapses. To compare
mixer architectures honestly, the trainer needs a K-step history buffer
feeding into a sequence-mixer encoder.

**Engineering scope (Phase 0):**
  - History-aware replay buffer (port pattern from `src/stj/rl/history.py`)
  - Encoder/actor APIs accepting `[batch, K, d_model]` input
  - Pluggable encoder: stock MLP (regression baseline) or `MixedBlock`
  - Verification: stock-MLP CRL still trains on humanoid (regression test)
  - Verification: history-CRL with MLP encoder also trains (sanity)

Estimated 1.5–2 weeks.

---

## 5. Architecture: existing `MixedBlock` with `head_gating`

Already implemented in `src/stj/models/blocks.py:140` (`MixedBlock` class).
For the niche+hybrid story:

  - **Concat mode** with explicit `attn_heads`, `stu_heads`, `mamba_heads`
    summing to `n_heads` (e.g. `n_heads=6` with 2/2/2).
  - **`head_gating: true`** — each branch is multiplied by a learned,
    input-dependent SiLU gate before concatenation.
  - The per-block, per-branch gate norm (mean over batch and tokens) is
    the **measurement signal** for "which mechanism is active right now."

Single-family architectures use the same `MixedBlock` code path with two
of three branches disabled — fair comparison.

Existing `configs/rl-probes/` 3-way hybrid configs use weighted-average
mode with fixed ratios; for this paper they need to be changed to concat
+ `head_gating`.

---

## 6. Hypotheses (in evidence order)

**H0 — CRL works on the env suite.** Stock-MLP CRL trains successfully on
humanoid, ant_u_maze, arm_binpick_easy. *Falsified if* CRL itself can't
make progress.

**H1 — Niche pattern replicates under CRL.** STU still dominates locomotion
(humanoid) when compared head-to-head with Attention and an MLP baseline,
under history-CRL with sequence-mixer encoders. *Falsified if* all
architectures perform similarly. **THIS IS THE LOAD-BEARING SANITY CHECK.**

**H2 — Each architecture has at least one niche.**
  - STU wins on locomotion (humanoid) — partially supported by wave-1 PPO.
  - Attention wins on navigation (ant_u_maze) — needs to be tested.
  - Mamba wins on manipulation (arm_binpick_easy) — most uncertain. Wave-1
    showed Mamba never wins on any env under PPO; if same under CRL, paper
    falls back to 2-way (STU + Attn) hybrid story.

**H3 — Hybrid wins on compounds.** 3-way hybrid (concat + head_gating, sum
to `n_heads`) beats every single-family architecture on compound envs
(`ant_ball_big_maze`, `arm_binpick_hard`) by a measurable margin.

**H4 — Sequential primitive acquisition.** During hybrid training, branch-
gate values ramp up at distinct training steps aligned with per-primitive
behavioral metrics (gait stability, contact rate, heading-to-goal
accuracy). This is the *headline figure*.

H1 is the kill-test (week 3). H2 may collapse 3-way to 2-way. H3 and H4
are the headline results.

---

## 7. Phased plan (~18 weeks, NeurIPS 2027)

### Phase 0 (weeks 0–2): CRL + history engineering
1. Read `JaxGCRL/jaxgcrl/agents/crl/crl.py` end-to-end; map every flat-obs assumption.
2. Port `src/stj/rl/history.py` history-buffer logic into a CRL replay buffer.
3. Define a pluggable encoder API; wrap `MixedBlock` as one option.
4. Verify stock-MLP CRL still trains on humanoid (regression test).
5. Verify history-CRL with MLP encoder still trains on humanoid (sanity).

### Phase 1 (week 3): NICHE-REPLICATION SANITY CHECK (DECISION GATE)
- Run STU vs Attention vs MLP-baseline on humanoid under history-CRL, 3 seeds each.
- **If STU clearly wins → Phase 2.**
- **If not → reformulate.** The niche-map premise was PPO-specific.

### Phase 2 (weeks 4–7): niche map
- 3 architectures × 3 envs (humanoid, ant_u_maze, arm_binpick_easy) × 5 seeds = **45 runs**.
- Identify each architecture's win-env.
- If Mamba has no win-env, drop to 2-way story (STU + Attn).

### Phase 3 (weeks 7–10): compounds
- 4 architectures (incl. hybrid) × 2 envs (ant_ball_big_maze, arm_binpick_hard) × 5 seeds = **40 runs**.
- Compare hybrid against best single-family per env.

### Phase 4 (weeks 10–11): training dynamics
- Re-run hybrid on best compound env with gate logging enabled, 5 seeds.
- Compute per-block, per-branch gate norms over training steps.
- Compute per-primitive behavioral metrics (gait, contact, heading).
- Phase-align gate trace with primitive-emergence trace.

### Phase 5 (weeks 11–18): writing + ablations + figures
- **Headline figure**: gate dynamics × primitive acquisition (Phase 4).
- **Niche map figure**: per-env best-architecture heatmap (Phase 2).
- **Compound figure**: training curves with hybrid vs specialists (Phase 3).
- Robustness ablations: depth sweep, mixing-mode comparison, seed variance.
- Paper draft.

**Total runs: ~100. Total wall-clock: ~18 weeks at full pace.**

---

## 8. The decision gate

Phase 1 (week 3) is binary. If STU does not clearly win on humanoid under
history-CRL with sequence-mixer encoders, the niche-map premise was
PPO-specific and the project must reformulate. **No work after Phase 1
should proceed without H1 confirmed.** This is the cheapest possible
falsification of the load-bearing assumption.

---

## 9. What dies from prior plans

| Killed | Why |
|---|---|
| PPO as primary algorithm | Cannot learn goal-conditioned manipulation/push |
| DMDc / TransferMatch from `ROADMAP.md` | Replaced with niche+hybrid story |
| Phase-modulated DMD-STU init | No algorithmic contribution this paper |
| SAE mechanistic verification | Out of scope |
| Cross-modal LM probes appendix | Out of scope |
| 23-env taxonomy | Reduced to 5 envs (3 niche + 2 compound) |
| NeurIPS 2026 timeline | Replaced with NeurIPS 2027 |

---

## 10. What survives from prior plans

  - **Mixer codebase** (`src/stj/`) — STU, Mamba, Attention, `MixedBlock` with `head_gating`: all usable as-is.
  - **JaxGCRL submodule** — provides envs and CRL trainer base.
  - **Wave-1 PPO data (634 runs)** — background context; confirms STU's locomotion niche under PPO; not main evidence.
  - **`src/stj/rl/history.py`** — history buffer logic, port to CRL replay.
  - **`configs/rl-probes/` 3-way hybrid configs** — adapt for CRL after fixing mixing mode (concat + `head_gating`).

---

## 11. Risks

| Risk | Likelihood | Mitigation |
|---|---|---|
| H1 fails (niche doesn't replicate under CRL) | moderate | Phase 1 catches in week 3, before large compute commitment |
| H2 fails for Mamba (no manipulation niche) | high | Fall back to 2-way (STU + Attn) hybrid story |
| Phase 0 engineering overruns 3 weeks | moderate | Time-box; if not done by week 4, escalate scope decision |
| Gate trace doesn't show clean sequential acquisition | moderate | Even noisy gate dynamics is a result; can frame as "gates redistribute over training" |
| CRL itself stalls on the compound envs | low | Wang et al. validated; envs designed for it |
| Compute exceeds budget | low | ~100 runs × ~1 day each = ~100 GPU-days; tractable for 2027 |

---

## 12. Open questions for execution

  - Best `K` (history length) for the encoder. PPO uses K=32; may want different for CRL.
  - Best `d_model` and depth. Wave-1 PPO peaked at d=4–8 for STU on locomotion; may differ under CRL.
  - Per-primitive behavioral metrics: which ones for ant_ball_big_maze and arm_binpick_hard? Needs env-specific design before Phase 4.
  - Best compound env for the headline training-dynamics figure. Decide in Phase 3.

---

## 13. Source-of-truth note

This document supersedes `PLAN.md` and `ROADMAP.md`. Both remain in the
repo as historical reference but **must not be used for planning
decisions**. When in doubt, edit this document, not those.
