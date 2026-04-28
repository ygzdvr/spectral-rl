# C2 (TransferMatch) Minimal Canary — Design Doc

> **Goal:** the smallest experiment that can falsify or support the
> central scientific claim of the paper:
> *spectral overlap predicts transfer gain across (source, target,
> architecture) triples.*

## C.1 The claim, formally

For source policy π_s on env 𝒯_s and target task 𝒯_t, define

    TransferMatch(π_s → 𝒯_t, 𝒜)
        = ∫ G_𝒜(λ) dρ_skill,π_s,𝒯_t(λ)

where ρ_skill is the closed-loop skill spectrum (`ρ_trained − ρ_random`)
and G_𝒜(λ) is the architecture's measured spectral response.

**Predictive target:** for held-out (source, target, arch) triples,

    transfer_gain ≈ a + b · TransferMatch + c · (other predictors)

with R² ≥ 0.6 on at least one leave-one-out split, and TransferMatch
adding ≥ 0.15 R² over the strongest non-spectral baseline (env-only,
arch-only, parameter-count, source asymptotic return).

## C.2 Minimal canary scope

**3 source-target pairs × 4 architectures × 3 seeds = 36 fine-tune jobs.**

### Source-target pairs

Designed to span one *spectrally-matched* and two *spectrally-mismatched*
pairs, so the law has discriminating power:

| # | Source skill | Target task | Predicted spectral match | Why |
|---|---|---|---:|---|
| **P1** | Ant locomotion (gait emergence ρ_skill, 1–3 Hz) | Ant Locomotion-on-flat (cousin of source) | **HIGH** | Same primitive niche. ρ_skill from source should overlap target's intrinsic dynamics. |
| **P2** | Ant_push manipulation (contact dynamics ρ_skill, broad low-|λ|) | Ant Locomotion (locomotion task) | **LOW** | Different niche. Source's contact-dominated skill spectrum should mismatch locomotion's. |
| **P3** | Humanoid stabilization (drift+ ρ_skill) | Humanoid_Locomotion (different but related) | **MEDIUM** | Similar physics, different task structure. |

(If we don't have a "Ant Locomotion-on-flat" target distinct from the
source env, substitute with "Ant" itself initialized from the source
checkpoint, which tests *fine-tuning vs scratch* — slightly weaker but
defensible.)

### Architectures (4)

The four mixer families ROADMAP §5.4 names:
- **STU** (Hankel-filter-based)
- **Mamba-2** (input-selective SSM)
- **Attention** (content-addressable)
- **Hybrid** (3-way attn_stu_mamba — already in our config registry)

All at **d_model=64, n_layers=8** to match the niche-map runs we already
have spectra for. Same PPO regime as the working niche-map.

### Seeds (3 per cell)

3 seeds is the minimum for a paired bootstrap CI to be diagnostic
(matching the residualization canary's seed count). Per the advisor:
*"3 seeds for smoke; 5–8 for paper."* This canary is the smoke that
gates the 5–8 seed expansion.

## C.3 Metrics

For each (source, target, arch, seed):

- **AUC** of fine-tune learning curve (sample efficiency proxy)
- **Steps-to-threshold** at 90% of from-scratch asymptotic return
- **Final IQM** at fixed env-step budget (10M)
- **Reliability** = fraction of seeds reaching threshold (per-cell)

For each (source, target, arch) cell (averaged over 3 seeds):

- **Transfer gain** = (transferred − from-scratch) / (oracle − from-scratch)

The from-scratch baseline already exists (the niche-map runs at d8
provide from-scratch IQM per env-arch). Oracle = same env trained for
≥10× the budget (we don't have this yet — substitute with "asymptote
within 10M steps").

## C.4 TransferMatch computation

For each (source, target, arch) cell:

1. **ρ_skill,π_s,𝒯_t**: re-collect rollouts of source policy π_s ON the
   target env 𝒯_t (the policy may not solve 𝒯_t, but its rollouts in
   that env still produce a closed-loop spectrum — that's the relevant
   one for transfer). DMDc, K=32, rank=64, 200 episodes. **Or, simpler
   approximation: use ρ_skill,π_s on the SOURCE env as a proxy.** This
   is what the original ROADMAP §1 specifies. Compute time saved.

2. **G_𝒜(λ)**: for STU, closed-form filter-projection score on the
   (|λ|, ω) grid (this is what `analysis/dmd_stu_init.py:filter_projection_score`
   computes). For Mamba/Attention, empirical Jacobian-Fourier under a
   fixed input distribution (Phase 1 of the ROADMAP — needs fresh code).

3. Compute the integral ∫ G_𝒜 dρ_skill on the shared (|λ|, ω) grid.

4. Fit linear model: transfer_gain ≈ a + b · TransferMatch on cells. Use
   leave-one-source-out and leave-one-arch-out splits to compute
   held-out R².

## C.5 Compute estimate

| Component | Jobs | Per-job time | Total |
|---|---:|---:|---:|
| Phase 0: source spectra (3 envs × 5 seeds for H1) | 15 sbatch | ~14 min | 3.5 GPU-hr |
| Phase 0b: source-policy-on-target spectra (3 pairs × 1 seed) | 3 sbatch | ~14 min | 0.7 GPU-hr |
| Phase 1: G_𝒜 measurement (4 archs × 1 forward pass) | 4 jobs | ~5 min | 0.3 GPU-hr |
| Phase 2: 3 pairs × 4 archs × 3 seeds fine-tune | 36 sbatch | ~14 min | **8.4 GPU-hr** |
| **Total** | **58 jobs** | | **~13 GPU-hr** |

At the queue throughput we observed today (~1 job/min effective on
ailab), wall-clock would be ~10–15 hours of training plus queue waits.

## C.6 Decision rule (gates the larger sweep)

After the canary closes:

- **If R² ≥ 0.4 on at least one leave-one-out split**: scale to 12
  pairs × 4 archs × 5 seeds (240 jobs) for paper-grade statistics.
  Estimated cost: ~70 GPU-hr.

- **If R² < 0.2 on all splits**: TransferMatch as a *predictive law*
  is dead at this scope. Pivot to "TransferMatch predicts architecture
  *ranking* on a fixed source-target pair" (a weaker but still
  publishable claim), or to a C1-only descriptive paper.

- **If 0.2 ≤ R² < 0.4**: ambiguous. Run one more pair × arch with
  fresh seeds before scaling. Pre-register the third pair explicitly.

## C.7 Open questions for the user before launching

1. **Pair choice.** Are the three pairs above the right ones, or should
   one be replaced by a known-clean transfer pair from the niche-map
   results?

2. **Source-policy-on-target rollouts.** Is the "approximation" path
   (ρ_skill on source env, used as the spectral predictor for any target)
   sufficient for the canary, or do we need the more honest "rollout
   π_s in 𝒯_t" version? The honest version costs 0.7 extra GPU-hr.

3. **Mamba/Attention G_𝒜 measurement.** Phase 1 of the ROADMAP says to
   estimate via Jacobian Fourier under a fixed input distribution. We
   haven't built that infrastructure yet. Should we (a) build the
   Jacobian probe now (~1 day of code), or (b) approximate G_𝒜 for
   Mamba/Attention with a coarser proxy (e.g. their empirical PSD of
   activations on a fixed input batch) and refine for the full sweep?

4. **Compute prioritization.** Submitting 36 fine-tune jobs adds to the
   already-busy queue. Is this canary the next compute commitment, or
   should we wait for the 12 H1 reseed jobs (already submitted) to land
   first to confirm the spectra ARE reproducible?

## C.8 Recommended action

1. **Wait for H1 reseed jobs to land** (12 sbatch in flight). If H1
   passes (cos-sim ≥ 0.85 across reseeds), proceed.
2. **Choose pairs** in conversation with the user — there's a real
   choice in P1/P2/P3 above.
3. **Submit Phase 0b + Phase 2 in one batch** (3 spectrum jobs + 36
   fine-tune jobs = 39 total). Phase 1 can run in parallel since it's
   compute-light.
4. **Use the source-on-source spectrum approximation** for the canary
   (saves 0.7 GPU-hr and reduces complexity). The full source-on-target
   refinement gates the *paper-grade* sweep, not the canary.
5. **Build the Mamba/Attention Jacobian probe in parallel** (separate
   PR, no blocking dependency).
