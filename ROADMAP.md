# ROADMAP — A Spectral Theory of Skill Transfer in Sequence-Mixer Policies

**Working title (paper):**
*Closed-Loop Spectra Predict and Improve Skill Transfer for Sequence-Mixer Policies*

**One-sentence thesis:**
> A skill's closed-loop dynamical spectrum and a sequence mixer's measured
> spectral response together predict transfer gain and sample efficiency on
> a target task, and matching the two via phase-modulated DMD-initialized
> STU filters yields measurable speedups on spectrally compatible transfers.

**Status:** Substantially revised from the first draft of this ROADMAP and
from `PLAN.md`. The previous framing ("environment spectrum × architecture
spectrum → final return") had two technical faults that would have been
attacked at review:

1. *Plain DMD on `s_{t+1} ≈ M·s_t` conflates env physics with action
   distribution.* The estimated operator depends on the policy that generated
   the rollouts, so calling its spectrum "the env spectrum" is wrong. **Fix:**
   use **DMDc** (Proctor, Brunton, Kutz 2016) — model `s_{t+1} ≈ A·s_t +
   B·a_t` and report eigenvalues of A. For policy-induced behavior, also
   report the *closed-loop* spectrum and call it that.

2. *Filter initialization needs to construct full filter vectors, not
   assign DMD eigenvalues directly.* A DMD eigenvalue is a complex scalar
   `λ = r·e^{iθ}`; an STU filter is a length-`L` vector. The correct
   construction is **phase-modulated DMD-STU**: keep the radial Hankel
   filters `φ_h(t)` (which approximate the decay component) and modulate
   them by DMD-derived phases:

       Φ_{h, θ_i}(t) = σ_h^{1/4} · φ_h(t) · cos(θ_i t)
       Φ_{h, θ_i}(t) = σ_h^{1/4} · φ_h(t) · sin(θ_i t)

   where `θ_i = arg(λ_i)` from DMD. Hankel filters handle decay; DMD phases
   handle oscillation. (Earlier drafts of this ROADMAP described a
   "scalar-to-filter" assignment for initialization — that approach is
   dimensionally invalid and has been removed.)

The previous "broad-net of five contributions" structure (predictive law +
preconditioning + SAE + cross-modal + composition) is also pulled in. The
revised paper has **one clear central claim**, with two supporting strands.
The narrower formulation is more defensible at NeurIPS and tells a better
story.

---

## 1. The central claim, formally

For a policy π_s on source task 𝒯_s, define the **closed-loop spectral
density** of its rollouts via DMDc on the augmented state — i.e., extract
the eigenvalues of the autonomous-dynamics operator A from snapshot triples
(ψ_t, ψ_{t+1}, a_t), where ψ_t is the time-delay-embedded observable
(optionally with goal):

    ρ_{π_s, 𝒯_s}(λ) = Σ_i a_i δ(|λ_i|, arg(λ_i)/(2π·dt))

Define the same for the target task, optionally under random or transferred
policy:

    ρ_{𝒯_t}(λ)

For a sequence mixer architecture 𝒜 (attention, STU, Mamba-2, hybrids,
each at depth d), define a **measured spectral response**:

    G_𝒜(λ) ∈ [0, 1]

quantifying how well 𝒜 represents/transmits a mode at eigenvalue λ. For
STU this has an analytic form (filter-bank projection score). For attention
and Mamba it is estimated empirically via Jacobian Fourier analysis under a
fixed input distribution.

**The central predictive claim:**

    TransferMatch(π_s → 𝒯_t, 𝒜)
        = ∫ G_𝒜(λ) · dρ_{π_s,𝒯_t}(λ)

predicts (a) sample efficiency (steps to threshold), (b) transfer gain
relative to from-scratch training, and (c) the architecture ranking on a
fixed source-target pair.

This subsumes the "composition law" of the old PLAN.md as a special case
(constant source = no transfer), but goes beyond it by being grounded in
controlled spectral theory rather than empirical regression.

---

## 2. Three contributions (revised after the 2026-04-27 canary)

| | Contribution | Type | Empirical status |
|---|---|---|---|
| **C1** | **Closed-loop skill-spectrum characterization** of JaxGCRL via DMDc; ρ_skill = ρ_trained − ρ_random reveals primitive-niche-distinct signatures | Methodology + Empirical | **First quantitative evidence in.** ‖ρ_skill‖₁ ranges 0.38–1.22 across {humanoid, ant, ant_push}; pairwise between-niche cos-dist of ρ_skill (mean 1.11) is **5× larger** than for ρ_random (0.24) or ρ_trained (0.21). Figure 1 (3-row heatmap) on disk. |
| **C2** | **TransferMatch law**: spectral overlap ⟨G_𝒜, ρ_skill ⊙ ρ_target⟩ predicts transfer gain across (source, target, architecture) triples | Theory + Empirical | **Untested; load-bearing for NeurIPS.** Minimal canary planned: 3 src-tgt pairs × 4 mixers × 3 seeds (~7 GPU-hr). |
| **C3** | Phase-modulated DMD-STU init at L=32 | Algorithm | **Empirically retired as a headline.** A residualized + Frob+y_RMS-matched canary at H=4, q=3 fails to beat band-matched random/uniform phase priors at fair normalization (paired Δfinal IQM CI [-1815, +713] vs band controls). Documented as appendix negative control. The "DMD gives a useful trajectory-phase prior" framing is dead at this configuration; whether L=64 or transfer-only settings revive it is open but explicitly out of scope unless the paper's main path requires it. |

**C1 is now the foundation AND the strongest deliverable; C2 is the
NeurIPS-critical contribution; C3 is an appendix negative-control finding.**
SAE-based mechanistic verification and cross-modal LM probes (formerly
headline contributions in the prior draft) remain **supporting evidence**
and **appendix** respectively.

---

## 3. Why this isn't an extension of Wang et al. 2025

| Axis | Wang et al. 2025 | Our paper |
|---|---|---|
| Variable | Network depth (4 → 1024) | Architecture's *spectral response* across families and depths |
| Claim shape | Empirical scaling curve | Quantitative predictive law with mechanism |
| Algorithm | CRL only | PPO main, mixer-architecture comparison; no CRL appendix |
| Theory | None | Koopman/DMDc + phase-modulated spectral filtering |
| Methodology | Train-and-measure | Predict-then-test on held-out transfer triples |
| Question | "How deep can it go?" | "Which source skill transfers to which target task under which mixer?" |

Wang's contribution is along the *depth* axis. Ours is along the
*spectral-compatibility* axis between source skill, target task, and
architecture. The papers compose; ours can cite Wang as the canonical depth
result and stand on its own as a transfer-prediction result.

---

## 4. Hypotheses (falsifiable, in evidence order)

**H1 — Closed-loop task spectra are reproducible.**
For each (env, policy, goal-distribution), DMDc on snapshot triples
yields a 2D spectral density `ρ(|λ|, ω)` that is reproducible across PRNG
reseeds. Threshold: pairwise cosine similarity of binned histograms
≥ 0.85 across 5 reseeds. *Falsified if* densities differ structurally
across seeds.

**H2 — Sequence mixers have distinguishable empirical spectral responses.**
Each mixer family (attention, STU, Mamba-2, and 3-way hybrids) has a
reproducible response `G_𝒜(λ)` to controlled probes (sinusoids, white
noise, step inputs, random-walk trajectories). Cross-family responses
differ: pairwise cosine similarity of `G_𝒜` densities ≤ 0.5 between any
two families. *Falsified if* all architectures look alike.

**H3 — Spectral match predicts transfer gain.**
The overlap

    TransferMatch(π_s → 𝒯_t, 𝒜)
        = ∫ G_𝒜(λ) dρ_{π_s, 𝒯_t}(λ)

predicts AUC of fine-tuning learning curves and steps-to-threshold for
transferred specialists, with R² ≥ 0.6 on held-out (source, target,
architecture) triples after **leave-one-env-out** and
**leave-one-architecture-family-out** validation. Beats baselines:
constant predictor, architecture-only predictor, env-only predictor,
parameter-count predictor, training-speed predictor. *Falsified if*
spectral match adds no predictive power over simpler baselines.

**H4 (FALSIFIED at L=32, q=3 from-scratch on Humanoid; demoted to
appendix negative control) — Phase-modulated DMD-STU improves transfer
in matched regimes.** Original target: median ≥ 2× steps-to-threshold
speedup on matched pairs and ≤ 1.2× on mismatched. The 2026-04-27
canary at L=32, H=4, q=3 with residualized + y_RMS-matched banks shows
that DMD-residual phase priors do *not* significantly beat band-matched
random/uniform priors at fair normalization (paired ΔIQM CI [-1815,
+713] across 3 seeds vs band controls). Default-large (28 σ-weighted
Hankel filters) is the strongest matched-capacity baseline. The
algorithmic claim is **retired as a headline contribution** at this
configuration. Whether L=64 or transfer-only settings revive it is
explicitly out of scope unless the paper requires the algorithm.

**H5 (supporting) — Learned representations contain spectral skill
variables.** Sparse autoencoders trained on STU-branch activations recover
features whose temporal activation spectra align with DMD modes
significantly better than null baselines (random-policy, phase-shuffled
rollouts, mode-shuffled spectra). The previous threshold of "≥ 30 % of
features align" is replaced by a controlled significance test. *If
falsified, the algorithmic and theoretical contributions stand alone.*

**H6 (supporting) — Causal interventions are behavior-specific.**
Ablating an aligned SAE feature degrades a *specific* behavioral primitive
(gait frequency, goal heading, contact timing) more than unrelated
primitives. Bootstrap CI on per-behavior delta is significant at p < 0.01.

**H1, H2, H3** are load-bearing for the main paper. **H4 is falsified
at the configuration tested**, retired to appendix; the paper does not
depend on it. H5 and H6 strengthen the mechanistic story but are not
required for acceptance.

---

## 5. Background

### 5.1 Closed-loop dynamics in controlled RL

A continuous-control RL env is a discrete-time controlled dynamical system

    s_{t+1} = F(s_t, a_t).

Plain DMD applied to `s_t → s_{t+1}` fits the best linear M for `s_{t+1} ≈
M·s_t`. The recovered M absorbs whatever the action distribution was during
data collection. So calling spec(M) "the env spectrum" is wrong — it's the
*closed-loop* spectrum specific to the data-generating policy.

The principled remedy is **DMDc** (Proctor, Brunton, Kutz 2016):

    s_{t+1} ≈ A · s_t + B · a_t

with A ∈ ℝ^{n×n} and B ∈ ℝ^{n×q}. The eigenvalues of A characterize the
*autonomous* part of the dynamics, factoring out the action contribution.
Algorithm: form Ω = [X; U], take its truncated SVD, project the OLS
solution `[A B] = X' Ω⁺` onto the leading subspace of X'.

For goal-conditioned envs, the observable can include the goal:

    ψ_t = [s_t, g_t, sin(θ_t), cos(θ_t), velocities, time-delay coordinates]

Then EDMD (Williams, Kevrekidis, Rowley 2015) applies the same machinery on
ψ_t. We use DMDc with K-step time-delay embedded ψ as our default.

### 5.2 Three spectra worth distinguishing

For each env we can extract:

  ρ_random       = DMDc spectrum from random-action rollouts
                   ≈ env-physics-only autonomous drift
  ρ_trained^π    = DMDc spectrum from trained-policy π rollouts
                   = env-physics + skill-induced modes
  ρ_skill^π      = ρ_trained^π − ρ_random  (mode-by-mode novelty)
                   = "what skill π adds on top of physics"

The transfer story is most natural in terms of `ρ_skill`. We refer to the
three by name throughout:

  - **Open-loop controlled spectrum**:    `ρ_random` (DMDc on uniform-action
                                          rollouts).
  - **Closed-loop skill spectrum**:       `ρ_trained` (DMDc on a trained
                                          policy's rollouts) and its policy-
                                          relative form `ρ_skill = ρ_trained
                                          − ρ_random`.

Historical note: earlier drafts (and the prior PLAN.md) used the term
"env spectrum" loosely. That terminology is deprecated because plain DMD
applied to (s_t → s_{t+1}) without separating actions confuses physics with
policy. Use the named spectra above instead.

### 5.3 STU and the spectral-filtering connection

Spectral State Space Models (Agarwal et al. 2024 / Liu et al. 2024 STU /
Flash STU) build a sequence mixer from fixed Hankel-SVD filters. The filter
bank `{φ_h}_{h=1..H}` is the leading eigenvectors of the Hankel matrix
associated with the family of stable LDS impulse responses. The mixer's
output is

    y_t = Σ_h W_h · (φ_h * x)_t

where * is causal convolution along time.

The architecture's natural inductive bias is in the spectral basis. For a
mode at eigenvalue λ = r·e^{iθ}, the impulse-response derivative is

    μ_{r,θ}(t) = (1 − r) · r^{t−1} · e^{iθ·t}

The radial part is exactly what Hankel filters approximate; the phase part
must be supplied separately. This is the gap that **phase-modulated wave
filters** fill (general spectral-filtering theory):

    Φ_{h, θ}(t) = σ_h^{1/4} · φ_h(t) · cos(θ · t)
    Φ_{h, θ}(t) = σ_h^{1/4} · φ_h(t) · sin(θ · t)

A standard STU has implicit filters that span only the radial part; the
phase content has to be learned. Phase-modulated STU explicitly bakes in
candidate phases. This is the basis for our C3 algorithm.

### 5.4 Mixer comparison framing

| Architecture | Mechanism | Inductive bias |
|---|---|---|
| **STU** | Fixed Hankel filters + learned weights | Smooth long-memory dynamics; spectral basis |
| **Mamba / Mamba-2** | Input-selective SSM (selective Δ, B, C) | Content-dependent compression; structured-attention-equivalent (Mamba-2: Gu/Dao 2024) |
| **Attention** | Soft content-addressable retrieval | Discrete event lookup |

The expected niches:
  - STU dominates pure locomotion (smooth periodic dynamics)
  - Attention dominates retrieval / navigation (event lookup)
  - Mamba dominates contact-rich manipulation (input-selective dynamics)
  - 3-way hybrids dominate compound envs by routing

This is consistent with the original PLAN's H1 niche-map prediction, but
the new framing makes it derivable from spectral compatibility rather than
asserted.

---

## 6. Experimental plan (5 phases, 10–14 weeks at unlimited compute)

Restructured: skill transfer is centered, not deferred to a final phase. The
SAE / cross-modal pieces are explicitly supporting, separated from the main
sequence.

### Phase 0 (weeks 0–2): Spectra of envs and skills

For each of N envs (10 to start; expand to 23 if H1 holds):

1. Collect random-action rollouts (1 000 episodes × 1 001 steps).
2. Collect trained-policy rollouts using PPO checkpoints from PLAN.md
   wave-1 (where stable; otherwise random-only).
3. Run DMDc with K=32 time-delay embedding, rank=64 truncation, on both
   sets.
4. Compute 2D spectral density ρ(|λ|, ω) for each.
5. Validate H1: pairwise cosine sim across 5 reseeds ≥ 0.85.
6. Optionally compute the "skill spectrum" ρ_skill = ρ_trained − ρ_random
   (in density space).

**Code:** `analysis/env_spectrum.py` is in place and tested for both DMDc and
closed-loop modes. Adding policy-driven rollouts requires loading a
checkpoint — small extension on top of `render_rollout.py`'s existing
checkpoint plumbing.

**Deliverable:** Figure 1 — three-row heatmap (random / trained / skill)
spectra for Humanoid, Ant U-Maze, Arm Grasp.

### Phase 1 (weeks 2–4): Architecture spectral response

For each mixer family × depth (initially 4 families × 3 depths = 12 nets):

1. **STU analytic response.** Compute G_STU(r, θ) = ‖proj_F μ_{r,θ}‖² /
   ‖μ_{r,θ}‖² where F is the span of the STU filter bank. Closed-form
   from filter convolutions.
2. **Attention/Mamba empirical response.** For a fixed input distribution
   (matched to the env primitives), estimate the Jacobian
   J_{t,τ} = ∂a_t / ∂s_{t-τ} for the trained mixer. Fourier-transform over
   τ to get G(ω). Optionally do this on radial sweeps too.
3. Bin into the same (|λ|, ω) grid as Phase 0 spectra.
4. Validate H2: cross-family densities pairwise cosine sim ≤ 0.5.

**Deliverable:** Figure 5 — G_𝒜 heatmaps for STU, Mamba, Attention,
showing distinct frequency-band coverage.

### Phase 2 (weeks 3–6): TransferMatch as predictor

This is the main scientific claim.

1. Define a transfer evaluation grid:
   - **Source skills:** trained PPO policies on N source envs (locomotion,
     navigation, manipulation primitives).
   - **Target tasks:** M target envs covering compound primitives.
   - **Architectures:** the 12 mixer × depth combos.
   - Total: N × M × 12 transfer experiments.
2. For each (source, target, arch), fine-tune the source policy on the
   target for X env_steps under PPO.
3. Measure transfer outcomes:
   - AUC over training (sample efficiency).
   - Steps to reach 90 % of from-scratch asymptotic return.
   - Transfer gain: (transferred − from-scratch) / (oracle − from-scratch).
4. Compute predicted TransferMatch from Phase 0 + Phase 1 spectra.
5. Fit: outcome ≈ a + b · TransferMatch + c · (other predictors).
6. Validate on held-out splits:
   - **Leave-one-target-env-out**
   - **Leave-one-architecture-family-out**
   - **Leave-one-source-env-out**
7. Compare R² to baselines: constant, env-only, arch-only, parameter
   count, source asymptotic return.

**Quantitative target:** Held-out R² ≥ 0.6 on at least 2 of 3 splits.
Spectral match adds ≥ 0.15 over the strongest non-spectral baseline.

**Deliverable:** Figure 2 — predicted-vs-actual transfer-gain scatter, with
held-out points colored differently.

### Phase 3 (weeks 5–9): Phase-modulated DMD-STU

The algorithmic contribution.

1. Implement the init (formula above):
   ```
   For each STU layer's filter bank {φ_h}_{h=1..H}:
       Compute DMD eigenvalues λ_i = r_i e^{iθ_i} on source / target
           rollouts via DMDc.
       Select top q phases θ_i by mode energy.
       Initialize spectral branch with paired cos/sin filters
           Φ_{h, θ_i}(t) = σ_h^{1/4} φ_h(t) {cos, sin}(θ_i t).
   ```
2. Compare 4 init schemes per architecture × env pair:
   - Random STU init (baseline)
   - Default STU init (Hankel only)
   - DMD-STU with target spectrum phases
   - DMD-STU with source-target intersection phases (for transfer)
3. Train for fixed budget; measure steps-to-threshold and final return.
4. Validate H4: ≥ 2× speedup on matched pairs, ≤ 1.2× on mismatched.

**Deliverable:** Figure 3 — training curves (env_steps vs return) for each
init scheme, showing horizontal compression on matched pairs and overlap
on mismatched.

### Phase 4 (weeks 8–12): SAE mechanism (supporting)

Demoted from headline. Run only after Phase 0–3 are landed.

1. Train SAEs on STU-branch activations of converged transferred policies
   on Humanoid, Ant U-Maze, Arm Grasp.
2. For each feature, compute its temporal activation FFT during eval
   rollouts.
3. Measure feature-mode alignment vs null baselines:
   - Random policy null
   - Phase-shuffled rollout null
   - PCA/ICA comparison (is it just dimensionality reduction?)
4. Causal interventions: ablate per-feature, measure behavior-specific
   deltas (gait frequency, goal heading, contact timing).

**Deliverables:** Figures 4a (alignment scatter with null), 4b (causal
intervention behavior-deltas).

### Phase 5 (weeks 10–14): Cross-modal LM probes (appendix)

Extracted from main paper per critique. Run if time permits as
exploratory cross-domain evidence.

1. Run the same mixer architectures through MQAR (Arora et al. 2024) and
   induction-head benchmarks.
2. Measure correlation between LM mechanistic scores and RL spectral-match
   scores.
3. Frame as "preliminary cross-modal correlation; not load-bearing."

---

## 7. Headline figures

**Figure 1 — Three spectra per env, three primitive niches.**
Rows: Humanoid (locomotion), Ant U-Maze (navigation), Arm Grasp
(manipulation). Columns: ρ_random, ρ_trained, ρ_skill = ρ_trained −
ρ_random. Color: spectral density in (|λ|, ω) bins. Sells the controlled-
DMD framing in one figure.

**Figure 2 — TransferMatch predicts transfer gain.**
Scatter of predicted vs actual transfer gain across source-target-arch
triples. Held-out points colored. Diagonal → R² ≥ 0.6 → law holds. Marginal
panels show how much each baseline (env-only, arch-only, etc.) lags.

**Figure 3 — Phase-modulated DMD-STU speeds up matched transfers.**
Training curves for STU on a matched transfer pair (e.g., Ant Locomotion
→ Ant U-Maze) under random / default / DMD-STU init. Inset: same on a
mismatched pair (no speedup), showing the specificity required by H4.

**Figure 4 — Mechanistic alignment.**
4a: SAE feature peak frequency vs nearest DMD mode frequency, with null
baseline shown as gray cloud. 4b: per-feature ablation behavior-deltas
showing specificity (gait feature hurts gait, not heading).

**Figure 5 — Architecture spectral fingerprints.**
G_𝒜(|λ|, ω) heatmaps for STU, Mamba-2, attention, and a 3-way hybrid.
Different bands; different envelopes.

**Figure 6 — Composition recovered from spectra.**
For each compound env, predicted TransferMatch from each primitive
specialist (rows = primitives × architectures, cols = compound envs);
realized transfer gain in the cell.

---

## 8. Risk register (revised)

| Risk | Likelihood | Mitigation |
|---|---|---|
| H1 fails: spectra not reproducible across reseeds | low | DMDc on dynamical systems is well-established; if random-policy spectra fluctuate, likely a stochasticity issue fixable by averaging more rollouts. |
| H2 fails: architectures look alike under probing | low | Even random-init networks have measurable transfer functions; if they all look alike, it's a probe-design problem and we use Jacobian-based response on trained networks. |
| H3 fails: no held-out predictive power | **moderate** | This is the load-bearing claim. If R² is low, fall back to "spectral compatibility predicts architecture *ranking*" (a weaker but useful claim). |
| H4 fails: DMD-STU init shows no speedup or unspecific speedup | moderate | The algorithm is one of three contributions; if it fails specifically, the theory + characterization stand. We frame as "init shape doesn't matter as much as predicted; theory still holds." |
| Trained policies aren't available for some envs | moderate | Wave-1 PPO results from PLAN.md cover ~6 envs. For envs without trained policies (binpick, ball_maze) we restrict to random-action analysis, smaller transfer grid. |
| Action distribution still influences DMDc spectrum | low | DMDc factors out the LINEAR action effect. Nonlinearities still leave residual policy-dependence. We mitigate by collecting both random + trained rollouts and reporting both spectra explicitly. |
| Compute exceeds budget | low | Phase 0–1 are cheap (no training). Phase 2 transfer experiments dominate; can scale down N×M grid if needed. |
| Reviewers attack DMDc as "still policy-dependent" | moderate | Pre-empt in the methods section. Distinguish open-loop / closed-loop / skill spectra explicitly. Cite Proctor 2016 and Brunton's textbook chapters. |
| The "phase-modulated STU init" doesn't connect to the math correctly | low (now) | The connection is in the original spectral-filtering paper (Agarwal et al. 2024 §3-4). We rederive in our methods section. |

---

## 9. Acceptance assessment (revised after 2026-04-27 canary)

### NeurIPS odds, with current empirical state

| Outcome | Odds |
|---|---|
| H1 + H2 + H3 hold + Fig 1 quantitative + C2 TransferMatch canary positive | **55–70 %**, solid acceptance plausible |
| H1 + H2 + H3 hold; C2 marginal (architecture *ranking* only, not gain) | 30–45 %, borderline |
| Only H1 + H2 hold; C1 quantitative; C2 untested | 10–15 %, workshop tier |
| H1 fails (within-policy spectra not reproducible across reseeds) | <10 %, paper rebuilds from scratch |

The **previous** odds table assumed C3 (DMD-STU init) would land at ≥2×
matched / ≤1.2× mismatched speedup. That hypothesis (H4) failed at L=32,
q=3, fair normalization. C3 is now an appendix negative control, NOT a
hypothesis the paper depends on for acceptance. The remaining
hypotheses H1, H2, H3 are unaffected.

### What's already in evidence (as of 2026-04-27)

- **C1 quantitative.** Three primitive niches (humanoid / ant / ant_push)
  show DISTINCT skill-spectrum signatures (mean pairwise cos-dist of
  ρ_skill = 1.11, vs 0.21–0.24 for the unfactored spectra). Figure 1
  (3-row × 3-col heatmap) on disk. The three signatures are interpretable:
  *stabilization* (humanoid), *gait emergence* (ant, with ρ_skill peaks
  at ±1–3 Hz aligning with the behavior PSD peak), *contact dynamics*
  (ant_push).
- **C3 negative control.** A residualized + y_RMS-matched DMD-phase init
  at L=32, q=3 does not significantly beat band-matched uniform/random
  controls. Paired Δfinal IQM CIs cross zero on every metric the advisor
  pre-specified (final IQM, best-so-far IQM, AUC, threshold reliability).
  Default-large with 28 σ-weighted Hankel filters is the strongest
  matched-capacity baseline. → Appendix.

### Why this still beats the previous plan

- **C1 became measurable, not just promised.** The skill-spectrum
  decomposition is literally visible in three heatmaps and quantified
  by three numbers per env.
- **DMDc** (not plain DMD) — the "spectrum is policy-dependent" attack
  is pre-empted methodologically.
- **C2 is the load-bearing claim**, not a side-show. The paper succeeds
  if the transfer law predicts. C3 was never required for the predictive
  story to work.
- **Held-out leave-one-out validation** for C2 instead of random splits.
- **SAE / cross-modal still demoted to supporting** so the paper has a
  clear spine.

---

## 10. What survives from PLAN.md

- Mixer codebase (`src/stj/rl/`) — unchanged
- JaxGCRL environment integration — unchanged
- PPO trainer — unchanged
- Wave-1 niche-map data (630 runs) — becomes:
  - Source for *trained policy checkpoints* used in DMDc Phase 0
  - One column of the TransferMatch validation table
  - Architecture comparison baselines for Phase 2
- The 23-env taxonomy — becomes the test bed for spectral analysis
- The composition law — a *consequence* of TransferMatch on compound envs,
  not a separately stated claim
- H4 mechanistic specialization → reframed as Phase 4 (supporting)

---

## 11. What dies from PLAN.md

- "Niche map" as a headline result. Demoted to a supporting figure (the
  primitive-niche pattern in the spectral fingerprints in Phase 1).
- The descriptive composition law `compound ≈ weighted_min(primitives)`.
  Replaced with the TransferMatch overlap law.
- The CRL appendix. Removed entirely — the orthogonal-axis framing is
  cleaner without it. Saves ~ 1 month.
- "Architecture-environment match" as the headline. Replaced with
  "skill-target-architecture transfer match", which is more original and
  more useful.
- The first ROADMAP's "5 contributions in case 4 fail" structure. Replaced
  with one central claim + two supporting threads.

---

## 12. First-week plan (concrete)

### Day 1 (today): policy-driven DMDc on Humanoid

`analysis/env_spectrum.py` already supports random-action DMDc and the 2D
spectral density. Add a `--policy-checkpoint <path>` flag and a small
rollout-collection variant that uses the checkpoint's actor instead of
uniform-random actions. Implementation crib: `analysis/render_rollout.py`
already loads checkpoints; reuse that plumbing.

Run on Humanoid with:
- Random-action rollouts → ρ_random
- Wave-1 stu-d8-s0 PPO checkpoint → ρ_trained^stu-d8

### Days 2–3: same triple for Ant U-Maze and Arm Grasp

Three primitive categories represented. Three (random, trained) pairs.
Generate Figure 1 v0 (three rows, two columns).

**Decision point:** does ρ_trained look qualitatively different from
ρ_random? If yes, the skill-spectrum decomposition is real and the project
is alive. If no, we pivot to something else (probably "DMDc-STU init for
warm-starting" as a standalone algorithmic paper).

### Days 4–5: STU empirical response

Build a simple probe harness that initializes STU at the canonical
(d_model, n_layers, n_heads), feeds (a) sinusoids at 32 frequencies,
(b) white noise, (c) step inputs, and records the per-frequency gain in
the output. Plot G_STU(ω). Compare to the analytic G_STU formula derived
from filter projection.

### Day 6: stand-up review

Three things to check before committing the next two months to this plan:

1. **Phase-modulated STU init does what the math says.** Implement the
   init, verify on a synthetic LDS (input = sum of known-frequency modes;
   STU output should track the input).
2. **Spectra differ across primitive categories.** From Days 1–3, do
   locomotion / navigation / manipulation envs have visibly different
   `ρ(|λ|, ω)` densities?
3. **Wave-1 checkpoint quality is sufficient for trained-policy spectra.**
   Wave-1 ant_push and ant_ball_big_maze were largely proxy-survival; their
   "skill spectra" may be uninformative. Decision: which envs make the
   final transfer grid?

If all three check out, run Phase 2 on a small N × M grid and have a
TransferMatch scatter by week 4. If not, we know the failure mode within a
week, with everything documented and the code in place to pivot.

---

## 13. The single most important question for the first week — ANSWERED 2026-04-27

> Does the policy-induced spectrum `ρ_trained` differ structurally from
> `ρ_random`, in a way that aligns with what the policy is *behaviorally*
> doing on the task?

**Answer: YES — across-env, with primitive-niche-distinct signatures.
Per-env signatures are not always the predicted "1–3 Hz gait peak":**

- **Humanoid** (locomotion, IQM 4141, ep_len 766/1000): trained policy
  CONCENTRATES probability mass at (|λ|=1, ω≈0) and SUPPRESSES off-axis
  ±5–10 Hz oscillations. ρ_skill cos-dist from ρ_random = 0.017
  (small, but ‖ρ_skill‖₁ = 0.375, structural). Behavior PSD peaks at
  3.5 Hz; DMD eigenvalues span this range but most have small
  amplitude — partial alignment. **Signature: stabilization.**
- **Ant** (locomotion, IQM 758@step_970, ep_len 642): trained policy
  ADDS mass at off-axis ±1–3 Hz; SUPPRESSES drift. ρ_skill cos-dist
  from ρ_random = 0.100. Behavior PSD peak 1.25 Hz; **largest DMD mode
  visually centered on the PSD peak — clean alignment.** Signature:
  **gait emergence — exactly the §13 prediction.**
- **Ant Push** (manipulation/contact, IQM 2627, ep_len 746): trained
  policy ADDS modes at LOWER |λ| (~0.85–0.95) with broader spread;
  ρ_skill cos-dist 0.404 — **largest skill-spectrum effect of the
  three envs.** Multiple DMD modes align with the 2.5 Hz behavior PSD
  peak. **Signature: contact dynamics.**

Quantitative cross-validation:

  | Pairwise cos-dist | ρ_random | ρ_trained | **ρ_skill** |
  |---|---:|---:|---:|
  | mean off-diagonal | 0.242 | 0.214 | **1.110** |

  ρ_skill is **~5× more discriminative across primitive niches** than
  ρ_random or ρ_trained. (humanoid, ant) skill cos-dist 1.561 means
  *anti-correlated* — "stabilization" and "gait emergence" are different
  operations on env dynamics, not different magnitudes of one operation.

The skill-spectrum decomposition is real, the project is in the main
branch (not pivot), and Figure 1 is on disk.
