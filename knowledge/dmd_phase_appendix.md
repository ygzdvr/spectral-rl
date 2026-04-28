# Appendix: DMD-Phase STU Initialization — Negative Control

> **Headline claim, retired:**
> *At L=32, DMD-derived residual phases do not outperform band-matched
> phase priors under fair normalization.*

This appendix documents the L=32 DMD-phase STU initializer as a studied
negative control. The construction is principled (Agarwal et al. 2024 §3
spectral-filtering theory says that for a stable LDS mode at λ=r·e^{iθ},
the impulse response decomposes into a radial part — covered by Hankel
filters — and a phase part `e^{iθ·t}` that must be supplied separately).
The natural step is to take the dominant DMD eigenvalue arguments θ_i
and use them as cos/sin modulation phases. We tested this rigorously and
it does not improve PPO sample efficiency at the configuration tested.

---

## A.1 Construction and ablation history

For each STU layer's filter bank `{φ_h}`, define phase-modulated wave
filters

    Φ^cos_{h, θ_i}(t) = σ_h^{1/4} · φ_h(t) · cos(θ_i · t)
    Φ^sin_{h, θ_i}(t) = σ_h^{1/4} · φ_h(t) · sin(θ_i · t)

with q phases θ_i drawn from the env's DMDc spectrum. The total filter
count is **F = H · (1 + 2q)**. We compared 5+ score functions, 3
normalization modes, and a Gram-Schmidt residualization of modulated
filters against the radial bank.

The principled selection criterion turned out to be:

    score_i = mode_energy_timeseries_i × |λ_i|^γ × (1 - ProjScore_radial(μ_{r_i, θ_i}))

i.e. **energy × persistence × residual-against-radial-bank** — modes that
are dominant AND not already covered by the standard Hankel filters. This
"useful phase-init spectrum" is distinct from the "dominant skill spectrum"
(energy alone): the former picks oscillatory modes at 1–3 Hz, the latter
collapses to drift modes at <0.5 Hz that the radial bank trivially covers.

## A.2 Empirical results — Humanoid, L=32, H=4, q=3, F=28

### Configuration

- Filter length **L = 32** (matches stj.config.max_sequence_length)
- **H = 4** σ-weighted Hankel filters (radial)
- **q = 3** DMD phases per filter, ×2 for cos/sin = 24 modulated
- Total **F = 28** filters per variant (matched capacity)
- Phase NMS at 0.1 Hz (rejects near-duplicate phases)
- Residualization: Gram-Schmidt against (radial ∪ already-accepted
  modulated), with relative-residual threshold 1e-3 to filter
  numerical-noise-only residuals
- Pad: when GS produces fewer than F orthogonal columns (because some
  modulated filters collapse fully into the radial span), fill with
  next-largest-σ Hankel eigvecs orthogonalized against everything before
- Normalization: rescale per-bank so STU branch output RMS matches
  default-large at frozen init (Path B, y_RMS-matched)

### Baselines, all at matched F=28 and y_RMS-matched

1. **default-large** — 28 standard σ-weighted Hankel filters, no phase
   modulation
2. **band-uniform-resid-yrms** — phases θ_p = (p+1)·π/(q+1) clipped to
   [0.5, 5] Hz, residualized + y_RMS-matched
3. **band-random-resid-yrms** — phases ~ Uniform([0.5, 5] Hz),
   residualized + y_RMS-matched
4. **dmd-energy-resid-yrms** — phases from DMDc, ranked by energy ×
   |λ|^γ (drift-dominated)
5. **dmd-residual-resid-yrms** — phases from DMDc, ranked by energy ×
   |λ|^γ × (1 − radial_proj) (oscillatory)

### Hyperparameters (matched to working niche-map regime)

`data.num_envs=2048, data.env_kwargs.dense_reward=true, ppo.rollout_len=5,
ppo.num_minibatches=32, ppo.gamma=0.97, ppo.entropy_coef=0.01,
ppo.target_kl=0.015, total_env_steps=10M, eval every 2M.`
3 seeds per variant.

### Bank stats (post-residualization, post-y_RMS-rescale)

| Variant | Frob | y_RMS / default | gram eff_rank | max coh | min ‖col‖₂ | near-zero cols |
|---|---:|---:|---:|---:|---:|---:|
| default-large | 0.92 | 1.000 | 7.70 | 0.000 | 0.010 | 0 |
| band-uniform | 1.29 | 1.000 | 26.75 | 0.000 | 0.038 | 0 |
| band-random | 1.14 | 1.000 | 26.75 | 0.000 | 0.033 | 0 |
| dmd-energy | 1.23 | 1.000 | 26.75 | 0.000 | 0.036 | 0 |
| dmd-residual | 1.18 | 1.000 | 26.75 | 0.000 | 0.037 | 0 |

All banks are full-rank, fully orthogonal, equal y_RMS. grad_norm at
init is 0.5–0.6× of default-large for the 4 phase-bank variants
(consequence of orthogonal banks vs σ-weighted Hankel; documented but
not matchable without re-architecting the model).

### Final IQM, n=3 per variant

| Variant | mean ± std | per-seed |
|---|---:|---|
| **default-large** | **4249 ± 128** ★ | [4314, 4362, 4070] |
| band-random-resid-yrms | 3477 ± 1096 | [4311, 1928, 4193] |
| dmd-energy-resid-yrms | 3472 ± 474 | [3749, 4075, 3424] |
| **dmd-residual-resid-yrms** | **3334 ± 569** | [3592, 2546, 3865] |
| band-uniform-resid-yrms | 3179 ± 920 | [4304, 3184, 2049] |

### Bootstrap-paired Δ vs dmd-residual-resid-yrms (10k resamples, 95% CI)

| Baseline | ΔFinal IQM | ΔAUC | Verdict |
|---|---|---|---|
| default-large | −915 [−1816, −205] | −300 [−902, +80] | **default beats dmd-residual** (CI excludes 0) |
| band-random-resid-yrms | −143 [−719, +617] | −236 [−484, +13] | tied |
| band-uniform-resid-yrms | +155 [−712, +1815] | +132 [−238, +389] | tied |
| dmd-energy-resid-yrms | −138 [−1530, +676] | −259 [−663, +200] | tied |

### High-threshold reliability (seeds reaching 3800 IQM)

| Variant | reliability |
|---|---:|
| default-large | 3/3 |
| band-random-resid-yrms | 2/3 |
| dmd-energy-resid-yrms | 1/3 |
| dmd-residual-resid-yrms | 1/3 |
| band-uniform-resid-yrms | 1/3 |

## A.3 Pre-registered success criterion (failed)

> *"dmd-residual-resid-yrms must beat both residualized band controls
> (band-uniform-resid-yrms AND band-random-resid-yrms) on at least one
> of: final IQM, best-so-far IQM, AUC, or high-threshold reliability."*

Result for all four metrics:

| Metric | dmd-residual vs band-uniform | dmd-residual vs band-random |
|---|---|---|
| final IQM | tied (+155, CI crosses 0) | tied (−143) |
| best-so-far IQM | tied | tied |
| AUC | tied (+132) | tied (−236) |
| reliability @ 3800 IQM | 1/3 vs 1/3 — tied | 1/3 vs 2/3 — band-random ahead |

**dmd-residual-resid-yrms ties the band controls on every metric and
significantly loses to default-large.**

## A.4 Why the algorithm fails at this configuration

Two structural reasons:

1. **L=32 is too short for q=3 phases to add useful capacity.** Of 24
   modulated filters constructed (4 radial × 3 phases × 2 cos/sin), only
   5–7 survive Gram-Schmidt against the radial span before collapsing
   (cos(θ·t) ≈ 1 over t∈[0, L) when θ is small). Padding the bank with
   extra σ-weighted Hankel eigvecs to reach F=28 means **17–19 of 28
   columns are just default-large filters in disguise**. The bank
   converges toward default-large at the matched-capacity boundary.

2. **σ-weighted radial filters dominate gradient flow at init.** The
   raw (unnormalized) phase-modulated bank has ~2× the Frobenius norm of
   default-large at the same F, which gave a +13% IQM lead in an earlier
   un-normalized canary. Frobenius-matching kills that lead. The
   activation-scale audit confirms y_RMS, not Frob, is what determines
   PPO's optimization trajectory.

## A.5 What would revive C3 (out of scope for this paper)

- **Longer L (e.g., L=64).** Larger filter window gives small-θ phases
  room to differ from constant; more modulated filters survive GS;
  bank has genuine "phase content" rather than pad. Requires retraining
  baselines and is a different model.
- **Transfer setting.** The current canary is from-scratch. The original
  H4 prediction was speedup on *spectrally-matched transfers*, not
  from-scratch. We never tested transfer.
- **Higher-frequency-only phase pool.** Force `min_phase_hz = 1.0` or
  higher so all chosen phases lie in a regime where cos(θt) varies
  meaningfully over L=32. This was logged but not run as a primary
  experiment.

## A.6 What survives as a useful artifact

- The **dmd_stu_init.py** module: residual-residualized phase-bank
  construction, full normalization modes (none / frob / column), Gram-
  Schmidt with relative-threshold rank-deficiency detection, padding
  with σ-weighted Hankel eigvecs, activation-scale audit, bank
  metadata (frob, mean_l2, std_l2, max_coh, gram_eff_rank,
  normalization_mode).
- The **`make_dmd_phase_banks.py`** script and its tests serve as a
  general-purpose tool for constructing phase-modulated wave-filter
  banks from any DMDc spectrum.
- The methodology of **fair-normalization ablation** (Frob → y_RMS →
  bootstrap-paired Δ + per-bank scale audit) is reusable for any
  matched-capacity comparison of filter banks.

## A.7 Files on disk (for reproducibility)

- Banks: `data/banks/humanoid_F28_resid_yrms/{band_uniform, band_random,
  dmd_phase_energy, dmd_phase_energy_residual}_yrms.npz`
- Configs: `configs/rl-ablations-dmdphase-resid-yrms/humanoid-stu-*.yaml`
- Submission: `scripts/rl/slurm/submit_dmdphase_residyrms_canary.sh`
- Training logs: `runs/slurm/logs/dmdresid-humanoid-*-s*.{out,err}`
- Analysis: `analysis/dmdphase_curve_analysis.py` (paired bootstrap)
- Init audit: `analysis/dmdphase_init_audit.py`
