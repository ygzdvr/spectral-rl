# Retrieval-Aware Distillation for Transformer-SSM Hybrids

**Authors:** Aviv Bick (CMU), Eric P. Xing (CMU / MBZUAI), Albert Gu (CMU / Cartesia AI)
**ArXiv:** 2602.11374 (Feb 2026)
**Source unpacked:** `/scratch/gpfs/EHAZAN/hd0216/spectral-transformer-jax/knowledge/2602.11374/`

---

## TL;DR

A pretrained Transformer can be distilled into a Transformer-SSM hybrid that matches teacher performance while keeping only **~2% of attention heads** — specifically the ones implementing "Gather-and-Aggregate" (G&A) in-context retrieval. Identify those heads by ablation on a synthetic KV-retrieval task; replace the rest with Mamba-2 heads; run modified MOHAWK distillation. Result: 5–6× memory savings vs other hybrids (Mamba-In-The-Llama, MOHAWK) at comparable downstream accuracy. Bonus finding: once attention handles retrieval, the SSM's state dim can shrink 8× (64 → 8).

This is essentially the strongest empirical version yet of the **"hybrid models work because mechanisms specialize for distinct functional roles"** claim — and that's the same claim the spectral-transformer-jax `FINAL.MD` plan makes for RL.

---

## Core mechanism: Gather-and-Aggregate heads

In language modeling, attention beats SSMs primarily on *in-context retrieval* (Zoology, MQAR). Bick et al. previously showed (Gather-and-Aggregate, 2025) that this gap is localized to a small set of attention heads with two roles:

- **Gather heads:** compress local info into "transport tokens" (e.g., move semantic content of `scallops:50` into the trailing `\n`).
- **Aggregate heads:** at query time, attend to the transport tokens to retrieve the matching value.

Transformers do this explicitly via attention; SSMs approximate it implicitly and badly. The new paper's contribution is *operationalizing* this: identify the G&A heads in a trained Transformer via per-head ablation, keep them, replace everything else.

## Method

**Step 1 — Identify G&A heads.** For each attention head in the teacher, mask its output to zero, measure the accuracy drop on a synthetic KV-retrieval task. Sort heads by drop magnitude.

**Step 2 — Construct the hybrid.** Keep top-`k` attention heads (with their original Q/K/V/output projections). Replace all other heads with `DiscreteMamba2` blocks of matching head dimension. Some layers become pure SSM (no top-`k` heads in that layer); other layers become heterogeneous (some attention heads + some SSM heads in parallel within the same layer).

**Step 3 — Feature alignment ("Adapter").** Before the post-attention output projection, apply a parameter-free LayerNorm to align the attention output's mean/variance to the SSM output's. Stabilizes the residual stream when the two branches have very different output statistics. **No new learnable parameters** — moves the existing output projection after the norm.

**Step 4 — Distill via modified MOHAWK.** Skip the *Matrix Orientation* phase (since retained heads already match teacher feature space). Run only:
- *Hidden-State Alignment* — match block-level outputs via L2.
- *Knowledge Distillation* — full-model fine-tune with logit cross-entropy.

12B tokens of training (Fineweb-edu + Finemath-4Plus, 50/50, 2048-token packed). 8 H100 GPUs, FSDP, AdamW (β₂=0.95, wd=0.1), WSD schedule.

## Headline empirical results

Applied to **Llama-3.2-1B-Instruct** (512 attention heads total) and **Qwen-2.5-1.5B-Instruct**:

| Heads kept | Coverage on retrieval-heavy tasks | Coverage on knowledge tasks |
|---|---|---|
| 0 (pure SSM) | ~50% | reasonable |
| 10 (~2%) | **>95%** | preserved |
| 20–30 | ~98% | preserved |
| ≥128 (≥25%) | ~99% (no benefit over 10–20) | preserved |

Specific lifts going from 0 → 10 retained heads:
- SWDE: **27.7% → 71.1%**
- KV-Retrieval (synthetic): **13.2% → 99%**
- Lambada perplexity: substantial drop, mostly on retrieval-heavy tokens

Comparison vs heuristic placement (fixed interleaving used in MOHAWK; annealed in Mamba-In-The-Llama): both heuristic baselines need 25–50% of heads; this method matches them at 2%.

**SSM state dim ablation** (top-20 heads fixed, varying `d_state`):
- `d_state=64`: full performance
- `d_state=8`: minimal degradation
- `d_state=4`: starts to drop, still beats SSM-only baseline at `d_state=64`

**Localization check.** Post-distillation, ablate each head in the student and rank by retrieval sensitivity. Of the top-20 most retrieval-sensitive heads in the hybrid: **11 are attention** (out of the 20 retained), only **5 are SSM** (out of 492 converted). G&A functionality stays where it was placed.

---

## Connections to `FINAL.MD` and the spectral-transformer-jax project

This paper is the closest LM-side analogue of the central claim in `FINAL.MD`. Maps as follows:

| `FINAL.MD` claim | This paper's analogue |
|---|---|
| Mixer architectures have functional niches in RL | Attention heads have a specific functional role (retrieval) in LM |
| Hybrid wins compounds | Hybrid recovers Transformer performance with 2% attention |
| Gate dynamics reveal which mechanism does what | Per-head ablation reveals which heads do what |
| 3-way: STU + Mamba + Attn | 2-way: Attn + Mamba |

The paper *empirically validates* the user's premise that hybrids work because of functional specialization, not just because of mixed capacity. This is the strongest existing precedent — citation worthy as motivation in `FINAL.MD`'s related work.

### Concrete things to consider importing into the project

**1. Per-branch (and per-head) ablation as a post-hoc analysis.**
The paper's evaluation methodology — train a hybrid, then ablate each component, measure the per-task drop — should be a Phase 5 ablation in `FINAL.MD`. Specifically: after training the 3-way hybrid on `ant_ball_big_maze`, ablate each of (STU branch, Mamba branch, Attn branch) at eval time and measure drop on:
- Locomotion sub-metric (gait stability, forward velocity)
- Navigation sub-metric (heading-to-goal accuracy)
- Manipulation sub-metric (contact rate with ball)

If STU ablation hurts locomotion specifically and Attn ablation hurts navigation specifically, that's a parallel localization result to this paper's "G&A stays in attention." Pairs with the gate-trace headline figure: gates *predict* which mechanism does what during training; ablations *verify* it after training.

**2. Feature alignment (Adapter) before concatenation.**
The paper's parameter-free LayerNorm before output projection is worth trying in `MixedBlock`. Right now (`src/stj/models/blocks.py:240`), branches are gated with SiLU then concatenated. If branch outputs have different output statistics (likely — STU's filter outputs are very different from attention's softmax-weighted values), an Adapter-style normalization might stabilize training, especially in the early phase where one branch dominates. Cheap to try, no new parameters.

**3. SSM state-dim ablation in the hybrid.**
The paper's "8× state shrinkage in hybrid Mamba" finding suggests that when Mamba is paired with other mechanisms, it doesn't need to do all the work. In the spectral-transformer-jax probe configs, `mamba_d_state: 64` is set for both single-family and hybrid configs. Worth running an ablation: in the 3-way hybrid, does `mamba_d_state=8` perform similarly to `mamba_d_state=64`? If so:
- Saves memory
- *And* it's a mechanistic signal: Mamba's burden has been offloaded
- Could be a small ablation figure in the paper

**4. Identification methodology for the niche claim.**
The paper identifies the *teacher's* G&A heads via synthetic KV-retrieval ablation, then preserves them. The user's setup is different — train hybrid from scratch, not distill — but the analogous question is: **after training, which branches in which layers carry which sub-skill?** Tools to use:
- Per-branch gate norms (already planned)
- Per-branch ablation post-training (new — adopt this paper's methodology)
- Per-layer comparison: do specific layers concentrate locomotion-handling? navigation-handling?

**5. Caveat: the 3-way story has no LM precedent.**
This paper is 2-way (Attn + Mamba). It does not include STU or anything STU-like. The user's 3-way framing (STU + Mamba + Attn) is more ambitious and has fewer precedents in the literature — the closest hybrid mixer literature is all 2-way. If H2-Mamba fails (no manipulation niche under CRL), the 2-way fallback (STU + Attn) actually has a better-supported narrative arc.

### Things to not import

- **The distillation framework itself.** This paper distills from a pretrained Transformer; the user's project trains hybrids from scratch on RL. Distillation isn't the right pipeline for the RL setup.
- **The MOHAWK pipeline.** Unnecessary for from-scratch training.
- **G&A specifics.** The "Gather-and-Aggregate" mechanism is a language-modeling phenomenon (transport tokens at word boundaries). RL has different functional decompositions; the analogues would be primitive-specific (e.g., "swing-leg gating" for locomotion, "goal-direction lookup" for navigation).
- **The 2% number.** Sparse retention works in LM because attention is rare and expensive; in the user's RL setup, the attention/STU/Mamba branches are roughly equal-cost, so "preserve 2%" doesn't translate.

---

## Position in the literature

This paper combines two threads:
1. **Functional localization in mixers** (Gather-and-Aggregate, Zoology, MQAR) — diagnoses *what* attention does that SSMs don't.
2. **Hybrid distillation** (Mamba-In-The-Llama, MOHAWK, Llamba, Hymba, Jamba, Zamba) — *how* to make hybrids.

The contribution is the bridge: use (1) to inform (2). Heuristic placement is wasteful because it doesn't know which heads matter; targeted retention via ablation is efficient because it does.

For `FINAL.MD`'s related-work section, this is a citation in two places:
- **Motivation** for "mixer hybrids work via functional specialization, not just mixed capacity."
- **Methodology contrast:** "prior work establishes per-head functional roles in LM via post-hoc ablation; we establish per-branch functional roles in RL via training-time gate dynamics."

The methodological contrast — *post-hoc ablation* vs *training-time dynamics* — is actually a real advantage of the user's project. Ablation tells you what the converged model uses; gate dynamics tells you when each mechanism *came online*. The latter is the more interesting story (sequential acquisition) and is the user's headline.

## One-line takeaway for `FINAL.MD`

> The strongest existing evidence that mixer hybrids beat single-family models because of functional specialization (not capacity) — directly motivates the niche+hybrid claim. Adopt the post-training ablation methodology as a Phase 5 supporting analysis; consider Adapter-style feature alignment in `MixedBlock`; run the Mamba `d_state` ablation in the 3-way hybrid as a mechanistic check.
