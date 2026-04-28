# Attention to Mamba: A Recipe for Cross-Architecture Distillation

**Authors:** Abhinav Moudgil (MILA, Apple intern), Ningyuan Huang (Flatiron, Apple intern), Eeshan Gunesh Dhekane, Pau Rodríguez, Luca Zappella, Federico Danieli (Apple)
**ArXiv:** 2604.14191 (April 2026, ICLR 2026 / NeurIPS 2025 submission)
**Source unpacked:** `/scratch/gpfs/EHAZAN/hd0216/spectral-transformer-jax/knowledge/2604.14191/`

---

## TL;DR

A two-stage recipe for distilling a pretrained Transformer (Pythia-1B) into a *pure* Mamba-style SSM (no retained attention layers, unlike Bick et al. 2026):

1. **Stage 1 — Softmax → Linear Attention** via Hedgehog (learn an MLP feature map φ such that φ(Q)·φ(K)^T ≈ exp(QK^T)/√d). Cosine-matching loss to teacher block outputs. ~1B tokens (10% of budget).
2. **Stage 2 — Linear Attention → Mamba** via the SSM↔Linear-Attention duality (Dao & Gu 2024). Initialize Mamba parameters: `B ← φ(K)`, `C ← φ(Q)`, `Λ ← I`, value projection from `V`. Then unlock conv + gate branches and fine-tune end-to-end with cross-entropy on ground-truth tokens. ~9B tokens (90% of budget).

Result: **Pythia-1B → HedgeMamba-1B preserves teacher performance** (PPL 13.86 → 14.11) at 10B tokens, ~2.7% of the teacher's pretraining budget. Naive direct Transformer→Mamba distillation fails (PPL > 100) — confirms prior negative results.

---

## Core method

### Stage 1: Hedgehog feature map

Goal: replace `softmax(QK^T/√d)` with `φ(Q)φ(K)^T` for some learnable φ.

By Mercer's theorem, `exp(x^T y) = ⟨φ*(x), φ*(y)⟩` for some infinite-dimensional φ*. Hedgehog approximates this via a single-layer MLP: `φ_MLP(x) = σ(Wx + b)`.

Training: freeze everything else in the teacher, replace each attention block with its Hedgehog version, learn W, b per layer by cosine-matching the *block output* of the linearized version to the teacher's. Pure parameter learning, no full fine-tune yet.

### Stage 2: HedgeMamba block

Goal: leverage the SSM↔Linear-Attention duality to upgrade the linearized attention to a full Mamba block, then fine-tune.

The duality (Dao & Gu 2024): for input-dependent SSM with Λ ≡ I, the recurrence `h_l = h_{l-1} + B_l ⊗ X_l, y_l = C_l^T h_l` is structurally equivalent to Linear Attention with `K = B`, `Q = C`, `V = X`. So:

| Linear Attention | Mamba |
|---|---|
| φ(K) | B |
| φ(Q) | C |
| I | Λ (set to identity) |
| V | X (modify Mamba to accept value projection) |

After init, three additional Mamba components are unlocked progressively:
- **+SSM**: learn Λ (causal mask) and B, C as input-dependent (departing from Λ=I)
- **+Conv**: short causal convolution at input (1D conv, kernel ~4)
- **+Gate**: SiLU-gated branch (the standard Mamba gating)

Each is initialized to behave like identity initially so Hedgehog's learned φ is preserved.

### Score normalization

Linear attention `(φ(Q)φ(K)^T)V` lacks softmax's normalization. They add a parallel pass over V=1 to compute the normalization denominator, and the final output is `Y_φ / Ȳ_φ`. Implementation: pack `[V; 1]` into a wider value tensor and duplicate Λ; one SSM pass produces both numerator and denominator.

---

## Key empirical findings

**Token budget allocation matters.** The Hedgehog paper recommended 50/50 split between stage 1 and stage 2; this paper finds the optimum is **10/90** (stage 2 dominates). A 0/100 split (skip Hedgehog initialization, just fine-tune the architecture from scratch) gives worse PPL (17.08 vs 14.11). A 100/0 split (Hedgehog only, no fine-tune) is much worse (25.71). Both stages are necessary, but stage 2 needs the bulk of the tokens.

**Gate branch is the biggest contributor.** Component-by-component ablation:
- Hedgehog only: PPL 14.89, AVG downstream 41.73
- + SSM: PPL 14.89, AVG 41.75
- + Conv: PPL 14.89, AVG 41.95
- + Gate (full HedgeMamba): **PPL 14.58, AVG 42.16**

The gate branch (SiLU-multiplicative gating around the SSM output) is solely responsible for the perplexity improvement. SSM and conv contribute small downstream-score improvements but don't move PPL.

**Scales reasonably with token budget.** PPL: 1B tokens → 16.56, 2B → 15.61, 3B → 15.15, 10B → 14.11. Has not saturated at 10B.

**Naive distillation fails.** Direct Pythia-1B → Mamba-1B distillation with no Hedgehog stage results in PPL > 100. The principled initialization is load-bearing.

---

## Connections to `FINAL.MD` and the spectral-transformer-jax project

### Direct relevance: low–moderate

This paper is about *distillation methodology* — converting a pretrained Transformer into a pure-SSM model. The user's project is *training-from-scratch architecture comparison*. The methodology doesn't transfer.

But several insights do:

**1. Gate-branch importance is empirically reconfirmed.** The user's `MixedBlock` already has `head_gating=True` as the recommended config. This paper's component ablation independently confirms that gating is the most impactful Mamba component. Worth a brief citation in the methods section: "the gate branch is empirically the most performance-critical Mamba component (Moudgil et al. 2026)."

**2. SSM↔Linear-Attention duality.** The paper makes the duality concrete: Mamba is, structurally, input-dependent linear attention. This is useful framing for the niche claim — if Mamba is "linear attention with selective state," then "Mamba's niche" should be where input-dependent linearization helps but full quadratic attention is overkill. For the user's RL setup, this might be: tasks with structured but selective dependencies (contact dynamics where the relevant past state depends on what's currently happening).

**3. Direct Transformer → Mamba distillation fails.** Independent evidence that Mamba and Attention are *not* trivially exchangeable, even at the parameter level. This supports the user's framing that the three architectures (STU, Mamba, Attn) have functionally distinct roles — they're not just "different ways to implement the same thing."

**4. Component-wise initialization insights.** The paper's Stage 2 trick — initialize new components to behave like identity, then unlock them — is a useful pattern for the user's training. If the 3-way hybrid is hard to train end-to-end at the start, you could initialize attention/STU/Mamba branches independently (or with one branch dominant) and progressively unlock the others. This is *not* in `FINAL.MD` and probably not needed since gating provides a similar effect, but it's a useful fallback if the hybrid training is unstable.

### Things NOT to import

- **The whole distillation pipeline.** Not relevant — user trains from scratch on RL.
- **Hedgehog feature maps.** STU is a different family; adding Hedgehog as a fourth architecture is scope creep.
- **HedgeMamba as an architecture choice.** It's an attention→SSM bridge specifically for distillation; the user has STU and stock Mamba2 already.

### Comparison with the Bick et al. 2026 paper (`summary_retrieval_aware_distillation.md`)

| | Bick et al. 2026 | Moudgil et al. 2026 |
|---|---|---|
| Resulting architecture | Hybrid (Attn + Mamba, 2% Attn retained) | Pure Mamba (no Attn retained) |
| Method | Identify retrieval-critical heads via ablation, keep them, replace rest with Mamba | Distill softmax → linear → Mamba via Hedgehog + duality |
| Key insight | Functional specialization of attention heads | Mathematical duality between Linear Attention and SSM |
| Distillation pipeline | Modified MOHAWK (skip orientation) | Two-stage cosine matching → cross-entropy |
| Scope of `FINAL.MD` relevance | High (functional specialization, ablation methodology) | Low–moderate (gate-branch confirmation, SSM↔LinAttn duality) |

The Bick paper is the more directly applicable precedent for the niche claim. This paper provides reinforcing evidence (gate branch matters; Mamba is not interchangeable with Attention) but no new methodology to adopt.

---

## One-line takeaway for `FINAL.MD`

> Reconfirms that Mamba's gate branch is the dominant performance contributor (supports `head_gating=True`), and that Mamba and Attention are not trivially substitutable (supports the niche-specialization framing). Methodology not directly applicable since the project trains from scratch rather than distills. Cite for "gate-branch importance" and "SSM↔LinAttn duality" but don't reorganize around it.
