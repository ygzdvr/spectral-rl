Layer-wise alternating ablations matched to the existing 150M mixed-head budget.

Target parameter count:
- `187,260,672` parameters from `configs/150m-multihead-mamba-4a4s4m.yaml`

These configs do not keep `d_model` fixed at 768. Instead, they adjust `d_model`,
`n_heads`, and `n_layers` so the total parameter count stays as close as possible
to the target while alternating whole-layer block types.

Estimated parameter counts:
- `150m-layer-ablation-attn-stu.yaml`: `187,334,664`
- `150m-layer-ablation-attn-mamba.yaml`: `187,250,752`
- `150m-layer-ablation-stu-mamba.yaml`: `187,253,640`

All three are within 0.04% of the target budget.
