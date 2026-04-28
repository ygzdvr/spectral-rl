#!/usr/bin/env python3
"""STU filter FFT analysis: check concentration in the 1-3 Hz gait band.

Loads a trained Humanoid 4a4s4m checkpoint, computes the effective STU filter
``F(t) = phi[:, :num_eigh] @ filter_proj``, FFTs along time, and overlays
empirical gait frequencies measured from rollouts.

See PLAN.md §6.4 (H4).

TODO: implementation pending.
"""
