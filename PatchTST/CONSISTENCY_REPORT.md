# SCORE v2 consistency audit

## Formula map

| Paper | Implementation | Audit status |
|---|---|---|
| (1) | `layers/imts_ode.py:LatentODEEncoder` | One vectorized evolution and counters added; future-query states are not yet returned. |
| (2) | `CurvatureEstimator` | Geometric numerator is implemented; current public tensor remains `[B,T]`, so variable-specific curvature is incomplete. |
| (3) | `adaptive_patching.py` | Existing discrete segment scan; cumulative curvature integral is not explicitly represented. |
| (4)-(5) | CAP `raw_tau` + soft gate | Positive learnable threshold added; density/gap adaptation and differentiable boundary DP remain incomplete. |
| (6) | `CurvatureGuidedRouter` | Raw/curvature projections, library, and additive compatibility logits implemented. |
| (7) | `CurvatureGuidedRouter` + `PatchStructureEncoder` | ST Gumbel assignments and hard group mask implemented; route feature preserves gradient path. |
| (8) | `build_refinement_mask` | Existing strict coarse-to-fine mask retained; safe attention rows are handled. |
| (9) | `QueryTimeDecoder` | Still uses a history latent summary; same-solve future latent query is not complete. |

## Static findings

The baseline contained a fixed group specification in the PhysioNet mode-8
script and passed it to `build_variable_isolation_mask`. It also used a
per-sample/per-observation integration loop and acceleration norm divided by
speed cubed. The v2 script removes the fixed grouping from the main mode,
adds routing controls, changes the ODE path to one batched vectorized evolution,
and changes curvature to the parameterization-invariant numerator.

The ordinary dense attention implementation still computes all score entries
before masking. Therefore the isolation mask is a correctness/gradient
constraint, not a measured FLOP reduction. Claims of computational pruning
must not be made without a sparse/block-sparse kernel benchmark.

## Runtime validation

`py_compile` passed for the changed modules. The bundled desktop Python does
not contain NumPy or PyTorch, so the synthetic forward/backward, gradient,
mask, dynamic-routing, and one-update tests could not be executed here.
Install `requirements-score-v2.txt` in the project environment and run:

```bash
cd PatchTST_score_v2
python -m pytest tests/test_score_v2_static.py tests/test_imts_smoke.py -q
```

No paper accuracy, speedup, or reproduction claim is made. Existing historical
experiments must be rerun because the default variable routing and ODE path
changed. The original `PatchTST/` tree remains untouched.
