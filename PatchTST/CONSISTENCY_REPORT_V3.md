# SCORE v3 consistency and verification report

## Implemented correspondence

| Paper | V3 implementation | Result |
|---|---|---|
| Eq. (1) | `VariableObservationEncoder` + `LatentODEEncoder` | One solve over the sorted unique history/query union; actual counter is returned. |
| Eq. (2) | `CurvatureEstimator` | Central non-uniform finite differences; numerator is `sqrt(||v||²||a||²-(v·a)²)` with safe denominators. Output is `[B,T,V]`. |
| Eq. (3) | `differentiable_boundary_weights` | Trapezoidal cumulative curvature from the event stream. |
| Eqs. (4)-(5) | CAP boundary probabilities and positive learnable `tau` | Local density/gap threshold and differentiable sigmoid probabilities; inference still materializes discrete segments. |
| Eq. (6) | `CurvatureGuidedRouter` | Raw patch projection, four curvature statistics, learnable library, positive gamma and compatibility logits. |
| Eq. (7) | ST route gate + dynamic attention mask | Hard forward assignment with soft backward path; invalid edges are isolated. Route features retain a differentiable path even though structural masking is discrete. |
| Eq. (8) | `build_refinement_mask` / structured attention | Coarse-to-fine one-way refinement retained and tested. |
| Eq. (9) | `future_latent` from the same ODE solve + decoder macro branch | Future macro prediction no longer substitutes `latent_summary`. |

## Actual CPU verification

Environment: `hyh-pytorch`, PyTorch 2.4.1, NumPy 1.24.4. Command:

```bash
PYTHONPATH=. conda run -n hyh-pytorch python -m pytest \
  tests/test_score_v2_static.py tests/test_score_v3_runtime.py \
  tests/test_imts_smoke.py -q
```

Result: **7 passed in 2.07s**.

The full smoke test includes forward, backward, finite and nonzero parameter
gradients, one `optimizer.step()`, output finiteness, `[B,T,V]` curvature,
future latent finiteness, and `ode_stats['solve_calls'] == 1`. Runtime tests
cover variable-dependent curvature and boundaries, ST routing gradients,
M_var behavior, and M_ref directionality.

## Remaining qualifications

1. CAP's discrete segment materialization remains Python-side for variable
   length batching; the boundary probability and cumulative curvature are
   differentiable, but the integer segment list itself is not.
2. The existing Transformer uses dense score computation before applying the
   isolation mask. M_var is therefore a correctness constraint, not a proven
   FLOP reduction or sparse-kernel speedup.
3. The ODE solve uses `torchdiffeq` when configured with a non-Euler solver and
   a vectorized Euler fallback otherwise. The reported NFE is a solver-call
   statistic, not a wall-clock benchmark.
4. No real PhysioNet/MIMIC/HumanActivity/USHCN training was rerun. All prior
   experimental results must be treated as stale after this implementation
   change and rerun before publication.
