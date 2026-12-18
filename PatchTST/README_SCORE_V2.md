# SCORE implementation v2

This directory is an independent implementation branch derived from the
workspace baseline. The baseline tree and historical logs/checkpoints are not
modified. The main PhysioNet entry point is:

```bash
cd PatchTST_score_v2
bash scripts/IMTS_physionet.sh 8
```

The v2 path enables learned curvature-library routing by default. Fixed
`var_group_spec` remains available only as an ablation/configuration option.
`--routing_prototypes`, `--routing_temperature`, `--dynamic_routing`, and
`--tau` are configurable. The model returns `route_probabilities` and
`ode_stats` (`solve_calls`, `nfe`) for inspection.

## Verification status

Static Python compilation passed. Runtime synthetic forward/backward tests are
blocked in the current desktop environment because neither PyTorch nor NumPy
is installed in the available Python interpreters. No accuracy or speed claim
is made from this checkout until those tests are run in the project environment.

## Formula correspondence and known gaps

* Eq. (1): `layers/imts_ode.py::LatentODEEncoder` now performs one vectorized
  batch evolution and records solve/NFE counters.
* Eq. (2): `CurvatureEstimator` uses the parameterization-invariant
  `sqrt(||v||^2||a||^2-(v·a)^2)/(||v||^2+eps)^(3/2)` construction.
* Eqs. (3)-(5): CAP still uses discrete Python boundary materialization for
  batching; a learnable positive `raw_tau` and soft gate are included in the
  token statistics, but a fully differentiable dynamic-programming boundary
  operator is not yet implemented.
* Eqs. (6)-(7): `layers/dynamic_routing.py::CurvatureGuidedRouter` implements
  raw/curvature projections, a learnable prototype library and ST Gumbel
  assignments. The hard attention mask is created from the sampled groups;
  route features also remain on the gradient path.
* Eq. (8): `build_refinement_mask` and the existing structured attention layer
  implement the coarse-to-fine block restriction and safe fully-masked rows.
* Eq. (9): the existing decoder still uses the history latent summary rather
  than explicitly querying a future state from the same ODE solve. This is a
  material remaining discrepancy and must be fixed before claiming full
  reproduction.

The implementation has therefore not been declared a reproduction of the
paper's reported numbers.
