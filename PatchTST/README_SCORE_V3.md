# SCORE reference implementation v3

V3 is an independent copy of V2. `PatchTST_score_v2/` and the original
`PatchTST/` tree are preserved unchanged. The main command is:

```bash
cd PatchTST_score_v3
bash scripts/IMTS_physionet.sh 8
```

V3 uses variable-wise observation encodings, one ODE solve over the sorted
union of historical and future query timestamps, `[B,T,V]` curvature, CAP
boundary probabilities, a learnable curvature library with ST Gumbel routing,
M_var, M_ref, and future macro states from the same ODE solve. `ode_stats`
reports the actual solve-call count and NFE estimate.

Install dependencies from `requirements-score-v3.txt`. The implementation is a
reference implementation: the CPU synthetic tests pass, but no real dataset
experiment has been rerun and no paper accuracy/speedup claim is made.
