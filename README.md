# COPE: Curvature-aware ODE-based Patching and Graph Enhancement for Irregular Multivariate Time Series

This repository provides the official implementation of **COPE**, a time-series forecasting framework designed for **irregularly sampled multivariate time series**.

COPE integrates:
- **Curvature-aware ODE-based patching (AOPS)** for adaptive temporal segmentation
- **Dual-level Graph Enhancement (DGE-GNN)** for inter-patch dependency modeling

The model improves robustness under asynchronous sampling while maintaining stable optimization behavior.

---

## Method Overview

COPE consists of four main components:

1. **ODE-based Temporal Encoder**  
   Encodes continuous-time dynamics using a stable GRU-based ODE-style encoder.

2. **Curvature-aware Adaptive Patching (AOPS)**  
   Segments time series into variable-length, overlapping patches based on trajectory curvature, avoiding fixed-window bias.

3. **Graph Enhancement via DGE-GNN**  
   Constructs enhanced patch graphs using feature similarity and gated residual graph refinement to model cross-patch dependencies.

4. **Prediction Head**  
   Produces final forecasts from graph-refined patch representations.

---

## Repository Structure

```text
COPE/
├── model/
│   ├── COPE.py        # Main model definition
│   ├── aops.py        # Curvature-aware adaptive patching
│   ├── dge_gnn.py     # Dual-level graph enhancement GNN
│   └── __init__.py
├── run_models.py      # Training & evaluation entry
└── README.md
