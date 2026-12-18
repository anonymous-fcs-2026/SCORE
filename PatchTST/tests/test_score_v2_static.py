"""Runtime checks for the SCORE v2 environment (requires torch/numpy)."""
import torch


def test_safe_mask_rows():
    from layers.structured_attention import _safe_softmax
    scores = torch.zeros(1, 1, 2, 3)
    blocked = torch.ones_like(scores, dtype=torch.bool)
    out = _safe_softmax(scores, blocked)
    assert torch.isfinite(out).all() and out.sum().item() == 0.0


def test_straight_through_router_gradients():
    from layers.dynamic_routing import CurvatureGuidedRouter
    router = CurvatureGuidedRouter(8, 4, num_prototypes=3)
    x = torch.randn(2, 4, 3, 8, requires_grad=True)
    valid = torch.ones(2, 4, 3, dtype=torch.bool)
    curvature = torch.rand(2, 4)
    route, _, _, features = router(x, valid, curvature)
    (features.square().mean() + route.square().mean()).backward()
    assert router.library.grad is not None
    assert router.raw_proj.weight.grad is not None


def test_single_solve_counter():
    from layers.imts_ode import LatentODEEncoder
    enc = LatentODEEncoder(8, solver='euler')
    z = torch.randn(2, 5, 8)
    t = torch.arange(5.).repeat(2, 1)
    m = torch.ones(2, 5, dtype=torch.bool)
    enc(z, t, m)
    assert enc.last_stats['solve_calls'] == 1
