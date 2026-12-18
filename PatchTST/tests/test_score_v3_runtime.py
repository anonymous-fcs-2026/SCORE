import torch

from layers.imts_ode import CurvatureEstimator
from layers.adaptive_patching import segment_from_importance
from layers.dynamic_routing import CurvatureGuidedRouter
from layers.structure_masks import build_refinement_mask, build_variable_isolation_mask


def test_variable_curvature_and_boundaries():
    torch.manual_seed(3)
    b, t, v, h = 1, 12, 3, 4
    times = torch.cumsum(torch.rand(b, t) + .2, 1)
    latent = torch.zeros(b, t, v, h)
    latent[0, :, 0, 0] = times[0]                 # straight
    latent[0, :, 1, 0] = torch.sin(times[0] * 4)   # high bend
    latent[0, :, 2, 0] = torch.sin(times[0] * .5)  # low bend
    mask = torch.ones(b, t, v, dtype=torch.bool)
    curvature = CurvatureEstimator()(latent, times, mask)
    assert curvature.shape == (b, t, v)
    assert not torch.allclose(curvature[0, :, 0], curvature[0, :, 1])
    seg0 = segment_from_importance(times[0], mask[0, :, 0], curvature[0, :, 0], 1, .0, 100.)
    seg1 = segment_from_importance(times[0], mask[0, :, 1], curvature[0, :, 1], 1, .0, 100.)
    assert seg0 != seg1


def test_dynamic_route_changes_and_gradients():
    torch.manual_seed(4)
    router = CurvatureGuidedRouter(8, 4, num_prototypes=3, temperature=.7)
    x = torch.randn(1, 5, 3, 8, requires_grad=True)
    valid = torch.ones(1, 5, 3, dtype=torch.bool)
    c = torch.zeros(1, 7, 3)
    c[:, 3:, 1] = 3.
    route, _, _, features = router(x, valid, c)
    assert route.shape == (1, 3, 3)
    (features.square().mean() + route.square().mean()).backward()
    assert router.library.grad is not None and torch.isfinite(router.library.grad).all()


def test_masks_and_future_independence():
    ids = torch.tensor([[0, 0, 1, 1]])
    m = build_variable_isolation_mask(ids, variable_groups=torch.tensor([0, 1]))
    assert not m[0, 0, 1] and m[0, 0, 2]
    scales = torch.tensor([[0, 0, 1, 1]])
    ref = build_refinement_mask(scales, mode='coarse_to_fine')
    assert ref[0, 0, 2] and not ref[0, 2, 0]


def main():
    for fn in (test_variable_curvature_and_boundaries, test_dynamic_route_changes_and_gradients, test_masks_and_future_independence):
        fn()
        print(fn.__name__, 'passed')


if __name__ == '__main__':
    main()
