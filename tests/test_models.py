import pytest
import torch

from volsurf.models import MODEL_REGISTRY, build_model


@pytest.mark.parametrize("name", sorted(MODEL_REGISTRY))
def test_shapes_and_persistence_start(name):
    torch.manual_seed(0)
    T, M, L, F, B = 9, 9, 10, 4, 3
    model = build_model(name, (T, M), F, L)
    x_surf = torch.randn(B, L, T, M)
    x_exo = torch.randn(B, L, F)
    out = model(x_surf, x_exo)
    assert out.shape == (B, T, M)
    # zero-initialised head: untrained model predicts "no change"
    assert torch.allclose(out, torch.zeros_like(out))


@pytest.mark.parametrize("name", sorted(MODEL_REGISTRY))
def test_gradients_flow(name):
    torch.manual_seed(0)
    model = build_model(name, (5, 6), 2, 4)
    out = model(torch.randn(2, 4, 5, 6), torch.randn(2, 4, 2))
    loss = (out - 1).pow(2).mean()
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads and any(g.abs().sum() > 0 for g in grads)
