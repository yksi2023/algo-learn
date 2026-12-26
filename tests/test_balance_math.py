"""Check the mini-batch gradients and both weighted balance measurements."""

import pytest
import torch

from algo_learn.balance import balance_metrics, gradients


@pytest.mark.parametrize("activation", ["linear", "relu"])
def test_gradients_match_autograd_per_batch(activation):
    rng = torch.Generator().manual_seed(42)
    weights = [torch.randn(shape, generator=rng, dtype=torch.float64, requires_grad=True)
               for shape in ((4, 3), (5, 4), (2, 5))]
    x = torch.randn(2, 7, 3, generator=rng, dtype=torch.float64)
    y = torch.randn(2, 7, 2, generator=rng, dtype=torch.float64)
    predictions, batched = gradients(weights, x, y, activation)

    for i in range(len(x)):
        expected = x[i]
        for w in weights[:-1]:
            expected = expected @ w.T
            if activation == "relu":
                expected = expected.relu()
        expected = expected @ weights[-1].T
        loss = (expected - y[i]).square().sum(dim=-1).mean()
        reference = torch.autograd.grad(loss, weights)
        prediction, single = gradients(weights, x[i], y[i], activation)
        torch.testing.assert_close(prediction, expected)
        torch.testing.assert_close(predictions[i], expected)
        torch.testing.assert_close(tuple(single), reference)
        torch.testing.assert_close(tuple(g[i] for g in batched), reference)


def test_balance_averages_squared_gradients_before_comparing_rows_and_columns():
    grads = [
        torch.tensor([[[1.], [1.], [0.]], [[-1.], [3.], [0.]]]),
        torch.tensor([[[1., 2., 0.]], [[1., 0., 0.]]]),
        torch.tensor([[[1.]], [[3.]]]),
    ]
    rates = [torch.tensor([[2.], [1.], [1.]]), torch.tensor([[1., 2., 1.]]), torch.tensor([[3.]])]
    result = balance_metrics(grads, rates)

    # Weighted energies are [2, 5, 0], [1, 4, 0] and [15]. Skip the 0/0 neuron.
    assert result["inactive_neurons"] == 1
    assert result["neuron_imbalance"] == pytest.approx((1/3 + 1/9 + 10/20) / 3)
    assert result["layer_imbalance"] == pytest.approx((2/12 + 10/20) / 2)
