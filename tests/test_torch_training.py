import pytest

torch = pytest.importorskip("torch")

from boltzflow.torch_energy import (  # noqa: E402
    ConditionalBoltzmannMachine,
    candidate_action_error,
    freeze_policy,
    listwise_loss_torch,
)


def test_cbm_energy_and_listwise_gradients_leave_errors_detached():
    model = ConditionalBoltzmannMachine(visible_dim=3, hidden_dim=4)
    condition = torch.randn(2, 3)
    candidates = torch.randint(0, 2, (2, 5, 4)).float()
    energies = model(condition[:, None, :], candidates)
    errors = torch.randn(2, 5).abs().requires_grad_()
    loss, target, prediction = listwise_loss_torch(energies, errors, temperature=0.7)
    loss.backward()
    assert model.bias.grad is not None and model.coupling.grad is not None
    assert errors.grad is None
    assert torch.allclose(target.sum(dim=-1), torch.ones(2))
    assert torch.allclose(prediction.sum(dim=-1), torch.ones(2))


def test_candidate_action_error_shape_and_modeled_dimension():
    predicted = torch.tensor([[[[1.0, 10.0], [3.0, 10.0]], [[2.0, 10.0], [4.0, 10.0]]]])
    expert = torch.tensor([[[1.0, 0.0], [1.0, 0.0]]])
    errors = candidate_action_error(predicted, expert, modeled_dim=1)
    assert torch.equal(errors, torch.tensor([[2.0, 5.0]]))


def test_freeze_policy_disables_parameter_updates():
    policy = torch.nn.Linear(3, 2)
    freeze_policy(policy)
    assert not policy.training
    assert all(not parameter.requires_grad for parameter in policy.parameters())
    assert all(parameter.grad is None for parameter in policy.parameters())
