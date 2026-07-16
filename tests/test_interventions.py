import torch

from jlens.interventions import prepare_coordinate_pair, swap_coordinates


def test_swap_coordinates_exchanges_only_the_chosen_coordinates():
    vectors = torch.tensor(
        [
            [1.0, 0.4],
            [0.2, 1.0],
            [0.0, 0.0],
        ]
    )
    basis, pseudoinverse = prepare_coordinate_pair(vectors)
    hidden = torch.tensor([[[2.0, -1.0, 7.0]]])

    before = hidden.float() @ pseudoinverse.T
    patched = swap_coordinates(hidden, basis, pseudoinverse)
    after = patched.float() @ pseudoinverse.T

    torch.testing.assert_close(after, before.flip(-1))
    torch.testing.assert_close(patched[..., 2], hidden[..., 2])
    before_orthogonal = hidden.float() - before @ basis.T
    after_orthogonal = patched.float() - after @ basis.T
    torch.testing.assert_close(after_orthogonal, before_orthogonal)


def test_swap_coordinates_alpha_zero_is_a_control():
    vectors = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    basis, pseudoinverse = prepare_coordinate_pair(vectors)
    hidden = torch.tensor([[[3.0, 5.0]]])

    patched = swap_coordinates(hidden, basis, pseudoinverse, alpha=0.0)

    torch.testing.assert_close(patched, hidden)
