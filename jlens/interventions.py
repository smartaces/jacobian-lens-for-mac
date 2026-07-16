# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Causal interventions in Jacobian-lens coordinates."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import torch
from torch import nn


def prepare_coordinate_pair(
    vectors: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return a two-vector basis and its pseudoinverse on CPU in float32."""
    if vectors.ndim != 2 or vectors.shape[1] != 2:
        raise ValueError("vectors must have shape [d_model, 2]")
    basis = vectors.detach().to(device="cpu", dtype=torch.float32).contiguous()
    if int(torch.linalg.matrix_rank(basis)) != 2:
        raise ValueError("the two coordinate vectors must be linearly independent")
    return basis, torch.linalg.pinv(basis)


def swap_coordinates(
    hidden: torch.Tensor,
    basis: torch.Tensor,
    pseudoinverse: torch.Tensor,
    *,
    alpha: float = 1.0,
) -> torch.Tensor:
    """Exchange two coordinates while preserving the orthogonal component.

    Implements ``h + alpha * V * (swap(V^+ h) - V^+ h)`` using row-vector
    activations, where the columns of ``V`` are the two J-lens vectors.
    """
    work = hidden.float()
    basis = basis.to(device=work.device, dtype=work.dtype)
    pseudoinverse = pseudoinverse.to(device=work.device, dtype=work.dtype)
    coordinates = work @ pseudoinverse.T
    delta = (coordinates.flip(-1) - coordinates) @ basis.T
    return (work + float(alpha) * delta).to(hidden.dtype)


class LensCoordinateSwapper:
    """Temporarily swap one pair of coordinates in residual block outputs."""

    def __init__(
        self,
        blocks: Sequence[nn.Module],
        vectors_by_layer: Mapping[int, torch.Tensor],
        *,
        alpha: float = 1.0,
        positions: Sequence[int] | None = None,
    ) -> None:
        self._blocks = blocks
        self._pairs = {
            int(layer): prepare_coordinate_pair(vectors)
            for layer, vectors in vectors_by_layer.items()
        }
        self._alpha = float(alpha)
        self._positions = None if positions is None else list(positions)
        self._handles: list[Any] = []
        self._device_cache: dict[
            tuple[int, torch.device], tuple[torch.Tensor, torch.Tensor]
        ] = {}

    def _pair_for(
        self,
        layer: int,
        tensor: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        key = (layer, tensor.device)
        if key not in self._device_cache:
            basis, pseudoinverse = self._pairs[layer]
            self._device_cache[key] = (
                basis.to(tensor.device),
                pseudoinverse.to(tensor.device),
            )
        return self._device_cache[key]

    def _make_hook(self, layer: int):
        def hook(_module: nn.Module, _inputs, output):
            tensor = output if torch.is_tensor(output) else output[0]
            basis, pseudoinverse = self._pair_for(layer, tensor)
            if self._positions is None:
                patched = swap_coordinates(
                    tensor,
                    basis,
                    pseudoinverse,
                    alpha=self._alpha,
                )
            else:
                patched = tensor.clone()
                patched[:, self._positions] = swap_coordinates(
                    tensor[:, self._positions],
                    basis,
                    pseudoinverse,
                    alpha=self._alpha,
                )
            if torch.is_tensor(output):
                return patched
            return (patched, *output[1:])

        return hook

    def __enter__(self) -> LensCoordinateSwapper:
        try:
            for layer in sorted(self._pairs):
                if not 0 <= layer < len(self._blocks):
                    raise ValueError(f"layer {layer} is outside the model")
                self._handles.append(
                    self._blocks[layer].register_forward_hook(
                        self._make_hook(layer)
                    )
                )
        except Exception:
            self.__exit__()
            raise
        return self

    def __exit__(self, *_exc) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles = []

