"""Regularizers and diagnostics on the neutral-atom readout and states.

All functions take the readout as [batch, n_clusters * n_correlators] in the
order of correlator_index_sets (order 1..k, itertools.combinations within each
order), cluster-major, and states as [batch, n_clusters, 2**n_atoms].
"""

from __future__ import annotations

import itertools
import math
from functools import lru_cache
from typing import List, Tuple

import torch

from .vicreg import variance_loss


def _set_partitions(items: Tuple[int, ...]):
    """All partitions of a tuple into non-empty blocks."""
    if len(items) == 1:
        yield [items]
        return
    first, rest = items[0], items[1:]
    for partition in _set_partitions(rest):
        for i in range(len(partition)):
            yield partition[:i] + [(first,) + partition[i]] + partition[i + 1:]
        yield [(first,)] + partition


@lru_cache(maxsize=None)
def _cumulant_plan(n_atoms: int, order: int):
    """For every correlator of order >= 2: the moment-product terms of its joint cumulant.

    Returns (terms, coefficients, target): for term t, the cumulant of
    correlator target[t] gets coefficients[t] * prod(readout[..., terms[t]]),
    with -1 padding in terms meaning a factor of 1.
    """
    combos = [c for k in range(1, order + 1) for c in itertools.combinations(range(n_atoms), k)]
    column = {c: i for i, c in enumerate(combos)}
    terms: List[List[int]] = []
    coefficients: List[float] = []
    target: List[int] = []
    connected = [c for c in combos if len(c) >= 2]
    for out_idx, subset in enumerate(connected):
        for partition in _set_partitions(subset):
            blocks = len(partition)
            coefficients.append((-1) ** (blocks - 1) * math.factorial(blocks - 1))
            factors = [column[tuple(sorted(block))] for block in partition]
            terms.append(factors + [-1] * (order - len(factors)))
            target.append(out_idx)
    return (
        torch.tensor(terms, dtype=torch.long),
        torch.tensor(coefficients, dtype=torch.float32),
        torch.tensor(target, dtype=torch.long),
        len(connected),
    )


def connected_correlators(readout: torch.Tensor, n_atoms: int, n_clusters: int, order: int) -> torch.Tensor:
    """Joint cumulants of all Z-correlators of order >= 2 within each cluster.

    readout: [B, n_clusters * M]. Returns [B, n_clusters, M_connected]; zero
    for product states.
    """
    terms, coefficients, target, n_connected = _cumulant_plan(n_atoms, order)
    batch = readout.shape[0]
    values = readout.reshape(batch, n_clusters, -1)
    padded = torch.cat([values, values.new_ones(batch, n_clusters, 1)], dim=-1)
    terms = torch.where(terms < 0, torch.full_like(terms, padded.shape[-1] - 1), terms).to(readout.device)
    products = padded[..., terms].prod(dim=-1) * coefficients.to(readout)  # [B, C, n_terms]
    out = readout.new_zeros(batch, n_clusters, n_connected)
    return out.index_add_(-1, target.to(readout.device), products)


def connected_variance_loss(readout: torch.Tensor, n_atoms: int, n_clusters: int, order: int,
                            target_std: float) -> torch.Tensor:
    """Hinge on the batch spread of every connected correlator."""
    connected = connected_correlators(readout, n_atoms, n_clusters, order)
    return variance_loss(connected.flatten(1), target_std)


def cluster_covariance_loss(readout: torch.Tensor, n_clusters: int) -> torch.Tensor:
    """Off-diagonal batch covariance between correlators of the same cluster.

    Correlations between clusters (neighbouring image regions) are left alone.
    """
    batch = readout.shape[0]
    if batch <= 1:
        return readout.new_zeros(())
    values = readout.reshape(batch, n_clusters, -1)
    centered = values - values.mean(dim=0, keepdim=True)
    cov = torch.einsum("bci,bcj->cij", centered, centered) / (batch - 1)
    dim = cov.shape[-1]
    off_diag = cov.pow(2).sum((-2, -1)) - cov.diagonal(dim1=-2, dim2=-1).pow(2).sum(-1)
    return (off_diag / dim).mean()


def state_fidelity_matrix(states: torch.Tensor) -> torch.Tensor:
    """|<psi_a|psi_b>|^2 for every pair in the batch, per cluster: [n_clusters, B, B]."""
    per_cluster = states.transpose(0, 1)  # [C, B, dim]
    overlap = per_cluster.conj() @ per_cluster.transpose(-2, -1)
    return overlap.real ** 2 + overlap.imag ** 2


def mean_state_fidelity(states: torch.Tensor) -> torch.Tensor:
    """Mean fidelity between the states of different images, over clusters."""
    batch = states.shape[0]
    if batch <= 1:
        return states.real.new_zeros(())
    fidelity = state_fidelity_matrix(states)
    off_diag = fidelity.sum((-2, -1)) - fidelity.diagonal(dim1=-2, dim2=-1).sum(-1)
    return (off_diag / (batch * (batch - 1))).mean()
