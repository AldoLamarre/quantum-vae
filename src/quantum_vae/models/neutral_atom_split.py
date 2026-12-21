"""Split-step (Strang) time evolution for the neutral-atom pulse layer.

Same Hamiltonian and conventions as ExpmEvolver. Each simulation step of
length dt is split into `split_substeps` substeps of length h:

    U(h) ~ exp(-i h/2 D) exp(-i h pi Omega sum_i sigma_x_i) exp(-i h/2 D)

(with a laser phase phi, sigma_x -> cos(phi) sigma_x - sin(phi) sigma_y)

with D the diagonal part (interactions, detuning, local fields). The drive
term is a product of identical single-atom rotations, applied as
psi' = R_a psi R_b on the state reshaped to a 2**a x 2**b matrix. Cost per
substep is O(dim * 2**max(a, b)) instead of O(dim**3) for a matrix
exponential; the error is second order in h.
"""

from __future__ import annotations

import math

import torch
from torch.utils.checkpoint import checkpoint

from .neutral_atom_expm import ExpmEvolver


def _kron_power(R: torch.Tensor, k: int) -> torch.Tensor:
    """R (x) R (x) ... (k times) for a batch of 2x2 matrices: [B, 2**k, 2**k]."""
    out = R
    for _ in range(k - 1):
        size = out.shape[-1] * 2
        out = (out[:, :, None, :, None] * R[:, None, :, None, :]).reshape(R.shape[0], size, size)
    return out


class SplitStepEvolver(ExpmEvolver):
    """Strang split-step evolution; drop-in replacement for ExpmEvolver."""

    dense_drive = False

    def __init__(self, device, V0: torch.Tensor):
        super().__init__(device, V0)
        self.substeps = int(device.split_substeps)
        self.rows_qubits = device.n_atoms // 2
        self.cols_qubits = device.n_atoms - self.rows_qubits

    def _evolve(self, local_diag, omega, delta, phase=None) -> torch.Tensor:
        batch, dim = local_diag.shape
        psi = torch.zeros(batch, dim, dtype=torch.complex64, device=local_diag.device)
        psi[:, 0] = 1.0
        for k in range(self.n_steps):
            h = (self.dt if k < self.n_steps - 1 else self.dt_last) / self.substeps
            diag = self._step_diag(local_diag, delta, k)
            half = torch.polar(torch.ones_like(diag), -0.5 * h * diag)
            theta = math.pi * omega[:, k] * h
            cos, sin = torch.cos(theta).to(torch.complex64), torch.sin(theta).to(torch.complex64)
            R = torch.stack([torch.stack([cos, -1j * sin], -1), torch.stack([-1j * sin, cos], -1)], -2)
            R_rows = _kron_power(R, self.rows_qubits) if self.rows_qubits else None
            R_cols = _kron_power(R, self.cols_qubits)
            if phase is not None:
                # Laser phase phi: off-diagonals -i e^{+i phi} sin and -i e^{-i phi} sin.
                # R is no longer symmetric, so the column factor is transposed.
                e = torch.polar(torch.ones_like(theta), phase[..., k].expand_as(theta))
                R = torch.stack([torch.stack([cos, -1j * sin * e], -1),
                                 torch.stack([-1j * sin * e.conj(), cos], -1)], -2)
                R_rows = _kron_power(R, self.rows_qubits) if self.rows_qubits else None
                R_cols = _kron_power(R, self.cols_qubits).transpose(-1, -2)
            if torch.is_grad_enabled():
                # Keep only the state at step boundaries; substeps are recomputed in backward.
                psi = checkpoint(self._step, psi, half, R_rows, R_cols, use_reentrant=False)
            else:
                psi = self._step(psi, half, R_rows, R_cols)
        return psi

    def _step(self, psi, half, R_rows, R_cols):
        batch, dim = psi.shape
        rows = 2 ** self.rows_qubits
        for _ in range(self.substeps):
            psi = (half * psi).reshape(batch, rows, dim // rows)
            # R_cols acts from the right: symmetric at phase 0, passed transposed otherwise.
            psi = psi @ R_cols if R_rows is None else R_rows @ psi @ R_cols
            psi = half * psi.reshape(batch, dim)
        return psi
