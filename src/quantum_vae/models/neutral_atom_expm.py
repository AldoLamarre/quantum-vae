"""Matrix-exponential time evolution for the neutral-atom pulse layer.

The pulse Hamiltonian is constant within each simulation step
(piecewise-constant Omega0/Delta0 and local-field window, time-independent
interaction), so the evolution is exact:

    |psi(T)> = U_S ... U_1 |0...0>,   U_k = expm(-i H_k T / S)

    H_k = 2*pi * sum_{i<j} C6/r_ij^6 n_i n_j
          + pi * Omega0_k * sum_i sigma_x_i
          - 2*pi * Delta0_k * sum_i n_i
          - pi * w_k * sum_i V_i(x) Z_i

w_k = 1, or the local-field ramp window when local_field_ramp_us is set.

With a laser phase phi_k the drive is pi * Omega0_k * sum_i (cos(phi_k)
sigma_x_i - sin(phi_k) sigma_y_i) = pi * Omega0_k * sum_i (e^{i phi_k}
|0><1|_i + h.c.), the convention of PennyLane's rydberg_drive(phase=phi).
The main program runs at phi = 0.

X/Y readout (readout_rotation="pulse"): the state at T goes through an
Omega = 0 buffer and a global pi/2 pulse (Delta = 0, local field 0,
interactions on, phase READOUT_PHASE) before the Z measurement.

C6 and the bounds on Omega0/Delta0/V_i come from device.device_profile.

Same conventions as PennyLane's rydberg_interaction/rydberg_drive (MHz with
an explicit 2*pi, n = (I - Z)/2, wire 0 = most significant bit) and the same
local term as PennyLaneEvolver. Pure torch: no JAX, no ODE tolerance.
"""

from __future__ import annotations

import cmath
import math

import torch
import torch.nn as nn

from .quantum_vae_neutral_atom import (
    READOUT_PHASE,
    NeutralAtomDeviceConfig,
    correlator_index_sets,
    local_field_mhz,
    ramp_window,
    readout_pulse_waveform,
)


def lowering_sum(n_atoms: int, dtype=torch.complex64) -> torch.Tensor:
    """Dense sum_i |0><1|_i [dim, dim]; sum_i sigma_x_i is this plus its transpose."""
    dim = 2 ** n_atoms
    lower = torch.zeros(dim, dim, dtype=dtype)
    basis = torch.arange(dim)
    for i in range(n_atoms):
        mask = 1 << (n_atoms - 1 - i)
        rows = basis[(basis & mask) == 0]
        lower[rows, rows ^ mask] = 1.0
    return lower


class ExpmEvolver(nn.Module):
    """Exact piecewise-constant pulse evolution via batched matrix exponentials.

    Called as evolver(x, lam, Omega0_MHz, Delta0_MHz) with already-bounded
    pulse values: x [B, n_atoms], lam [B], Omega0/Delta0 [S] or [B, S].
    Returns [B, n_bases * per_cluster_dim] readout. All buffers are non-persistent,
    so the layer's state_dict matches the PennyLane backend.
    """

    # Dense sum_i sigma_x_i [dim, dim]; subclasses that apply the drive otherwise skip it.
    dense_drive = True

    def __init__(self, device: NeutralAtomDeviceConfig, V0: torch.Tensor):
        super().__init__()
        self.device_cfg = device
        n = device.n_atoms
        dim = 2 ** n
        self.n_steps = device.main_steps
        # Step of the main pulse (the readout buffer and pulse are separate).
        self.dt = device.evolution_time_us / device.simulation_steps
        # Last main step, shorter when T_main is not a whole number of steps (readout pulse only).
        self.dt_last = device.main_last_step_us if device.uses_readout_pulse else self.dt
        self.bounded = device.bound_pulse_params
        self.profile = device.profile
        self.measurement_kind = device.measurement_kind
        self.readout_errors = (device.readout_error_ground_to_rydberg, device.readout_error_rydberg_to_ground)

        # Computational basis bits, wire 0 = most significant bit.
        shifts = torch.arange(n - 1, -1, -1)
        bits = (torch.arange(dim)[:, None] >> shifts) & 1  # [dim, n]
        bits_f = bits.to(torch.float64)
        z = 1.0 - 2.0 * bits_f  # Z eigenvalues

        pos = torch.tensor(device.register_um, dtype=torch.float64)
        interaction = torch.zeros(dim, dtype=torch.float64)
        for i in range(n):
            for j in range(i + 1, n):
                r = torch.linalg.norm(pos[i] - pos[j])
                interaction += device.C6 / r ** 6 * bits_f[:, i] * bits_f[:, j]
        interaction *= 2.0 * math.pi

        self.register_buffer("V0", V0.detach().clone().to(torch.float32), persistent=False)
        self.register_buffer("z", z.to(torch.float32), persistent=False)
        self.register_buffer("interaction_diag", interaction.to(torch.float32), persistent=False)
        self.register_buffer("number_diag", bits_f.sum(1).to(torch.float32), persistent=False)
        local_window = None
        if device.local_field_ramp_us is not None:
            local_window = ramp_window(self.n_steps, device.main_pulse_us, device.local_field_ramp_us,
                                       t=device.main_step_midpoints() if device.uses_readout_pulse else None)
        self.register_buffer("local_window", local_window, persistent=False)
        if self.dense_drive:
            sigma_x_sum = torch.zeros(dim, dim, dtype=torch.float32)
            basis = torch.arange(dim)
            for i in range(n):
                sigma_x_sum[basis, basis ^ (1 << (n - 1 - i))] += 1.0
            self.register_buffer("sigma_x_sum", sigma_x_sum, persistent=False)
        # Final states of the last forward call, [B, 2**n_atoms] (complex64).
        self.last_state: torch.Tensor | None = None

        if self.measurement_kind != "probability":
            order = 1 if self.measurement_kind == "expectation" else device.correlator_order
            combos = correlator_index_sets(n, order)
            signs = torch.stack([z[:, list(c)].prod(dim=1) for c in combos], dim=1)  # [dim, M]
            self.register_buffer("readout_signs", signs.to(torch.float32), persistent=False)

        self.bases = tuple(device.readout_bases)
        self.readout_pulse = device.uses_readout_pulse
        # States measured in the X/Y bases in the last forward call ("pulse" only).
        self.last_readout_states: dict = {}
        if self.readout_pulse:
            # Buffer: Omega = 0, local field 0. Delta ramps linearly to 0 on
            # profiles with a Delta slew limit (mean Delta(T) / 2), else Delta = 0.
            self.buffer_us = device.readout_pulse_spec[0]
            self.buffer_delta_factor = 0.5 if self.profile.delta_slew_max_mhz_per_us is not None else 0.0
            for b in self.bases[1:]:
                unitary = self.readout_pulse_unitary(READOUT_PHASE[b], interaction.to(torch.complex128))
                self.register_buffer(f"readout_unitary_{b}", unitary.to(torch.complex64), persistent=False)
        else:
            # Ideal basis rotations applied to the final state before the Z
            # readout: H for X, H S^dagger for Y (Z: none).
            h = torch.tensor([[1, 1], [1, -1]], dtype=torch.complex64) / math.sqrt(2.0)
            s_dag = torch.tensor([[1, 0], [0, -1j]], dtype=torch.complex64)
            rotations = {"x": h, "y": h @ s_dag}
            for b in self.bases[1:]:
                self.register_buffer(f"rotation_{b}", rotations[b], persistent=False)

    def readout_pulse_unitary(self, phase: float, interaction_diag=None, n_steps=None) -> torch.Tensor:
        """Unitary [dim, dim] (complex128) of the readout pulse at laser phase `phase`.

        Delta = 0, local field 0, interactions on (interaction_diag defaults
        to the register's), Omega from readout_pulse_waveform.
        """
        cfg = self.device_cfg
        _, pulse_us, ramp_us, _ = cfg.readout_pulse_spec
        n_steps = cfg.readout_pulse_steps if n_steps is None else n_steps
        if interaction_diag is None:
            interaction_diag = self.interaction_diag
        diag = torch.diag(interaction_diag.detach().cpu().to(torch.complex128))
        lower = lowering_sum(cfg.n_atoms, torch.complex128)
        drive = cmath.exp(1j * phase) * lower + cmath.exp(-1j * phase) * lower.T
        omega = readout_pulse_waveform(n_steps, pulse_us, ramp_us)
        H = math.pi * omega[:, None, None] * drive + diag
        steps = torch.linalg.matrix_exp((-1j * pulse_us / n_steps) * H)
        unitary = steps[0]
        for step in steps[1:]:
            unitary = step @ unitary
        return unitary

    def forward(self, x, lam, Omega0_MHz, Delta0_MHz) -> torch.Tensor:
        batch = x.shape[0]
        S = self.n_steps
        # With a readout pulse, piecewise values after T_main are not simulated.
        omega = Omega0_MHz[..., :S].expand(batch, S) if Omega0_MHz.dim() == 1 else Omega0_MHz[..., :S]
        delta = Delta0_MHz[..., :S].expand(batch, S) if Delta0_MHz.dim() == 1 else Delta0_MHz[..., :S]

        v = local_field_mhz(x, lam[:, None], self.V0, self.bounded, torch, self.profile)  # [B, n]
        local_diag = -math.pi * (v @ self.z.T)  # [B, dim]
        return self._measure(self._evolve(local_diag, omega, delta), delta[:, -1])

    def _step_diag(self, local_diag, delta, k: int) -> torch.Tensor:
        """Diagonal of H at simulation step k: interaction, local field, detuning."""
        if self.local_window is not None:
            local_diag = self.local_window[k] * local_diag
        return self.interaction_diag + local_diag - 2.0 * math.pi * delta[:, k : k + 1] * self.number_diag

    def _evolve(self, local_diag, omega, delta, phase=None) -> torch.Tensor:
        """Final states [B, dim] from |0...0>, one exact step per simulation step.

        phase: laser phase per step in rad, [S] or [B, S]; None is phase 0.
        """
        psi = None
        if phase is not None:
            lower = lowering_sum(self.device_cfg.n_atoms).to(local_diag.device)
        for k in range(self.n_steps):
            diag = self._step_diag(local_diag, delta, k)
            if phase is None:
                H = math.pi * omega[:, k, None, None] * self.sigma_x_sum + torch.diag_embed(diag)
            else:
                e = torch.polar(torch.ones_like(phase[..., k]), phase[..., k]).reshape(-1, 1, 1)
                H = math.pi * omega[:, k, None, None] * (e * lower + e.conj() * lower.T) + torch.diag_embed(diag)
            dt = self.dt if k < self.n_steps - 1 else self.dt_last
            U = torch.linalg.matrix_exp((-1j * dt) * H.to(torch.complex64))
            # Initial state |0...0>: first step is U's first column.
            psi = U[:, :, 0] if psi is None else (U @ psi[..., None]).squeeze(-1)
        return psi

    def _rotate_all(self, psi: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        """Apply the same single-atom gate [2, 2] to every atom of psi [B, dim]."""
        batch, dim = psi.shape
        n = self.device_cfg.n_atoms
        for i in range(n):
            psi = torch.einsum("ab,xbz->xaz", gate, psi.reshape(batch * 2 ** i, 2, 2 ** (n - 1 - i)))
        return psi.reshape(batch, dim)

    def _measure(self, psi: torch.Tensor, delta_end: torch.Tensor | None = None) -> torch.Tensor:
        """Readout of the state at T; delta_end [B] is Delta(T) in MHz."""
        self.last_state = psi
        if len(self.bases) == 1:
            return self._readout(psi)
        blocks = [self._readout(psi)]
        if self.readout_pulse:
            # Buffer: diagonal, so one exact phase per basis state.
            angle = -self.buffer_us * self.interaction_diag
            if self.buffer_delta_factor:
                angle = angle + (2.0 * math.pi * self.buffer_delta_factor * self.buffer_us) * (
                    delta_end[:, None] * self.number_diag
                )
            psi_b = psi * torch.polar(torch.ones_like(angle), angle)
            for b in self.bases[1:]:
                psi_r = psi_b @ getattr(self, f"readout_unitary_{b}").T
                self.last_readout_states[b] = psi_r
                blocks.append(self._readout(psi_r))
        else:
            for b in self.bases[1:]:
                blocks.append(self._readout(self._rotate_all(psi, getattr(self, f"rotation_{b}"))))
        # [B, n_bases * d], basis-major; readout errors and readout_shots apply per basis.
        return torch.cat(blocks, dim=-1)

    def _readout(self, psi: torch.Tensor) -> torch.Tensor:
        """Z-basis readout of psi: readout errors, shots, correlators."""
        probs = psi.real ** 2 + psi.imag ** 2
        if any(self.readout_errors):
            probs = self._apply_readout_errors(probs)
        shots = self.device_cfg.readout_shots
        if shots is not None:
            # Empirical frequencies of `shots` sampled bitstrings; gradients of the exact probabilities.
            weights = probs.detach() / probs.detach().sum(-1, keepdim=True)
            counts = torch.distributions.Multinomial(int(shots), probs=weights).sample()
            probs = probs + (counts / shots - probs).detach()
        if self.measurement_kind == "probability":
            return probs
        return probs @ self.readout_signs

    def _apply_readout_errors(self, probs: torch.Tensor) -> torch.Tensor:
        """Distribution of the measured bitstrings under independent per-atom bit flips."""
        to_rydberg, to_ground = self.readout_errors
        n = self.device_cfg.n_atoms
        p = probs.reshape(probs.shape[0], *([2] * n))
        for axis in range(1, n + 1):
            ground, rydberg = p.unbind(axis)
            p = torch.stack(
                ((1.0 - to_rydberg) * ground + to_ground * rydberg,
                 to_rydberg * ground + (1.0 - to_ground) * rydberg),
                dim=axis,
            )
        return p.reshape(probs.shape)
