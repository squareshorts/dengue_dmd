from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class DMDResult:
    eigvals: np.ndarray
    modes: np.ndarray
    amplitudes: np.ndarray
    omega: np.ndarray
    reconstruction: np.ndarray
    operator: np.ndarray
    rank: int


@dataclass
class HankelDMDResult:
    embedded: DMDResult
    reconstruction: np.ndarray
    observation_modes: np.ndarray
    delays: int


@dataclass
class SPODResult:
    frequencies_cpy: np.ndarray
    eigenvalues: np.ndarray
    modes: np.ndarray
    spectral_snapshots: np.ndarray
    segment_length: int
    overlap: int
    steps_per_year: float

    @property
    def n_segments(self) -> int:
        return int(self.spectral_snapshots.shape[0])


def standardize_rows(matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    means = matrix.mean(axis=1, keepdims=True)
    stds = matrix.std(axis=1, keepdims=True)
    stds[stds == 0.0] = 1.0
    standardized = (matrix - means) / stds
    return standardized, means, stds


def fit_exact_dmd(matrix: np.ndarray, rank: int) -> DMDResult:
    if matrix.ndim != 2:
        raise ValueError('Expected a 2D array with shape locations x time.')
    if matrix.shape[1] < 3:
        raise ValueError('Need at least three time points for DMD.')

    x = matrix[:, :-1]
    x_prime = matrix[:, 1:]

    u, singular_values, vh = np.linalg.svd(x, full_matrices=False)
    nonzero_rank = int(np.sum(singular_values > 1e-10))
    if nonzero_rank == 0:
        raise ValueError('All singular values are effectively zero.')

    rank = max(1, min(rank, nonzero_rank))
    u_r = u[:, :rank]
    s_r = singular_values[:rank]
    v_r = vh.conj().T[:, :rank]

    a_tilde = u_r.conj().T @ x_prime @ v_r @ np.diag(1.0 / s_r)
    eigvals, w = np.linalg.eig(a_tilde)
    modes = x_prime @ v_r @ np.diag(1.0 / s_r) @ w
    operator = x_prime @ v_r @ np.diag(1.0 / s_r) @ u_r.conj().T

    amplitudes = np.linalg.lstsq(modes, matrix[:, 0], rcond=None)[0]
    omega = np.log(eigvals.astype(complex))

    timesteps = np.arange(matrix.shape[1], dtype=float)
    dynamics = np.vstack([amplitudes * np.exp(omega * timestep) for timestep in timesteps]).T
    reconstruction = np.real(modes @ dynamics)

    return DMDResult(
        eigvals=eigvals,
        modes=modes,
        amplitudes=amplitudes,
        omega=omega,
        reconstruction=reconstruction,
        operator=operator,
        rank=rank,
    )


def build_hankel_matrix(matrix: np.ndarray, delays: int) -> np.ndarray:
    if delays < 2:
        raise ValueError('Hankel DMD needs at least two delays.')
    if delays >= matrix.shape[1]:
        raise ValueError('Number of delays must be smaller than the time dimension.')

    columns = matrix.shape[1] - delays + 1
    return np.vstack([matrix[:, offset : offset + columns] for offset in range(delays)])


def build_hankel_state(matrix: np.ndarray, delays: int) -> np.ndarray:
    if matrix.shape[1] < delays:
        raise ValueError('Need at least `delays` observations to build a Hankel state.')
    return np.concatenate([matrix[:, -delays + offset] for offset in range(delays)], axis=0)


def collapse_hankel_reconstruction(
    hankel_reconstruction: np.ndarray,
    original_rows: int,
    delays: int,
    total_steps: int,
) -> np.ndarray:
    collapsed = np.zeros((original_rows, total_steps), dtype=float)
    counts = np.zeros((original_rows, total_steps), dtype=float)

    columns = hankel_reconstruction.shape[1]
    for offset in range(delays):
        row_slice = hankel_reconstruction[offset * original_rows : (offset + 1) * original_rows, :]
        collapsed[:, offset : offset + columns] += row_slice
        counts[:, offset : offset + columns] += 1.0

    counts[counts == 0.0] = 1.0
    return collapsed / counts


def fit_hankel_dmd(matrix: np.ndarray, rank: int, delays: int) -> HankelDMDResult:
    hankel = build_hankel_matrix(matrix, delays=delays)
    embedded = fit_exact_dmd(hankel, rank=rank)
    reconstruction = collapse_hankel_reconstruction(
        hankel_reconstruction=embedded.reconstruction,
        original_rows=matrix.shape[0],
        delays=delays,
        total_steps=matrix.shape[1],
    )
    observation_modes = embedded.modes[: matrix.shape[0], :]
    return HankelDMDResult(
        embedded=embedded,
        reconstruction=reconstruction,
        observation_modes=observation_modes,
        delays=delays,
    )


def recursive_exact_forecast(result: DMDResult, initial_state: np.ndarray, horizon: int) -> np.ndarray:
    state = np.asarray(initial_state, dtype=complex).reshape(-1)
    forecasts = np.zeros((state.shape[0], horizon), dtype=float)
    for step in range(horizon):
        state = result.operator @ state
        forecasts[:, step] = np.real_if_close(state).real
    return forecasts


def recursive_hankel_forecast(result: HankelDMDResult, history: np.ndarray, horizon: int) -> np.ndarray:
    history = np.asarray(history, dtype=float)
    if history.ndim != 2:
        raise ValueError('History must have shape locations x time.')
    original_rows = history.shape[0]
    state = build_hankel_state(history, delays=result.delays).astype(complex)
    forecasts = np.zeros((original_rows, horizon), dtype=float)
    start = (result.delays - 1) * original_rows
    stop = result.delays * original_rows
    for step in range(horizon):
        state = result.embedded.operator @ state
        forecasts[:, step] = np.real_if_close(state[start:stop]).real
    return forecasts


def _build_spod_segments(matrix: np.ndarray, segment_length: int, overlap: int) -> np.ndarray:
    if matrix.ndim != 2:
        raise ValueError('Expected a 2D array with shape locations x time.')
    if segment_length < 4:
        raise ValueError('SPOD segment length must be at least 4 time steps.')
    if overlap < 0 or overlap >= segment_length:
        raise ValueError('SPOD overlap must be non-negative and smaller than the segment length.')
    if matrix.shape[1] < segment_length:
        raise ValueError('SPOD segment length must be smaller than or equal to the time dimension.')

    step = segment_length - overlap
    starts = np.arange(0, matrix.shape[1] - segment_length + 1, step, dtype=int)
    if starts.size < 2:
        raise ValueError('SPOD needs at least two Welch segments to estimate sampling variability.')
    return np.stack([matrix[:, start : start + segment_length] for start in starts], axis=0)


def _segment_cross_spectral_density(spectral_snapshots: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n_segments, n_freq, n_locations = spectral_snapshots.shape
    eigenvalues = np.zeros((n_freq, n_locations), dtype=float)
    modes = np.zeros((n_freq, n_locations, n_locations), dtype=complex)
    for freq_idx in range(n_freq):
        q = spectral_snapshots[:, freq_idx, :]
        csd = (q.conj().T @ q) / float(n_segments)
        eigvals, eigvecs = np.linalg.eigh(csd)
        order = np.argsort(eigvals.real)[::-1]
        eigenvalues[freq_idx] = eigvals.real[order]
        modes[freq_idx] = eigvecs[:, order]
    return eigenvalues, modes


def fit_spod(
    matrix: np.ndarray,
    segment_length: int,
    overlap: int,
    steps_per_year: float = 52.0,
    detrend: bool = True,
) -> SPODResult:
    segments = _build_spod_segments(np.asarray(matrix, dtype=float), segment_length=segment_length, overlap=overlap)
    if detrend:
        segments = segments - segments.mean(axis=2, keepdims=True)

    window = np.hanning(segment_length)
    scale = np.sqrt(np.sum(window ** 2))
    weighted = segments * window[None, None, :]
    spectrum = np.fft.rfft(weighted, axis=2) / scale
    spectral_snapshots = np.transpose(spectrum, (0, 2, 1))

    frequencies_cpy = np.fft.rfftfreq(segment_length, d=1.0) * steps_per_year
    eigenvalues, modes = _segment_cross_spectral_density(spectral_snapshots)
    return SPODResult(
        frequencies_cpy=frequencies_cpy,
        eigenvalues=eigenvalues,
        modes=modes,
        spectral_snapshots=spectral_snapshots,
        segment_length=int(segment_length),
        overlap=int(overlap),
        steps_per_year=float(steps_per_year),
    )


def nearest_spod_frequency_index(result: SPODResult, target_cpy: float) -> int:
    return int(np.argmin(np.abs(result.frequencies_cpy - float(target_cpy))))


def align_mode_to_reference(mode: np.ndarray, reference_mode: np.ndarray) -> np.ndarray:
    mode = np.asarray(mode, dtype=complex)
    reference = np.asarray(reference_mode, dtype=complex)
    phase_shift = np.angle(np.vdot(reference, mode))
    return mode * np.exp(-1j * phase_shift)


def wrapped_spod_phase_weeks(mode: np.ndarray, reference_index: int = 0, steps_per_year: float = 52.0) -> np.ndarray:
    phases = np.angle(np.asarray(mode, dtype=complex))
    reference = phases[int(reference_index)]
    centered = np.angle(np.exp(1j * (phases - reference)))
    return centered * float(steps_per_year) / (2.0 * np.pi)


def bootstrap_spod_frequency_mode(
    result: SPODResult,
    frequency_index: int,
    n_boot: int,
    rng_seed: int,
    reference_index: int = 0,
) -> dict[str, np.ndarray | float | int]:
    if n_boot < 1:
        raise ValueError('SPOD bootstrap needs at least one resample.')

    baseline_mode = result.modes[frequency_index, :, 0]
    baseline_mode = align_mode_to_reference(baseline_mode, baseline_mode)
    baseline_phase = wrapped_spod_phase_weeks(
        baseline_mode,
        reference_index=reference_index,
        steps_per_year=result.steps_per_year,
    )
    baseline_rel = baseline_phase * (2.0 * np.pi / result.steps_per_year)
    samples = result.spectral_snapshots[:, frequency_index, :]

    rng = np.random.default_rng(rng_seed)
    draws = np.zeros((n_boot, baseline_mode.shape[0]), dtype=float)
    leading_eigs = np.zeros(n_boot, dtype=float)
    total_eigs = np.zeros(n_boot, dtype=float)

    for draw_idx in range(n_boot):
        sample_idx = rng.integers(0, samples.shape[0], samples.shape[0])
        q = samples[sample_idx]
        csd = (q.conj().T @ q) / float(q.shape[0])
        eigvals, eigvecs = np.linalg.eigh(csd)
        order = np.argsort(eigvals.real)[::-1]
        mode = align_mode_to_reference(eigvecs[:, order[0]], baseline_mode)
        rel_phase = wrapped_spod_phase_weeks(
            mode,
            reference_index=reference_index,
            steps_per_year=result.steps_per_year,
        )
        rel_phase_rad = rel_phase * (2.0 * np.pi / result.steps_per_year)
        delta = np.angle(np.exp(1j * (rel_phase_rad - baseline_rel)))
        draws[draw_idx] = baseline_phase + delta * result.steps_per_year / (2.0 * np.pi)
        leading_eigs[draw_idx] = float(eigvals.real[order[0]])
        total_eigs[draw_idx] = float(np.maximum(eigvals.real.sum(), 1e-12))

    return {
        'phase_weeks': baseline_phase,
        'phase_ci_low': np.quantile(draws, 0.025, axis=0),
        'phase_ci_high': np.quantile(draws, 0.975, axis=0),
        'phase_sd_weeks': draws.std(axis=0, ddof=1),
        'phase_draws': draws,
        'leading_energy_fraction': float(result.eigenvalues[frequency_index, 0] / np.maximum(result.eigenvalues[frequency_index].sum(), 1e-12)),
        'leading_energy_fraction_ci_low': float(np.quantile(leading_eigs / total_eigs, 0.025)),
        'leading_energy_fraction_ci_high': float(np.quantile(leading_eigs / total_eigs, 0.975)),
        'n_segments': int(result.n_segments),
    }


def mode_energy(result: DMDResult) -> np.ndarray:
    return np.abs(result.amplitudes) * np.linalg.norm(result.modes, axis=0)


def cycles_per_year(result: DMDResult, steps_per_year: float = 52.0) -> np.ndarray:
    return np.abs(np.imag(result.omega)) * steps_per_year / (2.0 * np.pi)

