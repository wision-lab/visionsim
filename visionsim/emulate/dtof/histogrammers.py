"""Single-pixel dToF kernels: Monte-Carlo photon sampling with dead time, analytical forward models and histogramming."""

from __future__ import annotations

from typing import Literal

import numpy as np
import numpy.typing as npt
import torch
from torch import Tensor

Acquisition = Literal["free-running", "synchronous"]


def _check_rates(rates: Tensor, dtype: torch.dtype) -> Tensor:
    """Validate a single-pixel photon arrival-rate tensor and return it as non-negative ``dtype`` values."""
    if rates.ndim != 1:
        raise ValueError(f"rates must be 1-D (single pixel), got shape {tuple(rates.shape)}")
    if not torch.isfinite(rates).all():
        raise ValueError("rates must contain only finite values")
    return torch.clamp(rates.to(dtype), min=0.0)


def _check_dead_time_bins(dead_time_bins: int) -> int:
    """Validate and normalize a non-negative integer dead time."""
    if int(dead_time_bins) != dead_time_bins or dead_time_bins < 0:
        raise ValueError(f"dead_time_bins must be a non-negative integer, got {dead_time_bins!r}")
    return int(dead_time_bins)


def _check_acquisition(acquisition: Acquisition) -> bool:
    """Validate an acquisition mode and report whether the receiver free-runs."""
    if acquisition not in ("free-running", "synchronous"):
        raise ValueError(f'acquisition must be "free-running" or "synchronous", got {acquisition!r}')
    return acquisition == "free-running"


def _sample_arrivals_dense(
    rates: Tensor,
    n_pulses: int,
    generator: torch.Generator | None = None,
) -> tuple[Tensor, Tensor]:
    """Draw a dense ``(n_pulses, n_tbins)`` Poisson table and return its occupied cells."""
    counts = torch.poisson(rates.to(torch.float32).expand(n_pulses, -1), generator=generator)
    flat = counts.reshape(-1).to(torch.int64)
    occupied = torch.nonzero(flat, as_tuple=False).squeeze(-1)
    return occupied, flat[occupied]


def _sample_arrivals_sparse(
    rates: Tensor,
    n_pulses: int,
    generator: torch.Generator | None = None,
) -> tuple[Tensor, Tensor]:
    """Draw photon arrivals of a single pixel over ``n_pulses`` laser cycles as occupied cells.

    Samples the total photon count, then each photon's bin and cycle, instead of a dense
    ``(n_pulses, n_tbins)`` Poisson table: the cost and memory scale with the number of photons,
    which suits the low flux (well under one photon per bin) of realistic dToF scenes.

    Args:
        rates (torch.Tensor): 1-D non-negative mean photon arrival rate per time bin.
        n_pulses (int): Number of laser cycles to sample.
        generator (torch.Generator, optional): Seeded CPU generator. Defaults to none (fresh entropy).

    Returns:
        Tuple of the sorted flat indices ``cycle * n_tbins + bin`` of occupied cells and the
        photon count of each occupied cell.
    """
    empty = torch.zeros(0, dtype=torch.int64)
    total_rate = float(rates.sum())
    if total_rate <= 0.0:
        return empty, empty

    lam = torch.tensor(total_rate * n_pulses, dtype=torch.float64)
    n_photons = int(torch.poisson(lam, generator=generator).item())
    if n_photons == 0:
        return empty, empty

    (n_tbins,) = rates.shape
    bins = torch.multinomial(rates.to(torch.float64), n_photons, replacement=True, generator=generator)
    cycles = torch.randint(0, n_pulses, (n_photons,), generator=generator, dtype=torch.int64)

    g, _ = torch.sort(cycles * n_tbins + bins)
    occupied, counts = torch.unique_consecutive(g, return_counts=True)
    return occupied.to(torch.int64), counts.to(torch.int64)


def _sample_arrivals(
    rates: Tensor,
    n_pulses: int,
    generator: torch.Generator | None = None,
) -> tuple[Tensor, Tensor]:
    """Draw occupied cells with whichever sampler yields fewer elements.

    Sparse sampling draws one element per photon; above one photon per bin the dense table is
    smaller than the arrival stream it represents.
    """
    (n_tbins,) = rates.shape
    if float(rates.sum()) >= n_tbins:
        return _sample_arrivals_dense(rates, n_pulses, generator=generator)
    return _sample_arrivals_sparse(rates, n_pulses, generator=generator)


def _walk_occupied(
    occupied: npt.NDArray[np.int64],
    n_tbins: int,
    dead_time_bins: int,
) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.int64]]:
    """Sequentially scan occupied cells under positive non-paralyzable dead time. Returns (cycles, bins)."""
    out_cycle: npt.NDArray[np.int64] = np.empty(int(occupied.shape[0]), dtype=np.int64)
    out_bin: npt.NDArray[np.int64] = np.empty_like(out_cycle)
    n_out = 0

    t_armed = -1
    for i in range(occupied.shape[0]):
        g = int(occupied[i])
        if g < t_armed:
            continue

        out_cycle[n_out], out_bin[n_out] = divmod(g, n_tbins)
        n_out += 1
        t_armed = g + dead_time_bins

    return out_cycle[:n_out], out_bin[:n_out]


def simulate_detections(
    rates: Tensor,
    n_pulses: int,
    *,
    acquisition: Acquisition = "free-running",
    dead_time_bins: int = 0,
    generator: torch.Generator | None = None,
) -> Tensor:
    r"""Simulate single-pixel photon detection timestamps over ``n_pulses`` laser cycles.

    Synchronous acquisition arms the receiver at every cycle start and records at most one
    photon per cycle, so ``dead_time_bins`` has no effect. Free-running acquisition keeps the
    receiver armed across cycles and applies a non-paralyzable dead time of ``dead_time_bins``
    bins after every detection.

    Dead-time convention: a detection in bin :math:`g` re-arms the receiver at bin
    :math:`g + d`, with :math:`d` the dead time in bins, so consecutive detections are at least
    :math:`d` bins apart (:math:`d - 1` bins are blocked). Dead time carries across cycle
    boundaries, so :math:`d > n_\mathrm{tbins}` is supported. With :math:`d = 0` every photon is
    detected, so a bin holding several photons yields several detections; with :math:`d \ge 1` a
    bin yields at most one detection. Photons are drawn sparsely below one mean photon per bin
    and as a dense per-cell table above it; both are exact.

    Args:
        rates (torch.Tensor): 1-D mean photon arrival rate per time bin per laser cycle of a single pixel.
        n_pulses (int): Number of laser cycles to simulate.
        acquisition (Acquisition, optional): ``"free-running"`` or ``"synchronous"`` single-hit
            operation. Defaults to ``"free-running"``.
        dead_time_bins (int, optional): Non-paralyzable dead time in time bins; ignored for
            synchronous acquisition. Defaults to 0.
        generator (torch.Generator, optional): Seeded CPU generator. Defaults to none (fresh entropy).

    Returns:
        Integer ``(n, 2)`` detection timestamps as (cycle, bin) pairs in detection order.

    Raises:
        ValueError: If ``rates`` is not 1-D or contains a non-finite value, ``n_pulses`` is not
            positive, ``acquisition`` is unknown, or ``dead_time_bins`` is not a non-negative
            integer.
    """
    free_running = _check_acquisition(acquisition)
    if n_pulses <= 0:
        raise ValueError(f"n_pulses must be > 0, got {n_pulses}")
    dead_time_bins = _check_dead_time_bins(dead_time_bins)
    rates = _check_rates(rates, torch.float32)
    (n_tbins,) = rates.shape

    occupied, occ_counts = _sample_arrivals(rates, n_pulses, generator=generator)
    occupied_np, occ_counts_np = occupied.numpy(), occ_counts.numpy()

    if not free_running:
        # Synchronous single-hit: keep only the first occupied bin of every cycle.
        cycle_of = occupied_np // n_tbins
        first = np.ones(cycle_of.shape[0], dtype=bool)
        first[1:] = cycle_of[1:] != cycle_of[:-1]
        g = occupied_np[first]
        cyc, bns = cycle_of[first], g % n_tbins
    elif dead_time_bins == 0:
        # Every photon is detected, so the dead-time scan can be skipped.
        cyc = np.repeat(occupied_np // n_tbins, occ_counts_np)
        bns = np.repeat(occupied_np % n_tbins, occ_counts_np)
    else:
        cyc, bns = _walk_occupied(occupied_np, n_tbins, dead_time_bins)
    return torch.stack([torch.from_numpy(cyc), torch.from_numpy(bns)], dim=1).to(torch.int64)


def timestamps_to_histogram(timestamps: Tensor, n_time_bins: int, n_hist_bins: int | None = None) -> Tensor:
    """Reduce ``(cycle, bin)`` timestamps to an equi-width photon histogram (EWH).

    Args:
        timestamps (torch.Tensor): Integer ``(n, 2)`` (cycle, bin) detection timestamps.
        n_time_bins (int): Number of time bins the timestamps are expressed in.
        n_hist_bins (int, optional): Number of histogram bins; must divide ``n_time_bins``.
            Defaults to none (use ``n_time_bins``).

    Returns:
        Photon counts of shape ``(n_hist_bins,)``.

    Raises:
        ValueError: If ``timestamps`` is not ``(n, 2)``, ``n_hist_bins`` exceeds ``n_time_bins``,
            or ``n_time_bins`` is not an exact multiple of ``n_hist_bins``.
    """
    if timestamps.ndim != 2 or timestamps.shape[1] != 2:
        raise ValueError(f"timestamps must be (n, 2) (cycle, bin) pairs, got shape {tuple(timestamps.shape)}")
    if n_hist_bins is None:
        n_hist_bins = n_time_bins
    if n_hist_bins > n_time_bins:
        raise ValueError(f"n_hist_bins ({n_hist_bins}) cannot exceed TDC resolution n_time_bins ({n_time_bins})")
    if n_time_bins % n_hist_bins != 0:
        raise ValueError(f"n_time_bins ({n_time_bins}) must be an exact multiple of n_hist_bins ({n_hist_bins})")

    if timestamps.numel() == 0:
        return torch.zeros(n_hist_bins, dtype=torch.float32)

    idx = timestamps[:, 1] * n_hist_bins // n_time_bins
    return torch.bincount(idx, minlength=n_hist_bins).to(torch.float32)


def _expected_detections_sync(rates: Tensor) -> Tensor:
    """First-photon-wins expectation of the synchronous Monte-Carlo."""
    phi = _check_rates(rates, torch.float64)
    # Flux accumulated strictly before each bin; exp/expm1 keep precision at low flux.
    before = torch.cumsum(phi, dim=0) - phi
    return torch.exp(-before) * -torch.expm1(-phi)


def _expected_detections_free_running(rates: Tensor, dead_time_bins: int) -> Tensor:
    r"""Steady-state expectation of the free-running Monte-Carlo.

    The receiver state is the number of bins left until re-arm, a Markov chain on :math:`d`
    states. Its one-cycle transition matrix :math:`T` is built exactly, the stationary
    distribution :math:`\pi` is solved from :math:`\pi T = \pi`, and the per-bin detection
    probability :math:`q_k = \pi_0 p_k` follows from propagating :math:`\pi` through one cycle.
    Cost is :math:`O(n_\mathrm{tbins}\,d^2)`.

    With :math:`d = 0` every photon is detected, so the result is ``rates`` itself.
    """
    d = _check_dead_time_bins(dead_time_bins)
    phi = _check_rates(rates, torch.float64)
    if d == 0:
        return phi
    if float(phi.sum()) == 0.0:
        return torch.zeros_like(phi)

    p = (-torch.expm1(-phi)).numpy()
    (n_tbins,) = p.shape

    def step(v: npt.NDArray[np.float64], p_k: float) -> npt.NDArray[np.float64]:
        # v[..., r]: probability of r bins left until re-arm. Dead states count down; the armed
        # state either detects (-> d - 1 bins left after this one) or stays armed.
        out = np.zeros_like(v)
        out[..., :-1] = v[..., 1:]
        out[..., d - 1] += v[..., 0] * p_k
        out[..., 0] += v[..., 0] * (1.0 - p_k)
        return out

    # One-cycle transition matrix: row i is the state distribution after a cycle that starts in state i.
    transition = np.eye(d)
    for k in range(n_tbins):
        transition = step(transition, float(p[k]))

    # Stationary distribution: pi @ T = pi with sum(pi) = 1.
    a = np.vstack([transition.T - np.eye(d), np.ones((1, d))])
    b = np.zeros(d + 1)
    b[-1] = 1.0
    pi = np.linalg.lstsq(a, b, rcond=None)[0]
    pi = np.clip(pi, 0.0, None)
    pi /= pi.sum()

    detections = np.empty(n_tbins)
    for k in range(n_tbins):
        detections[k] = pi[0] * p[k]
        pi = step(pi, float(p[k]))
    return torch.from_numpy(detections)


def expected_detections(
    rates: Tensor,
    *,
    acquisition: Acquisition = "free-running",
    dead_time_bins: int = 0,
) -> Tensor:
    r"""Expected single-pixel detections per bin per laser cycle.

    Synchronous acquisition records only the first photon of each cycle [1]_, so bin :math:`k` is
    detected with probability

    .. math::

        q_k = e^{-\sum_{j<k} \varphi_j} \left(1 - e^{-\varphi_k}\right),

    i.e. no photon arrived before :math:`k` and at least one arrives in :math:`k`.

    Free-running acquisition keeps the receiver armed across cycles and applies non-paralyzable
    dead time [2]_. A bin is occupied with probability :math:`p_k = 1 - e^{-\varphi_k}`, a
    detection in bin :math:`g` re-arms the receiver at :math:`g + d`, and the per-bin detection
    probability is the steady-state expectation of the resulting re-arm chain. This is the
    exact steady-state expectation of :func:`simulate_detections` and ignores its initial
    (armed) start-up transient.

    Args:
        rates (torch.Tensor): 1-D mean photon arrival rate per time bin per laser cycle of a single pixel.
        acquisition (Acquisition, optional): ``"free-running"`` or ``"synchronous"`` single-hit
            operation. Defaults to ``"free-running"``.
        dead_time_bins (int, optional): Non-paralyzable dead time in time bins; ignored for
            synchronous acquisition. Defaults to 0.

    Returns:
        Expected detections per bin per laser cycle, float64, shape ``(n_time_bins,)``. For
        synchronous acquisition the values sum to :math:`1 - e^{-\sum_k \varphi_k}`.

    Raises:
        ValueError: If ``rates`` is not 1-D or contains a non-finite value, ``acquisition`` is
            unknown, or ``dead_time_bins`` is not a non-negative integer.

    References:
        .. [1] `Coates (1968), "The correction for photon 'pile-up' in the measurement of
                radiative lifetimes". <https://doi.org/10.1088/0022-3735/1/8/437>`_
        .. [2] `Müller (1973), "Dead-time problems".
                <https://doi.org/10.1016/0029-554X(73)90773-8>`_
    """
    if _check_acquisition(acquisition):
        return _expected_detections_free_running(rates, dead_time_bins)
    return _expected_detections_sync(rates)


def simulate_histogram(
    rates: Tensor,
    *,
    n_pulses: int,
    n_hist_bins: int | None = None,
    acquisition: Acquisition = "free-running",
    dead_time_bins: int = 0,
    generator: torch.Generator | None = None,
) -> Tensor:
    """Simulate a single pixel's equi-width histogram (EWH) via per-cycle Monte-Carlo.

    Args:
        rates (torch.Tensor): 1-D mean photon arrival rate per time bin per laser cycle of a single pixel.
        n_pulses (int): Number of laser cycles to simulate.
        n_hist_bins (int, optional): Number of histogram bins; must divide the transient width.
            Defaults to none (use the transient width).
        acquisition (Acquisition, optional): ``"free-running"`` or ``"synchronous"`` single-hit
            operation. Defaults to ``"free-running"``.
        dead_time_bins (int, optional): Non-paralyzable dead time in time bins; ignored for
            synchronous acquisition. Defaults to 0.
        generator (torch.Generator, optional): Seeded CPU generator. Defaults to none (fresh entropy).

    Returns:
        Realized photon counts of shape ``(n_hist_bins,)`` over ``n_pulses`` cycles.

    Raises:
        ValueError: If ``rates`` is rejected by :func:`simulate_detections`, or ``n_hist_bins``
            does not divide the transient width.
    """
    timestamps = simulate_detections(
        rates,
        n_pulses,
        acquisition=acquisition,
        dead_time_bins=dead_time_bins,
        generator=generator,
    )
    (n_time_bins,) = rates.shape
    return timestamps_to_histogram(timestamps, n_time_bins, n_hist_bins)
