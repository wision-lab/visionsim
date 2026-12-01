"""Single-pixel dToF functions: Monte-Carlo sampling with dead time, analytical forward models, histogramming."""

from __future__ import annotations

import logging

import numpy as np
import numpy.typing as npt
import torch
from torch import Tensor

logger = logging.getLogger(__name__)


def dead_time_to_bins(dead_time: float, bin_width: float | None) -> int:
    """Convert a dead time in seconds to a whole number of time bins.

    The simulation is discretized in time bins, so a dead time is rounded to the nearest bin. A
    warning is logged when this changes the dead time (it is not within 1e-6 of a whole number of bins).

    Args:
        dead_time (float): Non-paralyzable dead time in seconds (``1e-9`` is 1 ns).
        bin_width (float, optional): Duration of one time bin in seconds. Not needed when
            ``dead_time`` is zero.

    Returns:
        Dead time in whole bins.

    Raises:
        ValueError: If ``dead_time`` is negative or not finite, or ``bin_width`` is missing or not
            positive while ``dead_time`` is non-zero.
    """
    if not np.isfinite(dead_time) or dead_time < 0:
        raise ValueError(f"dead_time must be a non-negative time in seconds, got {dead_time!r}")
    if dead_time == 0:
        return 0
    if bin_width is None or not bin_width > 0:
        raise ValueError(f"bin_width (seconds) must be given and positive to convert dead_time, got {bin_width!r}")

    exact = dead_time / bin_width
    bins = round(exact)
    if abs(exact - bins) > 1e-6 * max(exact, 1.0):
        logger.warning(
            "dead_time %r s is %.4g bins of %r s; rounding to %d bins (%r s)",
            dead_time,
            exact,
            bin_width,
            bins,
            bins * bin_width,
        )
    return bins


def _sample_occupied_cells(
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

    n_tbins = int(rates.shape[0])
    bins = torch.multinomial(rates.to(torch.float64), n_photons, replacement=True, generator=generator)
    cycles = torch.randint(0, n_pulses, (n_photons,), generator=generator, dtype=torch.int64)

    g, _ = torch.sort(cycles * n_tbins + bins)
    occupied, counts = torch.unique_consecutive(g, return_counts=True)
    return occupied.to(torch.int64), counts.to(torch.int64)


def _walk_occupied(
    occupied: npt.NDArray[np.int64],
    occ_counts: npt.NDArray[np.int64],
    n_tbins: int,
    dead_time_bins: int,
) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.int64]]:
    """Sequentially scan occupied cells under non-paralyzable dead time. Returns (cycles, bins)."""
    out_cycle: npt.NDArray[np.int64] = np.empty(int(occ_counts.sum()), dtype=np.int64)
    out_bin: npt.NDArray[np.int64] = np.empty(out_cycle.shape[0], dtype=np.int64)
    n_out = 0

    t_armed = -1
    for i in range(occupied.shape[0]):
        g = int(occupied[i])
        if g < t_armed:
            continue

        # A cell inside dead time yields one detection; without dead time every photon is detected.
        n_emit = int(occ_counts[i]) if dead_time_bins == 0 else 1
        cycle, bin_ = divmod(g, n_tbins)
        for _ in range(n_emit):
            out_cycle[n_out] = cycle
            out_bin[n_out] = bin_
            n_out += 1
        t_armed = g + dead_time_bins

    return out_cycle[:n_out], out_bin[:n_out]


def simulate_photon_timestamps(
    phi_bar: Tensor,
    n_pulses: int,
    *,
    dead_time: float = 0.0,
    bin_width: float | None = None,
    free_running: bool = True,
    generator: torch.Generator | None = None,
) -> Tensor:
    """Simulate photon detection timestamps of a single pixel over ``n_pulses`` laser cycles.

    Synchronous operation (``free_running=False``) arms the receiver at every cycle start and
    records at most one photon per cycle, so ``dead_time`` has no effect. Free-running
    operation keeps the receiver armed across cycles and applies a non-paralyzable dead time
    of ``dead_time`` seconds after every detection.

    The simulation is discretized in time bins of ``bin_width`` seconds, so ``dead_time`` is rounded
    to a whole number of bins ``d`` (see :func:`dead_time_to_bins`; a warning is logged if it changes).
    Dead-time convention: a detection in bin ``g`` re-arms the receiver at bin ``g + d``,
    so consecutive detections are at least ``d`` bins apart (``d - 1`` bins are blocked). Dead time
    carries across cycle boundaries, so dead times longer than the laser period are supported.
    With ``d == 0`` every photon is detected, so a bin holding several photons yields
    several detections; with ``d >= 1`` a bin yields at most one detection.

    Args:
        phi_bar (torch.Tensor): 1-D mean photon arrival rate per time bin of a single pixel.
        n_pulses (int): Number of laser cycles to simulate.
        dead_time (float, optional): Non-paralyzable dead time in seconds. Ignored when
            ``free_running`` is False. Defaults to 0.0.
        bin_width (float, optional): Duration of one time bin in seconds; required for a non-zero
            ``dead_time`` in free-running operation. Defaults to none.
        free_running (bool, optional): Free-running (True) or synchronous single-hit (False)
            operation. Defaults to True.
        generator (torch.Generator, optional): Seeded CPU generator. Defaults to none (fresh entropy).

    Returns:
        Integer ``(n, 2)`` detection timestamps as (cycle, bin) pairs in detection order.

    Raises:
        ValueError: If ``phi_bar`` is not 1-D, ``n_pulses`` is not positive, ``dead_time`` is
            negative, or ``bin_width`` is missing or not positive for a non-zero free-running ``dead_time``.
    """
    if phi_bar.ndim != 1:
        raise ValueError(f"phi_bar must be 1-D (single pixel), got shape {tuple(phi_bar.shape)}")
    if n_pulses <= 0:
        raise ValueError(f"n_pulses must be > 0, got {n_pulses}")
    # Synchronous operation ignores dead time, so it neither needs a bin width nor warns about rounding.
    dead_time_bins = dead_time_to_bins(dead_time, bin_width) if free_running else 0

    rates = torch.clamp(phi_bar.to(torch.float32), min=0.0)
    n_tbins = int(rates.shape[-1])

    occupied, occ_counts = _sample_occupied_cells(rates, n_pulses, generator=generator)
    occupied_np, occ_counts_np = occupied.numpy(), occ_counts.numpy()

    if not free_running:
        # Synchronous single-hit: keep only the first occupied bin of every cycle.
        if occupied_np.shape[0] == 0:
            return torch.zeros((0, 2), dtype=torch.int64)
        cycle_of = occupied_np // n_tbins
        first = np.empty(cycle_of.shape[0], dtype=bool)
        first[0] = True
        np.not_equal(cycle_of[1:], cycle_of[:-1], out=first[1:])
        g = occupied_np[first]
        cyc, bns = cycle_of[first], g % n_tbins
        return torch.stack([torch.from_numpy(cyc), torch.from_numpy(bns)], dim=1).to(torch.int64)

    cyc, bns = _walk_occupied(occupied_np, occ_counts_np, n_tbins, dead_time_bins)
    return torch.stack([torch.from_numpy(cyc), torch.from_numpy(bns)], dim=1).to(torch.int64)


def timestamps_to_histogram(timestamps: Tensor, n_tbins: int, n_hist_bins: int | None = None) -> Tensor:
    """Reduce ``(cycle, bin)`` timestamps to an equi-width photon histogram (EWH).

    Args:
        timestamps (torch.Tensor): Integer ``(n, 2)`` (cycle, bin) detection timestamps.
        n_tbins (int): Number of time bins the timestamps are expressed in.
        n_hist_bins (int, optional): Number of histogram bins; must divide ``n_tbins``.
            Defaults to none (use ``n_tbins``).

    Returns:
        Photon counts of shape ``(n_hist_bins,)``.

    Raises:
        ValueError: If ``timestamps`` is not ``(n, 2)``, ``n_hist_bins`` exceeds ``n_tbins``, or
            ``n_tbins`` is not an exact multiple of ``n_hist_bins``.
    """
    if timestamps.ndim != 2 or timestamps.shape[1] != 2:
        raise ValueError(f"timestamps must be (n, 2) (cycle, bin) pairs, got shape {tuple(timestamps.shape)}")
    if n_hist_bins is None:
        n_hist_bins = n_tbins
    if n_hist_bins > n_tbins:
        raise ValueError(f"n_hist_bins ({n_hist_bins}) cannot exceed TDC resolution n_tbins ({n_tbins})")
    if n_tbins % n_hist_bins != 0:
        raise ValueError(f"n_tbins ({n_tbins}) must be an exact multiple of n_hist_bins ({n_hist_bins})")

    if timestamps.numel() == 0:
        return torch.zeros(n_hist_bins, dtype=torch.float32)

    idx = timestamps[:, 1] * n_hist_bins // n_tbins
    return torch.bincount(idx, minlength=n_hist_bins).to(torch.float32)


def forward_sync(phi_bar: Tensor) -> Tensor:
    """Analytical single-pixel forward model (Coates) for synchronous operation.

    The receiver records only the first photon of each cycle, so bin ``k`` is detected with
    probability ``exp(-sum_{j<k} phi_j) * (1 - exp(-phi_k))``: no photon arrived before ``k`` and
    at least one arrives in ``k``. This is the exact expectation of the synchronous Monte-Carlo.

    Args:
        phi_bar (torch.Tensor): 1-D mean photon arrival rate per time bin of a single pixel.

    Returns:
        Detection probability per bin per laser cycle, float64, shape ``(n_tbins,)``. It sums to
        the single-hit probability ``1 - exp(-sum(phi_bar))``.

    Raises:
        ValueError: If ``phi_bar`` is not 1-D.
    """
    if phi_bar.ndim != 1:
        raise ValueError(f"phi_bar must be 1-D (single pixel), got shape {tuple(phi_bar.shape)}")
    phi = torch.clamp(phi_bar.to(torch.float64), min=0.0)
    # Flux accumulated strictly before each bin; exp/expm1 keep precision at low flux.
    before = torch.cumsum(phi, dim=0) - phi
    return torch.exp(-before) * -torch.expm1(-phi)


def forward_free_running(phi_bar: Tensor, dead_time: float, bin_width: float | None = None) -> Tensor:
    """Analytical single-pixel forward model for free-running operation with non-paralyzable dead time.

    Models the same bin-discretized process as the Monte-Carlo: a bin is occupied with probability
    ``p_k = 1 - exp(-phi_k)``, and a detection in bin ``g`` re-arms the receiver at ``g + d``, where ``d`` is
    ``dead_time`` rounded to whole bins of ``bin_width`` seconds (see :func:`dead_time_to_bins`; a warning is
    logged if rounding changes it). Dead time carries across cycle boundaries. The receiver state is the number
    of bins left until re-arm, a Markov chain on ``d`` states. The chain's one-cycle transition matrix is
    built exactly, its stationary distribution is solved for, and the detection probability of every
    bin follows from propagating that distribution through one cycle. The result is the exact
    steady-state expectation of the Monte-Carlo; it ignores the initial (armed) start-up transient.
    Cost is ``O(n_tbins * d**2)``.

    With ``d == 0`` every photon is detected, so the result is ``phi_bar`` itself.

    Args:
        phi_bar (torch.Tensor): 1-D mean photon arrival rate per time bin of a single pixel.
        dead_time (float): Non-paralyzable dead time in seconds; may exceed the laser period.
        bin_width (float, optional): Duration of one time bin in seconds; required for a non-zero
            ``dead_time``. Defaults to none.

    Returns:
        Expected detections per bin per laser cycle, float64, shape ``(n_tbins,)``.

    Raises:
        ValueError: If ``phi_bar`` is not 1-D, ``dead_time`` is negative, or ``bin_width`` is missing or not
            positive for a non-zero ``dead_time``.
    """
    if phi_bar.ndim != 1:
        raise ValueError(f"phi_bar must be 1-D (single pixel), got shape {tuple(phi_bar.shape)}")
    d = dead_time_to_bins(dead_time, bin_width)

    phi = torch.clamp(phi_bar.to(torch.float64), min=0.0)
    if d == 0:
        return phi
    if float(phi.sum()) == 0.0:
        return torch.zeros_like(phi)

    p = (-torch.expm1(-phi)).numpy()
    n_tbins = p.shape[0]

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


def simulate_ewh(
    phi_bar: Tensor,
    *,
    n_pulses: int,
    n_bins: int | None = None,
    dead_time: float = 0.0,
    bin_width: float | None = None,
    free_running: bool = True,
    generator: torch.Generator | None = None,
) -> Tensor:
    """Simulate a single pixel's equi-width histogram (EWH) via per-cycle Monte-Carlo.

    Args:
        phi_bar (torch.Tensor): 1-D mean photon arrival rate per time bin of a single pixel.
        n_pulses (int): Number of laser cycles to simulate.
        n_bins (int, optional): Number of histogram bins; must divide the transient width.
            Defaults to none (use the transient width).
        dead_time (float, optional): Non-paralyzable dead time in seconds, free-running
            only. Defaults to 0.0.
        bin_width (float, optional): Duration of one transient time bin in seconds; required for a
            non-zero free-running ``dead_time``. Defaults to none.
        free_running (bool, optional): Free-running (True) or synchronous single-hit (False)
            operation. Defaults to True.
        generator (torch.Generator, optional): Seeded CPU generator. Defaults to none (fresh entropy).

    Returns:
        Realized photon counts of shape ``(n_bins,)`` over ``n_pulses`` cycles.
    """
    timestamps = simulate_photon_timestamps(
        phi_bar, n_pulses, dead_time=dead_time, bin_width=bin_width, free_running=free_running, generator=generator
    )
    return timestamps_to_histogram(timestamps, phi_bar.shape[-1], n_bins)
