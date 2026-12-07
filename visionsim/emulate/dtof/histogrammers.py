"""Single-pixel dToF kernels: Monte-Carlo photon sampling with dead time, analytical forward models and histogramming."""

from __future__ import annotations

import logging
import math
from typing import Literal

import torch
from torch import Tensor

Acquisition = Literal["free-running", "synchronous"]
logger = logging.getLogger(__name__)


def dead_time_to_bins(dead_time: float, bin_width: float | None) -> int:
    """Convert a dead time in seconds to a whole number of time bins.

    The simulation is discretized in time bins, so a dead time is rounded to the nearest bin. A
    warning is logged when this changes the dead time by more than 1e-6 of a bin.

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
    if not math.isfinite(dead_time) or dead_time < 0:
        raise ValueError(f"dead_time must be a non-negative time in seconds, got {dead_time!r}")
    if dead_time == 0:
        return 0
    if bin_width is None or not bin_width > 0:
        raise ValueError(f"bin_width (seconds) must be given and positive to convert dead_time, got {bin_width!r}")

    exact = dead_time / bin_width
    bins = round(exact)
    if abs(exact - bins) > 1e-6 * max(exact, 1.0):
        logger.warning(
            f"dead_time {dead_time!r} s is {exact:.4g} bins of {bin_width!r} s; "
            f"rounding to {bins} bins ({bins * bin_width!r} s)"
        )
    return bins


def _check_rates(rates: Tensor, dtype: torch.dtype, *, batched: bool = False) -> Tensor:
    """Return a finite 1-D (or 2-D when ``batched``) rate tensor as non-negative ``dtype`` values."""
    if rates.ndim not in ((1, 2) if batched else (1,)):
        shape_desc = "1-D or 2-D" if batched else "1-D"
        raise ValueError(f"rates must be {shape_desc}, got shape {tuple(rates.shape)}")
    if not torch.isfinite(rates).all():
        raise ValueError("rates must contain only finite values")
    return torch.clamp(rates.to(dtype), min=0.0)


def _check_dead_time_bins(dead_time_bins: int) -> int:
    """Return ``dead_time_bins`` as an int after checking it is non-negative."""
    if int(dead_time_bins) != dead_time_bins or dead_time_bins < 0:
        raise ValueError(f"dead_time_bins must be a non-negative integer, got {dead_time_bins!r}")
    return int(dead_time_bins)


def _check_acquisition(acquisition: Acquisition) -> bool:
    """Return whether ``acquisition`` is free-running after validating the mode."""
    if acquisition not in ("free-running", "synchronous"):
        raise ValueError(f'acquisition must be "free-running" or "synchronous", got {acquisition!r}')
    return acquisition == "free-running"


def _check_hist_bins(n_time_bins: int, n_hist_bins: int) -> int:
    """Return ``n_hist_bins`` after checking it divides the transient width exactly."""
    if n_hist_bins < 1:
        raise ValueError(f"n_hist_bins must be positive, got {n_hist_bins}")
    if n_hist_bins > n_time_bins:
        raise ValueError(f"n_hist_bins ({n_hist_bins}) cannot exceed TDC resolution n_time_bins ({n_time_bins})")
    if n_time_bins % n_hist_bins != 0:
        raise ValueError(f"n_time_bins ({n_time_bins}) must be an exact multiple of n_hist_bins ({n_hist_bins})")
    return n_hist_bins


def _bin_counts(
    det_pixel: Tensor,
    bin_idx: Tensor,
    n_time_bins: int,
    n_hist_bins: int,
    n_pixels: int,
) -> Tensor:
    """Rebin per-pixel time-bin indices into float32 EWH counts.

    Args:
        det_pixel (torch.Tensor): Integer pixel index per detection, shape ``(n_detections,)``.
        bin_idx (torch.Tensor): Integer time-bin index per detection, shape ``(n_detections,)``.
        n_time_bins (int): Transient width in time bins.
        n_hist_bins (int): Histogram width in bins; must divide ``n_time_bins``.
        n_pixels (int): Number of output rows.

    Returns:
        Photon counts of shape ``(n_pixels, n_hist_bins)`` and dtype float32.
    """
    idx = det_pixel * n_hist_bins + bin_idx // (n_time_bins // n_hist_bins)
    return torch.bincount(idx, minlength=n_pixels * n_hist_bins).reshape(n_pixels, n_hist_bins).to(torch.float32)


def _sample_arrivals_dense(
    rates: Tensor,
    n_pulses: int,
    generator: torch.Generator | None = None,
) -> tuple[Tensor, Tensor]:
    """Draw one independent Poisson count per (cycle, bin) for a single pixel.

    Args:
        rates (torch.Tensor): Non-negative mean photon rate per time bin and cycle, shape
            ``(n_time_bins,)``.
        n_pulses (int): Number of laser cycles to draw.
        generator (torch.Generator, optional): Seeded generator on the rates' device. Defaults
            to ``None`` (fresh entropy).

    Returns:
        Tuple ``(occupied, counts)`` of int64 tensors. ``occupied`` holds the sorted flat indices
        ``cycle * n_time_bins + bin`` of the occupied bins. ``counts`` holds the photon count of
        each occupied bin.

    The dense table costs ``O(n_pulses * n_time_bins)``, which wins once bins are saturated.
    """
    table = torch.poisson(rates.to(torch.float32).expand(n_pulses, -1), generator=generator)
    flat = table.reshape(-1).to(torch.int64)
    occupied = torch.nonzero(flat, as_tuple=False).squeeze(-1)
    return occupied, flat[occupied]


def _sample_arrivals_sparse(
    rates: Tensor,
    n_pulses: int,
    generator: torch.Generator | None = None,
) -> tuple[Tensor, Tensor]:
    """Draw a sparse set of photon arrivals for one pixel.

    Args:
        rates (torch.Tensor): Non-negative mean photon rate per time bin and cycle, shape
            ``(n_time_bins,)``.
        n_pulses (int): Number of laser cycles to sample.
        generator (torch.Generator, optional): Seeded generator on the rates' device. Defaults
            to ``None`` (fresh entropy).

    Returns:
        Tuple ``(occupied, counts)`` of int64 tensors. ``occupied`` holds the sorted flat indices
        ``cycle * n_time_bins + bin`` of the occupied bins. ``counts`` holds the photon count of
        each occupied bin.

    Cost scales with the number of photons rather than the number of bins.
    """
    empty = rates.new_zeros(0, dtype=torch.int64)
    total_rate = float(rates.sum())
    if total_rate <= 0.0:
        return empty, empty

    lam = torch.tensor(total_rate * n_pulses, dtype=torch.float64, device=rates.device)
    n_photons = int(torch.poisson(lam, generator=generator).item())
    if n_photons == 0:
        return empty, empty

    (n_tbins,) = rates.shape
    bins = torch.multinomial(rates.to(torch.float64), n_photons, replacement=True, generator=generator)
    cycles = torch.randint(0, n_pulses, (n_photons,), generator=generator, dtype=torch.int64, device=rates.device)
    occupied, counts = torch.unique_consecutive(torch.sort(cycles * n_tbins + bins).values, return_counts=True)
    return occupied, counts


def _sample_arrivals_batched(
    rates: Tensor,
    n_pulses: int,
    generator: torch.Generator | None = None,
) -> tuple[Tensor, Tensor, Tensor]:
    """Draw photon arrivals for many pixels in one batch.

    Each pixel's total photon count is Poisson. Photon counts differ by pixel, so a rectangular
    ``(pixel, photon)`` tensor would pad every pixel to the busiest one. Packing every photon's
    uniform draw into one vector avoids that padding.

    Each pixel's CDF is offset by ``2p``, so the flattened CDF stays sorted and one lookup
    serves the whole batch.

    Args:
        rates (torch.Tensor): Non-negative mean photon rate per pixel, time bin and cycle, shape
            ``(n_pixels, n_time_bins)``.
        n_pulses (int): Number of laser cycles to sample.
        generator (torch.Generator, optional): Seeded generator on the rates' device. Defaults
            to ``None`` (fresh entropy).

    Returns:
        Tuple ``(pixel, flat, counts)`` of int64 tensors, each of length ``n_occupied``.
        ``pixel`` is the pixel index of each occupied bin. ``flat`` is the local flat index
        ``cycle * n_time_bins + bin``. ``counts`` is the photon count of that bin. Entries are
        sorted by pixel, then flat index.
    """
    n_pixels, n_tbins = rates.shape
    phi = rates.to(torch.float64)
    lam = phi.sum(dim=-1) * n_pulses
    n_photons = torch.poisson(lam, generator=generator).to(torch.int64)
    pixel = torch.repeat_interleave(torch.arange(n_pixels, dtype=torch.int64, device=rates.device), n_photons)
    if pixel.numel() == 0:
        empty = rates.new_zeros(0, dtype=torch.int64)
        return empty, empty, empty

    # Inverse-CDF bin sampling for all rows at once: offset each row by more than the largest
    # cumulative value so the concatenated CDF stays sorted for a single searchsorted.
    cdf = torch.cumsum(phi, dim=-1) / phi.sum(dim=-1).clamp(min=1e-300).unsqueeze(-1)
    cdf += torch.arange(n_pixels, dtype=torch.float64, device=rates.device).unsqueeze(-1) * 2.0
    u = torch.rand(pixel.numel(), dtype=torch.float64, device=rates.device, generator=generator)
    pos = torch.searchsorted(cdf.reshape(-1), u + pixel.to(torch.float64) * 2.0)
    bins = (pos - pixel * n_tbins).clamp(0, n_tbins - 1)
    cycles = torch.randint(0, n_pulses, (pixel.numel(),), dtype=torch.int64, device=rates.device, generator=generator)

    keys = (pixel * (n_pulses * n_tbins) + cycles * n_tbins + bins).sort().values
    unique, counts = torch.unique_consecutive(keys, return_counts=True)
    return unique // (n_pulses * n_tbins), unique % (n_pulses * n_tbins), counts


def _sample_arrivals(
    rates: Tensor,
    n_pulses: int,
    generator: torch.Generator | None = None,
) -> tuple[Tensor, Tensor, Tensor]:
    """Draw arrival bins for one pixel or a batch.

    One pixel uses the dense or sparse sampler, whichever is cheaper for its rate density. A
    batch with more than one pixel uses the batched inverse-CDF sampler.

    Args:
        rates (torch.Tensor): 1-D rates of shape ``(n_time_bins,)`` for one pixel, or 2-D rates
            of shape ``(n_pixels, n_time_bins)`` for a batch.
        n_pulses (int): Number of laser cycles to sample.
        generator (torch.Generator, optional): Seeded generator on the rates' device. Defaults
            to ``None`` (fresh entropy).

    Returns:
        Tuple ``(pixel, flat, counts)`` of int64 tensors, each of length ``n_occupied``.
        ``pixel`` is the pixel index of each occupied bin and is all zeros for 1-D input.
        ``flat`` is the local flat index ``cycle * n_time_bins + bin``. ``counts`` is the photon
        count of that bin. Entries are sorted by pixel, then flat index.
    """
    if rates.ndim == 1 or rates.shape[0] == 1:
        row = rates if rates.ndim == 1 else rates[0]
        # A dense Poisson table is smaller than the arrival stream once bins are saturated.
        if float(row.sum()) >= row.shape[0]:
            occupied, counts = _sample_arrivals_dense(row, n_pulses, generator=generator)
        else:
            occupied, counts = _sample_arrivals_sparse(row, n_pulses, generator=generator)
        return row.new_zeros(occupied.shape[0], dtype=torch.int64), occupied, counts

    return _sample_arrivals_batched(rates, n_pulses, generator=generator)


def _detect_arrivals(
    pixel: Tensor,
    flat: Tensor,
    counts: Tensor,
    *,
    n_pulses: int,
    n_tbins: int,
    acquisition: Acquisition,
    dead_time_bins: int,
) -> tuple[Tensor, Tensor]:
    """Apply the acquisition model to sorted, pixel-major occupied bins.

    The input is compressed: each row is an occupied bin with a photon count, not one photon.
    The output has one row per detection, so it can be longer than the input at zero dead time.

    Args:
        pixel (torch.Tensor): Integer pixel index per occupied bin, shape ``(n_occupied,)``,
            sorted pixel-major.
        flat (torch.Tensor): Integer local flat index ``cycle * n_tbins + time_bin`` per occupied
            bin, shape ``(n_occupied,)``, non-decreasing within each pixel.
        counts (torch.Tensor): Photon count per occupied bin, shape ``(n_occupied,)``. Used only
            when ``dead_time_bins == 0``.
        n_pulses (int): Number of laser cycles in the sampled data.
        n_tbins (int): Number of time bins per cycle.
        acquisition (Acquisition): ``"free-running"`` or ``"synchronous"``.
        dead_time_bins (int): Non-paralyzable dead time in time bins; ignored for synchronous
            acquisition.

    Returns:
        Tuple ``(det_pixel, det_flat)`` of int64 tensors, each of shape ``(n_detections,)``,
        sorted pixel-major. ``det_flat`` is ``cycle * n_tbins + time_bin``. With zero dead time,
        ``n_detections == sum(counts)``. With positive dead time, at most one detection is
        returned per occupied bin.

    Raises:
        ValueError: If ``acquisition`` is unknown or ``dead_time_bins`` is not a non-negative
            integer.

    Synchronous acquisition keeps the first arrival of every cycle. Free-running acquisition
    detects every photon at zero dead time, every occupied bin at one bin, and otherwise applies
    dead time with a serial scan for one pixel or a batched successor scan for many.
    """
    free_running = _check_acquisition(acquisition)
    dead_time_bins = _check_dead_time_bins(dead_time_bins)
    if not free_running:
        pair = pixel * n_pulses + flat // n_tbins
        first = torch.ones_like(pair, dtype=torch.bool)
        first[1:] = pair[1:] != pair[:-1]
        return pixel[first], flat[first]
    if dead_time_bins == 0:
        return torch.repeat_interleave(pixel, counts), torch.repeat_interleave(flat, counts)
    if flat.numel() == 0:
        return pixel, flat
    if dead_time_bins == 1:
        return pixel, flat
    if int(pixel.max()) == 0:
        # One pixel is inherently sequential; a list loop is faster than batched rounds here.
        t_armed, kept = -1, []
        for arrival in flat.tolist():
            if arrival >= t_armed:
                kept.append(arrival)
                t_armed = arrival + dead_time_bins
        det_flat = torch.tensor(kept, dtype=torch.int64, device=flat.device)
        return torch.zeros_like(det_flat), det_flat

    # next[i]: first occupied bin of the same pixel at least dead_time_bins after arrival i.
    n_arrivals = flat.numel()
    period_bins = int(flat.max()) + dead_time_bins + 1
    keys = pixel * period_bins + flat
    j = torch.searchsorted(keys, keys + dead_time_bins)
    same_pixel = (j < n_arrivals) & (pixel[j.clamp(max=n_arrivals - 1)] == pixel)
    nxt = torch.where(same_pixel, j, n_arrivals)

    starts = torch.ones(n_arrivals, dtype=torch.bool, device=flat.device)
    starts[1:] = pixel[1:] != pixel[:-1]
    if n_arrivals > 1:
        # Subsample gaps so the density gate stays cheap on dense scenes.
        step = max(1, (n_arrivals - 1) // 4096)
        sel = torch.arange(0, n_arrivals - 1, step, device=flat.device)
        if float((flat[sel + 1] - flat[sel] >= dead_time_bins).float().mean()) >= 0.8:
            # contiguous[i]: detecting arrival i guarantees arrival i + 1 is detected too. One round
            # per dead-time break replaces one round per detection.
            idx = torch.arange(n_arrivals, device=flat.device)
            contiguous = torch.zeros(n_arrivals, dtype=torch.bool, device=flat.device)
            contiguous[:-1] = nxt[:-1] == idx[1:]
            contiguous[:-1] &= pixel[1:] == pixel[:-1]
            break_idx = torch.nonzero(~contiguous).squeeze(-1)
            diff = torch.zeros(n_arrivals + 1, dtype=torch.int32, device=flat.device)
            cur = torch.nonzero(starts).squeeze(-1)
            while cur.numel():
                ends = break_idx[torch.searchsorted(break_idx, cur)]
                diff[cur] += 1
                diff[ends + 1] -= 1
                cur = nxt[ends]
                cur = cur[cur < n_arrivals]
            keep = torch.cumsum(diff, dim=0)[:n_arrivals] > 0
            return pixel[keep], flat[keep]

    keep = torch.zeros(n_arrivals, dtype=torch.bool, device=flat.device)
    cur = torch.nonzero(starts).squeeze(-1)
    while cur.numel():
        keep[cur] = True
        cur = nxt[cur]
        cur = cur[cur < n_arrivals]
    return pixel[keep], flat[keep]


def simulate_detections(
    rates: Tensor,
    n_pulses: int,
    *,
    acquisition: Acquisition = "free-running",
    dead_time: float = 0.0,
    bin_width: float | None = None,
    generator: torch.Generator | None = None,
) -> Tensor:
    r"""Simulate single-pixel photon detection timestamps over ``n_pulses`` laser cycles.

    Synchronous acquisition arms the receiver at every cycle start and records at most one
    photon per cycle, so ``dead_time`` has no effect. Free-running acquisition keeps the
    receiver armed across cycles and applies a non-paralyzable dead time of ``dead_time``
    seconds after every detection.

    Dead-time convention: a detection in bin :math:`g` re-arms the receiver at bin
    :math:`g + d`, with :math:`d` the dead time rounded to whole bins, so consecutive detections
    are at least :math:`d` bins apart (:math:`d - 1` bins are blocked). Dead time carries across
    cycle boundaries, so :math:`d > n_\mathrm{tbins}` is supported. With :math:`d = 0` every
    photon is detected, so a bin holding several photons yields several detections; with
    :math:`d \ge 1` a bin yields at most one detection. Photons are drawn sparsely below one mean
    photon per bin and as a dense per-bin table above it; both are exact.

    Args:
        rates (torch.Tensor): 1-D mean photon arrival rate per time bin per laser cycle of a single pixel.
        n_pulses (int): Number of laser cycles to simulate.
        acquisition (Acquisition, optional): ``"free-running"`` or ``"synchronous"`` single-hit
            operation. Defaults to ``"free-running"``.
        dead_time (float, optional): Non-paralyzable dead time in seconds; ignored for synchronous
            acquisition. Defaults to 0.0.
        bin_width (float, optional): Duration of one time bin in seconds; required for a non-zero
            free-running dead time. Defaults to none.
        generator (torch.Generator, optional): Seeded generator on the rates' device. Defaults to none (fresh entropy).

    Returns:
        Integer ``(n, 2)`` detection timestamps as (cycle, bin) pairs in detection order.

    Raises:
        ValueError: If ``rates`` is not 1-D or contains a non-finite value, ``n_pulses`` is not
            positive, ``acquisition`` is unknown, ``dead_time`` is negative, or ``bin_width`` is
            missing or not positive while ``dead_time`` is non-zero.
    """
    if n_pulses <= 0:
        raise ValueError(f"n_pulses must be > 0, got {n_pulses}")
    rates = _check_rates(rates, torch.float32)
    (n_tbins,) = rates.shape
    free_running = _check_acquisition(acquisition)
    dead_time_bins = dead_time_to_bins(dead_time, bin_width) if free_running else 0

    _, occupied, occ_counts = _sample_arrivals(rates, n_pulses, generator=generator)
    _, det_flat = _detect_arrivals(
        torch.zeros_like(occupied),
        occupied,
        occ_counts,
        n_pulses=n_pulses,
        n_tbins=n_tbins,
        acquisition=acquisition,
        dead_time_bins=dead_time_bins,
    )
    cyc, bns = det_flat // n_tbins, det_flat % n_tbins
    return torch.stack([cyc, bns], dim=1).to(torch.int64)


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
        ValueError: If ``timestamps`` is not ``(n, 2)``, ``n_hist_bins`` is not positive or
            exceeds ``n_time_bins``, or ``n_time_bins`` is not an exact multiple of ``n_hist_bins``.
    """
    if timestamps.ndim != 2 or timestamps.shape[1] != 2:
        raise ValueError(f"timestamps must be (n, 2) (cycle, bin) pairs, got shape {tuple(timestamps.shape)}")
    if n_hist_bins is None:
        n_hist_bins = n_time_bins
    n_hist_bins = _check_hist_bins(n_time_bins, n_hist_bins)
    pixel = timestamps.new_zeros(timestamps.shape[0], dtype=torch.int64)
    return _bin_counts(pixel, timestamps[:, 1], n_time_bins, n_hist_bins, 1)[0]


def _expected_detections_free_running(rates: Tensor, dead_time_bins: int) -> Tensor:
    r"""Solve the steady-state free-running expectation from the one-cycle re-arm chain.

    Args:
        rates (torch.Tensor): 1-D rates of shape ``(n_time_bins,)``, or 2-D rates of shape
            ``(n_pixels, n_time_bins)``.
        dead_time_bins (int): Non-paralyzable dead time in time bins.

    Returns:
        Expected detections per time bin and laser cycle, dtype float32, with the same shape as
        ``rates``. Zero dead time returns ``rates``, one bin gives the Bernoulli expectation,
        and longer dead times solve the stationary distribution.

    Raises:
        ValueError: If ``rates`` is not 1-D or 2-D, contains a non-finite value, or
            ``dead_time_bins`` is not a non-negative integer.
    """
    d = _check_dead_time_bins(dead_time_bins)
    phi = _check_rates(rates, torch.float32, batched=True)
    batched = phi.ndim == 2
    if not batched:
        phi = phi.unsqueeze(0)
    if d == 0:
        detections = phi
    elif d == 1:
        # The receiver is armed every bin, so each bin is an independent Bernoulli detection.
        detections = -torch.expm1(-phi)
    else:
        p = -torch.expm1(-phi)
        n_pixels, n_tbins = p.shape
        eye = torch.eye(d, dtype=p.dtype, device=p.device)

        def step(v: Tensor, p_k: Tensor) -> Tensor:
            # v[..., r]: probability of r bins left until re-arm. Dead states count down; the
            # armed state either detects (-> d - 1 bins left) or stays armed.
            out = torch.zeros_like(v)
            out[..., :-1] = v[..., 1:]
            out[..., d - 1] += v[..., 0] * p_k
            out[..., 0] += v[..., 0] * (1.0 - p_k)
            return out

        # One-cycle transition: row i is the state distribution after a cycle that starts in state i.
        transition = eye.unsqueeze(0).repeat(n_pixels, 1, 1)
        for k in range(n_tbins):
            transition = step(transition, p[:, k].unsqueeze(-1))

        a = torch.cat(
            [
                transition.transpose(-1, -2) - eye,
                torch.ones(1, d, dtype=p.dtype, device=p.device).expand(n_pixels, 1, d),
            ],
            dim=-2,
        )
        b = torch.zeros(n_pixels, d + 1, 1, dtype=p.dtype, device=p.device)
        b[:, -1, 0] = 1.0
        pi = torch.linalg.lstsq(a, b).solution[..., 0]
        pi = pi.clamp(min=0.0)
        pi = pi / pi.sum(-1, keepdim=True)

        detections = torch.empty(n_pixels, n_tbins, dtype=p.dtype, device=p.device)
        for k in range(n_tbins):
            detections[:, k] = pi[:, 0] * p[:, k]
            pi = step(pi, p[:, k])
        detections = torch.where(phi.sum(-1, keepdim=True) > 0, detections, torch.zeros_like(detections))
    return detections if batched else detections.squeeze(0)


def expected_detections(
    rates: Tensor,
    *,
    acquisition: Acquisition = "free-running",
    dead_time: float = 0.0,
    bin_width: float | None = None,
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
    probability is the steady-state expectation of the resulting re-arm chain, the binned form
    of the asynchronous dead-time Markov chain in [3]_. This is the exact steady-state
    expectation of :func:`simulate_detections` and ignores its initial (armed) start-up
    transient.

    Args:
        rates (torch.Tensor): Mean photon arrival rate per time bin per laser cycle, either a
            single pixel ``(n_time_bins,)`` or a batch ``(n_pixels, n_time_bins)``.
        acquisition (Acquisition, optional): ``"free-running"`` or ``"synchronous"`` single-hit
            operation. Defaults to ``"free-running"``.
        dead_time (float, optional): Non-paralyzable dead time in seconds; ignored for synchronous
            acquisition. Defaults to 0.0.
        bin_width (float, optional): Duration of one time bin in seconds; required for a non-zero
            free-running dead time. Defaults to none.

    Returns:
        Expected detections per bin per laser cycle, float32, with the shape of ``rates``. For
        synchronous acquisition the values sum to :math:`1 - e^{-\sum_k \varphi_k}` per pixel.

    Raises:
        ValueError: If ``rates`` is not 1-D/2-D or contains a non-finite value, ``acquisition``
            is unknown, ``dead_time`` is negative, or ``bin_width`` is missing or not positive
            while ``dead_time`` is non-zero.

    References:
        .. [1] `P. B. Coates, "The correction for photon 'pile-up' in the measurement of
                radiative lifetimes," Journal of Physics E: Scientific Instruments, 1(8),
                878-879, 1968. <https://doi.org/10.1088/0022-3735/1/8/437>`_
        .. [2] `J. W. Müller, "Dead-time problems," Nuclear Instruments and Methods, 112(1-2),
                47-57, 1973. <https://doi.org/10.1016/0029-554X(73)90773-8>`_
        .. [3] `J. Rapp, Y. Ma, R. M. A. Dawson, and V. K. Goyal, "Dead time compensation for
                high-flux ranging," IEEE Transactions on Signal Processing, 67(13), 3471-3486,
                2019. <https://doi.org/10.1109/TSP.2019.2914891>`_
    """
    if _check_acquisition(acquisition):
        return _expected_detections_free_running(rates, dead_time_to_bins(dead_time, bin_width))
    phi = _check_rates(rates, torch.float32, batched=True)
    # Flux accumulated strictly before each bin; exp/expm1 keep precision at low flux.
    before = torch.cumsum(phi, dim=-1) - phi
    return torch.exp(-before) * -torch.expm1(-phi)


def simulate_histogram(
    rates: Tensor,
    *,
    n_pulses: int,
    n_hist_bins: int | None = None,
    acquisition: Acquisition = "free-running",
    dead_time: float = 0.0,
    bin_width: float | None = None,
    generator: torch.Generator | None = None,
) -> Tensor:
    """Simulate Monte-Carlo histograms for one pixel or a ``(n_pixels, n_tbins)`` batch.

    Args:
        rates (torch.Tensor): Mean photon arrival rate per bin per cycle; 1-D for one pixel or
            2-D for a batch.
        n_pulses (int): Laser cycles to simulate.
        n_hist_bins (int, optional): Histogram bins; must divide the transient width.
        acquisition (Acquisition, optional): Single-hit mode.
        dead_time (float, optional): Non-paralyzable dead time in seconds; ignored for synchronous.
        bin_width (float, optional): Duration of one time bin in seconds; required for a non-zero
            free-running dead time.
        generator (torch.Generator, optional): Seeded generator on the rates' device.

    Returns:
        Realized counts with shape ``(n_hist_bins,)`` for 1-D input, or
        ``(n_pixels, n_hist_bins)`` for 2-D input.

    Raises:
        ValueError: If rates are not 1-D/2-D or finite, ``n_pulses`` is not positive,
            ``acquisition`` is unknown, ``dead_time`` is negative, ``bin_width`` is missing or
            not positive while ``dead_time`` is non-zero, or ``n_hist_bins`` is invalid.
    """
    single = rates.ndim == 1
    if rates.ndim not in (1, 2):
        raise ValueError(f"rates must be 1-D or 2-D, got shape {tuple(rates.shape)}")
    if n_pulses <= 0:
        raise ValueError(f"n_pulses must be > 0, got {n_pulses}")
    phi = _check_rates(rates.unsqueeze(0) if single else rates, torch.float64, batched=True)
    n_pixels, n_tbins = phi.shape
    n_hist_bins = n_tbins if n_hist_bins is None else n_hist_bins
    n_hist_bins = _check_hist_bins(n_tbins, n_hist_bins)
    free_running = _check_acquisition(acquisition)
    dead_time_bins = dead_time_to_bins(dead_time, bin_width) if free_running else 0
    pixel, flat, counts = _sample_arrivals(phi, n_pulses, generator=generator)
    det_pixel, det_flat = _detect_arrivals(
        pixel,
        flat,
        counts,
        n_pulses=n_pulses,
        n_tbins=n_tbins,
        acquisition=acquisition,
        dead_time_bins=dead_time_bins,
    )
    out = _bin_counts(det_pixel, det_flat % n_tbins, n_tbins, n_hist_bins, n_pixels)
    return out[0] if single else out
