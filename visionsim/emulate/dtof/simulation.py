"""Scene-level emulation of direct time-of-flight (dToF) measurements."""

from __future__ import annotations

import math
from typing import Literal

import numpy as np
import numpy.typing as npt
import scipy.constants
import torch
from torch import Tensor

from visionsim.emulate.dtof.geometry import ToFGeometry
from visionsim.emulate.dtof.histogrammers import (
    Acquisition,
    _check_acquisition,
    _check_hist_bins,
    dead_time_to_bins,
    expected_detections,
    simulate_histogram,
)

Readout = Literal["monte-carlo", "expected"]
_DEFAULT_CHUNK_SIZE = 4096


def make_irf(pulse_width_bins: float = 1.0) -> Tensor:
    r"""Build a normalized Gaussian laser pulse (impulse response function) kernel.

    The kernel is

    .. math::

        w(x) \propto \exp\left(-\frac{x^2}{2\sigma^2}\right), \qquad
        \sigma = \frac{w_\mathrm{FWHM}}{2\sqrt{2\ln 2}},

    sampled at bin centers and normalized. It is accurate for pulses of at least about one bin;
    narrower pulses collapse towards a single tap.

    Args:
        pulse_width_bins (float, optional): Pulse full width at half maximum, in time bins.
            Defaults to 1.0.

    Returns:
        Normalized kernel of odd length, symmetric about its center bin.

    Raises:
        ValueError: If ``pulse_width_bins`` is not positive.
    """
    if pulse_width_bins <= 0:
        raise ValueError(f"pulse_width_bins must be positive, got {pulse_width_bins!r}")

    sigma = pulse_width_bins / (2 * math.sqrt(2 * math.log(2)))
    half = max(math.ceil(3 * sigma), 1)
    x = torch.arange(-half, half + 1, dtype=torch.float32)
    irf = torch.exp(-0.5 * (x / sigma) ** 2)
    return irf / irf.sum()


def apply_irf(transients: Tensor, irf: Tensor) -> Tensor:
    r"""Circularly convolve transients with an impulse-response kernel.

    The transient is periodic over the unambiguous range, so the kernel wraps around the last
    axis: pulse energy leaving one end re-enters at the other. This keeps
    :math:`\sum_k y_k = \sum_k x_k`; zero padding would drop that energy. ``irf`` is normally
    the output of :func:`make_irf`.

    Args:
        transients (torch.Tensor): Photon rates of shape ``(..., n_time_bins)``.
        irf (torch.Tensor): Odd-length 1-D impulse response kernel; moved to ``transients``' device and dtype.

    Returns:
        Shaped transients, same shape as ``transients``.

    Raises:
        ValueError: If ``irf`` is not a non-empty, odd-length 1-D tensor.
    """
    if irf.ndim != 1 or irf.numel() == 0 or irf.numel() % 2 == 0:
        raise ValueError(f"irf must be an odd-length 1-D kernel, got shape {tuple(irf.shape)}")
    kernel = irf.to(device=transients.device, dtype=transients.dtype)
    n_bins = transients.shape[-1]
    half = kernel.numel() // 2
    # F.conv1d has no circular padding mode, and nn.Conv1d's rejects kernels that wrap more than
    # once. Pad explicitly: concatenate the ends for one wrap, or gather modulo n_bins for longer
    # kernels.
    if half == 0:
        padded = transients
    elif half <= n_bins:
        padded = torch.cat([transients[..., -half:], transients, transients[..., :half]], dim=-1)
    else:
        padded = transients[..., torch.arange(-half, n_bins + half, device=transients.device) % n_bins]
    # A valid convolution with the flipped kernel is the circular convolution defined above.
    shaped = torch.nn.functional.conv1d(padded.reshape(-1, 1, padded.shape[-1]), kernel.flip(0).view(1, 1, -1))
    return shaped.reshape(*transients.shape[:-1], n_bins)


def calculate_transients(
    depths: Tensor | npt.NDArray | float,
    albedos: Tensor | npt.NDArray | float,
    *,
    ambient: Tensor | npt.NDArray | float | None = None,
    geometry: ToFGeometry,
    signal_photons: float = 1.0,
    ambient_photons: float = 4.0,
    reference_depth: float | None = 1.0,
    pulse_width_s: float = 0.0,
) -> Tensor:
    r"""Mean signal and ambient photon arrivals per time bin, before detection.

    Returns the noiseless, periodic transient consumed by :func:`emulate_dtof`: one value per time
    bin over the unambiguous range, after pulse shaping and cropping to the (possibly gated) range.
    It contains no sensor effects: no single-hit/synchronous selection, no dead time, no histogram
    rebinning and no Poisson noise. The readout in :func:`emulate_dtof` applies those.

    Signal is ``signal_photons`` at ``reference_depth`` and unit albedo, scaled by albedo and the
    inverse square of the true depth:

    .. math::

        r = \Phi_\mathrm{sig}\,\alpha\left(\frac{d_\mathrm{ref}}{d}\right)^2 .

    Ambient is ``ambient_photons`` per cycle, weighted per pixel by ``ambient`` and spread uniformly
    over the period. Returns alias modulo the unambiguous range :math:`cT/2`; non-positive or
    non-finite depths contribute ambient only.

    Args:
        depths (torch.Tensor | npt.NDArray | float): Depths in metres. A scalar is one pixel;
            otherwise any shape ``(*spatial,)``.
        albedos (torch.Tensor | npt.NDArray | float): Per-pixel reflectance, finite and
            non-negative, matching ``depths``.
        ambient (torch.Tensor | npt.NDArray | float, optional): Per-pixel ambient weights or one
            positive scalar. Defaults to none (uniform).
        geometry (ToFGeometry): Resolved time-of-flight grid.
        signal_photons (float, optional): Signal photons per cycle at unit albedo and
            ``reference_depth``. Defaults to 1.0.
        ambient_photons (float, optional): Scene-average ambient photons per cycle. Defaults to 4.0.
        reference_depth (float, optional): Reference depth for the signal falloff; None disables it.
            Defaults to 1.0.
        pulse_width_s (float, optional): Laser pulse FWHM in seconds; zero skips pulse shaping.
            Defaults to 0.0.

    Returns:
        Mean photon rate per bin, ``(n_time_bins,)`` for scalar input or
        ``(n_pixels, n_time_bins)`` otherwise; rows follow flattened ``depths``.

    Raises:
        ValueError: If the scene arrays, pulse width, resulting photon rates, or geometry are
            invalid.
    """

    depths = torch.as_tensor(depths, dtype=torch.float32)
    albedos = torch.as_tensor(albedos, dtype=torch.float32)
    single = depths.ndim == 0
    if single:
        depths = depths.reshape(1)
        albedos = albedos.reshape(1)
    if albedos.shape != depths.shape:
        raise ValueError(
            f"albedos and depths must have the same shape, got {tuple(albedos.shape)} and {tuple(depths.shape)}"
        )
    if not torch.isfinite(albedos).all() or (albedos < 0).any():
        raise ValueError("albedos must be finite and non-negative")
    if (
        not math.isfinite(signal_photons)
        or not math.isfinite(ambient_photons)
        or signal_photons < 0
        or ambient_photons < 0
    ):
        raise ValueError(
            f"signal_photons and ambient_photons must be finite and non-negative, "
            f"got {signal_photons!r} and {ambient_photons!r}"
        )
    if reference_depth is not None and (not math.isfinite(reference_depth) or reference_depth <= 0):
        raise ValueError(f"reference_depth must be finite and > 0, or None, got {reference_depth!r}")
    if not math.isfinite(pulse_width_s) or pulse_width_s < 0:
        raise ValueError(f"pulse_width_s must be finite and non-negative, got {pulse_width_s!r}")

    if ambient is None:
        weights = torch.ones_like(depths)
    else:
        ambient_map: Tensor = torch.as_tensor(ambient, dtype=torch.float32)
        if ambient_map.ndim == 0:
            # A scalar weights every pixel equally; mean-normalization cancels its value.
            ambient_map = ambient_map.expand(depths.shape)
        if ambient_map.shape != depths.shape:
            raise ValueError(
                f"ambient and depths must have the same shape, got {tuple(ambient_map.shape)} and {tuple(depths.shape)}"
            )
        if not torch.isfinite(ambient_map).all() or (ambient_map < 0).any():
            raise ValueError("ambient must be finite and non-negative")
        if float(ambient_map.mean()) <= 0:
            raise ValueError("ambient must have a positive mean")
        weights = ambient_map / ambient_map.mean()

    depths = depths.reshape(-1)
    albedos = albedos.reshape(-1)
    weights = weights.reshape(-1)

    bin_width = geometry.bin_width
    alias_span = geometry.n_period_bins * bin_width

    # One bin lasts 2 * bin_width / c; narrower pulses are not resolved by the sampled kernel.
    pulse_width_bins = pulse_width_s * scipy.constants.c / (2 * bin_width)
    if 0 < pulse_width_bins < 1 - 1e-9:
        raise ValueError(
            f"pulse_width_s must be 0 (no shaping) or at least one time bin "
            f"({2 * bin_width / scipy.constants.c!r} s for this geometry), got {pulse_width_s!r}"
        )

    valid = torch.isfinite(depths) & (depths > 0)

    # Returns alias modulo the unambiguous range; the crop below keeps only the range.
    phase_idx = (torch.remainder(depths - geometry.min_depth, alias_span) / bin_width).floor().to(torch.int64)
    phase_idx = phase_idx.clamp(max=geometry.n_period_bins - 1)

    transients = torch.zeros(depths.shape[0], geometry.n_period_bins, dtype=torch.float32, device=depths.device)
    rows = torch.nonzero(valid).squeeze(-1)
    signal = signal_photons * albedos[valid]
    if reference_depth is not None:
        # True depth, not the wrapped one: an aliased return is still as faint as its real distance.
        signal = signal * (reference_depth / depths[valid].clamp(min=bin_width)) ** 2
    transients[rows, phase_idx[valid]] = signal

    transients += (ambient_photons * weights / geometry.n_period_bins).unsqueeze(1)
    if pulse_width_bins > 0:
        transients = apply_irf(transients, make_irf(pulse_width_bins))
    transients = transients[:, : geometry.n_time_bins]
    if not torch.isfinite(transients).all():
        raise ValueError("photon rates must be finite")
    return transients[0] if single else transients


def emulate_dtof(
    depths: Tensor | npt.NDArray | float,
    albedos: Tensor | npt.NDArray | float,
    *,
    ambient: Tensor | npt.NDArray | float | None = None,
    geometry: ToFGeometry,
    signal_photons: float = 1.0,
    ambient_photons: float = 4.0,
    reference_depth: float | None = 1.0,
    n_pulses: int = 1000,
    n_hist_bins: int | None = None,
    dead_time: float = 0.0,
    acquisition: Acquisition = "free-running",
    readout: Readout = "monte-carlo",
    pulse_width_s: float = 0.0,
    chunk_size: int | None = _DEFAULT_CHUNK_SIZE,
    generator: torch.Generator | None = None,
) -> npt.NDArray[np.floating]:
    r"""Emulate one frame of equi-width histogram (EWH) photon counts.

    Builds the noiseless per-bin transient with :func:`calculate_transients`, then applies the
    sensor readout: single-hit selection, non-paralyzable dead time, optional rebinning, and either
    Monte-Carlo photon sampling or the analytical expectation. The result is a histogram of detected
    photons, not a transient.

    Synchronous acquisition records at most one photon per cycle and ignores ``dead_time``; a
    gated range narrower than the unambiguous range drops returns outside it.

    Args:
        depths (torch.Tensor | npt.NDArray | float): Depths in metres. A scalar is one pixel;
            otherwise any shape ``(*spatial,)``.
        albedos (torch.Tensor | npt.NDArray | float): Per-pixel reflectance, finite and
            non-negative, matching ``depths``.
        ambient (torch.Tensor | npt.NDArray | float, optional): Per-pixel ambient weights or one
            positive scalar. Defaults to none (uniform).
        geometry (ToFGeometry): Resolved time-of-flight grid.
        signal_photons (float, optional): Signal photons per cycle at unit albedo and
            ``reference_depth``. Defaults to 1.0.
        ambient_photons (float, optional): Scene-average ambient photons per cycle. Defaults to 4.0.
        reference_depth (float, optional): Reference depth for the signal falloff; None disables it.
            Defaults to 1.0.
        n_pulses (int, optional): Laser cycles per frame. Defaults to 1000.
        n_hist_bins (int, optional): EWH bins; must divide ``n_time_bins``. Defaults to all bins.
        dead_time (float, optional): Non-paralyzable dead time in seconds (``10e-9`` is 10 ns),
            rounded to whole time bins with a warning if that changes it. Ignored for synchronous
            acquisition. Defaults to 0.0.
        acquisition (Acquisition, optional): ``"free-running"`` or ``"synchronous"`` single-hit
            operation. Defaults to ``"free-running"``.
        readout (Readout, optional): ``"monte-carlo"`` for one noisy frame, or ``"expected"`` for the
            stationary analytical expectation. Defaults to ``"monte-carlo"``.
        pulse_width_s (float, optional): Laser pulse FWHM in seconds; zero skips shaping.
            Defaults to 0.0.
        chunk_size (int, optional): Pixels per readout chunk. Defaults to a conservative 4096
            to bound readout memory; pass None for the whole frame or a larger value for
            throughput. Expected results are chunk-invariant and Monte-Carlo results are
            distributionally identical.
        generator (torch.Generator, optional): Seeded generator on the inputs' device for Monte-Carlo.
            Defaults to none (fresh entropy).

    Returns:
        Histogram counts ``(*spatial, n_hist_bins)``: realized counts for ``"monte-carlo"``,
        steady-state expected counts for ``"expected"``. Scalar input returns ``(n_hist_bins,)``.

    Raises:
        ValueError: If ``readout``, ``acquisition``, bin counts, ``chunk_size``, scene inputs,
            or geometry are invalid.
    """

    if readout not in ("monte-carlo", "expected"):
        raise ValueError(f"readout must be one of 'monte-carlo' or 'expected', got {readout!r}")
    if int(n_pulses) != n_pulses or n_pulses <= 0:
        raise ValueError(f"n_pulses must be a positive integer, got {n_pulses!r}")
    n_pulses = int(n_pulses)
    if not math.isfinite(dead_time) or dead_time < 0:
        raise ValueError(f"dead_time must be a non-negative time in seconds, got {dead_time!r}")
    if chunk_size is not None and (int(chunk_size) != chunk_size or chunk_size <= 0):
        raise ValueError(f"chunk_size must be a positive integer or None, got {chunk_size!r}")
    if chunk_size is not None:
        chunk_size = int(chunk_size)
    n_time_bins = geometry.n_time_bins
    n_hist_bins = n_time_bins if n_hist_bins is None else n_hist_bins
    if int(n_hist_bins) != n_hist_bins or not 1 <= n_hist_bins <= n_time_bins:
        raise ValueError(f"n_hist_bins must be an integer in [1, {n_time_bins}], got {n_hist_bins!r}")
    n_hist_bins = _check_hist_bins(n_time_bins, int(n_hist_bins))
    # Round once per scene so per-pixel readout calls do not each warn about it.
    if _check_acquisition(acquisition):
        dead_time = dead_time_to_bins(dead_time, geometry.bin_width_s) * geometry.bin_width_s
    else:
        dead_time = 0.0

    scalar = torch.as_tensor(depths).ndim == 0
    shape = () if scalar else (tuple(depths.shape) if isinstance(depths, Tensor) else np.shape(depths))
    transients = calculate_transients(
        depths,
        albedos,
        ambient=ambient,
        geometry=geometry,
        signal_photons=signal_photons,
        ambient_photons=ambient_photons,
        reference_depth=reference_depth,
        pulse_width_s=pulse_width_s,
    )
    if transients.ndim == 1:
        transients = transients.unsqueeze(0)

    chunk = transients.shape[0] if chunk_size is None else min(chunk_size, transients.shape[0])
    ewh = transients.new_empty((transients.shape[0], n_hist_bins), dtype=torch.float32)
    for start in range(0, transients.shape[0], chunk):
        block = transients[start : start + chunk]
        if readout == "monte-carlo":
            ewh[start : start + chunk] = simulate_histogram(
                block,
                n_pulses=n_pulses,
                n_hist_bins=n_hist_bins,
                acquisition=acquisition,
                dead_time=dead_time,
                bin_width=geometry.bin_width_s,
                generator=generator,
            )
        else:
            distorted = expected_detections(
                block, acquisition=acquisition, dead_time=dead_time, bin_width=geometry.bin_width_s
            )
            ewh[start : start + chunk] = (
                (n_pulses * distorted).reshape(-1, n_hist_bins, n_time_bins // n_hist_bins).sum(dim=-1)
            )

    return ewh.reshape(*shape, n_hist_bins).cpu().numpy()
