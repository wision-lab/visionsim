"""Scene-level emulation of direct time-of-flight (dToF) measurements."""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
import numpy.typing as npt
import scipy.constants
import torch
from torch import Tensor

from visionsim.emulate.dtof.histogrammers import (
    Acquisition,
    _check_dead_time_bins,
    expected_detections,
    simulate_histogram,
)

Readout = Literal["monte-carlo", "expected"]

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ToFGeometry:
    """Resolved ToF grid: the histogram depth range and the full unambiguous-range bin count.

    Build it with :meth:`from_depth_range`, :meth:`from_period` or :meth:`from_bins`.
    """

    n_time_bins: int
    """Number of time bins in the histogram depth range."""
    bin_width: float
    """Bin width in metres."""
    min_depth: float
    """Depth of the first bin, in metres."""
    max_depth: float
    """Depth past the last bin, in metres."""
    period_s: float
    """Laser period in seconds."""
    n_period_bins: int
    """Number of bins spanning the unambiguous range."""

    @staticmethod
    def _resolve(
        *,
        n_time_bins: int | None = None,
        bin_width: float | None = None,
        min_depth: float = 0.0,
        max_depth: float | None = None,
        period_s: float | None = None,
    ) -> ToFGeometry:
        r"""Resolve the transient grid from any sufficient combination of geometry inputs.

        The span is set by :math:`d_\mathrm{max} - d_\mathrm{min}`, by one full laser round
        trip (:math:`cT/2` for period :math:`T`), or by :math:`n_\mathrm{tbins}\,\Delta` for
        bin width :math:`\Delta`. It may be narrower than the unambiguous range (a gated
        acquisition) but never wider, and every given source must agree. Any sufficient subset
        resolves the rest. Redundant but consistent inputs log a warning; contradictory inputs
        raise. The bin grid tiles the unambiguous range exactly, so :math:`cT/2` is always an
        integer number of bins.

        Args:
            n_time_bins (int, optional): Number of transient bins over the span. Defaults to
                none (derived from ``span / bin_width``, which must divide evenly).
            bin_width (float, optional): Bin width in metres. Defaults to none
                (``span / n_time_bins``).
            min_depth (float, optional): Depth of the first bin. Defaults to 0.0.
            max_depth (float, optional): Depth past the last bin, in metres; may stop short of
                the unambiguous range for a gated range. Defaults to none (:math:`d_\mathrm{min}
                + cT/2` when only ``period_s`` is given).
            period_s (float, optional): Laser period in seconds, spanning :math:`cT/2` of range.
                Defaults to none (:math:`2s/c` for span :math:`s`, i.e. an ungated range).

        Returns:
            The resolved geometry; ``n_period_bins`` is the number of bins spanning the
            unambiguous range.

        Raises:
            ValueError: If no span or bin count can be derived, the span exceeds the
                unambiguous range, the unambiguous range is not an integer number of bins, or
                given sources contradict.
        """
        tol = 1e-6
        if n_time_bins is not None and (int(n_time_bins) != n_time_bins or n_time_bins <= 0):
            raise ValueError(f"n_time_bins must be a positive integer, got {n_time_bins!r}")
        if bin_width is not None and bin_width <= 0:
            raise ValueError(f"bin_width must be > 0, got {bin_width!r}")
        if min_depth < 0:
            raise ValueError(f"min_depth must be >= 0, got {min_depth!r}")
        if period_s is not None and period_s <= 0:
            raise ValueError(f"period_s must be > 0, got {period_s!r}")
        if max_depth is not None and max_depth <= min_depth:
            raise ValueError(f"max_depth must be greater than min_depth ({min_depth!r}), got {max_depth!r}")

        span: float
        span_from_bins = False
        if max_depth is not None:
            span = max_depth - min_depth
            if period_s is not None:
                alias_span = scipy.constants.c * period_s / 2
                if span > alias_span * (1 + tol):
                    raise ValueError(
                        f"histogram span {span!r} m exceeds the unambiguous range {alias_span!r} m implied by period"
                    )
                if abs(span - alias_span) <= tol * alias_span:
                    # Over-constrained but consistent: the explicit range wins.
                    logger.warning("both max_depth and period given and consistent; using max_depth=%r", max_depth)
        elif period_s is not None:
            span = scipy.constants.c * period_s / 2
            max_depth = min_depth + span
        else:
            if n_time_bins is None or bin_width is None:
                raise ValueError(
                    "ToF geometry is under-specified: provide max_depth or period, or both n_time_bins and bin_width"
                )
            span = n_time_bins * bin_width
            max_depth = min_depth + span
            span_from_bins = True

        if n_time_bins is None:
            if bin_width is None:
                raise ValueError("ToF geometry is under-specified: provide n_time_bins or bin_width")
            n_exact = span / bin_width
            n_time_bins = round(n_exact)
            if abs(n_exact - n_time_bins) > tol * max(n_exact, 1.0):
                raise ValueError(
                    f"bin_width {bin_width!r} m does not divide the span {span!r} m into an integer bin count"
                )
        elif bin_width is None:
            bin_width = span / n_time_bins
        elif not span_from_bins and abs(n_time_bins * bin_width - span) > tol * max(span, n_time_bins * bin_width):
            raise ValueError(
                f"n_time_bins * bin_width is {n_time_bins * bin_width!r} m but the span is {span!r} m; "
                "give only one of them"
            )
        elif not span_from_bins:
            logger.warning("both n_time_bins and bin_width given and consistent; using the span %r m", span)

        if period_s is None:
            period_s = 2 * span / scipy.constants.c
        n_period_bins = scipy.constants.c * period_s / 2 / bin_width
        if abs(n_period_bins - round(n_period_bins)) > tol * max(n_period_bins, 1.0):
            raise ValueError(
                f"the unambiguous range spans {n_period_bins!r} bins of {bin_width!r} m; it must be an integer"
            )
        return ToFGeometry(n_time_bins, bin_width, min_depth, max_depth, period_s, round(n_period_bins))

    @classmethod
    def from_depth_range(
        cls,
        *,
        max_depth: float,
        min_depth: float = 0.0,
        n_time_bins: int | None = None,
        bin_width: float | None = None,
        period_s: float | None = None,
    ) -> ToFGeometry:
        """Resolve the depth range ending at ``max_depth``; give ``period_s`` for a gated range."""
        return cls._resolve(
            n_time_bins=n_time_bins,
            bin_width=bin_width,
            min_depth=min_depth,
            max_depth=max_depth,
            period_s=period_s,
        )

    @classmethod
    def from_period(
        cls,
        *,
        period_s: float,
        min_depth: float = 0.0,
        n_time_bins: int | None = None,
        bin_width: float | None = None,
    ) -> ToFGeometry:
        """Resolve an ungated range covering the full unambiguous range."""
        return cls._resolve(
            n_time_bins=n_time_bins,
            bin_width=bin_width,
            min_depth=min_depth,
            max_depth=None,
            period_s=period_s,
        )

    @classmethod
    def from_bins(
        cls,
        *,
        n_time_bins: int,
        bin_width: float,
        min_depth: float = 0.0,
    ) -> ToFGeometry:
        """Resolve a range from its bin count and width; the laser period is derived."""
        return cls._resolve(
            n_time_bins=n_time_bins,
            bin_width=bin_width,
            min_depth=min_depth,
            max_depth=None,
            period_s=None,
        )


def make_irf(pulse_width_bins: float = 1.0) -> Tensor:
    r"""Build a normalized Gaussian laser pulse (instrument response function) kernel.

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

    # the FWHM-to-sigma conversion of a Gaussian.
    sigma = pulse_width_bins / (2 * math.sqrt(2 * math.log(2)))
    half = max(math.ceil(3 * sigma), 1)
    x = torch.arange(-half, half + 1, dtype=torch.float32)
    irf = torch.exp(-0.5 * (x / sigma) ** 2)
    return irf / irf.sum()


def apply_irf(transients: Tensor, pulse_width_bins: float) -> Tensor:
    r"""Convolve transients with a Gaussian laser pulse along the last (time) axis.

    The transient spans one full unambiguous range (:math:`cT/2`), over which returns alias by
    whole cycles, so the convolution is circular:

    .. math::

        y_k = \sum_j w_j\, x_{(k - j + h) \bmod n},

    with :math:`h` the half-width of the kernel and :math:`n` the number of bins. Pulse energy
    spilling past one end of the period re-enters at the other, so :math:`\sum_k y_k = \sum_k x_k`;
    zero padding instead drops that energy at the edges. Callers modelling a gated histogram
    range crop the shaped period afterwards, so pulses straddling the gate edges keep their
    tails.

    Args:
        transients (torch.Tensor): Photon rates of shape ``(..., n_time_bins)``.
        pulse_width_bins (float): Pulse full width at half maximum, in time bins. Zero skips
            pulse shaping.

    Returns:
        Shaped transients, same shape as ``transients``.

    Raises:
        ValueError: If ``pulse_width_bins`` is negative (raised by :func:`make_irf`).
    """
    if pulse_width_bins == 0:
        return transients
    irf = make_irf(pulse_width_bins).to(transients.dtype)
    half = irf.numel() // 2
    # Sum of shifted copies handles kernels longer than the range, unlike circular padding.
    return sum(w * torch.roll(transients, shifts=k - half, dims=-1) for k, w in enumerate(irf))


def calculate_transients(
    depths: Tensor | npt.NDArray,
    albedos: Tensor | npt.NDArray,
    ambient: Tensor | npt.NDArray | float | None = None,
    *,
    geometry: ToFGeometry,
    signal_photons: float = 1.0,
    ambient_photons: float = 4.0,
    reference_depth: float | None = 1.0,
    pulse_width_s: float = 0.0,
) -> Tensor:
    r"""Compute per-pixel photon arrival rates from a depth map and reflectance.

    Signal and ambient flux are defined at scene level through a calibration setup
    assumption: ``signal_photons`` is the mean signal photons returned per laser cycle by
    a unit-albedo surface, and ``ambient_photons`` is the scene-average ambient photons per
    cycle, spatially weighted by ``ambient`` (e.g. the mean of a linear RGB render's
    channels) when provided, else uniform. Laser power conversion and ambient light
    source physics are intentionally left out.

    The signal rate per bin falls off with the inverse square of the true surface depth,

    .. math::

        r = \Phi_\mathrm{sig}\,\alpha \left(\frac{d_\mathrm{ref}}{d}\right)^2,

    where :math:`\Phi_\mathrm{sig}` is ``signal_photons``, :math:`\alpha` the albedo,
    :math:`d` the true depth and :math:`d_\mathrm{ref}` the reference depth, so
    ``signal_photons`` is the return of a unit-albedo surface at ``reference_depth``. The falloff
    uses the depth before range wrapping and is floored at one bin width to stay finite near
    zero. Ambient does not fall off.

    The signal impulse is then shaped by a Gaussian laser pulse of the given FWHM (see
    :func:`make_irf`) over one full unambiguous range, which conserves flux, and the result is
    cropped to the histogram range. Ambient is spread uniformly over the period, so a gated
    range records only its share of the scene ambient.

    Non-finite or non-positive depths model no surface and contribute ambient only. Returns
    alias modulo the unambiguous range :math:`cT/2`; those falling outside the (possibly gated)
    range are not recorded. The transient is built over the whole period_s and cropped, so cost
    scales with the unambiguous range rather than only the depth-range width.

    Args:
        depths (torch.Tensor | npt.NDArray): Depths in metres, arbitrary shape ``(*spatial,)``.
        albedos (torch.Tensor | npt.NDArray): Per-pixel reflectance (or gain), finite and
            non-negative, same shape as ``depths``.
        ambient (torch.Tensor | npt.NDArray | float, optional): Per-pixel ambient weights,
            finite and non-negative with a positive mean, same shape as ``depths``, or a single
            positive scalar for the whole scene. Defaults to none (uniform ambient).
        geometry (ToFGeometry): Resolved time-of-flight grid; build it with
            :meth:`ToFGeometry.from_depth_range`, :meth:`ToFGeometry.from_period` or
            :meth:`ToFGeometry.from_bins`.
        signal_photons (float, optional): Scene-level signal photons per cycle at unit albedo.
            Defaults to 1.0.
        ambient_photons (float, optional): Scene-average ambient photons per cycle.
            Defaults to 4.0.
        reference_depth (float, optional): Depth in metres at which ``signal_photons`` is defined;
            signal scales as :math:`(d_\mathrm{ref}/d)^2`. None disables the falloff.
            Defaults to 1.0.
        pulse_width_s (float, optional): Laser pulse full width at half maximum, in seconds
            (``1e-9`` is 1 ns); zero skips pulse shaping, otherwise it must span at least one
            time bin (:math:`2\Delta/c`). Defaults to 0.0.

    Returns:
        Per-pixel mean photon rate per bin of shape ``(n_pixels, n_time_bins)``, one row per flattened pixel.

    Raises:
        ValueError: If ``depths`` is not at least 1-D, ``albedos`` or ``ambient`` does not
            match its shape, ``albedos`` or ``ambient`` contains a negative or non-finite value,
            ``ambient`` has non-positive mean, ``pulse_width_s`` is negative or shorter than one
            time bin, the photon rates are non-finite, or the geometry is under-specified or
            contradictory.
    """
    depths = torch.as_tensor(depths, dtype=torch.float32)
    albedos = torch.as_tensor(albedos, dtype=torch.float32)
    if depths.ndim < 1:
        raise ValueError(f"depths must be at least 1-D, got shape {tuple(depths.shape)}")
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

    # Flatten to one row per pixel so valid rows and bins index 1-D against each other.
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

    transients = torch.zeros(depths.shape[0], geometry.n_period_bins, dtype=torch.float32)
    rows = torch.nonzero(valid).squeeze(-1)
    signal = signal_photons * albedos[valid]
    if reference_depth is not None:
        # True depth, not the wrapped one: an aliased return is still as faint as its real distance.
        signal = signal * (reference_depth / depths[valid].clamp(min=bin_width)) ** 2
    transients[rows, phase_idx[valid]] = signal

    # Ambient: ambient_photons per cycle spread flat across the period.
    transients += (ambient_photons * weights / geometry.n_period_bins).unsqueeze(1)
    transients = apply_irf(transients, pulse_width_bins)[:, : geometry.n_time_bins]
    if not torch.isfinite(transients).all():
        raise ValueError("photon rates must be finite")
    return transients


def emulate_dtof(
    depths: Tensor | npt.NDArray,
    albedos: Tensor | npt.NDArray,
    ambient: Tensor | npt.NDArray | float | None = None,
    *,
    geometry: ToFGeometry,
    signal_photons: float = 1.0,
    ambient_photons: float = 4.0,
    reference_depth: float | None = 1.0,
    n_pulses: int = 1000,
    n_hist_bins: int | None = None,
    dead_time_bins: int = 10,
    acquisition: Acquisition = "free-running",
    readout: Readout = "monte-carlo",
    pulse_width_s: float = 0.0,
    generator: torch.Generator | None = None,
) -> npt.NDArray[np.floating]:
    r"""Emulate dToF equi-width histogram (EWH) measurements for one frame.

    Signal and ambient flux follow the scene-level calibration of
    :func:`calculate_transients`; passing an ambient map (e.g. the mean of a linear
    RGB render's channels) weights the ambient flux per pixel, while the albedo map
    scales the signal return.

    Two readouts are supported: ``"monte-carlo"`` simulates every laser cycle with Poisson
    photon arrivals and non-paralyzable dead time, while ``"expected"`` applies the analytical
    single-pixel expectation of the chosen acquisition mode. Synchronous acquisition
    (``acquisition="synchronous"``) records at most one photon per cycle and ignores
    ``dead_time_bins``. A range narrower than the unambiguous range models a gated
    acquisition: returns outside it are not recorded.

    Args:
        depths (torch.Tensor | npt.NDArray): Depths in metres, arbitrary shape ``(*spatial,)``.
        albedos (torch.Tensor | npt.NDArray): Per-pixel reflectance (or gain), finite and
            non-negative, same shape as ``depths``.
        ambient (torch.Tensor | npt.NDArray | float, optional): Per-pixel ambient weights,
            finite and non-negative with a positive mean, same shape as ``depths``, or a single
            positive scalar for the whole scene. Defaults to none (uniform ambient).
        geometry (ToFGeometry): Resolved time-of-flight grid; build it with
            :meth:`ToFGeometry.from_depth_range`, :meth:`ToFGeometry.from_period` or
            :meth:`ToFGeometry.from_bins`.
        signal_photons (float, optional): Scene-level signal photons per cycle at unit albedo.
            Defaults to 1.0.
        ambient_photons (float, optional): Scene-average ambient photons per cycle. Defaults to 4.0.
        reference_depth (float, optional): Depth in metres at which ``signal_photons`` is defined;
            signal falls off as the inverse square of depth. None disables it. Defaults to 1.0.
        n_pulses (int, optional): Number of laser cycles per frame; a positive integer.
            Defaults to 1000.
        n_hist_bins (int, optional): Number of EWH bins; a positive integer no larger than
            ``n_time_bins`` that divides it. Defaults to none (use ``n_time_bins``).
        dead_time_bins (int, optional): Non-paralyzable dead time in time bins; ignored for
            synchronous acquisition. Defaults to 10.
        acquisition (Acquisition, optional): ``"free-running"`` or ``"synchronous"`` single-hit
            operation. Defaults to ``"free-running"``.
        readout (Readout, optional): ``"monte-carlo"`` simulates each frame with the receiver
            armed at start (able to detect; it is disarmed for ``dead_time_bins`` after every
            detection). ``"expected"`` returns the stationary expectation: the detection
            probability averaged over the receiver's long-run re-arm state, i.e. as if the
            detector had been running before the frame. The two differ slightly until the
            receiver has detected once (largest when ``n_pulses`` is comparable to one
            detection interval, negligible for realistic frames). Defaults to
            ``"monte-carlo"``.
        pulse_width_s (float, optional): Laser pulse full width at half maximum, in seconds
            (``1e-9`` is 1 ns); zero skips pulse shaping. Defaults to 0.0.
        generator (torch.Generator, optional): Seeded CPU generator for ``"monte-carlo"``.
            Defaults to none (fresh entropy).

    Returns:
        EWH photon counts of shape ``(*spatial, n_hist_bins)``: realized counts for
        ``"monte-carlo"``, steady-state expected counts for ``"expected"``.

    Raises:
        ValueError: If ``readout`` or ``acquisition`` is unknown, ``n_pulses`` is not a
            positive integer, ``n_hist_bins`` is not an integer in ``[1, n_time_bins]``,
            ``dead_time_bins`` is not a non-negative integer, ``n_time_bins`` is not an exact
            multiple of ``n_hist_bins``, the scene inputs are invalid, or the geometry is
            under-specified or contradictory.
    """
    if readout not in ("monte-carlo", "expected"):
        raise ValueError(f"readout must be one of 'monte-carlo' or 'expected', got {readout!r}")
    if int(n_pulses) != n_pulses or n_pulses <= 0:
        raise ValueError(f"n_pulses must be a positive integer, got {n_pulses!r}")
    n_pulses = int(n_pulses)
    dead_time_bins = _check_dead_time_bins(dead_time_bins)
    n_time_bins = geometry.n_time_bins
    n_hist_bins = n_time_bins if n_hist_bins is None else n_hist_bins
    if int(n_hist_bins) != n_hist_bins or not 1 <= n_hist_bins <= n_time_bins:
        raise ValueError(f"n_hist_bins must be an integer in [1, {n_time_bins}], got {n_hist_bins!r}")
    n_hist_bins = int(n_hist_bins)
    if n_time_bins % n_hist_bins != 0:
        raise ValueError(f"n_time_bins ({n_time_bins}) must be an exact multiple of n_hist_bins ({n_hist_bins})")

    shape = np.shape(depths)
    transients = calculate_transients(
        depths,
        albedos,
        ambient,
        geometry=geometry,
        signal_photons=signal_photons,
        ambient_photons=ambient_photons,
        reference_depth=reference_depth,
        pulse_width_s=pulse_width_s,
    )

    # Pixels are independent, so the scene is a plain loop over the single-pixel models.
    if readout == "monte-carlo":
        ewh = torch.stack(
            [
                simulate_histogram(
                    row,
                    n_pulses=n_pulses,
                    n_hist_bins=n_hist_bins,
                    acquisition=acquisition,
                    dead_time_bins=dead_time_bins,
                    generator=generator,
                )
                for row in transients
            ]
        )
    else:
        # Expected counts per bin over all cycles, rebinned to the EWH resolution.
        distorted = torch.stack(
            [expected_detections(row, acquisition=acquisition, dead_time_bins=dead_time_bins) for row in transients]
        )
        ewh = (n_pulses * distorted).reshape(-1, n_hist_bins, n_time_bins // n_hist_bins).sum(dim=-1).to(torch.float32)

    return ewh.reshape(*shape, n_hist_bins).numpy()
