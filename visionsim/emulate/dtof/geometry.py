"""Time-of-flight geometry resolution."""

from __future__ import annotations

import logging
from dataclasses import dataclass

import scipy.constants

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

    @property
    def bin_width_s(self) -> float:
        """Duration of one time bin, in seconds."""
        return self.period_s / self.n_period_bins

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
