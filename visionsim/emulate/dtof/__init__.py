"""dToF (direct time-of-flight) sensor emulation."""

from .geometry import ToFGeometry
from .histogrammers import (
    Acquisition,
    dead_time_to_bins,
    expected_detections,
    simulate_detections,
    simulate_histogram,
    timestamps_to_histogram,
)
from .simulation import (
    Readout,
    apply_irf,
    calculate_transients,
    emulate_dtof,
    make_irf,
)

__all__ = [
    "Acquisition",
    "Readout",
    "ToFGeometry",
    "apply_irf",
    "calculate_transients",
    "dead_time_to_bins",
    "emulate_dtof",
    "expected_detections",
    "make_irf",
    "simulate_detections",
    "simulate_histogram",
    "timestamps_to_histogram",
]
