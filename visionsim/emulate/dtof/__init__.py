"""dToF (direct time-of-flight) sensor emulation."""

from .data import (  # noqa: F401
    DtoFFrames,
    albedo_from_color,
    ambient_from_rgb,
    depth_from_pass,
    radial_from_z,
)
from .histogrammers import (  # noqa: F401
    dead_time_to_bins,
    forward_free_running,
    forward_sync,
    simulate_ewh,
    simulate_photon_timestamps,
    timestamps_to_histogram,
)
from .simulation import (  # noqa: F401
    DtoFModel,
    apply_irf,
    calculate_transients,
    emulate_dtof,
    make_irf,
)
