"""Compare Monte-Carlo and analytical dToF histograms for one pixel. SI units are used."""

import matplotlib.pyplot as plt
import numpy as np
from scipy.constants import c

from visionsim.emulate.dtof import ToFGeometry, calculate_transients, expected_detections, simulate_histogram


def main(
    *,
    depth: float = 4.0,
    albedo: float = 0.8,
    n_tbins: int = 1024,
    period: float = 102.4e-9,
    n_pulses: int = 1_000_000,
    dead_time: float = 10e-9,
    pulse_width: float = 1e-9,
    signal_photons: float = 1.0,
    ambient_photons: float = 4.0,
):
    # Resolve the periodic time grid.
    geometry = ToFGeometry.from_period(period_s=period, n_time_bins=n_tbins)

    # Incident photon rate for one pixel: ambient light plus the signal return.
    transient = calculate_transients(
        depth,
        albedo,
        geometry=geometry,
        signal_photons=signal_photons,
        ambient_photons=ambient_photons,
        pulse_width_s=pulse_width,
    )

    # Synchronous: at most one detection per laser cycle.
    sync_expected = n_pulses * expected_detections(transient, acquisition="synchronous").numpy()
    sync_mc = simulate_histogram(transient, n_pulses=n_pulses, acquisition="synchronous").numpy()

    # Free-running: detections share the receiver, so the 10 ns dead time carries across cycles.
    free_expected = (
        n_pulses
        * expected_detections(
            transient, acquisition="free-running", dead_time=dead_time, bin_width=geometry.bin_width_s
        ).numpy()
    )
    free_mc = simulate_histogram(
        transient,
        n_pulses=n_pulses,
        dead_time=dead_time,
        bin_width=geometry.bin_width_s,
        acquisition="free-running",
    ).numpy()

    time_axis_ns = (np.arange(geometry.n_time_bins) + 0.5) * geometry.bin_width_s / 1e-9
    time_edges_ns = np.arange(geometry.n_time_bins + 1) * geometry.bin_width_s / 1e-9
    true_time_ns = 2 * depth / c / 1e-9

    # Plot the synchronous and free-running comparisons.
    fig = plt.figure(figsize=(16, 6))
    ax = plt.subplot(1, 2, 1)
    ax.stairs(sync_mc, time_edges_ns, color="0.35", linewidth=0.8, label=f"MC ({int(sync_mc.sum())} detections)")
    ax.plot(time_axis_ns, sync_expected, "-r", lw=2.5, label="Forward model")
    ax.axvline(true_time_ns, color="k", ls=":", lw=1, label="True return time")
    ax.set_title("Synchronous (one photon per cycle)")
    ax.set_xlabel("Time (ns)")
    ax.set_ylabel("Photon counts")
    ax.legend(frameon=False, fontsize="12", loc="upper right")

    ax = plt.subplot(1, 2, 2)
    ax.stairs(free_mc, time_edges_ns, color="0.35", linewidth=0.8, label=f"MC ({int(free_mc.sum())} detections)")
    ax.plot(time_axis_ns, free_expected, "-r", lw=2.5, label="Forward model")
    ax.axvline(true_time_ns, color="k", ls=":", lw=1, label="True return time")
    ax.set_title(f"Free-running (dead time {dead_time / 1e-9:g} ns)")
    ax.set_xlabel("Time (ns)")
    ax.set_ylabel("Photon counts")
    ax.legend(frameon=False, fontsize="12", loc="upper right")

    fig.tight_layout()
    fig.savefig("dtof_single_pixel.svg", dpi=350)


if __name__ == "__main__":
    main()
