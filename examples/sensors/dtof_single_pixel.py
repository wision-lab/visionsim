"""Compare Monte-Carlo and analytical forward dToF models for a single pixel.

Builds the photon arrival rate of one pixel (a surface at a given depth and albedo plus ambient light),
then simulates the equi-width histogram (EWH) in synchronous and free-running operation with both the
per-cycle Monte-Carlo (MC) and the analytical forward model, and plots them together.

Run with: ``python examples/sensors/dtof_single_pixel.py`` (add ``--no-show`` to only save the figure).
"""

import argparse

import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.constants import c

from visionsim.emulate.dtof import (
    calculate_transients,
    forward_free_running,
    forward_sync,
    simulate_ewh,
)

# Scene and sensor parameters
DEPTH = 4.0  # Surface depth in metres
ALBEDO = 0.8  # Surface reflectance in [0, 1]
NS = 1e-9  # One nanosecond, in seconds: all times below are given in seconds
N_TBINS = 1024  # Time bins per laser period
PERIOD = 102.4 * NS  # Laser period; chosen so a bin is exactly 0.1 ns. Covers c * PERIOD / 2 = 15.35 m of range
BIN_WIDTH = PERIOD / N_TBINS  # Duration of one time bin
SIGNAL_PHOTONS = 1.0  # Signal photons per cycle at unit albedo and reference depth
AMBIENT_PHOTONS = 4.0  # Ambient photons per cycle over the whole period
PULSE_WIDTH = 1 * NS  # Laser pulse FWHM (at least one bin)
N_PULSES = 1_000_000  # Laser cycles
DEAD_TIME = 10 * NS  # Non-paralyzable dead time (free-running only)
SEED = 0


def main(show: bool = True, out: str = "dtof_single_pixel.svg") -> None:
    transient = calculate_transients(
        np.array([DEPTH]),
        np.array([ALBEDO]),
        None,
        n_tbins=N_TBINS,
        period=PERIOD,
        signal_photons=SIGNAL_PHOTONS,
        ambient_photons=AMBIENT_PHOTONS,
        pulse_width=PULSE_WIDTH,
    )[0]
    # Time axis in ns: a depth d returns after the round trip 2 * d / c.
    time_axis_ns = (np.arange(N_TBINS) + 0.5) * BIN_WIDTH / NS
    time_edges_ns = np.arange(N_TBINS + 1) * BIN_WIDTH / NS
    true_time_ns = 2 * DEPTH / c / NS

    gen = torch.Generator().manual_seed(SEED)
    modes = {
        "Synchronous (one photon per cycle)": {
            "free_running": False,
            "forward": forward_sync(transient),
        },
        f"Free-running (dead time {DEAD_TIME / NS:g} ns)": {
            "free_running": True,
            "forward": forward_free_running(transient, DEAD_TIME, BIN_WIDTH),
        },
    }

    plt.style.use("seaborn-v0_8-poster")
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    for ax, (title, mode) in zip(axes, modes.items()):
        mc = simulate_ewh(
            transient,
            n_pulses=N_PULSES,
            dead_time=DEAD_TIME,
            bin_width=BIN_WIDTH,
            free_running=mode["free_running"],
            generator=gen,
        ).numpy()
        forward = N_PULSES * mode["forward"].numpy()  # expected counts over all cycles

        # Same look as the SPC examples: an outlined (unfilled) histogram with a thick red curve. A step
        # outline stays readable at 1024 bins, where individual bar edges would merge into a solid block.
        ax.stairs(mc, time_edges_ns, color="0.35", linewidth=0.8, label=f"MC histogram ({int(mc.sum())} detections)")
        ax.plot(time_axis_ns, forward, "-r", lw=2.5, label=f"Forward model ({forward.sum():.0f} expected)")
        ax.axvline(true_time_ns, color="k", ls=":", lw=1, label="True return time")
        ax.set_title(title)
        ax.set_xlabel("Time (ns)")
        ax.set_ylabel("Photon counts")
        ax.legend(frameon=False, fontsize="12", loc="upper right")

    fig.tight_layout()
    fig.savefig(out, dpi=350)
    print(f"Saved {out}")
    if show:
        plt.show()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-show", action="store_true", help="save the figure without opening a window")
    parser.add_argument("--out", default="dtof_single_pixel.svg", help="output figure path")
    args = parser.parse_args()
    main(show=not args.no_show, out=args.out)
