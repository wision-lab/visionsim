"""Visual verification of the single-pixel dToF Monte-Carlo (MC) models against the analytical forward models.

Saves five figures, covering synchronous and free-running operation:

1. ``1_arrival_rate.svg``: input photon arrival rate, before any detector distortion.
2. ``2_residuals.svg``: ``(MC - forward) / standard error`` per bin and its distribution.
3. ``3_flux_sweep.svg``: histograms and total detection rate from low to high ambient flux.
4. ``4_dead_time_sweep.svg``: free-running histograms for short to long dead times.
5. ``5_convergence.svg``: MC error against the forward model as the number of laser cycles grows.

Run with: ``python examples/sensors/dtof_verification.py`` (add ``--out-dir`` to change the output folder).
With the default 1,000,000 cycles it takes a few minutes and up to about 4 GB of memory, for the highest-flux
point of the total-rate sweep in figure 3; lower ``N_PULSES`` for a quick look.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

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

# Scene and sensor parameters (same operating point as dtof_single_pixel.py)
DEPTH = 4.0  # Surface depth in metres
ALBEDO = 0.8  # Surface reflectance in [0, 1]
NS = 1e-9  # One nanosecond, in seconds: all times below are given in seconds
N_TBINS = 1024  # Time bins per laser period
PERIOD = 102.4 * NS  # Laser period; chosen so a bin is exactly 0.1 ns. Covers c * PERIOD / 2 = 15.35 m of range
BIN_WIDTH = PERIOD / N_TBINS  # Duration of one time bin
SIGNAL_PHOTONS = 1.0  # Signal photons per cycle at unit albedo and reference depth
AMBIENT_PHOTONS = 4.0  # Ambient photons per cycle over the whole period
PULSE_WIDTH = 1 * NS  # Laser pulse FWHM
N_PULSES = 1_000_000  # Laser cycles
DEAD_TIME = 10 * NS  # Non-paralyzable dead time (free-running only)
SEED = 0

# Sweeps
N_REPLICAS = 100  # Independent MC runs used for the residuals
AMBIENT_LEVELS = (0.1, 1.0, 4.0, 16.0)
DEAD_TIMES = tuple(t * NS for t in (0.1, 2.0, 10.0, 51.2, 102.4, 160.0))  # The last two reach and pass one period
CYCLE_COUNTS = (100, 300, 1_000, 3_000, 10_000, 30_000, 100_000)
N_CONVERGENCE_SEEDS = 8

# Time axis in ns: a depth d returns after the round trip 2 * d / c.
TIME_AXIS_NS = (np.arange(N_TBINS) + 0.5) * BIN_WIDTH / NS
TIME_EDGES_NS = np.arange(N_TBINS + 1) * BIN_WIDTH / NS
TRUE_TIME_NS = 2 * DEPTH / c / NS
MODES = (("Synchronous", False), ("Free-running", True))


def arrival_rate(ambient: float = AMBIENT_PHOTONS, signal: float = SIGNAL_PHOTONS) -> torch.Tensor:
    """Photon arrival rate per time bin of the single test pixel."""
    return calculate_transients(
        np.array([DEPTH]),
        np.array([ALBEDO]),
        None,
        n_tbins=N_TBINS,
        period=PERIOD,
        signal_photons=signal,
        ambient_photons=ambient,
        pulse_width=PULSE_WIDTH,
    )[0]


def forward(rate: torch.Tensor, free_running: bool, dead_time: float = DEAD_TIME) -> np.ndarray:
    """Expected detections per bin per laser cycle."""
    result = forward_free_running(rate, dead_time, BIN_WIDTH) if free_running else forward_sync(rate)
    return result.numpy()


def monte_carlo(
    rate: torch.Tensor,
    free_running: bool,
    gen: torch.Generator,
    n_pulses: int = N_PULSES,
    dead_time: float = DEAD_TIME,
) -> np.ndarray:
    """Realized detections per bin over ``n_pulses`` cycles."""
    return simulate_ewh(
        rate, n_pulses=n_pulses, dead_time=dead_time, bin_width=BIN_WIDTH, free_running=free_running, generator=gen
    ).numpy()


def overlay(ax: plt.Axes, counts: np.ndarray, expected: np.ndarray, title: str) -> None:
    """MC histogram with the forward expectation on top."""
    # Same look as the SPC examples: an outlined (unfilled) histogram with a thick red curve. A step
    # outline stays readable at 1024 bins, where individual bar edges would merge into a solid block.
    ax.stairs(counts, TIME_EDGES_NS, color="0.35", linewidth=0.8, label="MC histogram")
    ax.plot(TIME_AXIS_NS, expected, "-r", lw=2.5, label="Forward model")
    ax.axvline(TRUE_TIME_NS, color="k", ls=":", lw=1, label="True return time")
    ax.set_title(title)


def save(fig: plt.Figure, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=350)
    plt.close(fig)
    print(f"Saved {path}")


def plot_arrival_rate(path: Path) -> None:
    total = arrival_rate().numpy()
    ambient = arrival_rate(signal=0.0).numpy()

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(TIME_AXIS_NS, total, label=f"Total ({total.sum():.3f} photons/cycle)")
    ax.plot(TIME_AXIS_NS, ambient, "--", label=f"Ambient only ({ambient.sum():.3f} photons/cycle)")
    ax.axvline(TRUE_TIME_NS, color="k", ls=":", lw=1, label="True return time")
    ax.set_title("Input photon arrival rate (no detector distortion)")
    ax.set_xlabel("Time (ns)")
    ax.set_ylabel("Mean photons per bin per cycle")
    ax.set_ylim(bottom=0)
    ax.legend(frameon=False, fontsize="12", loc="upper right")
    save(fig, path)


def plot_residuals(path: Path, gen: torch.Generator) -> None:
    rate = arrival_rate()
    fig, axes = plt.subplots(2, 2, figsize=(16, 9), gridspec_kw={"width_ratios": [3, 1]})

    for (ax, ax_hist), (name, free_running) in zip(axes, MODES):
        runs = np.stack([monte_carlo(rate, free_running, gen) for _ in range(N_REPLICAS)])
        expected = N_PULSES * forward(rate, free_running)
        # The spread across replicas gives the standard error without assuming Poisson counts.
        stderr = runs.std(axis=0, ddof=1) / np.sqrt(N_REPLICAS)
        z = (runs.mean(axis=0) - expected) / stderr
        rel_total = runs.sum(axis=1).mean() / expected.sum() - 1.0

        rms, outside = np.sqrt(np.mean(z**2)), np.mean(np.abs(z) > 2)
        print(
            f"  {name}: residual mean {z.mean():+.2f}, RMS {rms:.2f}, |z|>2 in {outside:.1%} of bins, "
            f"max |z| {np.abs(z).max():.2f}, total count error {rel_total:+.4%}"
        )

        ax.plot(TIME_AXIS_NS, z, ".", ms=4)
        for level in (-2, 2):
            ax.axhline(level, color="r", ls="--", lw=0.8)
        ax.axhline(0, color="k", lw=0.8)
        ax.axvline(TRUE_TIME_NS, color="k", ls=":", lw=1)
        ax.set_ylim(-5, 5)
        ax.set_title(f"{name}: mean {z.mean():+.2f}, RMS {rms:.2f}, |z|>2 in {outside:.1%} of bins")
        ax.set_xlabel("Time (ns)")
        ax.set_ylabel("(MC - forward) / std. error")

        x = np.linspace(-5, 5, 200)
        ax_hist.hist(z, bins=np.linspace(-5, 5, 21), density=True, alpha=0.5, label="Residuals")
        ax_hist.plot(x, np.exp(-(x**2) / 2) / np.sqrt(2 * np.pi), "r-", label="Unit normal")
        ax_hist.set_xlabel("z")
        ax_hist.legend(frameon=False, fontsize="12")

    fig.suptitle(f"Residuals over {N_REPLICAS} MC runs of {N_PULSES:,} cycles each")
    save(fig, path)


def plot_flux_sweep(path: Path, gen: torch.Generator) -> None:
    fig = plt.figure(figsize=(24, 14))
    grid = fig.add_gridspec(3, len(AMBIENT_LEVELS))

    for row, (name, free_running) in enumerate(MODES):
        for col, ambient in enumerate(AMBIENT_LEVELS):
            rate = arrival_rate(ambient)
            ax = fig.add_subplot(grid[row, col])
            overlay(
                ax,
                monte_carlo(rate, free_running, gen),
                N_PULSES * forward(rate, free_running),
                f"{ambient:g} ambient photons/cycle",
            )
            ax.set_xlabel("Time (ns)")
            if col == 0:
                ax.set_ylabel(f"{name}\nPhoton counts")
                ax.legend(frameon=False, fontsize="12", loc="upper right")

    ax = fig.add_subplot(grid[2, :])
    ambients = np.geomspace(0.01, 64, 25)
    for (name, free_running), color in zip(MODES, ("C0", "C1")):
        rates = [arrival_rate(float(a)) for a in ambients]
        expected = [forward(r, free_running).sum() for r in rates]
        measured = [monte_carlo(r, free_running, gen).sum() / N_PULSES for r in rates]
        ax.plot(ambients, expected, color=color, label=f"{name} forward")
        # The poster style draws markers with no edge, which would hide hollow markers: set the edge width.
        ax.plot(ambients, measured, "o", color=color, mfc="none", mew=1.5, ms=8, label=f"{name} MC")
    ax.axhline(1.0, color="k", ls=":", lw=1, label="Synchronous limit (1 per cycle)")
    ax.axhline(PERIOD / DEAD_TIME, color="k", ls="--", lw=1, label="Free-running limit (period / dead time)")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Ambient photons per cycle")
    ax.set_ylabel("Photon counts per cycle")
    ax.legend(frameon=False, fontsize="12", ncol=3)
    save(fig, path)


def plot_dead_time_sweep(path: Path, gen: torch.Generator) -> None:
    rate = arrival_rate()
    fig, axes = plt.subplots(2, 3, figsize=(22, 10))

    for ax, dead_time in zip(axes.flat, DEAD_TIMES):
        counts = monte_carlo(rate, True, gen, dead_time=dead_time)
        expected = N_PULSES * forward(rate, True, dead_time)
        rel_total = counts.sum() / expected.sum() - 1.0
        overlay(ax, counts, expected, f"Dead time {dead_time / NS:g} ns\n(total error {rel_total:+.2%})")
        ax.set_xlabel("Time (ns)")
        ax.set_ylabel("Photon counts")
        print(
            f"  dead time {dead_time / NS:>6.1f} ns: MC {counts.sum():.0f}, "
            f"forward {expected.sum():.0f} ({rel_total:+.2%})"
        )

    axes[0, 0].legend(frameon=False, fontsize="12", loc="upper right")
    fig.suptitle(f"Free-running dead-time sweep ({PERIOD / NS:g} ns period, {N_TBINS} bins)")
    save(fig, path)


def plot_convergence(path: Path, gen: torch.Generator) -> None:
    rate = arrival_rate()
    cycles = np.array(CYCLE_COUNTS)
    fig, ax = plt.subplots(figsize=(12, 8))

    for (name, free_running), color in zip(MODES, ("C0", "C1")):
        expected = forward(rate, free_running)
        errors = []
        for n in CYCLE_COUNTS:
            runs = [monte_carlo(rate, free_running, gen, n_pulses=n) / n for _ in range(N_CONVERGENCE_SEEDS)]
            # RMS error over bins and seeds, relative to the mean detection rate per bin.
            errors.append(np.sqrt(np.mean((np.stack(runs) - expected) ** 2)) / expected.mean())
        slope = np.polyfit(np.log(cycles), np.log(errors), 1)[0]
        print(f"  {name}: log-log slope {slope:.3f} (ideal -0.5), error at {cycles[-1]} cycles {errors[-1]:.2%}")
        ax.loglog(cycles, errors, "o-", color=color, label=f"{name} (slope {slope:.3f})")
        ax.loglog(cycles, errors[0] * np.sqrt(cycles[0] / cycles), "--", color=color, lw=0.8, label=r"$1/\sqrt{N}$")

    ax.set_title(f"MC convergence to the forward model ({N_CONVERGENCE_SEEDS} seeds per point)")
    ax.set_xlabel("Laser cycles N")
    ax.set_ylabel("Relative RMS error per bin")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(frameon=False, fontsize="12")
    save(fig, path)


def main(out_dir: str = "dtof_verification_plots") -> None:
    plt.style.use("seaborn-v0_8-poster")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    gen = torch.Generator().manual_seed(SEED)

    plot_arrival_rate(out / "1_arrival_rate.svg")
    plot_residuals(out / "2_residuals.svg", gen)
    plot_flux_sweep(out / "3_flux_sweep.svg", gen)
    plot_dead_time_sweep(out / "4_dead_time_sweep.svg", gen)
    plot_convergence(out / "5_convergence.svg", gen)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", default="dtof_verification_plots", help="folder for the output figures")
    main(parser.parse_args().out_dir)
