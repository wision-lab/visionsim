"""Distance maps from one rendered frame, measured by a synchronous and a free-running dToF sensor.

Loads the albedo, RGB and depth of one frame, emulates the dToF equi-width histograms (EWH) of every pixel
in both modes of operation, and estimates depth from the histogram peak. ``--model forward`` uses the analytical
forward model and ``--model mc`` the per-cycle Monte-Carlo simulation.
The figure has three rows:

1. Scene albedo, RGB frame and true depth.
2. Depth from the synchronous sensor, and the measurements of two marked pixels.
3. The same for the free-running sensor with dead time.

The forward model gives expected counts, so its maps and histograms show the systematic effects of the sensor
(background, pile-up, dead time) without shot noise; the Monte-Carlo model adds the shot noise of a real measurement.

Render the frame first, for example::

    visionsim blender.render-animation ultramodern.blend renders/ultramodern \\
        --frame-start=150 --frame-end=150 --config.width=80 --config.height=60 \\
        --config.include-depths --config.include-diffuse-pass

then run ``python examples/sensors/dtof_frame_distance.py renders/ultramodern`` (add ``--model mc`` for
Monte-Carlo, ``--distance radial`` to use the distance along each pixel's ray instead of Z-depth, and
``--no-show`` to only save the figure; the output is named after the model, the frame size and the distance).
"""

import argparse
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.constants import c

from visionsim.emulate.dtof import DtoFFrames, emulate_dtof

# Sensor parameters
NS = 1e-9  # One nanosecond, in seconds: all times below are given in seconds
N_TBINS = 256  # Time bins per laser period
PERIOD = 100 * NS  # Laser period, covers c * PERIOD / 2 = 15 m of range
BIN_WIDTH = PERIOD / N_TBINS
PULSE_WIDTH = 2 * NS  # Laser pulse FWHM
SIGNAL_PHOTONS = 2.0  # Signal photons per cycle from a unit-albedo surface at the 1 m reference depth
AMBIENT_PHOTONS = 2.0  # Background photons per cycle at a gray value of 1
N_PULSES = 10_000  # Laser cycles
DEAD_TIME = 75 * NS  # Non-paralyzable dead time (free-running only)
SEED = 0
PIXEL_COLORS = ("tab:red", "tab:blue")
MARGIN = 4  # Pixels from the image border that are not picked for the marked histograms


def estimate_depth(histograms: np.ndarray) -> np.ndarray:
    """Depth of the peak bin of each histogram, using the bin centre (``(..., n_bins)`` to ``(...)``)."""
    time_of_flight = (histograms.argmax(-1) + 0.5) * BIN_WIDTH
    return c * time_of_flight / 2


def pick_pixels(depth: np.ndarray, albedo: np.ndarray) -> list[tuple[int, int]]:
    """A pixel with a strong return and one with a weak return, as ``(row, col)``.

    The return strength follows ``albedo / depth ** 2``. The strongest pixel is the first, and the second is the
    pixel at the 10th percentile of strength among surfaces with a measurable albedo. Pixels within ``MARGIN``
    of the image border are skipped so their markers stay fully visible.
    """
    strength = np.where(np.isfinite(depth) & (albedo > 0.05), albedo / np.maximum(depth, 1e-6) ** 2, np.nan)
    strength[:MARGIN] = strength[-MARGIN:] = np.nan
    strength[:, :MARGIN] = strength[:, -MARGIN:] = np.nan
    strong = np.unravel_index(np.nanargmax(strength), strength.shape)
    target = np.nanpercentile(strength, 10)
    weak = np.unravel_index(np.nanargmin(np.abs(strength - target)), strength.shape)
    return [(int(strong[0]), int(strong[1])), (int(weak[0]), int(weak[1]))]


def mark(ax, pixels: list[tuple[int, int]]) -> None:
    """Draw a hollow marker on each selected pixel."""
    for (row, col), color in zip(pixels, PIXEL_COLORS):
        ax.plot(col, row, "o", ms=14, mfc="none", mec=color, mew=2.5)


def show_map(fig, ax, image, title, pixels, *, cmap=None, vmin=None, vmax=None, label=None):
    """Show an image panel with the marked pixels and, if ``label`` is given, a colorbar."""
    handle = ax.imshow(image, cmap=cmap, vmin=vmin, vmax=vmax)
    ax.set_title(title)
    ax.axis("off")
    mark(ax, pixels)
    if label:
        fig.colorbar(handle, ax=ax, label=label, fraction=0.046, pad=0.02)


def main(
    root: Path,
    frame: int = 0,
    model: str = "forward",
    distance: str = "z",
    show: bool = True,
    out: str | None = None,
) -> None:
    frames = DtoFFrames.from_root(root / "frames", root / "diffuse" / "color", root / "depths", distance=distance)
    depth, albedo, ambient = frames[frame]
    rgb = frames.frames[frame][0]
    suffix = "_radial" if distance == "radial" else ""
    out = out or f"dtof_frame_distance_{model}_{depth.shape[1]}x{depth.shape[0]}{suffix}.svg"
    pixels = pick_pixels(depth, albedo)

    common = {
        "n_tbins": N_TBINS,
        "period": PERIOD,
        "signal_photons": SIGNAL_PHOTONS,
        "ambient_photons": AMBIENT_PHOTONS,
        "pulse_width": PULSE_WIDTH,
        "n_pulses": N_PULSES,
        "model": model,
    }
    generator = torch.Generator().manual_seed(SEED)
    settings = {
        "Synchronous": {"free_running": False},
        f"Free-running, dead time {DEAD_TIME / NS:g} ns": {"free_running": True, "dead_time": DEAD_TIME},
    }
    modes = {}
    for name, kwargs in settings.items():
        start = time.perf_counter()
        modes[name] = emulate_dtof(depth, albedo, ambient, generator=generator, **kwargs, **common)
        print(f"{name}: {model} model, {depth.size} pixels, {time.perf_counter() - start:.1f} s")

    time_edges_ns = np.arange(N_TBINS + 1) * BIN_WIDTH / NS
    d_min, d_max = float(np.nanmin(depth)), float(np.nanmax(depth))

    plt.style.use("seaborn-v0_8-poster")
    fig, axes = plt.subplots(3, 3, figsize=(24, 18), constrained_layout=True)
    label = "Monte-Carlo" if model == "mc" else "Forward model"
    quantity = "Distance along the ray" if distance == "radial" else "Z-depth"
    fig.suptitle(f"{label}, {N_PULSES} laser cycles, {quantity}", fontsize=28)

    show_map(fig, axes[0, 0], albedo, "Albedo", pixels, cmap="gray", vmin=0, vmax=1, label="Albedo")
    show_map(fig, axes[0, 1], rgb, "RGB", pixels)
    show_map(
        fig,
        axes[0, 2],
        depth,
        f"True {quantity.lower()}",
        pixels,
        cmap="viridis",
        vmin=d_min,
        vmax=d_max,
        label="Distance (m)",
    )

    for row, (name, histograms) in enumerate(modes.items(), start=1):
        estimate = estimate_depth(histograms)
        show_map(
            fig,
            axes[row, 0],
            estimate,
            f"dToF {'distance' if distance == 'radial' else 'depth'}: {name}",
            pixels,
            cmap="viridis",
            vmin=d_min,
            vmax=d_max,
            label="Distance (m)",
        )
        for ax, (r, col), color, letter in zip(axes[row, 1:], pixels, PIXEL_COLORS, "AB"):
            counts = histograms[r, col]
            true_ns = 2 * depth[r, col] / c / NS
            ax.stairs(counts, time_edges_ns, color=color, linewidth=2, label=f"{counts.sum():.0f} detections")
            ax.axvline(true_ns, color="k", ls=":", lw=1.5, label="True return time")
            ax.set_xlabel("Time (ns)")
            ax.set_ylabel("Photon counts")
            ax.set_title(f"Pixel {letter} ({r}, {col}): {depth[r, col]:.2f} m, albedo {albedo[r, col]:.2f}")
            ax.legend(frameon=False, fontsize="12", loc="upper right")

    fig.savefig(out, dpi=350)
    print(f"Saved {out}")
    if show:
        plt.show()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("root", type=Path, help="render directory with frames/, depths/ and diffuse/color/")
    parser.add_argument("--frame", type=int, default=0, help="index of the frame to use")
    parser.add_argument("--model", choices=("forward", "mc"), default="forward", help="histogram model")
    parser.add_argument(
        "--distance",
        choices=("z", "radial"),
        default="z",
        help="treat the depth pass as Z-depth, or convert it to the distance along each pixel's ray",
    )
    parser.add_argument("--no-show", action="store_true", help="save the figure without opening a window")
    parser.add_argument(
        "--out", default=None, help="output figure path, default dtof_frame_distance_<model>_<width>x<height>.svg"
    )
    args = parser.parse_args()
    main(args.root, frame=args.frame, model=args.model, distance=args.distance, show=not args.no_show, out=args.out)
