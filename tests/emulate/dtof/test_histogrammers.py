"""Tests for dToF photon sampling, dead-time and histogramming kernels.

Stage 2 covers the Monte-Carlo and histogram utilities; stage 3 checks the single-pixel analytical
forward models against them (3a synchronous, 3b free-running).
"""

from __future__ import annotations

import logging
import math

import numpy as np
import pytest
import scipy.stats
import torch

from tests.emulate.dtof import BIN_WIDTH, N_TBINS, dead, make_generator
from visionsim.emulate.dtof.histogrammers import (
    _sample_occupied_cells,
    dead_time_to_bins,
    forward_free_running,
    forward_sync,
    simulate_ewh,
    simulate_photon_timestamps,
    timestamps_to_histogram,
)

# Statistical tests use fixed seeds (deterministic); thresholds come from the statistics, not hand tuning.
Z_MAX = 4.0  # bound on |z| for count tests
P_MIN = 1e-3  # floor on chi-square p-values
N_PULSES = 10_000


# ──────── Stage 2: utilities and Monte-Carlo behavior ────────


def test_occupied_cells_shape_and_range():
    phi = torch.zeros(N_TBINS)
    phi[10] = 2.0
    cells, counts = _sample_occupied_cells(phi, 50, generator=make_generator())
    assert cells.dtype == counts.dtype == torch.int64
    assert (counts > 0).all() and (cells.diff() > 0).all()  # sorted, unique, non-empty cells
    assert cells.max() < 50 * N_TBINS
    # A zero-rate bin never receives photons.
    assert (cells % N_TBINS == 10).all()
    assert all(t.numel() == 0 for t in _sample_occupied_cells(torch.zeros(N_TBINS), 50))


def test_timestamps_validation_and_zero_rate():
    phi = torch.zeros(4)
    with pytest.raises(ValueError, match="1-D"):
        simulate_photon_timestamps(phi[None], 10)
    with pytest.raises(ValueError, match="n_pulses"):
        simulate_photon_timestamps(phi, 0)
    with pytest.raises(ValueError, match="dead_time must be a non-negative"):
        simulate_photon_timestamps(phi, 10, dead_time=-1e-9, bin_width=BIN_WIDTH)
    with pytest.raises(ValueError, match="bin_width"):
        simulate_photon_timestamps(phi, 10, dead_time=1e-9)  # a free-running dead time needs a bin width
    assert simulate_photon_timestamps(phi, 10, generator=make_generator()).shape == (0, 2)


def test_sync_timestamps_single_hit_per_cycle():
    phi = torch.full((N_TBINS,), 0.3)
    ts = simulate_photon_timestamps(phi, 400, free_running=False, generator=make_generator(1))
    cycles = ts[:, 0]
    # Synchronous operation records at most one photon per cycle.
    assert cycles.unique().numel() == cycles.numel()
    assert cycles.numel() > 300


def test_sync_ignores_dead_time():
    phi = torch.full((N_TBINS,), 0.2)
    armed = simulate_photon_timestamps(phi, 200, **dead(0), free_running=False, generator=make_generator(2))
    blocked = simulate_photon_timestamps(phi, 200, **dead(32), free_running=False, generator=make_generator(2))
    assert torch.equal(armed, blocked)


def test_free_running_no_dead_time_detects_every_arrival():
    phi = torch.full((N_TBINS,), 0.5)
    ts = simulate_photon_timestamps(phi, 300, **dead(0), generator=make_generator(7))
    _, counts = _sample_occupied_cells(phi, 300, generator=make_generator(7))
    assert ts.shape[0] == counts.sum()


def test_histogram_counts_and_rebin():
    ts = torch.tensor([[0, 0], [0, 10], [1, 20], [5, 63]])
    hist = timestamps_to_histogram(ts, N_TBINS)
    assert hist.shape == (N_TBINS,)
    assert hist.sum() == 4
    assert hist[0] == 1 and hist[10] == 1 and hist[20] == 1 and hist[63] == 1

    rebinned = timestamps_to_histogram(ts, N_TBINS, 8)
    assert rebinned.shape == (8,)
    assert rebinned[0] == 1 and rebinned[1] == 1 and rebinned[2] == 1 and rebinned[7] == 1

    empty = timestamps_to_histogram(torch.zeros((0, 2), dtype=torch.int64), N_TBINS, 8)
    assert empty.shape == (8,) and empty.sum() == 0

    with pytest.raises(ValueError, match="must be \\(n, 2\\)"):
        timestamps_to_histogram(ts[:, 0], N_TBINS)
    with pytest.raises(ValueError, match="exceed"):
        timestamps_to_histogram(ts, N_TBINS, 128)
    with pytest.raises(ValueError, match="exact multiple"):
        timestamps_to_histogram(ts, N_TBINS, 10)


def test_ewh_rebin_preserves_counts():
    phi = torch.full((N_TBINS,), 0.3)
    full = simulate_ewh(phi, n_pulses=200, n_bins=N_TBINS, **dead(4), generator=make_generator(8))
    rebinned = simulate_ewh(phi, n_pulses=200, n_bins=N_TBINS // 4, **dead(4), generator=make_generator(8))
    assert full.shape == (N_TBINS,) and rebinned.shape == (N_TBINS // 4,)
    assert full.sum() == rebinned.sum()


# ──────── Dead time in seconds ────────


def test_dead_time_to_bins_exact_multiples_do_not_warn(caplog):
    with caplog.at_level(logging.WARNING):
        assert dead_time_to_bins(10e-9, 0.1e-9) == 100
        assert dead_time_to_bins(0.3e-9, 0.1e-9) == 3  # 0.3 / 0.1 is not exactly 3 in floating point
        assert dead_time_to_bins(0.0, None) == 0  # no dead time needs no bin width
    assert caplog.text == ""


def test_dead_time_to_bins_rounds_and_warns(caplog):
    with caplog.at_level(logging.WARNING):
        assert dead_time_to_bins(1.04e-9, 0.1e-9) == 10
    assert "rounding to 10 bins" in caplog.text
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        assert dead_time_to_bins(0.04e-9, 0.1e-9) == 0  # shorter than half a bin: no dead time at all
    assert "rounding to 0 bins" in caplog.text


def test_dead_time_to_bins_validation():
    for bad in (-1e-9, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="dead_time must be a non-negative"):
            dead_time_to_bins(bad, 0.1e-9)
    for bad_width in (None, 0.0, -1e-10):
        with pytest.raises(ValueError, match="bin_width"):
            dead_time_to_bins(1e-9, bad_width)


def test_mc_dead_time_is_rounded_to_whole_bins(caplog):
    phi = torch.full((N_TBINS,), 0.3)
    exact = simulate_photon_timestamps(phi, 200, **dead(5), generator=make_generator(30))
    with caplog.at_level(logging.WARNING):
        rounded = simulate_photon_timestamps(
            phi, 200, dead_time=5.2 * BIN_WIDTH, bin_width=BIN_WIDTH, generator=make_generator(30)
        )
    assert torch.equal(exact, rounded)
    assert "rounding to 5 bins" in caplog.text


def test_sync_needs_no_bin_width_for_dead_time(caplog):
    phi = torch.full((N_TBINS,), 0.3)
    with caplog.at_level(logging.WARNING):
        ts = simulate_photon_timestamps(phi, 50, dead_time=1e-9, free_running=False, generator=make_generator(31))
    assert ts.shape[0] > 0 and caplog.text == ""


# ──────── Stage 2: Monte-Carlo against independent ground truth ────────


def _coates(phi: np.ndarray) -> np.ndarray:
    """First-photon-wins detection probability per bin of one synchronous cycle."""
    p = 1 - np.exp(-phi)
    survival = np.concatenate([[1.0], np.cumprod(1 - p)[:-1]])
    return p * survival


def _chi_square_p(observed: np.ndarray, probs: np.ndarray, n: int) -> float:
    """p-value of per-bin counts (plus a no-detection category) against ``probs``; sparse bins are pooled."""
    observed = np.append(observed, n - observed.sum())
    expected = n * np.append(probs, 1 - probs.sum())
    keep = expected >= 5
    o = np.append(observed[keep], observed[~keep].sum())
    e = np.append(expected[keep], expected[~keep].sum())
    nonzero = e > 0
    o, e = o[nonzero], e[nonzero]
    return float(scipy.stats.chi2.sf(((o - e) ** 2 / e).sum(), len(o) - 1))


@pytest.mark.parametrize("phi", [0.002, 0.5], ids=["low-flux", "bright"])
@pytest.mark.parametrize("dead_bins", [1, 5, 16, 100])  # In bins; 100 exceeds n_tbins
def test_mc_free_running_matches_renewal_rate(phi, dead_bins):
    # With flat flux, a detection is followed by the first occupied bin at or after dead_bins bins later:
    # the gap is dead_bins + Geometric(p), a renewal process with a known mean and variance.
    p = 1 - math.exp(-phi)
    mean_gap, var_gap = dead_bins + (1 - p) / p, (1 - p) / p**2
    n_bins = N_PULSES * N_TBINS
    expected, sd = n_bins / mean_gap, math.sqrt(n_bins * var_gap / mean_gap**3)
    ts = simulate_photon_timestamps(
        torch.full((N_TBINS,), phi), N_PULSES, **dead(dead_bins), generator=make_generator(1)
    )
    assert abs(ts.shape[0] - expected) / sd < Z_MAX


@pytest.mark.parametrize("phi", [0.002, 0.5], ids=["low-flux", "bright"])
def test_mc_zero_dead_time_is_poisson(phi):
    ts = simulate_photon_timestamps(torch.full((N_TBINS,), phi), N_PULSES, **dead(0), generator=make_generator(2))
    per_cycle = torch.bincount(ts[:, 0], minlength=N_PULSES).double()
    lam = N_TBINS * phi
    assert abs(per_cycle.mean().item() - lam) / math.sqrt(lam / N_PULSES) < Z_MAX
    # Poisson counts have variance equal to their mean (Fano factor 1).
    fano_sd = math.sqrt((1 / lam + 2) / N_PULSES)
    assert abs(per_cycle.var().item() / per_cycle.mean().item() - 1) / fano_sd < Z_MAX


@pytest.mark.parametrize("dead_bins", [1, 10, 64, 100])  # In bins; 64 equals and 100 exceeds n_tbins
def test_dead_time_convention_exact_spacing(dead_bins):
    # Saturating flux occupies every bin, so the detector re-arms exactly dead_bins bins after each
    # detection, across cycle boundaries too: detections are at least dead_bins bins apart.
    phi = torch.full((N_TBINS,), 50.0)
    ts = simulate_photon_timestamps(phi, 300, **dead(dead_bins), generator=make_generator(3))
    g = ts[:, 0] * N_TBINS + ts[:, 1]
    assert g[0] == 0 and (g.diff() == dead_bins).all()
    assert torch.equal(ts, simulate_photon_timestamps(phi, 300, **dead(dead_bins), generator=make_generator(3)))
    # Realistic flux never violates the minimum spacing.
    dim = simulate_photon_timestamps(torch.full((N_TBINS,), 0.4), 300, **dead(dead_bins), generator=make_generator(4))
    assert (dim[:, 0] * N_TBINS + dim[:, 1]).diff().min() >= dead_bins


# ──────── Stage 3a: single-pixel synchronous forward model ────────


def test_sync_forward_impulse_detection_probability():
    phi = torch.zeros(N_TBINS, dtype=torch.float64)  # float64 so 0.7 is exact
    phi[5] = 0.7
    out = forward_sync(phi)
    assert out[5].item() == pytest.approx(1 - math.exp(-0.7), abs=1e-12)
    assert out[:5].sum() == 0 and out[6:].sum() == 0


def test_sync_forward_flat_geometric_detection():
    c = 0.05
    out = forward_sync(torch.full((N_TBINS,), c, dtype=torch.float64))
    expected = (1 - math.exp(-c)) * np.exp(-c * np.arange(N_TBINS))
    np.testing.assert_allclose(out.numpy(), expected, rtol=1e-12)


def test_sync_forward_sums_to_single_hit_probability():
    phi = torch.rand(N_TBINS, generator=make_generator(9)) * 0.3
    assert forward_sync(phi).sum().item() == pytest.approx(1 - math.exp(-phi.double().sum().item()), rel=1e-12)


def test_sync_forward_low_flux_is_the_transient():
    phi = torch.rand(N_TBINS, generator=make_generator(5)) * 1e-6
    np.testing.assert_allclose(forward_sync(phi).numpy(), phi.double().numpy(), rtol=1e-4)


def test_sync_forward_matches_independent_coates_and_validates():
    phi = torch.rand(N_TBINS, generator=make_generator(6))
    np.testing.assert_allclose(forward_sync(phi).numpy(), _coates(phi.double().numpy()), rtol=1e-10)
    assert forward_sync(torch.zeros(N_TBINS)).sum() == 0
    with pytest.raises(ValueError, match="1-D"):
        forward_sync(phi[None])


@pytest.mark.parametrize("shape", ["flat-low", "flat-high", "spike"])
def test_mc_sync_matches_forward_sync(shape):
    phi = {"flat-low": torch.full((N_TBINS,), 0.003), "flat-high": torch.full((N_TBINS,), 0.3)}.get(
        shape, torch.full((N_TBINS,), 0.02)
    )
    if shape == "spike":
        phi[20] = 1.5
    ts = simulate_photon_timestamps(phi, N_PULSES, free_running=False, generator=make_generator(11))
    counts = np.bincount(ts[:, 1].numpy(), minlength=N_TBINS)
    assert _chi_square_p(counts, forward_sync(phi).numpy(), N_PULSES) > P_MIN


# ──────── Stage 3b: single-pixel free-running forward model ────────


def _flat(phi: float) -> torch.Tensor:
    return torch.full((N_TBINS,), phi, dtype=torch.float64)


def test_free_running_forward_zero_dead_time_is_undistorted():
    phi = torch.rand(N_TBINS, generator=make_generator(10))
    np.testing.assert_allclose(forward_free_running(phi, **dead(0)).numpy(), phi.double().numpy())


def test_free_running_forward_unit_dead_time_is_bernoulli_per_bin():
    # With a dead time of one bin the receiver is armed every bin: each occupied bin gives one detection.
    phi = torch.rand(N_TBINS, generator=make_generator(11), dtype=torch.float64)
    np.testing.assert_allclose(forward_free_running(phi, **dead(1)).numpy(), (1 - torch.exp(-phi)).numpy(), rtol=1e-10)


@pytest.mark.parametrize("phi", [0.002, 0.05, 0.5, 5.0])
@pytest.mark.parametrize("dead_bins", [1, 5, 16, 63, 64, 100])  # In bins; 64 equals and 100 exceeds n_tbins
def test_free_running_forward_flat_flux_matches_renewal_rate(phi, dead_bins):
    # Flat flux is a renewal process: every gap is dead_bins + Geometric(p), so the rate per bin is
    # 1 / (dead_bins + (1 - p) / p), identical in every bin up to cycle-phase effects that average out.
    p = 1 - math.exp(-phi)
    out = forward_free_running(_flat(phi), **dead(dead_bins))
    assert out.sum().item() == pytest.approx(N_TBINS / (dead_bins + (1 - p) / p), rel=1e-9)
    assert (out >= 0).all()


def test_free_running_forward_saturating_flux_is_one_detection_per_dead_time():
    out = forward_free_running(_flat(50.0), **dead(10))
    assert out.sum().item() == pytest.approx(N_TBINS / 10, rel=1e-9)


def test_free_running_forward_suppresses_rate_and_handles_edges():
    phi = _flat(0.5)
    assert forward_free_running(phi, **dead(N_TBINS // 2)).sum() < 0.5 * forward_free_running(phi, **dead(0)).sum()
    assert forward_free_running(torch.zeros(N_TBINS), **dead(7)).sum() == 0
    with pytest.raises(ValueError, match="1-D"):
        forward_free_running(phi[None], **dead(4))
    with pytest.raises(ValueError, match="dead_time must be a non-negative"):
        forward_free_running(phi, -1e-9, BIN_WIDTH)
    with pytest.raises(ValueError, match="bin_width"):
        forward_free_running(phi, 1e-9)


def _mc_free_running_counts(phi, dead_bins, n_replicas=30, n_pulses=3000, warmup=10):
    """Per-bin detection counts of independent MC replicas, skipping the armed start-up transient."""
    rows = []
    for seed in range(n_replicas):
        ts = simulate_photon_timestamps(phi.float(), n_pulses, **dead(dead_bins), generator=make_generator(100 + seed))
        ts = ts[ts[:, 0] >= warmup]
        rows.append(np.bincount(ts[:, 1].numpy(), minlength=N_TBINS))
    return np.array(rows), n_pulses - warmup


@pytest.mark.parametrize(
    ("shape", "dead_bins"),
    [("flat", 5), ("flat", 100), ("spike", 12), ("spike", 64), ("bright", 20)],
)
def test_mc_free_running_matches_forward_free_running(shape, dead_bins):
    phi = _flat({"flat": 0.05, "spike": 0.05, "bright": 0.5}[shape])
    if shape == "spike":
        phi[20] += 0.5
    counts, n_cycles = _mc_free_running_counts(phi, dead_bins)
    expected = n_cycles * forward_free_running(phi, **dead(dead_bins)).numpy()
    # Detections within a replica are correlated, so use the spread across independent replicas.
    sem = counts.std(axis=0, ddof=1) / math.sqrt(len(counts))
    z = (counts.mean(axis=0) - expected) / np.maximum(sem, 1e-9)
    assert np.abs(z).max() < 4.5  # 64 bins tested at once
    total_sem = counts.sum(axis=1).std(ddof=1) / math.sqrt(len(counts))
    assert abs(counts.sum(axis=1).mean() - expected.sum()) / total_sem < Z_MAX
