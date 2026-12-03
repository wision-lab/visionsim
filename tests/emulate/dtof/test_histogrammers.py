"""Tests for dToF photon sampling, dead-time and histogramming kernels."""

from __future__ import annotations

import math

import numpy as np
import pytest
import scipy.stats
import torch

from tests.emulate.dtof import N_TBINS, make_generator
from visionsim.emulate.dtof.histogrammers import (
    _sample_arrivals_dense,
    _sample_arrivals_sparse,
    expected_detections,
    simulate_detections,
    simulate_histogram,
    timestamps_to_histogram,
)

# Statistical tests use fixed seeds (deterministic); thresholds come from the statistics, not hand tuning.
Z_MAX = 4.0  # bound on |z| for count tests
P_MIN = 1e-3  # floor on chi-square p-values
N_PULSES = 10_000


def test_occupied_cells_shape_and_range():
    phi = torch.zeros(N_TBINS)
    phi[10] = 2.0
    cells, counts = _sample_arrivals_sparse(phi, 50, generator=make_generator())
    assert cells.dtype == counts.dtype == torch.int64
    assert (counts > 0).all() and (cells.diff() > 0).all()  # sorted, unique, non-empty cells
    assert cells.max() < 50 * N_TBINS
    # A zero-rate bin never receives photons.
    assert (cells % N_TBINS == 10).all()
    assert all(t.numel() == 0 for t in _sample_arrivals_sparse(torch.zeros(N_TBINS), 50))


def test_dense_sampler_occupied_contract():
    phi = torch.full((16,), 2.0)
    cells, counts = _sample_arrivals_dense(phi, 50, generator=make_generator(21))
    assert cells.dtype == counts.dtype == torch.int64
    assert (counts > 0).all() and (cells.diff() > 0).all()
    assert cells.max() < 50 * 16
    again, again_counts = _sample_arrivals_dense(phi, 50, generator=make_generator(21))
    assert torch.equal(cells, again) and torch.equal(counts, again_counts)


def test_timestamps_validation_and_zero_rate():
    phi = torch.zeros(4)
    with pytest.raises(ValueError, match="1-D"):
        simulate_detections(phi[None], 10)
    with pytest.raises(ValueError, match="n_pulses"):
        simulate_detections(phi, 0)
    with pytest.raises(ValueError, match="dead_time_bins"):
        simulate_detections(phi, 10, dead_time_bins=-1)
    with pytest.raises(ValueError, match="dead_time_bins"):
        simulate_detections(phi, 10, dead_time_bins=1.5)
    with pytest.raises(ValueError, match="finite"):
        simulate_detections(torch.tensor([float("nan")]), 10)
    with pytest.raises(ValueError, match="finite"):
        simulate_histogram(torch.tensor([float("nan")]), n_pulses=10)
    assert simulate_detections(phi, 10, generator=make_generator()).shape == (0, 2)


def test_sync_timestamps_single_hit_per_cycle():
    phi = torch.full((N_TBINS,), 0.3)
    ts = simulate_detections(phi, 400, acquisition="synchronous", generator=make_generator(1))
    cycles = ts[:, 0]
    # Synchronous operation records at most one photon per cycle.
    assert cycles.unique().numel() == cycles.numel()
    assert cycles.numel() > 300
    # With a single lit bin, every hit must land there.
    lit = torch.zeros(N_TBINS)
    lit[40] = 0.5
    hits = simulate_detections(lit, 500, acquisition="synchronous", generator=make_generator(3))
    assert hits.numel() > 0 and (hits[:, 1] == 40).all()


def test_sync_ignores_dead_time():
    phi = torch.full((N_TBINS,), 0.2)
    armed = simulate_detections(phi, 200, dead_time_bins=0, acquisition="synchronous", generator=make_generator(2))
    blocked = simulate_detections(phi, 200, dead_time_bins=32, acquisition="synchronous", generator=make_generator(2))
    assert torch.equal(armed, blocked)


def test_free_running_no_dead_time_detects_every_arrival():
    phi = torch.full((N_TBINS,), 0.5)
    ts = simulate_detections(phi, 300, dead_time_bins=0, generator=make_generator(7))
    _, counts = _sample_arrivals_sparse(phi, 300, generator=make_generator(7))
    assert ts.shape[0] == counts.sum()
    # Dead time suppresses detections relative to the free-running count.
    dead = simulate_detections(phi, 300, dead_time_bins=16, generator=make_generator(7))
    assert dead.shape[0] < ts.shape[0]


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
    full = simulate_histogram(phi, n_pulses=200, n_hist_bins=N_TBINS, dead_time_bins=4, generator=make_generator(8))
    rebinned = simulate_histogram(
        phi, n_pulses=200, n_hist_bins=N_TBINS // 4, dead_time_bins=4, generator=make_generator(8)
    )
    assert full.shape == (N_TBINS,) and rebinned.shape == (N_TBINS // 4,)
    assert full.sum() == rebinned.sum()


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
@pytest.mark.parametrize("dead_time", [1, 5, 16, 100])  # 100 exceeds n_tbins
def test_mc_free_running_matches_renewal_rate(phi, dead_time):
    # With flat flux, a detection is followed by the first occupied bin at or after dead_time bins later:
    # the gap is dead_time + Geometric(p), a renewal process with a known mean and variance.
    p = 1 - math.exp(-phi)
    mean_gap, var_gap = dead_time + (1 - p) / p, (1 - p) / p**2
    n_bins = N_PULSES * N_TBINS
    expected, sd = n_bins / mean_gap, math.sqrt(n_bins * var_gap / mean_gap**3)
    ts = simulate_detections(
        torch.full((N_TBINS,), phi), N_PULSES, dead_time_bins=dead_time, generator=make_generator(1)
    )
    assert abs(ts.shape[0] - expected) / sd < Z_MAX


@pytest.mark.parametrize("phi", [0.002, 0.5], ids=["low-flux", "bright"])
def test_mc_zero_dead_time_is_poisson(phi):
    ts = simulate_detections(torch.full((N_TBINS,), phi), N_PULSES, dead_time_bins=0, generator=make_generator(2))
    per_cycle = torch.bincount(ts[:, 0], minlength=N_PULSES).double()
    lam = N_TBINS * phi
    assert abs(per_cycle.mean().item() - lam) / math.sqrt(lam / N_PULSES) < Z_MAX
    # Poisson counts have variance equal to their mean (Fano factor 1).
    fano_sd = math.sqrt((1 / lam + 2) / N_PULSES)
    assert abs(per_cycle.var().item() / per_cycle.mean().item() - 1) / fano_sd < Z_MAX


@pytest.mark.parametrize("dead_time", [1, 10, 64, 100])  # 64 equals and 100 exceeds n_tbins
def test_dead_time_convention_exact_spacing(dead_time):
    # Saturating flux occupies every bin, so the detector re-arms exactly dead_time bins after each
    # detection, across cycle boundaries too: detections are at least dead_time bins apart.
    phi = torch.full((N_TBINS,), 50.0)
    ts = simulate_detections(phi, 300, dead_time_bins=dead_time, generator=make_generator(3))
    g = ts[:, 0] * N_TBINS + ts[:, 1]
    assert g[0] == 0 and (g.diff() == dead_time).all()
    assert torch.equal(ts, simulate_detections(phi, 300, dead_time_bins=dead_time, generator=make_generator(3)))
    # Realistic flux never violates the minimum spacing.
    dim = simulate_detections(torch.full((N_TBINS,), 0.4), 300, dead_time_bins=dead_time, generator=make_generator(4))
    assert (dim[:, 0] * N_TBINS + dim[:, 1]).diff().min() >= dead_time


def test_sync_forward_impulse_detection_probability():
    phi = torch.zeros(N_TBINS, dtype=torch.float64)  # float64 so 0.7 is exact
    phi[5] = 0.7
    out = expected_detections(phi, acquisition="synchronous")
    assert out[5].item() == pytest.approx(1 - math.exp(-0.7), abs=1e-12)
    assert out[:5].sum() == 0 and out[6:].sum() == 0


def test_sync_forward_flat_geometric_detection():
    c = 0.05
    out = expected_detections(torch.full((N_TBINS,), c, dtype=torch.float64), acquisition="synchronous")
    expected = (1 - math.exp(-c)) * np.exp(-c * np.arange(N_TBINS))
    np.testing.assert_allclose(out.numpy(), expected, rtol=1e-12)


def test_sync_forward_sums_to_single_hit_probability():
    phi = torch.rand(N_TBINS, generator=make_generator(9)) * 0.3
    assert expected_detections(phi, acquisition="synchronous").sum().item() == pytest.approx(
        1 - math.exp(-phi.double().sum().item()), rel=1e-12
    )


def test_sync_forward_low_flux_is_the_transient():
    phi = torch.rand(N_TBINS, generator=make_generator(5)) * 1e-6
    np.testing.assert_allclose(
        expected_detections(phi, acquisition="synchronous").numpy(), phi.double().numpy(), rtol=1e-4
    )


def test_sync_forward_matches_independent_coates_and_validates():
    phi = torch.rand(N_TBINS, generator=make_generator(6))
    np.testing.assert_allclose(
        expected_detections(phi, acquisition="synchronous").numpy(), _coates(phi.double().numpy()), rtol=1e-10
    )
    assert expected_detections(torch.zeros(N_TBINS), acquisition="synchronous").sum() == 0
    with pytest.raises(ValueError, match="1-D"):
        expected_detections(phi[None], acquisition="synchronous")
    with pytest.raises(ValueError, match="finite"):
        expected_detections(torch.tensor([float("nan")]), acquisition="synchronous")


@pytest.mark.parametrize("shape", ["flat-low", "flat-high", "spike"])
def test_mc_sync_matches_expected_sync(shape):
    phi = {"flat-low": torch.full((N_TBINS,), 0.003), "flat-high": torch.full((N_TBINS,), 0.3)}.get(
        shape, torch.full((N_TBINS,), 0.02)
    )
    if shape == "spike":
        phi[20] = 1.5
    ts = simulate_detections(phi, N_PULSES, acquisition="synchronous", generator=make_generator(11))
    counts = np.bincount(ts[:, 1].numpy(), minlength=N_TBINS)
    assert _chi_square_p(counts, expected_detections(phi, acquisition="synchronous").numpy(), N_PULSES) > P_MIN


def _flat(phi: float) -> torch.Tensor:
    return torch.full((N_TBINS,), phi, dtype=torch.float64)


def test_free_running_forward_zero_dead_time_is_undistorted():
    phi = torch.rand(N_TBINS, generator=make_generator(10))
    np.testing.assert_allclose(
        expected_detections(phi, acquisition="free-running", dead_time_bins=0).numpy(), phi.double().numpy()
    )


def test_free_running_forward_unit_dead_time_is_bernoulli_per_bin():
    # With dead_time_bins == 1 the receiver is armed every bin: each occupied bin gives one detection.
    phi = torch.rand(N_TBINS, generator=make_generator(11), dtype=torch.float64)
    np.testing.assert_allclose(
        expected_detections(phi, acquisition="free-running", dead_time_bins=1).numpy(),
        (1 - torch.exp(-phi)).numpy(),
        rtol=1e-10,
    )


@pytest.mark.parametrize("phi", [0.002, 0.05, 0.5, 5.0])
@pytest.mark.parametrize("dead_time", [1, 5, 16, 63, 64, 100])  # 64 equals and 100 exceeds n_tbins
def test_free_running_forward_flat_flux_matches_renewal_rate(phi, dead_time):
    # Flat flux is a renewal process: every gap is dead_time + Geometric(p), so the rate per bin is
    # 1 / (dead_time + (1 - p) / p), identical in every bin up to cycle-phase effects that average out.
    p = 1 - math.exp(-phi)
    out = expected_detections(_flat(phi), acquisition="free-running", dead_time_bins=dead_time)
    assert out.sum().item() == pytest.approx(N_TBINS / (dead_time + (1 - p) / p), rel=1e-9)
    assert (out >= 0).all()


def test_free_running_forward_saturating_flux_is_one_detection_per_dead_time():
    out = expected_detections(_flat(50.0), acquisition="free-running", dead_time_bins=10)
    assert out.sum().item() == pytest.approx(N_TBINS / 10, rel=1e-9)


def test_free_running_forward_suppresses_rate_and_handles_edges():
    phi = _flat(0.5)
    assert (
        expected_detections(phi, acquisition="free-running", dead_time_bins=N_TBINS // 2).sum()
        < 0.5 * expected_detections(phi, acquisition="free-running", dead_time_bins=0).sum()
    )
    assert expected_detections(torch.zeros(N_TBINS), acquisition="free-running", dead_time_bins=7).sum() == 0
    with pytest.raises(ValueError, match="1-D"):
        expected_detections(phi[None], acquisition="free-running", dead_time_bins=4)
    with pytest.raises(ValueError, match="dead_time_bins"):
        expected_detections(phi, acquisition="free-running", dead_time_bins=-1)
    with pytest.raises(ValueError, match="dead_time_bins"):
        expected_detections(phi, acquisition="free-running", dead_time_bins=2.5)
    with pytest.raises(ValueError, match="finite"):
        expected_detections(torch.tensor([float("inf")]), acquisition="free-running", dead_time_bins=4)


def _mc_free_running_counts(phi, dead_time, n_replicas=30, n_pulses=3000, warmup=10):
    """Per-bin detection counts of independent MC replicas, skipping the armed start-up transient."""
    rows = []
    for seed in range(n_replicas):
        ts = simulate_detections(phi.float(), n_pulses, dead_time_bins=dead_time, generator=make_generator(100 + seed))
        ts = ts[ts[:, 0] >= warmup]
        rows.append(np.bincount(ts[:, 1].numpy(), minlength=N_TBINS))
    return np.array(rows), n_pulses - warmup


@pytest.mark.parametrize(
    ("shape", "dead_time"),
    [("flat", 5), ("flat", 100), ("spike", 12), ("spike", 64), ("bright", 20), ("saturated", 10)],
)
def test_mc_free_running_matches_expected_free_running(shape, dead_time):
    phi = _flat({"flat": 0.05, "spike": 0.05, "bright": 0.5, "saturated": 2.0}[shape])
    if shape == "spike":
        phi[20] += 0.5
    counts, n_cycles = _mc_free_running_counts(phi, dead_time)
    expected = n_cycles * expected_detections(phi, acquisition="free-running", dead_time_bins=dead_time).numpy()
    # Detections within a replica are correlated, so use the spread across independent replicas.
    sem = counts.std(axis=0, ddof=1) / math.sqrt(len(counts))
    z = (counts.mean(axis=0) - expected) / np.maximum(sem, 1e-9)
    assert np.abs(z).max() < 4.5  # 64 bins tested at once
    total_sem = counts.sum(axis=1).std(ddof=1) / math.sqrt(len(counts))
    assert abs(counts.sum(axis=1).mean() - expected.sum()) / total_sem < Z_MAX
