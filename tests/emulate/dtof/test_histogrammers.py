"""Tests for dToF photon sampling, dead-time and histogramming kernels."""

from __future__ import annotations

import logging
import math

import numpy as np
import pytest
import scipy.stats
import torch

import visionsim.emulate.dtof.histogrammers as h
from tests.emulate.dtof import BIN_WIDTH, N_TBINS, dead, make_generator
from visionsim.emulate.dtof.histogrammers import (
    _bin_counts,
    _detect_arrivals,
    _sample_arrivals,
    _sample_arrivals_batched,
    _sample_arrivals_dense,
    _sample_arrivals_sparse,
    dead_time_to_bins,
    expected_detections,
    simulate_detections,
    simulate_histogram,
    timestamps_to_histogram,
)

# Statistical tests use fixed seeds (deterministic); thresholds come from the statistics, not hand tuning.
Z_MAX = 4.0  # bound on |z| for count tests
P_MIN = 1e-3  # floor on chi-square p-values
N_PULSES = 10_000


def test_occupied_bins_shape_and_range():
    phi = torch.zeros(N_TBINS)
    phi[10] = 2.0
    arrivals, counts = _sample_arrivals_sparse(phi, 50, generator=make_generator())
    assert arrivals.dtype == counts.dtype == torch.int64
    assert (counts > 0).all() and (arrivals.diff() > 0).all()  # sorted, unique, non-empty arrival bins
    assert arrivals.max() < 50 * N_TBINS
    # A zero-rate bin never receives photons.
    assert (arrivals % N_TBINS == 10).all()
    assert all(t.numel() == 0 for t in _sample_arrivals(torch.zeros(N_TBINS), 50))


def test_dense_sampler_occupied_contract():
    phi = torch.full((16,), 2.0)
    arrivals, counts = _sample_arrivals_dense(phi, 50, generator=make_generator(21))
    assert arrivals.dtype == counts.dtype == torch.int64
    assert (counts > 0).all() and (arrivals.diff() > 0).all()
    assert arrivals.max() < 50 * 16
    again, again_counts = _sample_arrivals_dense(phi, 50, generator=make_generator(21))
    assert torch.equal(arrivals, again) and torch.equal(counts, again_counts)


def test_timestamps_validation_and_zero_rate():
    phi = torch.zeros(4)
    with pytest.raises(ValueError, match="1-D"):
        simulate_detections(phi[None], 10)
    with pytest.raises(ValueError, match="n_pulses"):
        simulate_detections(phi, 0)
    with pytest.raises(ValueError, match="dead_time"):
        simulate_detections(phi, 10, dead_time=-1.0, bin_width=BIN_WIDTH)
    with pytest.raises(ValueError, match="bin_width"):
        simulate_detections(phi, 10, dead_time=BIN_WIDTH)
    with pytest.raises(ValueError, match="finite"):
        simulate_detections(torch.tensor([float("nan")]), 10)
    with pytest.raises(ValueError, match="finite"):
        simulate_histogram(torch.tensor([float("nan")]), n_pulses=10)
    assert simulate_detections(phi, 10, generator=make_generator()).shape == (0, 2)


def test_dead_time_to_bins_exact_multiples_do_not_warn(caplog):
    with caplog.at_level(logging.WARNING):
        assert dead_time_to_bins(10e-9, 0.1e-9) == 100
        assert dead_time_to_bins(0.3e-9, 0.1e-9) == 3  # 0.3 / 0.1 is not exactly 3 in floating point
        assert dead_time_to_bins(0.0, None) == 0  # no dead time needs no bin width
    assert "rounding" not in caplog.text


def test_dead_time_to_bins_rounds_and_warns(caplog):
    with caplog.at_level(logging.WARNING):
        assert dead_time_to_bins(1.04e-9, 0.1e-9) == 10
        assert "rounding to 10 bins" in caplog.text
        caplog.clear()
        assert dead_time_to_bins(0.04e-9, 0.1e-9) == 0  # shorter than half a bin: no dead time
        assert "rounding to 0 bins" in caplog.text


def test_dead_time_to_bins_validation():
    for bad in (-1e-9, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="dead_time must be a non-negative"):
            dead_time_to_bins(bad, 0.1e-9)
    for bad_width in (None, 0.0, -0.1e-9):
        with pytest.raises(ValueError, match="bin_width"):
            dead_time_to_bins(1e-9, bad_width)


def test_sync_needs_no_bin_width_for_dead_time(caplog):
    phi = torch.full((N_TBINS,), 0.1)
    with caplog.at_level(logging.WARNING):
        ts = simulate_detections(phi, 50, dead_time=1e-9, acquisition="synchronous", generator=make_generator(31))
    assert ts.shape[0] > 0
    assert "rounding" not in caplog.text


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
    armed = simulate_detections(phi, 200, **dead(0), acquisition="synchronous", generator=make_generator(2))
    blocked = simulate_detections(phi, 200, **dead(32), acquisition="synchronous", generator=make_generator(2))
    assert torch.equal(armed, blocked)


def test_free_running_no_dead_time_detects_every_arrival():
    phi = torch.full((N_TBINS,), 0.5)
    ts = simulate_detections(phi, 300, **dead(0), generator=make_generator(7))
    _, counts = _sample_arrivals_sparse(phi, 300, generator=make_generator(7))
    assert ts.shape[0] == counts.sum()
    # Dead time suppresses detections relative to the free-running count.
    blocked = simulate_detections(phi, 300, **dead(16), generator=make_generator(7))
    assert blocked.shape[0] < ts.shape[0]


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
    full = simulate_histogram(phi, n_pulses=200, n_hist_bins=N_TBINS, **dead(4), generator=make_generator(8))
    rebinned = simulate_histogram(phi, n_pulses=200, n_hist_bins=N_TBINS // 4, **dead(4), generator=make_generator(8))
    assert full.shape == (N_TBINS,) and rebinned.shape == (N_TBINS // 4,)
    assert full.sum() == rebinned.sum()


def _serial_walk(occupied: np.ndarray, n_tbins: int, dead_time: int) -> tuple[np.ndarray, np.ndarray]:
    """Reference greedy scan of one pixel's arrival bins."""
    kept, t_armed = [], -1
    for g in occupied:
        if g >= t_armed:
            kept.append(int(g))
            t_armed = int(g) + dead_time
    flat = np.array(kept, dtype=np.int64)
    return flat // n_tbins, flat % n_tbins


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
    ts = simulate_detections(torch.full((N_TBINS,), phi), N_PULSES, **dead(dead_time), generator=make_generator(1))
    assert abs(ts.shape[0] - expected) / sd < Z_MAX


@pytest.mark.parametrize("phi", [0.002, 0.5], ids=["low-flux", "bright"])
def test_mc_zero_dead_time_is_poisson(phi):
    ts = simulate_detections(torch.full((N_TBINS,), phi), N_PULSES, **dead(0), generator=make_generator(2))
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
    ts = simulate_detections(phi, 300, **dead(dead_time), generator=make_generator(3))
    g = ts[:, 0] * N_TBINS + ts[:, 1]
    assert g[0] == 0 and (g.diff() == dead_time).all()
    assert torch.equal(ts, simulate_detections(phi, 300, **dead(dead_time), generator=make_generator(3)))
    # Realistic flux never violates the minimum spacing.
    dim = simulate_detections(torch.full((N_TBINS,), 0.4), 300, **dead(dead_time), generator=make_generator(4))
    assert (dim[:, 0] * N_TBINS + dim[:, 1]).diff().min() >= dead_time


def test_sync_forward_impulse_detection_probability():
    phi = torch.zeros(N_TBINS, dtype=torch.float64)  # float64 so 0.7 is exact
    phi[5] = 0.7
    out = expected_detections(phi, acquisition="synchronous")
    assert out[5].item() == pytest.approx(1 - math.exp(-0.7), abs=2e-6)
    assert out[:5].sum() == 0 and out[6:].sum() == 0


def test_sync_forward_flat_geometric_detection():
    c = 0.05
    out = expected_detections(torch.full((N_TBINS,), c, dtype=torch.float64), acquisition="synchronous")
    expected = (1 - math.exp(-c)) * np.exp(-c * np.arange(N_TBINS))
    np.testing.assert_allclose(out.numpy(), expected, rtol=1e-5)


def test_sync_forward_sums_to_single_hit_probability():
    phi = torch.rand(N_TBINS, generator=make_generator(9)) * 0.3
    assert expected_detections(phi, acquisition="synchronous").sum().item() == pytest.approx(
        1 - math.exp(-phi.double().sum().item()), rel=1e-5
    )


def test_sync_forward_low_flux_is_the_transient():
    phi = torch.rand(N_TBINS, generator=make_generator(5)) * 1e-6
    np.testing.assert_allclose(
        expected_detections(phi, acquisition="synchronous").numpy(), phi.double().numpy(), rtol=1e-4
    )


def test_sync_forward_matches_independent_coates_and_validates():
    phi = torch.rand(N_TBINS, generator=make_generator(6))
    np.testing.assert_allclose(
        expected_detections(phi, acquisition="synchronous").numpy(), _coates(phi.double().numpy()), rtol=1e-5
    )
    assert expected_detections(torch.zeros(N_TBINS), acquisition="synchronous").sum() == 0
    with pytest.raises(ValueError, match="1-D or 2-D"):
        expected_detections(phi[None, None], acquisition="synchronous")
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
    np.testing.assert_allclose(expected_detections(phi, acquisition="free-running", **dead(0)).numpy(), phi.numpy())


def test_free_running_forward_unit_dead_time_is_bernoulli_per_bin():
    # With one bin of dead time the receiver is armed every bin: each occupied bin gives one detection.
    phi = torch.rand(N_TBINS, generator=make_generator(11), dtype=torch.float64)
    np.testing.assert_allclose(
        expected_detections(phi, acquisition="free-running", **dead(1)).numpy(),
        (1 - torch.exp(-phi.float())).numpy(),
        rtol=1e-5,
    )


@pytest.mark.parametrize("phi", [0.002, 0.05, 0.5, 5.0])
@pytest.mark.parametrize("dead_time", [1, 5, 16, 63, 64, 100])  # 64 equals and 100 exceeds n_tbins
def test_free_running_forward_flat_flux_matches_renewal_rate(phi, dead_time):
    # Flat flux is a renewal process: every gap is dead_time + Geometric(p), so the rate per bin is
    # 1 / (dead_time + (1 - p) / p), identical in every bin up to cycle-phase effects that average out.
    p = 1 - math.exp(-phi)
    out = expected_detections(_flat(phi), acquisition="free-running", **dead(dead_time))
    assert out.sum().item() == pytest.approx(N_TBINS / (dead_time + (1 - p) / p), rel=1e-4)
    assert (out >= 0).all()


def test_free_running_forward_saturating_flux_is_one_detection_per_dead_time():
    out = expected_detections(_flat(50.0), acquisition="free-running", **dead(10))
    assert out.sum().item() == pytest.approx(N_TBINS / 10, rel=1e-4)


def test_free_running_forward_suppresses_rate_and_handles_edges():
    phi = _flat(0.5)
    assert (
        expected_detections(phi, acquisition="free-running", **dead(N_TBINS // 2)).sum()
        < 0.5 * expected_detections(phi, acquisition="free-running", **dead(0)).sum()
    )
    assert expected_detections(torch.zeros(N_TBINS), acquisition="free-running", **dead(7)).sum() == 0
    with pytest.raises(ValueError, match="1-D or 2-D"):
        expected_detections(phi[None, None], acquisition="free-running", **dead(4))
    with pytest.raises(ValueError, match="dead_time"):
        expected_detections(phi, acquisition="free-running", dead_time=-1.0, bin_width=BIN_WIDTH)
    with pytest.raises(ValueError, match="bin_width"):
        expected_detections(phi, acquisition="free-running", dead_time=BIN_WIDTH)
    with pytest.raises(ValueError, match="finite"):
        expected_detections(torch.tensor([float("inf")]), acquisition="free-running", **dead(4))


def _mc_free_running_counts(phi, dead_time, n_replicas=30, n_pulses=3000, warmup=10):
    """Per-bin detection counts of independent MC replicas, skipping the armed start-up transient."""
    rows = []
    for seed in range(n_replicas):
        ts = simulate_detections(phi.float(), n_pulses, **dead(dead_time), generator=make_generator(100 + seed))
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
    expected = n_cycles * expected_detections(phi, acquisition="free-running", **dead(dead_time)).numpy()
    # Detections within a replica are correlated, so use the spread across independent replicas.
    sem = counts.std(axis=0, ddof=1) / math.sqrt(len(counts))
    z = (counts.mean(axis=0) - expected) / np.maximum(sem, 1e-9)
    assert np.abs(z).max() < 4.5  # 64 bins tested at once
    total_sem = counts.sum(axis=1).std(ddof=1) / math.sqrt(len(counts))
    assert abs(counts.sum(axis=1).mean() - expected.sum()) / total_sem < Z_MAX


def test_expected_detections_batched_matches_rows():
    rates = torch.rand(4, N_TBINS, generator=make_generator(12), dtype=torch.float64) * 0.3
    for acquisition in ("free-running", "synchronous"):
        batched = expected_detections(rates, acquisition=acquisition, **dead(5))
        rows = torch.stack([expected_detections(row, acquisition=acquisition, **dead(5)) for row in rates])
        torch.testing.assert_close(batched, rows)


def test_batched_sync_histograms_match_expected():
    rates = _flat(0.05).unsqueeze(0).repeat(3, 1)
    rates[1] = _flat(0.1)
    rates[2, 10:20] += 0.2
    n_pulses, n_hist_bins, replicas = 2000, 16, 30
    hist = torch.stack(
        [
            simulate_histogram(
                rates,
                n_pulses=n_pulses,
                n_hist_bins=n_hist_bins,
                acquisition="synchronous",
                generator=make_generator(300 + seed),
            )
            for seed in range(replicas)
        ]
    ).numpy()
    assert hist.shape == (replicas, 3, n_hist_bins)
    assert np.all(hist == np.floor(hist)) and np.all(hist.sum(axis=-1) <= n_pulses)

    expected = n_pulses * expected_detections(rates, acquisition="synchronous")
    expected = expected.reshape(3, n_hist_bins, -1).sum(dim=-1).numpy()
    sem = hist.std(axis=0, ddof=1) / math.sqrt(replicas)
    z = (hist.mean(axis=0) - expected) / np.maximum(sem, 1e-9)
    assert np.abs(z).max() < 4.5


def test_batched_free_running_histograms_match_expected():
    rates = _flat(0.05).unsqueeze(0).repeat(3, 1)
    rates[1] = _flat(0.1)
    rates[2, 10:20] += 0.2
    n_pulses, n_hist_bins, replicas = 1000, 16, 20
    for dead_time in (0, 5):
        hist = torch.stack(
            [
                simulate_histogram(
                    rates,
                    n_pulses=n_pulses,
                    n_hist_bins=n_hist_bins,
                    acquisition="free-running",
                    **dead(dead_time),
                    generator=make_generator(500 + seed),
                )
                for seed in range(replicas)
            ]
        ).numpy()
        expected = n_pulses * expected_detections(rates, acquisition="free-running", **dead(dead_time))
        expected = expected.reshape(3, n_hist_bins, -1).sum(dim=-1).numpy()
        sem = hist.std(axis=0, ddof=1) / math.sqrt(replicas)
        z = (hist.mean(axis=0) - expected) / np.maximum(sem, 1e-9)
        assert np.abs(z).max() < 4.5, dead_time


def test_batched_free_running_histograms_handle_dead_time_beyond_period():
    rates = _flat(0.1).unsqueeze(0).repeat(2, 1)
    n_pulses, dead_time = 500, 100
    hist = simulate_histogram(
        rates,
        n_pulses=n_pulses,
        n_hist_bins=16,
        acquisition="free-running",
        **dead(dead_time),
        generator=make_generator(9),
    )
    assert np.all(hist.numpy() == np.floor(hist.numpy()))
    expected = n_pulses * expected_detections(rates, acquisition="free-running", **dead(dead_time)).reshape(
        2, 16, -1
    ).sum(dim=-1)
    assert np.allclose(hist.numpy().sum(axis=-1), expected.numpy().sum(axis=-1), rtol=0.05)


@pytest.mark.parametrize(("n_pixels", "dead_time"), [(1, 1), (1, 10), (8, 1), (8, 5), (8, 64), (8, 5000)])
def test_batched_dead_time_walk_matches_sequential(n_pixels, dead_time):
    n_tbins, n_pulses, per_pixel = 64, 20, 30
    generator = make_generator(77)
    pixel, flat, counts, ref = [], [], [], []
    for p in range(n_pixels):
        g = torch.randperm(n_pulses * n_tbins, generator=generator)[:per_pixel].sort().values
        c = torch.randint(1, 3, (per_pixel,), generator=generator)
        pixel.append(torch.full((per_pixel,), p))
        flat.append(g)
        counts.append(c)
        if dead_time == 0:
            ref.append((torch.full((int(c.sum()),), p), torch.repeat_interleave(g, c)))
        else:
            cyc, bns = _serial_walk(g.numpy(), n_tbins, dead_time)
            ref.append((torch.from_numpy(np.full(cyc.shape, p)), torch.from_numpy(cyc * n_tbins + bns)))

    pixel, flat, counts = torch.cat(pixel), torch.cat(flat), torch.cat(counts)
    det_pixel, det_flat = _detect_arrivals(
        pixel,
        flat,
        counts,
        n_pulses=n_pulses,
        n_tbins=n_tbins,
        acquisition="free-running",
        dead_time_bins=dead_time,
    )
    got = torch.sort(det_pixel * (n_pulses * n_tbins) + det_flat).values.numpy()
    want = np.sort(np.concatenate([p.numpy() * (n_pulses * n_tbins) + f.numpy() for p, f in ref]))
    np.testing.assert_array_equal(got, want)


def _fixed_arrivals():
    t_bins, n_pulses = 16, 4
    arrivals = [
        [0, 1, 15, 16, 17, 33, 34, 35, 63],
        [2, 3, 18, 19, 20, 50],
        [0, 8, 9, 10, 31, 32, 47, 48],
    ]
    pixel = torch.cat([torch.full((len(c),), p, dtype=torch.int64) for p, c in enumerate(arrivals)])
    flat = torch.cat([torch.tensor(c, dtype=torch.int64) for c in arrivals])
    counts = torch.randint(1, 3, (flat.numel(),), generator=make_generator(41))
    return pixel, flat, counts, t_bins, n_pulses


def _reference_hist(pixel, flat, counts, t_bins, n_pulses, n_hist_bins, dead_time, synchronous):
    n_pixels = int(pixel.max()) + 1
    out = torch.zeros(n_pixels, n_hist_bins)
    for p in range(n_pixels):
        sel = pixel == p
        g, c = flat[sel], counts[sel]
        if synchronous:
            cyc = g // t_bins
            first = torch.ones_like(cyc, dtype=torch.bool)
            first[1:] = cyc[1:] != cyc[:-1]
            det = g[first]
        elif dead_time == 0:
            det = torch.repeat_interleave(g, c)
        else:
            t_armed, kept = -1, []
            for arrival in g.tolist():
                if arrival >= t_armed:
                    kept.append(arrival)
                    t_armed = arrival + dead_time
            det = torch.tensor(kept, dtype=torch.int64)
        b = det % t_bins // (t_bins // n_hist_bins)
        out[p] = torch.bincount(b, minlength=n_hist_bins)[:n_hist_bins]
    return out


@pytest.mark.parametrize("synchronous", [False, True])
@pytest.mark.parametrize("dead_time", [0, 1, 5, 50])
def test_histogram_paths_agree_on_fixed_arrivals(monkeypatch, synchronous, dead_time):
    pixel, flat, counts, t_bins, n_pulses = _fixed_arrivals()
    n_pixels = int(pixel.max()) + 1
    n_hist_bins = 4
    monkeypatch.setattr(h, "_sample_arrivals", lambda rates, pulses, generator=None: (pixel, flat, counts))
    rates = torch.zeros(n_pixels, t_bins)

    expected = _reference_hist(pixel, flat, counts, t_bins, n_pulses, n_hist_bins, dead_time, synchronous)
    got = simulate_histogram(
        rates,
        n_pulses=n_pulses,
        n_hist_bins=n_hist_bins,
        acquisition="synchronous" if synchronous else "free-running",
        **dead(dead_time),
        generator=make_generator(1),
    )
    assert torch.equal(got, expected)


def test_single_pixel_histogram_path_matches_timestamps(monkeypatch):
    _, flat, counts, t_bins, n_pulses = _fixed_arrivals()
    flat, counts = flat[:8], counts[:8]
    monkeypatch.setattr(
        h, "_sample_arrivals", lambda rates, pulses, generator=None: (torch.zeros_like(flat), flat, counts)
    )
    rates = torch.zeros(t_bins)
    for synchronous in (False, True):
        kwargs = {"acquisition": "synchronous"} if synchronous else dead(5)
        ts = simulate_detections(rates, n_pulses, **kwargs)
        expected = timestamps_to_histogram(ts, t_bins, 4)
        got = simulate_histogram(
            rates,
            n_pulses=n_pulses,
            n_hist_bins=4,
            acquisition="synchronous" if synchronous else "free-running",
            **dead(5),
            generator=make_generator(2),
        )
        assert torch.equal(got, expected)


def test_histogram_rebin_paths_agree():
    t_bins, n_hist_bins = 16, 4
    ts = torch.tensor([[0, 0], [0, 1], [1, 15], [2, 7], [3, 7]], dtype=torch.int64)
    flat = ts[:, 0] * t_bins + ts[:, 1]
    expected = timestamps_to_histogram(ts, t_bins, n_hist_bins)
    got = _bin_counts(torch.zeros(ts.shape[0], dtype=torch.int64), flat % t_bins, t_bins, n_hist_bins, 1)[0]
    assert torch.equal(got, expected)


@pytest.mark.parametrize("rates_value", [0.02, 2.0])
def test_sampler_paths_have_same_distribution(rates_value):
    t_bins, n_pulses, replicas = 64, 200, 20
    rates = torch.full((t_bins,), rates_value)
    expected = n_pulses * rates.numpy()
    sums_1d, sums_2d = [], []
    bins_2d = []
    for seed in range(replicas):
        _, arrivals, counts = _sample_arrivals(rates, n_pulses, generator=make_generator(seed))
        flat_1d = torch.repeat_interleave(arrivals, counts)
        sums_1d.append(flat_1d.numel())
        pixel, flat_2d, counts_2d = _sample_arrivals_batched(
            rates.unsqueeze(0), n_pulses, generator=make_generator(seed)
        )
        assert pixel.numel() == flat_2d.numel() and set(pixel.tolist()) == {0}
        expanded = torch.repeat_interleave(flat_2d, counts_2d)
        sums_2d.append(expanded.numel())
        bins_2d.append(torch.bincount(expanded % t_bins, minlength=t_bins).numpy())

    lam = n_pulses * rates.sum().item()
    sem = math.sqrt(lam / replicas)
    assert abs(np.mean(sums_1d) - lam) < 4.5 * sem
    assert abs(np.mean(sums_2d) - lam) < 4.5 * sem
    bins = np.mean(bins_2d, axis=0)
    bin_sem = np.sqrt(bins / replicas).clip(min=1e-9)
    assert np.max(np.abs(bins - expected) / bin_sem) < 4.5


def test_simulate_histogram_single_and_batched_shapes():
    rates = _flat(0.05)
    for acquisition, dead_time in (("synchronous", 5), ("free-running", 0), ("free-running", 5)):
        one = simulate_histogram(
            rates,
            n_pulses=300,
            n_hist_bins=8,
            acquisition=acquisition,
            **dead(dead_time),
            generator=make_generator(6),
        )
        batch = simulate_histogram(
            rates.unsqueeze(0),
            n_pulses=300,
            n_hist_bins=8,
            acquisition=acquisition,
            **dead(dead_time),
            generator=make_generator(6),
        )
        assert one.shape == (8,)
        assert batch.shape == (1, 8)
        assert torch.equal(one, batch[0])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
@pytest.mark.parametrize("acquisition", ["free-running", "synchronous"])
def test_histogram_paths_match_across_devices(monkeypatch, acquisition):
    pixel, flat, counts, t_bins, n_pulses = _fixed_arrivals()
    n_hist_bins = 4

    def fake(rates, pulses, generator=None):
        return pixel.to(rates.device), flat.to(rates.device), counts.to(rates.device)

    monkeypatch.setattr(h, "_sample_arrivals", fake)
    rates = torch.zeros(int(pixel.max()) + 1, t_bins)
    kwargs = {
        "n_pulses": n_pulses,
        "n_hist_bins": n_hist_bins,
        "acquisition": acquisition,
        **dead(5),
    }
    cpu = simulate_histogram(rates, generator=make_generator(7), **kwargs)
    gpu = simulate_histogram(rates.cuda(), generator=torch.Generator(device="cuda").manual_seed(7), **kwargs)
    assert torch.equal(cpu, gpu.cpu())
