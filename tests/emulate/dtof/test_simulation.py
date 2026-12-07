"""Tests for scene-level dToF transient generation and emulation.

Tests cover single-pixel photon arrival rates (transients) and the scene-level readout.
"""

from __future__ import annotations

import logging
import math

import numpy as np
import pytest
import scipy.constants
import torch

from tests.emulate.dtof import make_generator
from visionsim.emulate.dtof import (
    ToFGeometry,
    apply_irf,
    calculate_transients,
    emulate_dtof,
    expected_detections,
    make_irf,
    simulate_histogram,
)

_GEOMETRY_KEYS = ("n_time_bins", "bin_width", "min_depth", "max_depth", "period_s")


def _tof_geometry(kwargs):
    geometry = {k: kwargs.pop(k) for k in _GEOMETRY_KEYS if k in kwargs}
    if geometry.get("max_depth") is not None:
        return ToFGeometry.from_depth_range(**geometry)
    if geometry.get("period_s") is not None:
        return ToFGeometry.from_period(**geometry)
    return ToFGeometry.from_bins(
        n_time_bins=geometry.get("n_time_bins"),
        bin_width=geometry.get("bin_width"),
        min_depth=geometry.get("min_depth", 0.0),
    )


def _transients(*args, **kwargs):
    return calculate_transients(*args, geometry=_tof_geometry(kwargs), **kwargs)


def _emulate(*args, **kwargs):
    dead_time_bins = kwargs.pop("dead_time_bins", None)
    geometry = _tof_geometry(kwargs)
    if dead_time_bins is not None:
        kwargs["dead_time"] = dead_time_bins * geometry.bin_width_s
    return emulate_dtof(*args, geometry=geometry, **kwargs)


def test_transient_impulse_bin_and_amplitude():
    depth = np.array([[2.5]])
    albedo = np.array([[0.5]])
    tr = _transients(
        depth,
        albedo,
        n_time_bins=100,
        max_depth=10.0,
        signal_photons=2.0,
        ambient_photons=0.0,
        reference_depth=None,
    )
    assert tr.shape == (1, 100)
    assert tr[0, 25].item() == pytest.approx(2.0 * 0.5)


def test_transient_ambient_scene_calibration():
    depth = np.full((1, 2), 5.0)
    albedo = np.zeros((1, 2))
    ambient = np.array([[1.0, 3.0]])  # mean-normalized weights: 0.5 and 1.5
    tr = _transients(
        depth, albedo, ambient=ambient, n_time_bins=10, max_depth=10.0, signal_photons=1.0, ambient_photons=4.0
    )
    assert tr.shape == (2, 10)
    # Albedo zero: ambient only, flat across the period, scene-average ambient_photons.
    assert (tr[0] == tr[0, 0]).all() and (tr[1] == tr[1, 0]).all()
    assert tr[0].sum().item() == pytest.approx(4.0 * 0.5)
    assert tr[1].sum().item() == pytest.approx(4.0 * 1.5)


def test_transient_scalar_ambient_broadcasts_over_scene():
    depth = np.full((2, 2), 5.0)
    albedo = np.full((2, 2), 0.5)
    uniform = _transients(depth, albedo, n_time_bins=8, max_depth=10.0, signal_photons=1.0, ambient_photons=2.0)
    for scalar in (0.7, 3.0):
        tr = _transients(
            depth, albedo, ambient=scalar, n_time_bins=8, max_depth=10.0, signal_photons=1.0, ambient_photons=2.0
        )
        assert torch.equal(tr, uniform)
    with pytest.raises(ValueError, match="reference_depth"):
        _transients(np.zeros((1, 1)), np.zeros((1, 1)), n_time_bins=4, max_depth=10.0, reference_depth=0.0)
    with pytest.raises(ValueError, match="positive mean"):
        _transients(depth, albedo, ambient=0.0, n_time_bins=8, max_depth=10.0)


def test_transient_depth_wraps_over_max_depth():
    depth = np.array([[12.8]])  # aliases to 2.8 m within the 10 m period
    albedo = np.array([[1.0]])
    tr = _transients(
        depth,
        albedo,
        n_time_bins=10,
        max_depth=10.0,
        signal_photons=1.0,
        ambient_photons=0.0,
        reference_depth=None,
    )
    assert tr[0, 2].item() == pytest.approx(1.0)
    assert tr[0].sum() == pytest.approx(1.0)


def test_transient_gated_window_records_only_window():
    depth = np.array([[3.0, 13.0, 21.0, 22.0]])
    albedo = np.ones((1, 4))
    tr = _transients(
        depth,
        albedo,
        n_time_bins=10,
        min_depth=2.0,
        max_depth=12.0,
        period_s=PERIOD_20M,
        signal_photons=1.0,
        ambient_photons=0.0,
        reference_depth=None,
    )
    # Gate covers 2-12 m of a 20 m unambiguous range: the 3 m return lands in bin 1 and the
    # 22 m return aliases back to 2 m; 13 m and 21 m fall outside the gate and are dropped.
    assert tr.shape == (4, 10)
    assert tr[0, 1].item() == pytest.approx(1.0)
    assert tr[1].sum().item() == 0
    assert tr[2].sum().item() == 0
    assert tr[3, 0].item() == pytest.approx(1.0)


def test_transient_gated_window_records_ambient_fraction():
    depth = np.full((1, 1), 5.0)
    tr = _transients(
        depth,
        np.zeros((1, 1)),
        n_time_bins=10,
        min_depth=2.0,
        max_depth=12.0,
        period_s=PERIOD_20M,
        signal_photons=0.0,
        ambient_photons=4.0,
    )
    # Ten of twenty period bins are inside the gate.
    assert tr[0, 0].item() == pytest.approx(0.2)
    assert tr.sum().item() == pytest.approx(2.0)


def test_transient_gated_window_pulse_crosses_gate_edges():
    bin_time = 2 * 1.0 / C
    tr = _transients(
        np.array([[1.0, 12.0]]),
        np.ones((1, 2)),
        n_time_bins=10,
        min_depth=2.0,
        max_depth=12.0,
        period_s=PERIOD_20M,
        signal_photons=1.0,
        ambient_photons=0.0,
        reference_depth=None,
        pulse_width_s=4 * bin_time,
    )
    # 1 m sits one period bin before the gate start and 12 m one bin past its end; the pulse
    # tails reach into the gate without the bulk of the energy being recorded.
    assert tr[0, 0].item() > 0 and 0 < tr[0].sum().item() < 1.0
    assert tr[1, -1].item() > 0 and 0 < tr[1].sum().item() < 1.0


def test_transient_gated_window_validates_geometry():
    depth, albedo = np.array([2.5]), np.array([1.0])
    with pytest.raises(ValueError, match="exceeds the unambiguous range"):
        _transients(depth, albedo, n_time_bins=10, max_depth=15.0, period_s=2 * 10.0 / C)
    with pytest.raises(ValueError, match="must be an integer"):
        # 20 m of unambiguous range does not tile into 3 m bins.
        _transients(depth, albedo, n_time_bins=3, bin_width=3.0, max_depth=9.0, period_s=PERIOD_20M)


def test_transient_nonfinite_depth_is_ambient_only():
    depth = np.array([[np.inf, 0.0, -1.0]])
    albedo = np.ones((1, 3))
    tr = _transients(depth, albedo, n_time_bins=8, max_depth=10.0, signal_photons=3.0, ambient_photons=2.0)
    assert tr.shape == (3, 8)
    assert (tr == tr[:, :1]).all()
    assert tr[0].sum().item() == pytest.approx(2.0)


def test_transient_signal_falls_off_with_inverse_square_depth():
    # 12.8 m aliases into bin 2 of the 10 m window but is attenuated by its true distance.
    depth = np.array([[2.0, 4.0, 12.8]])
    tr = _transients(
        depth,
        np.ones((1, 3)),
        n_time_bins=10,
        max_depth=10.0,
        signal_photons=1.0,
        ambient_photons=0.0,
        reference_depth=2.0,
    )
    assert tr.max(dim=1).values.tolist() == pytest.approx([1.0, 0.25, (2.0 / 12.8) ** 2])
    # Ambient does not fall off, and None disables the signal falloff.
    ambient = _transients(
        depth, np.zeros((1, 3)), n_time_bins=10, max_depth=10.0, signal_photons=1.0, ambient_photons=2.0
    )
    assert torch.allclose(ambient, torch.full_like(ambient, 0.2))
    flat = _transients(depth, np.ones((1, 3)), n_time_bins=10, max_depth=10.0, ambient_photons=0.0, reference_depth=None)
    assert flat.max(dim=1).values.tolist() == pytest.approx([1.0, 1.0, 1.0])


def test_transient_tiny_depth_is_floored_to_one_bin():
    tr = _transients(
        np.array([[1e-6]]), np.ones((1, 1)), n_time_bins=100, max_depth=10.0, ambient_photons=0.0, reference_depth=1.0
    )
    assert tr.max().item() == pytest.approx((1 / 0.1) ** 2)  # bin width is 0.1 m


def test_transient_min_depth_wraps_forward():
    depth = np.array([[3.0, 1.0]])
    albedo = np.ones((1, 2))
    tr = _transients(
        depth,
        albedo,
        n_time_bins=8,
        min_depth=2.0,
        max_depth=10.0,
        signal_photons=1.0,
        ambient_photons=0.0,
        reference_depth=None,
    )
    # The 8 m window starts at 2 m: the 3 m return lands in bin 1, the 1 m return arrives
    # before the window and wraps to its end.
    assert tr[0, 1].item() == pytest.approx(1.0)
    assert tr[1, 7].item() == pytest.approx(1.0)


def test_transient_accepts_1d_and_2d_inputs():
    depths = np.array([2.0, 4.0])
    albedos = np.full(2, 0.5)
    kwargs = {"n_time_bins": 32, "max_depth": 10.0, "signal_photons": 1.0, "ambient_photons": 0.0}
    tr_1d = _transients(depths, albedos, **kwargs)
    tr_2d = _transients(depths.reshape(1, 2), albedos.reshape(1, 2), **kwargs)
    # Flat pixel rows: input shape only changes the emulator output, not the transients.
    torch.testing.assert_close(tr_1d, tr_2d)


def test_transient_accepts_scalar_inputs():
    tr = _transients(
        2.5, 0.5, n_time_bins=10, max_depth=10.0, signal_photons=1.0, ambient_photons=0.0, reference_depth=None
    )
    assert tr.shape == (10,)
    assert tr[2].item() == pytest.approx(0.5)


def test_transient_validation():
    with pytest.raises(ValueError, match="same shape"):
        _transients(np.zeros((2, 2)), np.zeros((3, 3)), n_time_bins=4, max_depth=10.0)
    with pytest.raises(ValueError, match="non-negative"):
        _transients(np.zeros((1, 1)), np.zeros((1, 1)), n_time_bins=4, max_depth=10.0, signal_photons=-1.0)
    with pytest.raises(ValueError, match="albedos must be finite and non-negative"):
        _transients(np.ones((1, 1)), np.array([[-1.0]]), n_time_bins=4, max_depth=10.0)
    with pytest.raises(ValueError, match="albedos must be finite and non-negative"):
        _transients(np.ones((1, 1)), np.array([[np.nan]]), n_time_bins=4, max_depth=10.0)
    with pytest.raises(ValueError, match="ambient must be finite and non-negative"):
        _transients(np.ones((1, 2)), np.ones((1, 2)), ambient=np.array([[1.0, -1.0]]), n_time_bins=4, max_depth=10.0)
    with pytest.raises(ValueError, match="ambient must be finite and non-negative"):
        _transients(np.ones((1, 2)), np.ones((1, 2)), ambient=np.array([[1.0, np.nan]]), n_time_bins=4, max_depth=10.0)
    with pytest.raises(ValueError, match="photon rates must be finite"):
        _transients(np.ones((1, 1)), np.ones((1, 1)), n_time_bins=4, max_depth=10.0, signal_photons=1e39)
    with pytest.raises(ValueError, match="signal_photons and ambient_photons must be finite"):
        _transients(np.ones((1, 1)), np.ones((1, 1)), n_time_bins=4, max_depth=10.0, signal_photons=float("nan"))
    with pytest.raises(ValueError, match="signal_photons and ambient_photons must be finite"):
        _transients(np.ones((1, 1)), np.ones((1, 1)), n_time_bins=4, max_depth=10.0, ambient_photons=float("inf"))
    with pytest.raises(ValueError, match="reference_depth must be finite"):
        _transients(np.ones((1, 1)), np.ones((1, 1)), n_time_bins=4, max_depth=10.0, reference_depth=float("nan"))
    with pytest.raises(ValueError, match="pulse_width_s must be finite"):
        _transients(np.ones((1, 1)), np.ones((1, 1)), n_time_bins=4, max_depth=10.0, pulse_width_s=float("inf"))
    # Albedo above one is a gain, not an error.
    gain = _transients(
        np.ones((1, 1)), np.full((1, 1), 2.0), n_time_bins=4, max_depth=10.0, ambient_photons=0.0, reference_depth=None
    )
    assert gain.sum().item() == pytest.approx(2.0)
    with pytest.raises(ValueError, match="positive mean"):
        _transients(np.zeros((1, 2)), np.zeros((1, 2)), ambient=np.zeros((1, 2)), n_time_bins=4, max_depth=10.0)
    with pytest.raises(ValueError, match="n_time_bins"):
        _transients(np.zeros((1, 1)), np.zeros((1, 1)), n_time_bins=0, max_depth=10.0)
    with pytest.raises(ValueError, match="max_depth"):
        _transients(np.zeros((1, 1)), np.zeros((1, 1)), n_time_bins=4, max_depth=0.0)


@pytest.mark.parametrize("depth", [0.05, 5.0, 9.95])  # the first and last bins exercise the window edges
def test_transient_pulse_width_in_seconds_conserves_flux(depth):
    bin_time = 2 * 10.0 / C / 100  # 100 bins spanning 10 m of range
    kwargs = {
        "n_time_bins": 100,
        "max_depth": 10.0,
        "signal_photons": 3.0,
        "ambient_photons": 2.0,
        "reference_depth": None,
    }
    tr = _transients(np.array([depth]), np.array([0.8]), pulse_width_s=4 * bin_time, **kwargs)
    assert tr.shape == (1, 100)
    assert tr.sum().item() == pytest.approx(3.0 * 0.8 + 2.0, rel=1e-5)
    assert tr.argmax().item() == int(depth * 10)
    # A pulse of 4 bin durations is the same as a 4-bin kernel.
    unshaped = _transients(np.array([depth]), np.array([0.8]), **kwargs)
    assert torch.allclose(tr, apply_irf(unshaped, make_irf(4.0)), atol=1e-6)


@pytest.mark.parametrize("width", [2.0, 4.0, 10.0])
def test_make_irf_matches_requested_width(width):
    irf = make_irf(width).double()
    x = torch.arange(irf.numel(), dtype=torch.float64) - irf.numel() // 2
    sigma = width / (2 * math.sqrt(2 * math.log(2)))
    assert ((x**2) * irf).sum().item() == pytest.approx(sigma**2, rel=0.05)


def test_transient_pulse_narrower_than_one_bin_raises():
    bin_time = 2 * 10.0 / C / 100
    kwargs = {"n_time_bins": 100, "max_depth": 10.0}
    depth, albedo = np.array([2.5]), np.array([1.0])
    _transients(depth, albedo, pulse_width_s=bin_time, **kwargs)  # exactly one bin is allowed
    with pytest.raises(ValueError, match="at least one time bin"):
        _transients(depth, albedo, pulse_width_s=0.5 * bin_time, **kwargs)
    with pytest.raises(ValueError, match="non-negative"):
        _transients(depth, albedo, pulse_width_s=-bin_time, **kwargs)


def test_apply_irf_is_circular_with_requested_width():
    # A spike in the last bin leaks its tail into the first bins instead of losing it.
    x = torch.zeros(1, 400)
    x[0, 399] = 1.0
    y = apply_irf(x, make_irf(12.0))[0]
    assert y.sum().item() == pytest.approx(1.0, rel=1e-5)
    assert y[:5].sum().item() > 0.1
    # A kernel longer than the window still conserves flux.
    z = torch.rand(2, 5)
    assert torch.allclose(apply_irf(z, make_irf(12.0)).sum(-1), z.sum(-1), rtol=1e-5)
    # Measured FWHM matches the request.
    mid = torch.zeros(1, 400)
    mid[0, 200] = 1.0
    assert (apply_irf(mid, make_irf(10.0))[0] > apply_irf(mid, make_irf(10.0)).max() / 2).sum().item() == pytest.approx(
        10, abs=1.5
    )


def test_make_irf_normalized_and_symmetric():
    irf = make_irf(2.0)
    assert irf.sum().item() == pytest.approx(1.0, abs=1e-6)
    assert torch.allclose(irf, irf.flip(-1))
    assert irf.numel() % 2 == 1
    assert irf.argmax() == irf.numel() // 2
    with pytest.raises(ValueError, match="pulse_width_bins"):
        make_irf(0.0)


C = scipy.constants.c
PERIOD_10M = 2 * 10.0 / C  # spans 10 m of round-trip range
PERIOD_20M = 2 * 20.0 / C  # spans 20 m of round-trip range


def test_tof_geometry_constructors():
    gated = ToFGeometry.from_depth_range(min_depth=2.0, max_depth=12.0, n_time_bins=10, period_s=PERIOD_20M)
    assert (gated.n_time_bins, gated.n_period_bins) == (10, 20)
    full = ToFGeometry.from_period(period_s=PERIOD_10M, n_time_bins=10)
    assert full.max_depth == pytest.approx(10.0)
    bins = ToFGeometry.from_bins(n_time_bins=8, bin_width=0.5)
    assert bins.max_depth == pytest.approx(4.0)
    with pytest.raises(ValueError, match="exceeds the unambiguous range"):
        ToFGeometry.from_depth_range(max_depth=15.0, n_time_bins=10, period_s=PERIOD_10M)


def test_transient_period_derives_max_depth():
    depth = np.array([[2.55]])
    albedo = np.array([[1.0]])
    by_range = _transients(depth, albedo, n_time_bins=100, max_depth=10.0, signal_photons=1.0, ambient_photons=0.0)
    by_period = _transients(depth, albedo, n_time_bins=100, period_s=PERIOD_10M, signal_photons=1.0, ambient_photons=0.0)
    torch.testing.assert_close(by_period, by_range, rtol=1e-4, atol=1e-9)


def test_transient_bin_width_resolves_geometry():
    depth = np.array([[2.55]])
    albedo = np.array([[1.0]])
    reference = _transients(depth, albedo, n_time_bins=10, max_depth=10.0, signal_photons=1.0, ambient_photons=0.0)
    from_width = _transients(depth, albedo, bin_width=1.0, max_depth=10.0, signal_photons=1.0, ambient_photons=0.0)
    from_bins = _transients(depth, albedo, bin_width=1.0, n_time_bins=10, signal_photons=1.0, ambient_photons=0.0)
    torch.testing.assert_close(from_width, reference, rtol=1e-6, atol=1e-9)
    torch.testing.assert_close(from_bins, reference, rtol=1e-6, atol=1e-9)


def test_transient_overconstrained_consistent_warns(caplog):
    depth = np.array([[2.55]])
    albedo = np.array([[1.0]])
    with caplog.at_level(logging.WARNING):
        tr = _transients(
            depth, albedo, n_time_bins=10, max_depth=10.0, period_s=PERIOD_10M, signal_photons=1.0, ambient_photons=0.0
        )
    reference = _transients(depth, albedo, n_time_bins=10, max_depth=10.0, signal_photons=1.0, ambient_photons=0.0)
    assert "both max_depth and period" in caplog.text
    torch.testing.assert_close(tr, reference, rtol=1e-6, atol=1e-9)


def test_transient_overconstrained_inconsistent_raises():
    depth = np.array([[2.55]])
    albedo = np.array([[1.0]])
    with pytest.raises(ValueError, match="exceeds the unambiguous range"):
        _transients(depth, albedo, n_time_bins=10, max_depth=15.0, period_s=2 * 10.0 / C)
    with pytest.raises(ValueError, match="give only one of them"):
        _transients(depth, albedo, n_time_bins=10, bin_width=1.0, max_depth=11.0)


def test_transient_underconstrained_raises():
    depth = np.array([[2.55]])
    albedo = np.array([[1.0]])
    with pytest.raises(ValueError, match="max_depth or period"):
        _transients(depth, albedo, n_time_bins=10)
    with pytest.raises(ValueError, match="n_time_bins or bin_width"):
        _transients(depth, albedo, max_depth=10.0)
    with pytest.raises(ValueError, match="positive integer"):
        _transients(depth, albedo, n_time_bins=0, max_depth=10.0)


def test_transient_bin_width_must_divide_span():
    depth = np.array([[2.55]])
    albedo = np.array([[1.0]])
    with pytest.raises(ValueError, match="integer bin count"):
        _transients(depth, albedo, bin_width=3.0, max_depth=10.0)


# A scene is a loop over independent pixels, so these use tiny scenes and check the wiring:
# transients, per-pixel readout, rebinning, reshaping, seeding. The per-pixel physics is verified
# in test_histogrammers.py.

MODELS = ["monte-carlo", "expected"]
SCENE = {"n_time_bins": 32, "max_depth": 10.0, "signal_photons": 0.4, "ambient_photons": 0.2, "pulse_width_s": 0.0}


def _single_pixel_reference(
    depth, albedo, readout, *, n_pulses, n_hist_bins, dead_time_bins, acquisition, generator=None
):
    """The scene-level result of a 1-pixel scene, built directly from the single-pixel kernels."""
    kwargs = {**SCENE, "n_time_bins": 32}
    geometry = _tof_geometry(dict(kwargs))
    transient = _transients(depth, albedo, **{k: v for k, v in SCENE.items() if k != "n_time_bins"}, n_time_bins=32)[0]
    dead_time = dead_time_bins * geometry.bin_width_s
    if readout == "monte-carlo":
        return simulate_histogram(
            transient,
            n_pulses=n_pulses,
            n_hist_bins=n_hist_bins,
            dead_time=dead_time,
            bin_width=geometry.bin_width_s,
            acquisition=acquisition,
            generator=generator,
        ).numpy()
    expected = expected_detections(
        transient, acquisition=acquisition, dead_time=dead_time, bin_width=geometry.bin_width_s
    )
    return (n_pulses * expected).reshape(n_hist_bins, -1).sum(dim=-1).float().numpy()


@pytest.mark.parametrize("readout", MODELS)
@pytest.mark.parametrize("acquisition", ["free-running", "synchronous"])
def test_emulate_dtof_single_pixel_matches_kernels(readout, acquisition):
    depth, albedo = np.array([[2.5]]), np.array([[0.7]])
    kwargs = {"n_pulses": 400, "n_hist_bins": 8, "dead_time_bins": 4, "acquisition": acquisition}
    out = _emulate(depth, albedo, readout=readout, generator=make_generator(20), **SCENE, **kwargs)
    ref = _single_pixel_reference(depth, albedo, readout, generator=make_generator(20), **kwargs)
    assert out.shape == (1, 1, 8)
    np.testing.assert_array_equal(out[0, 0], ref)


def test_emulate_dtof_accepts_scalar_scene():
    out = _emulate(
        2.5,
        0.5,
        n_time_bins=16,
        max_depth=10.0,
        n_pulses=10,
        n_hist_bins=4,
        readout="expected",
        pulse_width_s=0.0,
    )
    assert out.shape == (4,)


def test_emulate_dtof_mc_shape_and_integer_counts():
    depth = np.array([[1.0, 2.0], [3.0, 4.0]])
    ewh = _emulate(
        depth, np.full((2, 2), 0.5), n_pulses=500, n_hist_bins=8, dead_time_bins=4, readout="monte-carlo", generator=make_generator(13), **SCENE
    )  # fmt: skip
    assert ewh.shape == (2, 2, 8)
    assert np.all(ewh >= 0)
    assert np.all(ewh == np.floor(ewh))


def test_emulate_dtof_reproducible_with_generator():
    depth, albedo = np.array([[1.0, 2.0]]), np.full((1, 2), 0.5)
    kwargs = {"n_pulses": 200, "dead_time_bins": 4, **SCENE}
    # A shared generator object advances between calls; identical seeds reproduce instead.
    first = _emulate(depth, albedo, generator=make_generator(15), **kwargs)
    second = _emulate(depth, albedo, generator=make_generator(15), **kwargs)
    assert np.array_equal(first, second)


def test_emulate_dtof_expected_sync_matches_analytic_counts():
    depth, albedo = np.array([[2.5]]), np.array([[1.0]])
    ewh = _emulate(
        depth, albedo, n_time_bins=100, max_depth=10.0, signal_photons=0.5, ambient_photons=0.0, reference_depth=None,
        n_pulses=1000, dead_time_bins=7, acquisition="synchronous", readout="expected", pulse_width_s=0.0,
    )  # fmt: skip
    # Delta pulse: all signal in bin 25 with single-hit detection probability 1 - exp(-0.5);
    # dead_time_bins is ignored in synchronous mode.
    assert ewh.shape == (1, 1, 100)
    assert ewh[0, 0, 25] == pytest.approx(1000 * (1 - math.exp(-0.5)), rel=1e-5)
    assert ewh[0, 0, :25].sum() == 0 and ewh[0, 0, 26:].sum() == 0


def test_emulate_dtof_forward_zero_dead_time_preserves_totals():
    depth, albedo = np.array([[1.0, 2.0]]), np.full((1, 2), 0.5)
    ewh = _emulate(
        depth, albedo, n_time_bins=32, max_depth=10.0, signal_photons=0.6, ambient_photons=0.3, reference_depth=None,
        n_pulses=100, n_hist_bins=4, dead_time_bins=0, readout="expected", pulse_width_s=0.0,
    )  # fmt: skip
    assert ewh.shape == (1, 2, 4)
    # No dead time: every arrival is an expected detection.
    assert ewh.sum() == pytest.approx(100 * 2 * (0.6 * 0.5 + 0.3), rel=1e-5)


@pytest.mark.parametrize("acquisition", ["free-running", "synchronous"])
def test_emulate_dtof_mc_matches_forward_at_low_flux(acquisition):
    depth, albedo = np.array([[2.0, 4.0]]), np.full((1, 2), 0.25)
    kwargs = {
        "n_time_bins": 64, "max_depth": 10.0, "signal_photons": 0.1, "ambient_photons": 0.05,
        "n_pulses": 50000, "dead_time_bins": 3, "acquisition": acquisition, "pulse_width_s": 0.0,
    }  # fmt: skip
    mc = _emulate(depth, albedo, readout="monte-carlo", generator=make_generator(14), **kwargs)
    fwd = _emulate(depth, albedo, readout="expected", **kwargs)
    assert mc.sum() == pytest.approx(fwd.sum(), rel=0.05)
    assert np.allclose(mc / mc.sum(), fwd / fwd.sum(), atol=0.02)


def test_emulate_dtof_gated_window_drops_outside_returns():
    depth = np.array([[3.0, 13.0]])
    ewh = _emulate(
        depth,
        np.ones((1, 2)),
        n_time_bins=10,
        min_depth=2.0,
        max_depth=12.0,
        period_s=PERIOD_20M,
        signal_photons=0.5,
        ambient_photons=0.0,
        reference_depth=None,
        n_pulses=1000,
        dead_time_bins=0,
        readout="expected",
        pulse_width_s=0.0,
    )
    # The 3 m return lands in gate bin 1; 13 m aliases outside the 2-12 m gate and is dropped.
    assert ewh.shape == (1, 2, 10)
    assert ewh[0, 0, 1].item() == pytest.approx(500.0)
    assert ewh[0, 1].sum().item() == 0


def test_emulate_dtof_validation():
    depth, albedo = np.zeros((1, 1)), np.zeros((1, 1))
    base = {"n_time_bins": 64, "max_depth": 10.0}
    with pytest.raises(ValueError, match="readout must be one of"):
        _emulate(depth, albedo, readout="coincident", **base)
    with pytest.raises(ValueError, match="n_pulses must be a positive integer"):
        _emulate(depth, albedo, n_pulses=0, **base)
    with pytest.raises(ValueError, match="n_pulses must be a positive integer"):
        _emulate(depth, albedo, n_pulses=10.5, **base)
    for n_hist_bins in (0, -8, 8.5, 128):
        with pytest.raises(ValueError, match="n_hist_bins must be an integer"):
            _emulate(depth, albedo, n_hist_bins=n_hist_bins, **base)
    for chunk_size in (0, -3, 2.5):
        with pytest.raises(ValueError, match="chunk_size"):
            _emulate(depth, albedo, chunk_size=chunk_size, **base)
    with pytest.raises(ValueError, match="exact multiple"):
        _emulate(depth, albedo, n_hist_bins=10, **base)
    for dead_time in (-1e-9, float("inf")):
        with pytest.raises(ValueError, match="dead_time must be a non-negative"):
            _emulate(depth, albedo, dead_time=dead_time, **base)
    with pytest.raises(ValueError, match="pulse_width_s"):
        _emulate(depth, albedo, pulse_width_s=-1.0, **base)


@pytest.mark.parametrize("readout", MODELS)
def test_emulate_dtof_period_derives_max_depth(readout):
    depth, albedo = np.array([[2.55]]), np.array([[1.0]])
    kwargs = {"n_pulses": 100, "readout": readout, "dead_time_bins": 0, "pulse_width_s": 0.0}
    by_range = _emulate(depth, albedo, n_time_bins=100, max_depth=10.0, generator=make_generator(16), **kwargs)
    by_period = _emulate(depth, albedo, n_time_bins=100, period_s=PERIOD_10M, generator=make_generator(16), **kwargs)
    assert np.allclose(by_period, by_range, rtol=1e-4, atol=1e-9)


@pytest.mark.parametrize("readout", MODELS)
def test_emulate_dtof_output_keeps_spatial_shape(readout):
    depths = np.array([[1.0, 2.0], [3.0, 4.0]])
    albedos = np.full((2, 2), 0.5)
    kwargs = {"n_pulses": 50, "readout": readout, **SCENE}
    ewh = _emulate(depths, albedos, generator=make_generator(17), **kwargs)
    ewh_1d = _emulate(depths.reshape(-1), albedos.reshape(-1), generator=make_generator(17), **kwargs)
    assert ewh.shape == (2, 2, 32)
    assert ewh_1d.shape == (4, 32)
    assert np.allclose(ewh.reshape(-1, 32), ewh_1d)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_scene_emulation_runs_on_cuda():
    depths = torch.tensor([[2.0, 4.0]], device="cuda")
    albedos = torch.ones_like(depths)
    generator = torch.Generator(device="cuda")
    generator.manual_seed(3)
    kwargs = dict(n_pulses=200, n_hist_bins=8, dead_time_bins=4, **SCENE)
    out = _emulate(depths, albedos, readout="monte-carlo", generator=generator, **kwargs)
    assert out.shape == (1, 2, 8)
    assert np.all(out >= 0) and np.all(out == np.floor(out))
    expected = _emulate(depths.cpu(), albedos.cpu(), readout="expected", **kwargs)
    assert expected.shape == (1, 2, 8)


def test_apply_irf_validates_kernel():
    with pytest.raises(ValueError, match="odd-length"):
        apply_irf(torch.zeros(1, 8), torch.ones(4))
    with pytest.raises(ValueError, match="odd-length"):
        apply_irf(torch.zeros(1, 8), torch.ones(3, 1))


def test_emulate_dtof_chunk_size_is_expected_invariant():
    depth = np.array([[1.0, 2.0], [3.0, 4.0]])
    albedo = np.full((2, 2), 0.5)
    kwargs = {"n_pulses": 200, "n_hist_bins": 8, "dead_time_bins": 4, "readout": "expected"}
    whole = _emulate(depth, albedo, **SCENE, **kwargs)
    chunked = _emulate(depth, albedo, chunk_size=1, **SCENE, **kwargs)
    np.testing.assert_allclose(whole, chunked, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("readout", MODELS)
def test_emulate_dtof_dead_time_rounding_warns_once_per_scene(readout, caplog):
    depths, albedos = np.array([[1.0, 2.0], [3.0, 4.0]]), np.full((2, 2), 0.5)
    geometry = ToFGeometry.from_depth_range(max_depth=10.0, n_time_bins=32)
    with caplog.at_level(logging.WARNING):
        rounded = _emulate(
            depths,
            albedos,
            n_pulses=50,
            dead_time=4.3 * geometry.bin_width_s,
            readout=readout,
            generator=make_generator(40),
            **SCENE,
        )
    assert caplog.text.count("rounding to 4 bins") == 1
    exact = _emulate(
        depths,
        albedos,
        n_pulses=50,
        dead_time=4 * geometry.bin_width_s,
        readout=readout,
        generator=make_generator(40),
        **SCENE,
    )
    np.testing.assert_array_equal(rounded, exact)


def test_emulate_dtof_sync_ignores_dead_time_without_warning(caplog):
    depths, albedos = np.array([[2.0]]), np.array([[0.5]])
    geometry = ToFGeometry.from_depth_range(max_depth=10.0, n_time_bins=32)
    with caplog.at_level(logging.WARNING):
        with_dead_time = _emulate(
            depths,
            albedos,
            n_pulses=100,
            dead_time=4.3 * geometry.bin_width_s,
            acquisition="synchronous",
            generator=make_generator(41),
            **SCENE,
        )
    without_dead_time = _emulate(
        depths,
        albedos,
        n_pulses=100,
        dead_time=0.0,
        acquisition="synchronous",
        generator=make_generator(41),
        **SCENE,
    )
    np.testing.assert_array_equal(with_dead_time, without_dead_time)
    assert caplog.text == ""


def test_emulate_dtof_dead_time_is_physical_not_per_bin():
    depths, albedos = np.array([[2.0]]), np.array([[0.5]])
    kwargs = {"n_pulses": 100, "readout": "expected", "max_depth": 10.0, "signal_photons": 0.4, "ambient_photons": 4.0}
    dead_time = 5 * PERIOD_10M / 64
    coarse = _emulate(depths, albedos, n_time_bins=64, dead_time=dead_time, **kwargs)
    fine = _emulate(depths, albedos, n_time_bins=128, dead_time=dead_time, **kwargs)
    assert fine.sum() == pytest.approx(coarse.sum(), rel=0.03)
