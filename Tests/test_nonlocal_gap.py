import numpy as np
import pytest
import sys
from pathlib import Path

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).parent.parent))
import src.helpers as hp

# Setup imports with azure-quantum-tgp if available
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "azure-quantum-tgp"))

try:
    import xarray as xr
    from tgp.two import extract_gap, antisymmetric_conductance_part
    HAS_TGP = True
except ImportError:
    HAS_TGP = False

pytestmark_tgp = pytest.mark.skipif(not HAS_TGP, reason="azure-quantum-tgp or xarray not installed")


def test_extract_nonlocal_gap_removed_from_helpers():
    """Verify legacy hp.extract_nonlocal_gap wrapper has been removed in favor of tgp.two.extract_gap."""
    assert not hasattr(hp, "extract_nonlocal_gap")


def test_antisymmetric_nonlocal_part_exactness():
    """Verify that antisymmetric_nonlocal_part strips even components and preserves odd components."""
    bias = np.linspace(-1.0, 1.0, 101)

    g_even = np.cos(bias) + 5.0
    assert np.allclose(hp.antisymmetric_nonlocal_part(g_even), 0.0, atol=1e-15)

    g_odd = bias**3
    assert np.allclose(hp.antisymmetric_nonlocal_part(g_odd), g_odd, atol=1e-15)

    g_mixed = g_odd + g_even
    assert np.allclose(hp.antisymmetric_nonlocal_part(g_mixed), g_odd, atol=1e-15)


@pytestmark_tgp
def test_antisymmetrization_cross_validation():
    """Verify exact numerical parity of anti-symmetrization with tgp.two.antisymmetric_conductance_part."""
    bias = np.linspace(-1.5, 1.5, 151)
    g_random = np.sin(2 * bias) + 0.3 * np.cos(3 * bias) + 1.2

    g_ours = hp.antisymmetric_nonlocal_part(g_random)
    da = xr.DataArray(g_random, dims=["left_bias"], coords={"left_bias": bias})
    da_tgp = antisymmetric_conductance_part(da, bias_name="left_bias", field_name=None)

    assert np.allclose(g_ours, da_tgp.values, atol=1e-14)


def test_nanmin_gap_combination():
    """Verify nanmin_gap_combination handles NaNs correctly as required by TGP."""
    gap_LR = np.array([0.2, np.nan, 0.3, np.nan])
    gap_RL = np.array([0.1, 0.15, np.nan, np.nan])

    combined = hp.nanmin_gap_combination(gap_LR, gap_RL)
    expected = np.array([0.1, 0.15, 0.3, np.nan])

    assert np.allclose(combined[:3], expected[:3], atol=1e-15)
    assert np.isnan(combined[3])


@pytestmark_tgp
def test_tgp_two_extract_gap_stage2_multidim():
    """Verify tgp.two.extract_gap directly on Stage 2 (cutter, B, V, temperature, bias) datasets as called by main_parallel.py."""
    energies = np.linspace(-0.134, 0.134, 97)
    dE = energies[1] - energies[0]
    n_c, n_b, n_v, n_t = 2, 5, 3, 2

    g_rl = np.zeros((n_c, n_b, n_v, n_t, len(energies)), dtype=float)
    g_lr = np.zeros_like(g_rl)
    delta_rl = 0.04
    delta_lr = 0.06
    for jb in range(n_b):
        g_rl[:, jb, :, :, energies >= delta_rl - 1e-9] = 1.0
        g_rl[:, jb, :, :, energies <= -delta_rl + 1e-9] = -1.0
        g_lr[:, jb, :, :, energies >= delta_lr - 1e-9] = 1.0
        g_lr[:, jb, :, :, energies <= -delta_lr + 1e-9] = -1.0

    ds_s2 = xr.Dataset(
        {
            "g_rl": (("cutter_pair_index", "zeeman_field", "chemical_potential", "temperature", "bias"), g_rl),
            "g_lr": (("cutter_pair_index", "zeeman_field", "chemical_potential", "temperature", "bias"), g_lr),
        },
        coords={
            "cutter_pair_index": np.arange(n_c),
            "zeeman_field": np.linspace(0.4, 0.8, n_b),
            "chemical_potential": np.linspace(2.0, 2.4, n_v),
            "temperature": [0.0, 40.0],
            "bias": energies,
        },
    )

    ds_for_gap = ds_s2.rename({"zeeman_field": "B", "chemical_potential": "V"})
    ds_gap_l, ds_gap_r = extract_gap(
        ds_for_gap.rename({"bias": "left_bias"}),
        ds_for_gap.rename({"bias": "right_bias"}),
        median_size=2,
        gauss_sigma=(0.0, 0.0),
        gap_threshold_factor=0.05,
        noise_threshold=1e-4,
    )

    gap_rl_arr = ds_gap_l["gap"].transpose("cutter_pair_index", "B", "V", "temperature").values
    gap_lr_arr = ds_gap_r["gap"].transpose("cutter_pair_index", "B", "V", "temperature").values
    transport_gap = np.minimum(gap_rl_arr, gap_lr_arr)

    assert gap_rl_arr.shape == (n_c, n_b, n_v, n_t)
    assert gap_lr_arr.shape == (n_c, n_b, n_v, n_t)
    assert np.all(gap_rl_arr > 0.03) and np.all(gap_rl_arr < 0.05)
    assert np.all(gap_lr_arr > 0.05) and np.all(gap_lr_arr < 0.07)
    assert np.allclose(transport_gap, gap_rl_arr, atol=1e-12)


def test_normalize_by_symmetric_and_calc_correlation_no_double_norm():
    """Verify normalize_by_symmetric is the sole normalization and calc_correlation does not re-normalize by f[0]."""
    b_arr = np.linspace(0.01, 0.85, 10)
    f1 = np.linspace(0.5, 2.0, 10)
    f2 = 3.0 * f1

    # Pure cosine similarity without internal f[0] sign flip
    assert np.isclose(hp.calc_correlation(f1, f2, b_arr), 1.0, atol=1e-15)
    assert np.isclose(hp.calc_correlation(-f1, f2, b_arr), -1.0, atol=1e-15)

    # normalize_by_symmetric normalizes at idx_sym and zeros below norm_floor
    idx_sym = len(b_arr) - 1
    f1_n = hp.normalize_by_symmetric(f1, idx_sym)
    f2_n = hp.normalize_by_symmetric(f2, idx_sym)
    assert np.isclose(f1_n[idx_sym], 1.0, atol=1e-15)
    assert np.allclose(f1_n, f2_n, atol=1e-15)
    assert np.isclose(hp.calc_correlation(f1_n, f2_n, b_arr), 1.0, atol=1e-15)

    tiny = np.full(10, 1e-15)
    assert np.all(hp.normalize_by_symmetric(tiny, idx_sym) == 0.0)
