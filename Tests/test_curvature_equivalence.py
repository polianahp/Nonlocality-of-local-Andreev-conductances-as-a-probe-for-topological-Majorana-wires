"""
Direct Quadrature-vs-TGP Finite-Temperature Harmonics Parity Suite
===================================================================

Verifies < 1e-9 parity between NonlocalProtocol's thermal quadrature methods
(Double-Exponential, Tanh-Legendre, and barrier Gauss-Legendre quadrature) and
Microsoft's Azure Quantum TGP (`tgp.prepare` and `tgp.two`) on identical
underlying conductance functions at finite electronic temperature.
"""

import sys
from pathlib import Path
import numpy as np
import xarray as xr

REPO_ROOT = Path(__file__).resolve().parent.parent
TGP_REPO = Path("/home/pseudonym/Documents/Code/azure-quantum-tgp")

for p in (TGP_REPO, REPO_ROOT):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import tgp.prepare
import tgp.two

import src.helpers as hp
import src.legendre_curvature as lc


def _make_tgp_dataset(
    bias: np.ndarray,
    g_ll: np.ndarray,
    g_rr: np.ndarray,
    g_lr: np.ndarray,
    g_rl: np.ndarray,
) -> xr.Dataset:
    """Wrap 1D bias conductance traces into an xarray.Dataset expected by tgp."""
    dims = ["cutter_pair_index", "B", "V", "bias"]
    return xr.Dataset(
        data_vars={
            "g_ll": (dims, g_ll[None, None, None, :]),
            "g_rr": (dims, g_rr[None, None, None, :]),
            "g_lr": (dims, g_lr[None, None, None, :]),
            "g_rl": (dims, g_rl[None, None, None, :]),
        },
        coords={"cutter_pair_index": [0], "B": [0.0], "V": [0.0], "bias": bias},
    )


def _eval_tgp_savgol_harmonics(
    ds_broadened: xr.Dataset,
    bias_window: float,
    polyorder: int,
) -> dict:
    """Extract 1w, 2w, and 3w harmonics via tgp.two._smooth_deriv_per_side."""
    ds_left = ds_broadened.rename({"bias": "left_bias"})
    ds_right = ds_broadened.rename({"bias": "right_bias"})
    return {
        "L_1w": float(ds_broadened["g_ll"].sel(bias=0.0, method="nearest").values.item()),
        "R_1w": float(ds_broadened["g_rr"].sel(bias=0.0, method="nearest").values.item()),
        "RL_2w": float(
            tgp.two._smooth_deriv_per_side(
                ds_left.assign(g_ll=ds_left["g_rl"]),
                side="left",
                bias_window=bias_window,
                deriv=1,
                polyorder=polyorder,
            ).values.item()
        ),
        "LR_2w": float(
            tgp.two._smooth_deriv_per_side(
                ds_right.assign(g_rr=ds_right["g_lr"]),
                side="right",
                bias_window=bias_window,
                deriv=1,
                polyorder=polyorder,
            ).values.item()
        ),
        "L_3w": float(
            tgp.two._smooth_deriv_per_side(
                ds_left,
                side="left",
                bias_window=bias_window,
                deriv=2,
                polyorder=polyorder,
            ).values.item()
        ),
        "R_3w": float(
            tgp.two._smooth_deriv_per_side(
                ds_right,
                side="right",
                bias_window=bias_window,
                deriv=2,
                polyorder=polyorder,
            ).values.item()
        ),
    }


def _eval_quad_harmonics(
    e_nodes: np.ndarray,
    w0: np.ndarray,
    w1: np.ndarray,
    w2: np.ndarray,
    g_ll_fn,
    g_rr_fn,
    g_lr_fn,
    g_rl_fn,
) -> dict:
    """Evaluate all 6 harmonic channels using quadrature weights."""
    return {
        "L_1w": float(np.dot(w0, g_ll_fn(e_nodes))),
        "R_1w": float(np.dot(w0, g_rr_fn(e_nodes))),
        "RL_2w": float(np.dot(w1, g_rl_fn(e_nodes))),
        "LR_2w": float(np.dot(w1, g_lr_fn(e_nodes))),
        "L_3w": float(np.dot(w2, g_ll_fn(e_nodes))),
        "R_3w": float(np.dot(w2, g_rr_fn(e_nodes))),
    }


def test_quadratic_planted_truth_vs_tgp_defaults_1e9():
    """
    Tier 1: Exact degree-2 planted-truth polynomials isolate thermal broadening,
    sign conventions, normalization, and Boltzmann constant parity against
    unmodified Microsoft TGP defaults (`tgp.prepare.prepare_sim` k=2 B-spline and
    `tgp.two._smooth_deriv_per_side` with bias_window=10e-3, polyorder=2) to < 1e-9.
    """
    T_mK = 40.0
    kBT = lc.KB_MEV_PER_MK * T_mK

    g_ll_fn = lambda E: 1.0 - 500.0 * E**2
    g_rr_fn = lambda E: 0.8 - 300.0 * E**2
    g_rl_fn = lambda E: 10.0 * E + 50.0 * E**2
    g_lr_fn = lambda E: -8.0 * E + 40.0 * E**2

    exact = {
        "L_1w": 1.0 - 500.0 * (np.pi**2 / 3.0) * kBT**2,
        "R_1w": 0.8 - 300.0 * (np.pi**2 / 3.0) * kBT**2,
        "RL_2w": 10.0,
        "LR_2w": -8.0,
        "L_3w": -1000.0,
        "R_3w": -600.0,
    }

    e_de, w0_de, w1_de, w2_de = lc.get_double_exponential_nodes(T_mK, n_nodes=55)
    assert np.max(np.abs(e_de)) < 1.0, f"Unphysical DE energy node bound: {np.max(np.abs(e_de))}"
    quad_vals = _eval_quad_harmonics(
        e_de, w0_de, w1_de, w2_de, g_ll_fn, g_rr_fn, g_lr_fn, g_rl_fn
    )

    bias = np.linspace(-0.20, 0.20, 401)
    ds_raw = _make_tgp_dataset(
        bias, g_ll_fn(bias), g_rr_fn(bias), g_lr_fn(bias), g_rl_fn(bias)
    )
    ds_prep = tgp.prepare.prepare_sim(ds_raw, T_mK=T_mK)
    prep_vals = {
        "L_1w": float(ds_prep["g_ll"].sel(bias=0.0, method="nearest").values.item()),
        "R_1w": float(ds_prep["g_rr"].sel(bias=0.0, method="nearest").values.item()),
        "RL_2w": float(ds_prep["L_2w_nl"].values.item()),
        "LR_2w": float(ds_prep["R_2w_nl"].values.item()),
        "L_3w": float(ds_prep["L_3w"].values.item()),
        "R_3w": float(ds_prep["R_3w"].values.item()),
    }

    savgol_vals = _eval_tgp_savgol_harmonics(ds_prep, bias_window=10e-3, polyorder=2)

    for key in exact:
        assert np.isclose(quad_vals[key], exact[key], rtol=1e-9, atol=0.0)
        assert np.isclose(quad_vals[key], prep_vals[key], rtol=1e-9, atol=0.0)
        assert np.isclose(quad_vals[key], savgol_vals[key], rtol=1e-9, atol=0.0)


def test_breit_wigner_harmonics_vs_tgp_1e9():
    """
    Tier 2: Analytic non-polynomial resonances broadened at T = 40 mK verify
    < 1e-9 parity on all 6 harmonic channels between Double-Exponential quadrature
    and `tgp.prepare.broaden_with_temperature` + `tgp.two._smooth_deriv_per_side(..., polyorder=4)`,
    as well as expected O(dV^2) behavior of `tgp.prepare.prepare_sim` (k=2 spline)
    and production 16-node Tanh-Legendre truncation bounds.
    """
    T_mK = 40.0
    gamma_bw = 0.015
    e_shift = 0.004
    g_max = 1.8

    g_ll_fn = lambda E: g_max * (gamma_bw**2) / ((E - e_shift) ** 2 + gamma_bw**2)
    g_rr_fn = lambda E: 0.9 * g_max * (gamma_bw**2) / ((E + 0.002) ** 2 + gamma_bw**2)
    g_rl_fn = lambda E: 0.5 * (E / gamma_bw) / (1.0 + (E / gamma_bw) ** 2) ** 2
    g_lr_fn = lambda E: -0.4 * (E / gamma_bw) / (1.0 + ((E - 0.001) / gamma_bw) ** 2) ** 2

    e_de_51, w0_51, w1_51, w2_51 = lc.get_double_exponential_nodes(T_mK, n_nodes=51)
    e_de_115, w0_115, w1_115, w2_115 = lc.get_double_exponential_nodes(T_mK, n_nodes=115)

    de_51 = _eval_quad_harmonics(
        e_de_51, w0_51, w1_51, w2_51, g_ll_fn, g_rr_fn, g_lr_fn, g_rl_fn
    )
    de_115 = _eval_quad_harmonics(
        e_de_115, w0_115, w1_115, w2_115, g_ll_fn, g_rr_fn, g_lr_fn, g_rl_fn
    )

    for key in de_115:
        assert np.isclose(de_51[key], de_115[key], rtol=1e-12, atol=0.0)

    bias = np.linspace(-0.20, 0.20, 16001)
    dV = float(bias[1] - bias[0])
    ds_raw = _make_tgp_dataset(
        bias, g_ll_fn(bias), g_rr_fn(bias), g_lr_fn(bias), g_rl_fn(bias)
    )
    ds_broad = tgp.prepare.broaden_with_temperature(ds_raw, T_mK=T_mK)
    tgp_savgol = _eval_tgp_savgol_harmonics(ds_broad, bias_window=3.1 * dV, polyorder=4)

    for key in de_51:
        assert np.isclose(de_51[key], tgp_savgol[key], rtol=1e-9, atol=0.0), (
            f"Mismatch for {key}: DE51={de_51[key]} vs TGP={tgp_savgol[key]}"
        )

    # Unmodified tgp.prepare.prepare_sim: 1w hits < 1e-9, while k=2 spline has O(dV^2) floor on 2w/3w
    ds_prep = tgp.prepare.prepare_sim(ds_raw, T_mK=T_mK)
    assert np.isclose(
        de_51["L_1w"],
        float(ds_prep["g_ll"].sel(bias=0.0, method="nearest").values.item()),
        rtol=1e-9,
        atol=0.0,
    )
    assert np.isclose(
        de_51["R_1w"],
        float(ds_prep["g_rr"].sel(bias=0.0, method="nearest").values.item()),
        rtol=1e-9,
        atol=0.0,
    )
    assert np.isclose(de_51["RL_2w"], float(ds_prep["L_2w_nl"].values.item()), rtol=1e-5, atol=0.0)
    assert np.isclose(de_51["LR_2w"], float(ds_prep["R_2w_nl"].values.item()), rtol=1e-5, atol=0.0)
    assert np.isclose(de_51["L_3w"], float(ds_prep["L_3w"].values.item()), rtol=1e-5, atol=0.0)
    assert np.isclose(de_51["R_3w"], float(ds_prep["R_3w"].values.item()), rtol=1e-5, atol=0.0)

    # Production 16-node Tanh-Legendre check against converged DE(115) reference
    e_tl_16, w0_tl_16, w1_tl_16, w2_tl_16 = lc.get_tanh_legendre_Curvature_nodes(T_mK, n_nodes=16)
    tl_16 = _eval_quad_harmonics(
        e_tl_16, w0_tl_16, w1_tl_16, w2_tl_16, g_ll_fn, g_rr_fn, g_lr_fn, g_rl_fn
    )
    assert np.isclose(tl_16["L_1w"], de_115["L_1w"], rtol=1e-3, atol=0.0)
    assert np.isclose(tl_16["R_1w"], de_115["R_1w"], rtol=1e-3, atol=0.0)
    assert np.isclose(tl_16["RL_2w"], de_115["RL_2w"], rtol=5e-3, atol=0.0)
    assert np.isclose(tl_16["LR_2w"], de_115["LR_2w"], rtol=5e-3, atol=0.0)
    assert np.isclose(tl_16["L_3w"], de_115["L_3w"], rtol=1e-2, atol=0.0)
    assert np.isclose(tl_16["R_3w"], de_115["R_3w"], rtol=1e-2, atol=0.0)


def test_barrier_quadrature_1w_vs_tgp_broaden_1e9():
    """
    Verifies barrier-sweep Gauss-Legendre quadrature (`hp.get_thermal_quadrature_nodes`)
    matches `tgp.prepare.broaden_with_temperature` at zero bias to < 1e-9 when
    configured with `window_kT=23.0, n_nodes=48`, and stays within 5e-5 at fast
    production defaults (`window_kT=10.0, n_nodes=16`).
    """
    T_mK = 40.0
    gamma_bw = 0.015
    e_shift = 0.004
    g_max = 1.8
    g_ll_fn = lambda E: g_max * (gamma_bw**2) / ((E - e_shift) ** 2 + gamma_bw**2)

    bias = np.linspace(-0.20, 0.20, 401)
    zeros = np.zeros_like(bias)
    ds_raw = _make_tgp_dataset(bias, g_ll_fn(bias), zeros, zeros, zeros)
    ds_broad = tgp.prepare.broaden_with_temperature(ds_raw, T_mK=T_mK, keys=("g_ll",))
    tgp_1w = float(ds_broad["g_ll"].sel(bias=0.0, method="nearest").values.item())

    e_hi, w_hi = hp.get_thermal_quadrature_nodes(
        T_mK=T_mK,
        n_nodes=48,
        bias_meV=0.0,
        k_B=lc.KB_MEV_PER_MK,
        window_kT=23.0,
    )
    assert np.isclose(float(np.dot(w_hi, g_ll_fn(e_hi))), tgp_1w, rtol=1e-9, atol=0.0)

    e_fast, w_fast = hp.get_thermal_quadrature_nodes(
        T_mK=T_mK,
        n_nodes=16,
        bias_meV=0.0,
        k_B=lc.KB_MEV_PER_MK,
        window_kT=10.0,
    )
    assert np.isclose(float(np.dot(w_fast, g_ll_fn(e_fast))), tgp_1w, rtol=5e-5, atol=0.0)


def test_kwant_nanowire_harmonics_vs_tgp_1e9():
    """
    Tier 3: Direct < 1e-9 parity on a real Kwant BdG nanowire junction at T = 40 mK
    between `lc.compute_harmonics_single_system` (Double-Exponential quadrature)
    and Microsoft TGP (`tgp.prepare.broaden_with_temperature` +
    `tgp.two._smooth_deriv_per_side(..., polyorder=4)`) across all 6 channels.
    """
    T_mK = 40.0
    syst = hp.build_system(
        t=16.565,
        mu=0.35,
        mu_n=0.0,
        Delta0=0.12,
        gamma=0.15,
        V_z=0.45,
        alpha=1.4,
        Ln=0,
        Lb=3,
        Ls=15,
        mu_leads=16.565,
        barrier_l=0.8,
        barrier_r=1.0,
        Vdisx=np.zeros(15),
    )

    quad_51 = lc.get_double_exponential_quadrature(T_mK, n_nodes=51)
    quad_115 = lc.get_double_exponential_quadrature(T_mK, n_nodes=115)
    harm_51 = lc.compute_harmonics_single_system(syst, quad_51, hamiltonian_mode="legacy")
    harm_115 = lc.compute_harmonics_single_system(syst, quad_115, hamiltonian_mode="legacy")

    keys = ("L_1w", "R_1w", "RL_2w", "LR_2w", "L_3w", "R_3w")
    for key in keys:
        assert np.isclose(harm_51[key], harm_115[key], rtol=1e-9, atol=0.0), (
            f"Kwant DE(51) vs DE(115) mismatch on {key}: {harm_51[key]} vs {harm_115[key]}"
        )

    bias = np.linspace(-0.10, 0.10, 1001)
    dV = float(bias[1] - bias[0])
    g_bias = np.array([hp.calc_conductance_matrix(syst, float(e)) for e in bias])
    ds_raw = _make_tgp_dataset(
        bias,
        g_bias[:, 0, 0],
        g_bias[:, 1, 1],
        g_bias[:, 0, 1],
        g_bias[:, 1, 0],
    )
    ds_broad = tgp.prepare.broaden_with_temperature(ds_raw, T_mK=T_mK)
    tgp_vals = _eval_tgp_savgol_harmonics(ds_broad, bias_window=3.1 * dV, polyorder=4)

    for key in keys:
        assert np.isclose(harm_115[key], tgp_vals[key], rtol=1e-9, atol=0.0), (
            f"Kwant DE(115) vs TGP mismatch on {key}: {harm_115[key]} vs {tgp_vals[key]}"
        )


def test_kwant_sharp_offzero_abs_de_convergence():
    """
    Regression check on the Ls=40 Kwant wire with a narrow off-zero ABS resonance
    (~2 ueV width near E = 0.0263 meV): confirms the t_max=1.75 fix eliminates
    unphysical ~1e13 meV nodes and delivers converged DE quadrature behavior.
    """
    T_mK = 40.0
    syst = hp.build_system(
        t=16.565,
        mu=0.35,
        mu_n=0.0,
        Delta0=0.12,
        gamma=0.15,
        V_z=0.45,
        alpha=1.4,
        Ln=0,
        Lb=3,
        Ls=40,
        mu_leads=16.565,
        barrier_l=2.5,
        barrier_r=2.8,
        Vdisx=np.zeros(40),
    )

    e_de_75, w0_de_75, w1_de_75, w2_de_75 = lc.get_double_exponential_nodes(T_mK, n_nodes=75)
    e_de_115, w0_de_115, w1_de_115, w2_de_115 = lc.get_double_exponential_nodes(T_mK, n_nodes=115)

    assert np.max(np.abs(e_de_115)) < 1.0

    g_de_75 = np.array([hp.calc_conductance_matrix(syst, float(e)) for e in e_de_75])
    g_de_115 = np.array([hp.calc_conductance_matrix(syst, float(e)) for e in e_de_115])

    h0_75 = np.tensordot(w0_de_75, g_de_75, axes=([0], [0]))
    h0_115 = np.tensordot(w0_de_115, g_de_115, axes=([0], [0]))
    assert np.allclose(h0_75, h0_115, rtol=1.5e-3, atol=1e-8)

    h1_75 = np.tensordot(w1_de_75, g_de_75, axes=([0], [0]))
    h1_115 = np.tensordot(w1_de_115, g_de_115, axes=([0], [0]))
    assert np.allclose(h1_75, h1_115, rtol=3e-2, atol=1e-7)

    h2_75 = np.tensordot(w2_de_75, g_de_75, axes=([0], [0]))
    h2_115 = np.tensordot(w2_de_115, g_de_115, axes=([0], [0]))
    assert np.allclose(h2_75, h2_115, rtol=1.5e-2, atol=1e-6)
