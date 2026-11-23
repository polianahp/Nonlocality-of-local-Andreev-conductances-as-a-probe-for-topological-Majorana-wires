#!/usr/bin/env python3
"""
[EXPLORATORY / QUICK-INSPECT — Unregistered]
Compute explicit scalar (Pfaffian) and complex (PDI chiral winding) intra-wire vs.
inter-wire coupling numbers by directly copying the decimation steps from
PfaffianSimulator.HHN2Dx (src/pfaffian_invariant.py) and PDICalculator
(src/helpers.py).
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import multiprocessing as mp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.lines import Line2D
import numpy as np
import xarray as xr

REPO_ROOT = Path("/home/pseudonym/Documents/Code/NonlocalProtocol").resolve()
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import src.helpers as hp
from src.pfaffian_invariant import PfaffianSimulator, eta_m, pfaffian


def compute_wire_couplings(
    mu: float,
    vz: float,
    t: float,
    alpha: float,
    gamma: float,
    Delta0: float,
    Ls: int,
    Vdisx: np.ndarray,
    nl_pdi: int = 20,
    n_phi: int = 64,
) -> Dict[str, Any]:
    """
    Extract intra-wire (within one wire) and inter-wire (between repeated wires)
    effective couplings for a single (mu, vz) point using:
      1. PfaffianSimulator.HHN2Dx endpoint decimation (PfP, PfM -> C_intra, C_inter)
      2. Chiral off-diagonal determinant D(phi) over Bloch phase phi = Nx * q
      3. PDICalculator.SigR / SigL / G0 / fg / fq winding integral decomposition
    """
    ax = 200.0 / alpha
    ms = 1000.0 * eta_m / (2.0 * ax**2 * t)
    sim = PfaffianSimulator(
        Nx=Ls,
        Ny=1,
        delta_N=0,
        ax=ax,
        ay=ax,
        ms=ms,
        gamma0=gamma,
        delta0=Delta0,
        method="h",
    )
    sim.load_disorder(Vdisx)

    # -------------------------------------------------------------------------
    # Step 1: Exact PfaffianSimulator.HHN2Dx decimation (src/pfaffian_invariant.py#L441-L493)
    # Collapse sites 1..Ls-2 from the center outward to an 8x8 endpoint Hamiltonian Hi
    # on [site 0 (left end, 0:4), site Ls-1 (right end, 4:8)].
    # -------------------------------------------------------------------------
    h0 = sim.build_H02D(vz, mu, 0.0)
    last_idx = sim.Nx // 2 - 1
    v_diss = sim.Vdiss[last_idx][:, np.newaxis] * sim.V2D
    sc_diss = gamma * sim.SCdiss2D[last_idx][:, np.newaxis] * sim.delta_2D
    # Seed at the wire center using the intra-wire center bond T1
    Hi = sim.Symm(h0 + sim.T1 + v_diss + sc_diss)
    eta = 1e-10j * np.eye(Hi.shape[0])
    Hi1 = sim.Symm(np.linalg.inv(Hi + eta))

    for ii in range(sim.Nx // 2 - 2, -1, -1):
        v_diss = sim.Vdiss[ii][:, np.newaxis] * sim.V2D
        sc_diss = gamma * sim.SCdiss2D[ii][:, np.newaxis] * sim.delta_2D
        Hi = sim.Symm(h0 + v_diss + sc_diss - sim.T2D.conj().T @ Hi1 @ sim.T2D)
        if ii > 0:
            Hi1 = sim.Symm(np.linalg.inv(Hi + eta))

    # Open-wire effective intra-wire end-to-end 4x4 block and inter-wire bond 4x4 block
    sigma_lr_intra = Hi[:4, 4:]
    t_lr_inter = sim.T1_outer[:4, 4:]

    # Pfaffians at phi = 0 (PBC, +T1_outer) and phi = pi (APBC, -T1_outer)
    matrix_P = sim.Asymm(sim.Symm(Hi + sim.T1_outer) @ sim.S2D)
    matrix_M = sim.Asymm(sim.Symm(Hi - sim.T1_outer) @ sim.S2D)
    PfP = float(np.real(pfaffian(matrix_P, method="h")))
    PfM = float(np.real(pfaffian(matrix_M, method="h")))

    c_intra_pf = 0.5 * (PfP + PfM)
    c_inter_pf = 0.5 * (PfP - PfM)
    q_pfaff = int(round((1.0 - np.sign(PfP) * np.sign(PfM)) / 2.0))

    # -------------------------------------------------------------------------
    # Step 2: Chiral Block Determinant Loop det D(phi) over phi = Nx * q in [0, 2*pi)
    # Because {S2D, H_tot(phi)} = 0 (BDI chiral symmetry), diagonalizing S2D puts
    # H_tot(phi) into strictly off-diagonal blocks D(phi) and D(phi)^dagger.
    # -------------------------------------------------------------------------
    _, U_S = np.linalg.eigh(sim.S2D)  # cols 0:4 have S=-1, cols 4:8 have S=+1
    U_minus = U_S[:, :4]
    U_plus = U_S[:, 4:]

    # Verify exact algebraic identity det D(0) == PfP and det D(pi) == PfM
    det_D_0 = complex(np.linalg.det(U_plus.conj().T @ (Hi + sim.T1_outer) @ U_minus))
    det_D_pi = complex(np.linalg.det(U_plus.conj().T @ (Hi - sim.T1_outer) @ U_minus))

    phis = np.linspace(0.0, 2.0 * np.pi, n_phi, endpoint=False)
    det_D_loop = np.empty(n_phi, dtype=complex)
    T_12 = sim.T1_outer[:4, 4:]
    T_21 = sim.T1_outer[4:, :4]
    zero4 = np.zeros((4, 4), dtype=complex)

    for idx_p, phi in enumerate(phis):
        T_phi = np.block([
            [zero4, T_12 * np.exp(-1j * phi)],
            [T_21 * np.exp(+1j * phi), zero4],
        ])
        D_phi = U_plus.conj().T @ (Hi + T_phi) @ U_minus
        det_D_loop[idx_p] = np.linalg.det(D_phi)

    # Exact Laurent/Fourier harmonics of det D(phi) = sum_k c_k exp(i k phi)
    harmonics = {
        k: complex(np.mean(det_D_loop * np.exp(-1j * k * phis)))
        for k in (-2, -1, 0, 1, 2)
    }
    winding_number = float(np.sum(np.angle(np.roll(det_D_loop, -1) / det_D_loop)) / (2.0 * np.pi))

    # -------------------------------------------------------------------------
    # Step 3: Exact PDICalculator.fq Winding Integral & Intra/Seam Bond Split
    # (src/helpers.py#L1920-L2064)
    # -------------------------------------------------------------------------
    pdi_calc = hp.PDICalculator(t, alpha, gamma, Ls, Vdisx, 1.0)
    pdi_val = float(pdi_calc.fq(vz, mu, NL=nl_pdi))

    # Endpoint effective Hamiltonian from PDICalculator.SigR (H_end + sigr[-1])
    H_end_pdi = np.block([
        [pdi_calc.H1(vz, mu, 1), pdi_calc.zero4],
        [pdi_calc.zero4, pdi_calc.H1(vz, mu, Ls)],
    ]) + pdi_calc.sigr[Ls // 2 - 1]
    pdi_sigma_lr_intra = H_end_pdi[:4, 4:]

    # Decompose PDICalculator.fq trace integral over coarse/fine q grid into
    # intra-wire bond sum (gg0 + gg2) vs inter-wire seam bond (exp(+-i Nx q) * gg1)
    delta_q = 2.0 * np.pi / (Ls * nl_pdi)
    q_pts = np.linspace(-np.pi / Ls, -0.5 * delta_q, max(nl_pdi // 2, 10))
    tr_intra_bonds = 0.0 + 0.0j
    tr_seam_bond = 0.0 + 0.0j
    for qq in q_pts:
        gg0, gg1, gg2 = pdi_calc.G0(vz, mu, qq)
        g12_intra = (gg0[0:4, 8:12] + gg0[12:16, 4:8] + gg2[0:4, 4:8]) / Ls
        g21_intra = (gg0[8:12, 0:4] + gg0[4:8, 12:16] + gg2[4:8, 0:4]) / Ls
        g12_seam = (np.exp(-1.0j * Ls * qq) * gg1[4:8, 0:4]) / Ls
        g21_seam = (np.exp(+1.0j * Ls * qq) * gg1[0:4, 4:8]) / Ls
        tr_intra_bonds += np.trace(pdi_calc.S @ (pdi_calc.h1T @ g12_intra - pdi_calc.h1 @ g21_intra))
        tr_seam_bond += np.trace(pdi_calc.S @ (pdi_calc.h1T @ g12_seam - pdi_calc.h1 @ g21_seam))

    return {
        "mu": float(mu),
        "vz": float(vz),
        "Q_pfaff": q_pfaff,
        "PfP": PfP,
        "PfM": PfM,
        "C_intra_pfaff": c_intra_pf,
        "C_inter_pfaff": c_inter_pf,
        "ratio_pfaff": abs(c_inter_pf) / max(abs(c_intra_pf), 1e-30),
        "abs_diff_pfaff": abs(c_inter_pf) - abs(c_intra_pf),
        "norm_diff_pfaff": (abs(c_inter_pf) - abs(c_intra_pf)) / max(abs(c_inter_pf) + abs(c_intra_pf), 1e-30),
        "det_D_0": det_D_0,
        "det_D_pi": det_D_pi,
        "c_intra_complex": harmonics[0],
        "c_even_total": harmonics[-2] + harmonics[0] + harmonics[2],
        "c_inter_p1": harmonics[1],
        "c_inter_m1": harmonics[-1],
        "c_inter_net": harmonics[1] + harmonics[-1],
        "ratio_chiral": abs(harmonics[1] + harmonics[-1]) / max(abs(harmonics[-2] + harmonics[0] + harmonics[2]), 1e-30),
        "chiral_winding": winding_number,
        "PDI_fq": pdi_val,
        "sigma_intra_frobenius": float(np.linalg.norm(sigma_lr_intra)),
        "pdi_sigma_intra_frobenius": float(np.linalg.norm(pdi_sigma_lr_intra)),
        "t_inter_frobenius": float(np.linalg.norm(t_lr_inter)),
        "pdi_trace_intra_bonds": complex(-tr_intra_bonds / len(q_pts)),
        "pdi_trace_seam_bond": complex(-tr_seam_bond / len(q_pts)),
    }


def print_report(res: Dict[str, Any], tag: str = "") -> None:
    hdr = f" ({tag})" if tag else ""
    print("=" * 78)
    print(f"mu = {res['mu']:.2f} meV, Vz = {res['vz']:.2f} meV{hdr}  |  Pfaffian Q = {res['Q_pfaff']}, PDI = {res['PDI_fq']:+.4f}")
    print("=" * 78)
    print(f"  [Identity Check] PfP - Re det D(0)  = {res['PfP'] - res['det_D_0'].real:+.3e}")
    print(f"  [Identity Check] PfM - Re det D(pi) = {res['PfM'] - res['det_D_pi'].real:+.3e}")
    print("  1. Pfaffian Decimation Couplings (real scalars):")
    print(f"     Pf_P (PBC, phi=0)     = {res['PfP']:+.6e}")
    print(f"     Pf_M (APBC, phi=pi)   = {res['PfM']:+.6e}")
    print(f"     C_intra = (PfP+PfM)/2 = {res['C_intra_pfaff']:+.6e}  (single-wire intra-wire coupling)")
    print(f"     C_inter = (PfP-PfM)/2 = {res['C_inter_pfaff']:+.6e}  (repeated-wire inter-wire coupling)")
    print(f"     |C_inter| - |C_intra| = {res['abs_diff_pfaff']:+.6e}  (> 0 => Topological)")
    print(f"     (|C_inter|-|C_intra|)/(|C_inter|+|C_intra|) = {res['norm_diff_pfaff']:+.4f}  (> 0 => Topological)")
    print(f"     |C_inter| / |C_intra| = {res['ratio_pfaff']:.4f}  (> 1.0 => Topological)")
    print("  2. Complex Chiral Winding Couplings det D(phi) (phi = Nx * q):")
    c0 = res["c_intra_complex"]
    ce = res["c_even_total"]
    cp1 = res["c_inter_p1"]
    cm1 = res["c_inter_m1"]
    cnet = res["c_inter_net"]
    print(f"     c_0   (intra-wire offset)    = {c0.real:+.6e} {c0.imag:+.2e}j")
    print(f"     c_even (c_0 + c_+2 + c_-2)   = {ce.real:+.6e} {ce.imag:+.2e}j")
    print(f"     c_+1  (inter-wire e^(+i phi))= {cp1.real:+.6e} {cp1.imag:+.2e}j")
    print(f"     c_-1  (inter-wire e^(-i phi))= {cm1.real:+.6e} {cm1.imag:+.2e}j")
    print(f"     c_inter_net (c_+1 + c_-1)    = {cnet.real:+.6e} {cnet.imag:+.2e}j")
    print(f"     Chiral Winding Number        = {res['chiral_winding']:+.4f}")
    print("  3. Raw 4x4 Endpoint Matrix Norms (Decimated Open-Wire vs Bare Inter-Wire Seam):")
    print(f"     ||H_intra_LR||_F (Pfaff / PDI) = {res['sigma_intra_frobenius']:.4f} / {res['pdi_sigma_intra_frobenius']:.4f} meV")
    print(f"     ||T_inter_LR||_F               = {res['t_inter_frobenius']:.4f} meV")
    print(f"     PDI seam-bond mean trace       = {res['pdi_trace_seam_bond'].real:+.4f} {res['pdi_trace_seam_bond'].imag:+.2e}j")
    print(f"     PDI intra-bonds mean trace     = {res['pdi_trace_intra_bonds'].real:+.4f} {res['pdi_trace_intra_bonds'].imag:+.2e}j")


def _sweep_mu_row_worker(
    args: Tuple[int, float, np.ndarray, float, float, float, float, int, np.ndarray]
) -> Tuple[int, np.ndarray, np.ndarray, np.ndarray]:
    """Compute PfP, PfM, and Q_pfaff across one mu row using PfaffianSimulator.HHN2Dx."""
    i_mu, mu_val, vz_vals, t, alpha, gamma, Delta0, Ls, Vdisx = args
    ax = 200.0 / alpha
    ms = 1000.0 * eta_m / (2.0 * ax**2 * t)
    sim = PfaffianSimulator(
        Nx=Ls,
        Ny=1,
        delta_N=0,
        ax=ax,
        ay=ax,
        ms=ms,
        gamma0=gamma,
        delta0=Delta0,
        method="h",
    )
    sim.load_disorder(Vdisx)

    n_vz = len(vz_vals)
    pfp_row = np.empty(n_vz, dtype=float)
    pfm_row = np.empty(n_vz, dtype=float)
    q_row = np.empty(n_vz, dtype=int)
    for j_vz, vz_val in enumerate(vz_vals):
        pff = sim.HHN2Dx(float(vz_val), float(mu_val), 1.0, gamma, 0.0)
        pfp = float(pff[0][0])
        pfm = float(pff[1][0])
        pfp_row[j_vz] = pfp
        pfm_row[j_vz] = pfm
        q_row[j_vz] = int(round((1.0 - np.sign(pfp) * np.sign(pfm)) / 2.0))
    return i_mu, pfp_row, pfm_row, q_row


def _plot_coupling_difference_comparison(
    mu_vals: np.ndarray,
    vz_vals: np.ndarray,
    abs_diff: np.ndarray,
    norm_diff: np.ndarray,
    overlays: List[Tuple[np.ndarray, str, str, str, float]],
    title_suffix: str,
    out_paths: List[Path],
) -> None:
    """
    Plot 1x2 Red-White-Blue (0 = white) inter/intra coupling magnitude difference maps with
    specified invariant contour overlays:
      overlays = [(mask_2d, label, color, linestyle, linewidth), ...]
    """
    fig, axes = plt.subplots(1, 2, figsize=(16.5, 7.2), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.06, right=0.96, bottom=0.10, top=0.84, wspace=0.16)

    panels = [
        (
            axes[0],
            abs_diff,
            TwoSlopeNorm(vmin=-3.0e5, vcenter=0.0, vmax=3.0e5),
            r"(a) Coupling Difference $|C_{\mathrm{inter}}| - |C_{\mathrm{intra}}|$ (clipped $\pm 3\times 10^5$, $0$ = white)",
            r"$|C_{\mathrm{inter}}| - |C_{\mathrm{intra}}|$",
            "both",
        ),
        (
            axes[1],
            norm_diff,
            TwoSlopeNorm(vmin=-1.0, vcenter=0.0, vmax=1.0),
            r"(b) Normalized Difference $\frac{|C_{\mathrm{inter}}| - |C_{\mathrm{intra}}|}{|C_{\mathrm{inter}}| + |C_{\mathrm{intra}}|} \in [-1, +1]$ ($0$ = white)",
            r"$(|C_{\mathrm{inter}}| - |C_{\mathrm{intra}}|) / (|C_{\mathrm{inter}}| + |C_{\mathrm{intra}}|)$",
            "neither",
        ),
    ]

    legend_handles = [
        Line2D([0], [0], color=col, linestyle=ls, linewidth=lw, label=lbl)
        for _, lbl, col, ls, lw in overlays
    ]

    for ax, arr, norm, ttl, cbar_lbl, ext_mode in panels:
        im = ax.pcolormesh(vz_vals, mu_vals, arr, shading="auto", cmap="bwr", norm=norm)
        for mask_2d, _, col, ls, lw in overlays:
            if np.any(mask_2d):
                ax.contour(
                    vz_vals,
                    mu_vals,
                    mask_2d.astype(float),
                    levels=[0.5],
                    colors=[col],
                    linestyles=[ls],
                    linewidths=[lw],
                    zorder=10,
                )
        ax.set_title(ttl, fontsize=11.0, fontweight="bold", pad=8)
        ax.set_xlabel(r"$V_z$ [meV]", fontsize=12)
        ax.set_xlim(float(vz_vals[0]), float(vz_vals[-1]))
        ax.set_ylim(float(mu_vals[0]), float(mu_vals[-1]))
        ax.legend(
            handles=legend_handles,
            loc="upper left",
            fontsize=10.0,
            framealpha=0.92,
            facecolor="white",
            edgecolor="#334155",
        )
        cb = fig.colorbar(im, ax=ax, extend=ext_mode, pad=0.02, fraction=0.046)
        cb.set_label(cbar_lbl, fontsize=11)

    axes[0].set_ylabel(r"$\mu$ [meV]", fontsize=12)
    fig.suptitle(
        f"[EXPLORATORY / QUICK-INSPECT — Unregistered] Tdispfaff_roi Coupling Difference ($|C_{{\\mathrm{{inter}}}}| - |C_{{\\mathrm{{intra}}}}|$) | {title_suffix}",
        fontsize=12.8,
        fontweight="bold",
        y=0.95,
    )
    for out_path in out_paths:
        fig.savefig(out_path, dpi=220)
        print(f"Saved: {out_path}")
    plt.close(fig)


def run_grid_sweep_and_plot(data_dir: Path, out_dir: Path, workers: int = 23) -> None:
    """Run full 100x25 coupling sweep on Tdispfaff_roi and generate Pfaffian + SI overlay plots."""
    out_dir.mkdir(parents=True, exist_ok=True)
    st = np.load(data_dir / "state.npz")
    t = float(st["t"])
    alpha = float(st["alpha"])
    gamma = float(st["gamma"])
    Delta0 = float(st["Delta0"])
    Ls = int(st["Ls"])
    Vdisx = np.asarray(st["Vdisx"], dtype=float)

    ds_spec = xr.open_dataset(data_dir / "spectra_and_topology.nc", engine="h5netcdf")
    mu_vals = ds_spec.coords["chemical_potential"].values.astype(float)
    vz_vals = ds_spec.coords["zeeman_field"].values.astype(float)
    ds_spec.close()

    n_mu, n_vz = len(mu_vals), len(vz_vals)
    pfp_grid = np.empty((n_mu, n_vz), dtype=float)
    pfm_grid = np.empty((n_mu, n_vz), dtype=float)
    q_pfaff_grid = np.empty((n_mu, n_vz), dtype=int)

    tasks = [
        (i_mu, float(mu_val), vz_vals, t, alpha, gamma, Delta0, Ls, Vdisx)
        for i_mu, mu_val in enumerate(mu_vals)
    ]
    n_workers = max(1, min(int(workers), n_mu))
    with mp.Pool(processes=n_workers) as pool:
        for i_mu, pfp_row, pfm_row, q_row in pool.map(_sweep_mu_row_worker, tasks):
            pfp_grid[i_mu, :] = pfp_row
            pfm_grid[i_mu, :] = pfm_row
            q_pfaff_grid[i_mu, :] = q_row

    c_intra = 0.5 * (pfp_grid + pfm_grid)
    c_inter = 0.5 * (pfp_grid - pfm_grid)
    c_intra_safe = np.where(c_intra == 0.0, 1e-30, c_intra)
    signed_ratio = c_inter / c_intra_safe
    abs_ratio = np.abs(c_inter) / np.maximum(np.abs(c_intra), 1e-30)
    log10_ratio = np.log10(np.maximum(abs_ratio, 1e-30))
    abs_diff = np.abs(c_inter) - np.abs(c_intra)
    norm_diff = abs_diff / np.maximum(np.abs(c_inter) + np.abs(c_intra), 1e-30)

    assert np.array_equal(q_pfaff_grid == 1, abs_diff > 0.0), (
        "Mismatch between Pfaffian Q == 1 and |C_inter| - |C_intra| > 0.0"
    )

    si_cache_path = (
        REPO_ROOT
        / "Outputs"
        / "slides"
        / "Tdispfaff_roi_2026_11_18"
        / "cache"
        / "tdispfaff_roi_zero_bias_scattering_all5.npz"
    )
    if not si_cache_path.exists():
        raise FileNotFoundError(f"Zero-bias Scattering Invariant cache not found: {si_cache_path}")
    si_cache = np.load(si_cache_path)
    if not (np.allclose(mu_vals, si_cache["mu_vals"]) and np.allclose(vz_vals, si_cache["vz_vals"])):
        raise ValueError("SI cache (mu_vals, vz_vals) coordinates do not match spectra_and_topology.nc")

    det_rl = si_cache["det_rL"]  # shape (5, 100, 25)
    target_gns = si_cache["target_gns"]
    si_c0 = det_rl[0] < 0.0
    si_c4 = det_rl[4] < 0.0

    npz_path = out_dir / "Tdispfaff_roi_inter_intra_couplings.npz"
    np.savez_compressed(
        npz_path,
        mu_vals=mu_vals,
        vz_vals=vz_vals,
        PfP=pfp_grid,
        PfM=pfm_grid,
        C_intra=c_intra,
        C_inter=c_inter,
        signed_ratio=signed_ratio,
        abs_ratio=abs_ratio,
        log10_ratio=log10_ratio,
        abs_diff=abs_diff,
        norm_diff=norm_diff,
        Q_pfaff=q_pfaff_grid,
        target_gns=target_gns,
        det_rL=det_rl,
        si_c0=si_c0,
        si_c4=si_c4,
    )
    print(f"Saved grid arrays: {npz_path}")
    print(
        f"Summary: Q_pfaff==1 pixels = {(q_pfaff_grid == 1).sum()}/{q_pfaff_grid.size} | "
        f"(|C_inter| - |C_intra| > 0) pixels = {(abs_diff > 0.0).sum()}/{abs_diff.size} (exact_match=True)"
    )
    print(
        f"         SI Cutter #0 (G_N={float(target_gns[0]):.2f}) pixels = {int(si_c0.sum())}/{si_c0.size} | "
        f"SI Cutter #4 (G_N={float(target_gns[4]):.2f}) pixels = {int(si_c4.sum())}/{si_c4.size}"
    )

    # Plot 1: Pfaffian invariant overlay (NOT PDI)
    _plot_coupling_difference_comparison(
        mu_vals=mu_vals,
        vz_vals=vz_vals,
        abs_diff=abs_diff,
        norm_diff=norm_diff,
        overlays=[
            (q_pfaff_grid == 1, rf"Pfaffian $Q = 1$ ({int((q_pfaff_grid == 1).sum())} px)", "#000000", "-", 1.8),
        ],
        title_suffix=r"Overlay: Pfaffian Invariant ($Q_{\mathrm{Pfaff}} = 1$, $T = 0$)",
        out_paths=[
            out_dir / "Tdispfaff_roi_inter_intra_diff_pfaffian.png",
            out_dir / "Tdispfaff_roi_inter_intra_ratio_pfaffian.png",
        ],
    )

    # Plot 2: Zero-bias Scattering Invariant overlay
    _plot_coupling_difference_comparison(
        mu_vals=mu_vals,
        vz_vals=vz_vals,
        abs_diff=abs_diff,
        norm_diff=norm_diff,
        overlays=[
            (si_c4, rf"SI Cutter #4 ($G_N={float(target_gns[4]):.2f}$: {int(si_c4.sum())} px)", "#000000", "-", 1.8),
            (si_c0, rf"SI Cutter #0 ($G_N={float(target_gns[0]):.2f}$: {int(si_c0.sum())} px)", "#15803d", "--", 1.5),
        ],
        title_suffix=r"Overlay: Scattering Invariant ($\det r_L(E=0) < 0$)",
        out_paths=[
            out_dir / "Tdispfaff_roi_inter_intra_diff_scattering_invariant.png",
            out_dir / "Tdispfaff_roi_inter_intra_ratio_scattering_invariant.png",
        ],
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute Pfaffian/PDI intra-wire vs inter-wire couplings.")
    parser.add_argument("--mu", type=float, default=None, help="Single chemical potential (meV) to evaluate.")
    parser.add_argument("--vz", type=float, default=None, help="Single Zeeman field (meV) to evaluate.")
    parser.add_argument("--sweep", action="store_true", help="Run full Tdispfaff_roi 100x25 sweep and generate overlay plots.")
    parser.add_argument("--workers", type=int, default=23, help="Number of worker processes for --sweep.")
    args = parser.parse_args()

    data_dir = REPO_ROOT / "Outputs" / "Data" / "Tdispfaff_roi"
    if args.sweep:
        run_grid_sweep_and_plot(data_dir, REPO_ROOT / "exploratory", workers=args.workers)
        return

    st = np.load(data_dir / "state.npz")
    t = float(st["t"])
    alpha = float(st["alpha"])
    gamma = float(st["gamma"])
    Delta0 = float(st["Delta0"])
    Ls = int(st["Ls"])
    Vdisx = np.asarray(st["Vdisx"], dtype=float)

    print("[EXPLORATORY / QUICK-INSPECT — Unregistered] Intra-Wire vs Inter-Wire Coupling Analysis")
    print(f"Dataset: {data_dir} | Ls={Ls}, t={t:.4f}, alpha={alpha:.4f}, gamma={gamma:.4f}, Delta0={Delta0:.4f}")

    if args.mu is not None and args.vz is not None:
        res = compute_wire_couplings(args.mu, args.vz, t, alpha, gamma, Delta0, Ls, Vdisx)
        print_report(res, "Custom Point")
    else:
        cases = [
            (2.46, 0.50, "Poorly-localized topological: weight_loc=0.863, mzm_sep=0.40"),
            (2.46, 0.74, "Well-localized topological: weight_loc=0.990, mzm_sep=0.60"),
            (2.46, 0.64, "Trivial between them: weight_loc=0.500, Pfaff=0"),
        ]
        for mu_v, vz_v, desc in cases:
            res = compute_wire_couplings(mu_v, vz_v, t, alpha, gamma, Delta0, Ls, Vdisx)
            print_report(res, desc)


if __name__ == "__main__":
    main()
