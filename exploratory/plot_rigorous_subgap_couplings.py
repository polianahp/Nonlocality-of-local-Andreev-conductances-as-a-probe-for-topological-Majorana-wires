#!/usr/bin/env python3
"""
[EXPLORATORY / QUICK-INSPECT — Unregistered]
Compute pole-free, UV-free physical Majorana intra-wire vs. inter-wire coupling
energies (in ueV) across the 100x25 Tdispfaff_roi grid using the exact full-wire
600x600 chiral block D = U_+^T H U_- of the renormalized BdG Hamiltonian (Z * H),
and generate Red-White-Blue (0 = white) phase maps with Pfaffian and Scattering
Invariant overlays.
"""
from __future__ import annotations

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
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import xarray as xr

REPO_ROOT = Path("/home/pseudonym/Documents/Code/NonlocalProtocol").resolve()
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import src.helpers as hp

_WORKER_CTX: Dict[str, Any] = {}


def _solve_min_sv(D_mat: sp.csc_matrix, need_vecs: bool = False) -> Any:
    """Compute smallest singular value (and optionally left/right vectors) via splu + inverse iteration."""
    lu = spla.splu(D_mat)
    rng = np.random.default_rng(12345)
    v = rng.standard_normal(D_mat.shape[1])
    v /= np.linalg.norm(v)
    for _ in range(10):
        u = lu.solve(v, trans="T")
        w = lu.solve(u, trans="N")
        v = w / np.linalg.norm(w)
    u = lu.solve(v, trans="T")
    sigma_min = 1.0 / float(np.linalg.norm(u))
    if not need_vecs:
        return sigma_min
    return sigma_min, v, u * sigma_min


def _init_row_worker(
    D_00: sp.csc_matrix,
    D_mu: sp.csc_matrix,
    D_vz: sp.csc_matrix,
    D_seam: sp.csc_matrix,
    vz_vals: np.ndarray,
) -> None:
    """Store read-only sparse operators in worker process globals."""
    _WORKER_CTX["D_00"] = D_00
    _WORKER_CTX["D_mu"] = D_mu
    _WORKER_CTX["D_vz"] = D_vz
    _WORKER_CTX["D_seam"] = D_seam
    _WORKER_CTX["vz_vals"] = vz_vals


def _eval_mu_row(
    task: Tuple[int, float, np.ndarray, np.ndarray]
) -> Tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute open-wire MZM energies and PBC/APBC ring lowest energies (in ueV) for one mu row."""
    i_mu, mu_val, _, _ = task
    D_base = _WORKER_CTX["D_00"] + float(mu_val) * _WORKER_CTX["D_mu"]
    D_vz = _WORKER_CTX["D_vz"]
    D_seam = _WORKER_CTX["D_seam"]
    vz_vals = _WORKER_CTX["vz_vals"]

    n_vz = len(vz_vals)
    e_intra_mzm = np.empty(n_vz, dtype=float)
    e_inter_mzm = np.empty(n_vz, dtype=float)
    e0_pbc = np.empty(n_vz, dtype=float)
    e0_apbc = np.empty(n_vz, dtype=float)

    for j_vz, vz_val in enumerate(vz_vals):
        D_open = (D_base + float(vz_val) * D_vz).tocsc()
        sig_o, v_m, u_p = _solve_min_sv(D_open, need_vecs=True)
        e_intra_mzm[j_vz] = sig_o * 1e3
        e_inter_mzm[j_vz] = abs(float(u_p @ (D_seam @ v_m))) * 1e3
        e0_pbc[j_vz] = _solve_min_sv((D_open + D_seam).tocsc(), need_vecs=False) * 1e3
        e0_apbc[j_vz] = _solve_min_sv((D_open - D_seam).tocsc(), need_vecs=False) * 1e3

    return i_mu, e_intra_mzm, e_inter_mzm, e0_pbc, e0_apbc


def _plot_rigorous_couplings(
    mu_vals: np.ndarray,
    vz_vals: np.ndarray,
    delta_e_mzm_uev: np.ndarray,
    delta_eps_ring_uev: np.ndarray,
    overlays: List[Tuple[np.ndarray, str, str, str, float]],
    title_suffix: str,
    out_path: Path,
) -> None:
    """
    Plot 1x2 Red-White-Blue (0 = white) subgap coupling energy difference maps (in ueV)
    with specified invariant contour overlays.
    """
    fig, axes = plt.subplots(1, 2, figsize=(16.5, 7.2), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.06, right=0.96, bottom=0.10, top=0.84, wspace=0.16)

    panels = [
        (
            axes[0],
            delta_e_mzm_uev,
            TwoSlopeNorm(vmin=-15.0, vcenter=0.0, vmax=15.0),
            r"(a) Direct Open-Wire MZM Pair $E_{\mathrm{inter}}^{\mathrm{MZM}} - E_{\mathrm{intra}}^{\mathrm{MZM}}$ ($\mu$eV, $0$ = white)",
            r"$\Delta E^{\mathrm{MZM}}$ ($\mu$eV)",
        ),
        (
            axes[1],
            delta_eps_ring_uev,
            TwoSlopeNorm(vmin=-25.0, vcenter=0.0, vmax=25.0),
            r"(b) Exact Full-Ring Subgap Difference $|\varepsilon_{\mathrm{inter}}^{\mathrm{ring}}| - |\varepsilon_{\mathrm{intra}}^{\mathrm{ring}}|$ ($\mu$eV, $0$ = white)",
            r"$\Delta \varepsilon^{\mathrm{ring}}$ ($\mu$eV)",
        ),
    ]

    legend_handles = [
        Line2D([0], [0], color=col, linestyle=ls, linewidth=lw, label=lbl)
        for _, lbl, col, ls, lw in overlays
    ]

    for ax, arr, norm, ttl, cbar_lbl in panels:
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
        ax.set_title(ttl, fontsize=10.8, fontweight="bold", pad=8)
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
        cb = fig.colorbar(im, ax=ax, extend="both", pad=0.02, fraction=0.046)
        cb.set_label(cbar_lbl, fontsize=11)

    axes[0].set_ylabel(r"$\mu$ [meV]", fontsize=12)
    fig.suptitle(
        f"[EXPLORATORY / QUICK-INSPECT — Unregistered] Tdispfaff_roi Rigorous Subgap Coupling Differences ($\mu$eV) | {title_suffix}",
        fontsize=12.8,
        fontweight="bold",
        y=0.95,
    )
    fig.savefig(out_path, dpi=220)
    plt.close(fig)
    print(f"Saved: {out_path}")


def main() -> None:
    data_dir = REPO_ROOT / "Outputs" / "Data" / "Tdispfaff_roi"
    out_dir = REPO_ROOT / "exploratory"
    out_dir.mkdir(parents=True, exist_ok=True)

    st = np.load(data_dir / "state.npz")
    t = float(st["t"])
    alpha = float(st["alpha"])
    gamma = float(st["gamma"])
    Delta0 = float(st["Delta0"])
    Ls = int(st["Ls"])
    Vdisx = np.asarray(st["Vdisx"], dtype=float)
    Z = Delta0 / (Delta0 + gamma)

    ds_spec = xr.open_dataset(data_dir / "spectra_and_topology.nc", engine="h5netcdf")
    mu_spec = ds_spec.coords["chemical_potential"].values.astype(float)
    vz_spec = ds_spec.coords["zeeman_field"].values.astype(float)
    ds_spec.close()

    pfaff_npz = np.load(out_dir / "Tdispfaff_roi_inter_intra_couplings.npz")
    mu_vals = pfaff_npz["mu_vals"].astype(float)
    vz_vals = pfaff_npz["vz_vals"].astype(float)
    if not (np.allclose(mu_vals, mu_spec) and np.allclose(vz_vals, vz_spec)):
        raise ValueError("Coordinate mismatch between couplings NPZ and spectra_and_topology.nc")

    pfp_grid = pfaff_npz["PfP"].astype(float)
    pfm_grid = pfaff_npz["PfM"].astype(float)
    q_pfaff = pfaff_npz["Q_pfaff"].astype(int)
    target_gns = pfaff_npz["target_gns"].astype(float)
    si_c0 = pfaff_npz["si_c0"].astype(bool)
    si_c4 = pfaff_npz["si_c4"].astype(bool)

    # Build chiral-projected sparse 600x600 operators for Z * H_open and Z * V_seam
    pdi = hp.PDICalculator(t, alpha, gamma, Ls, Vdisx, 1.0)
    S_site = np.array([[0, 0, 1, 0], [0, 0, 0, 1], [1, 0, 0, 0], [0, 1, 0, 0]], dtype=float)
    _, U_s = np.linalg.eigh(S_site)
    U_m = sp.kron(sp.eye(Ls, format="csc"), U_s[:, :2], format="csc")
    U_p = sp.kron(sp.eye(Ls, format="csc"), U_s[:, 2:], format="csc")

    H_00 = Z * sp.csc_matrix(np.real(pdi.get_full_Hamiltonian(0.0, 0.0)))
    H_10 = Z * sp.csc_matrix(np.real(pdi.get_full_Hamiltonian(1.0, 0.0))) - H_00
    H_01 = Z * sp.csc_matrix(np.real(pdi.get_full_Hamiltonian(0.0, 1.0))) - H_00

    D_00 = (U_p.T @ H_00 @ U_m).tocsc()
    D_vz = (U_p.T @ H_10 @ U_m).tocsc()
    D_mu = (U_p.T @ H_01 @ U_m).tocsc()

    V_seam_dense = np.zeros((4 * Ls, 4 * Ls), dtype=float)
    V_seam_dense[:4, -4:] = Z * np.real(pdi.h1T)
    V_seam_dense[-4:, :4] = Z * np.real(pdi.h1)
    D_seam = (U_p.T @ sp.csc_matrix(V_seam_dense) @ U_m).tocsc()

    n_mu, n_vz = len(mu_vals), len(vz_vals)
    e_intra_mzm = np.empty((n_mu, n_vz), dtype=float)
    e_inter_mzm = np.empty((n_mu, n_vz), dtype=float)
    e0_pbc = np.empty((n_mu, n_vz), dtype=float)
    e0_apbc = np.empty((n_mu, n_vz), dtype=float)

    tasks = [(i_mu, float(mu_val), pfp_grid[i_mu], pfm_grid[i_mu]) for i_mu, mu_val in enumerate(mu_vals)]
    with mp.Pool(
        processes=min(23, n_mu),
        initializer=_init_row_worker,
        initargs=(D_00, D_mu, D_vz, D_seam, vz_vals),
    ) as pool:
        for i_mu, ei_row, ex_row, ep_row, ea_row in pool.map(_eval_mu_row, tasks):
            e_intra_mzm[i_mu, :] = ei_row
            e_inter_mzm[i_mu, :] = ex_row
            e0_pbc[i_mu, :] = ep_row
            e0_apbc[i_mu, :] = ea_row

    delta_e_mzm = e_inter_mzm - e_intra_mzm

    s_p = np.where(pfp_grid >= 0.0, 1.0, -1.0)
    s_m = np.where(pfm_grid >= 0.0, 1.0, -1.0)
    eps_intra_ring = 0.5 * (s_p * e0_pbc + s_m * e0_apbc)
    eps_inter_ring = 0.5 * (s_p * e0_pbc - s_m * e0_apbc)
    delta_eps_ring = np.abs(eps_inter_ring) - np.abs(eps_intra_ring)

    # Verify algebraic identity: sign(delta_eps_ring) matches Q_pfaff == 1 on all pixels
    delta_eps_identity = (-s_p * s_m) * np.minimum(e0_pbc, e0_apbc)
    max_id_err = float(np.max(np.abs(delta_eps_ring - delta_eps_identity)))
    assert np.array_equal(delta_eps_ring > 0.0, q_pfaff == 1), (
        "Mismatch between delta_eps_ring > 0 and Q_pfaff == 1"
    )

    npz_out = out_dir / "Tdispfaff_roi_rigorous_subgap_couplings.npz"
    np.savez_compressed(
        npz_out,
        mu_vals=mu_vals,
        vz_vals=vz_vals,
        Z=Z,
        E_intra_mzm_uev=e_intra_mzm,
        E_inter_mzm_uev=e_inter_mzm,
        delta_E_mzm_uev=delta_e_mzm,
        E0_pbc_uev=e0_pbc,
        E0_apbc_uev=e0_apbc,
        eps_intra_ring_uev=eps_intra_ring,
        eps_inter_ring_uev=eps_inter_ring,
        delta_eps_ring_uev=delta_eps_ring,
        Q_pfaff=q_pfaff,
        target_gns=target_gns,
        si_c0=si_c0,
        si_c4=si_c4,
    )

    q_mask = q_pfaff == 1
    mzm_pos_in_q = int((delta_e_mzm[q_mask] > 0.0).sum())
    print(f"Saved rigorous subgap arrays: {npz_out}")
    print(f"Identity max |delta_eps_ring - (-s_p*s_m)*min(E0+, E0-)| = {max_id_err:.3e} ueV")
    print(f"Panel (a) delta_E_mzm_uev range: [{delta_e_mzm.min():.2f}, {delta_e_mzm.max():.2f}] ueV")
    print(f"Panel (b) delta_eps_ring_uev range: [{delta_eps_ring.min():.2f}, {delta_eps_ring.max():.2f}] ueV")
    print(
        f"Inside Q_pfaff==1 ({int(q_mask.sum())} px): {mzm_pos_in_q}/{int(q_mask.sum())} "
        f"({100.0 * mzm_pos_in_q / q_mask.sum():.1f}%) have isolated lowest-MZM delta_E_mzm > 0; "
        f"{int(q_mask.sum()) - mzm_pos_in_q} px require multi-band seam hybridization."
    )
    print(
        f"Outside Q_pfaff==1 ({int((~q_mask).sum())} px): "
        f"{int((delta_e_mzm[~q_mask] > 0.0).sum())} px have delta_E_mzm > 0."
    )

    # Plot 1: Pfaffian overlay
    _plot_rigorous_couplings(
        mu_vals=mu_vals,
        vz_vals=vz_vals,
        delta_e_mzm_uev=delta_e_mzm,
        delta_eps_ring_uev=delta_eps_ring,
        overlays=[
            (q_mask, rf"Pfaffian $Q = 1$ ({int(q_mask.sum())} px)", "#000000", "-", 1.8),
        ],
        title_suffix=r"Overlay: Pfaffian Invariant ($Q_{\mathrm{Pfaff}} = 1$, $T = 0$)",
        out_path=out_dir / "Tdispfaff_roi_rigorous_couplings_pfaffian.png",
    )

    # Plot 2: Scattering Invariant overlay
    _plot_rigorous_couplings(
        mu_vals=mu_vals,
        vz_vals=vz_vals,
        delta_e_mzm_uev=delta_e_mzm,
        delta_eps_ring_uev=delta_eps_ring,
        overlays=[
            (si_c4, rf"SI Cutter #4 ($G_N={float(target_gns[4]):.2f}$: {int(si_c4.sum())} px)", "#000000", "-", 1.8),
            (si_c0, rf"SI Cutter #0 ($G_N={float(target_gns[0]):.2f}$: {int(si_c0.sum())} px)", "#15803d", "--", 1.5),
        ],
        title_suffix=r"Overlay: Scattering Invariant ($\det r_L(E=0) < 0$)",
        out_path=out_dir / "Tdispfaff_roi_rigorous_couplings_scattering_invariant.png",
    )


if __name__ == "__main__":
    main()
