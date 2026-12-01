#!/usr/bin/env python3
"""
[EXPLORATORY / QUICK-INSPECT — Unregistered]
Diagnostic investigation of Cut_3 (mu = 2.46 meV) in Outputs/Data/Tdispfaff_roi/:
1. Exact OBC, PBC, and APBC low-energy BdG spectra (linear + log10|E0|).
2. Exact full-wire fermion parities P_OBC, P_PBC, P_APBC, and Kitaev invariant Q = P_PBC * P_APBC,
   cross-checked against direct 1200x1200 Pfaffian and spectra_and_topology.nc.
3. Local Majorana mass m(x) = sqrt((mu - Vdis(x))^2 + gamma^2) - Vz and local invariant p(x).
4. Marra & Nigro (arXiv:2112.00757v2) metrics:
   - Mutual Majorana density overlap Omega
   - Transition matrix element W and W / DeltaE
   - Majorana pseudospin <T_x(x)>, <T_z(x)>, <T_x^2>, <T_z^2>
   - Spin polarization <S_x^2>, <S_z^2>
   - Wavefunction IPR at OBC, PBC, and APBC crossings.
"""
from __future__ import annotations

import sys
from pathlib import Path
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import xarray as xr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO_ROOT = Path("/home/pseudonym/Documents/Code/NonlocalProtocol").resolve()
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.pfaffian_invariant import PfaffianSimulator, pfaffian, eta_m
from src import helpers as hp


def build_full_H_pfaff_basis(sim: PfaffianSimulator, vz: float, mu: float, Vdisx: np.ndarray, bc: str = "OBC") -> sp.csc_matrix:
    """
    Construct the EXACT full 4*Nx x 4*Nx real symmetric BdG Hamiltonian in PfaffianSimulator's
    unfolded site ordering (x = 0, 1, ..., Nx-1), basis (c_up, c_dn, c_up^dag, c_dn^dag)^T.
    bc in {'OBC', 'PBC', 'APBC'}.
    """
    Nx = sim.Nx
    eps0 = sim.epsilon0
    tx = sim.tx
    ax = sim.alphax
    gam = sim.gamma0

    # 4x4 onsite templates
    h_base = np.array([
        [eps0 - mu, vz, 0.0, gam],
        [vz, eps0 - mu, -gam, 0.0],
        [0.0, -gam, -eps0 + mu, -vz],
        [gam, 0.0, -vz, -eps0 + mu],
    ], dtype=float)
    v_mat = np.diag([1.0, 1.0, -1.0, -1.0])

    # Forward hopping <x+1 | H | x> matching PfaffianSimulator T2D / T1
    # Check PfaffianSimulator: chain 1 goes 0 -> 1 -> ... -> Nx/2-1 with T2D block_1 = <x+1|H|x> or <x|H|x+1>?
    # In HHN2Dx: Hi = h0 - T2D^dagger @ Hi1 @ T2D where Hi1 is at index ii+1 (closer to center).
    # In block matrix [[H_ii, T_out], [T_out^dag, H_{ii+1}]], Schur complement is H_ii - T_out H_{ii+1}^{-1} T_out^dag.
    # So T2D^dag = <ii | H | ii+1>, hence T2D = <ii+1 | H | ii>.
    # In build_T2D, chain 1 (first 4x4 block) has [-tx, -0.5*ax; +0.5*ax, -tx] on particle block.
    T_fwd = np.array([
        [-tx, -0.5 * ax, 0.0, 0.0],
        [0.5 * ax, -tx, 0.0, 0.0],
        [0.0, 0.0, tx, 0.5 * ax],
        [0.0, 0.0, -0.5 * ax, tx],
    ], dtype=float)
    T_bwd = T_fwd.T

    rows, cols, vals = [], [], []

    def add_block(bi: int, bj: int, mat: np.ndarray) -> None:
        r0, c0 = 4 * bi, 4 * bj
        for dr in range(4):
            for dc in range(4):
                v = mat[dr, dc]
                if v != 0.0:
                    rows.append(r0 + dr)
                    cols.append(c0 + dc)
                    vals.append(v)

    for x in range(Nx):
        add_block(x, x, h_base + Vdisx[x] * v_mat)
        if x < Nx - 1:
            add_block(x + 1, x, T_fwd)
            add_block(x, x + 1, T_bwd)

    if bc == "PBC":
        add_block(0, Nx - 1, T_fwd)
        add_block(Nx - 1, 0, T_bwd)
    elif bc == "APBC":
        add_block(0, Nx - 1, -T_fwd)
        add_block(Nx - 1, 0, -T_bwd)
    elif bc != "OBC":
        raise ValueError(f"Unknown bc={bc}")

    return sp.csc_matrix((vals, (rows, cols)), shape=(4 * Nx, 4 * Nx))


def exact_decimation_parities(sim: PfaffianSimulator, vz: float, mu: float) -> tuple[int, int, int, float, float, float]:
    """
    Exact O(Nx) Schur-complement Pfaffian tracking ALL pivot Pfaffian signs so that
    P_OBC, P_PBC, and P_APBC each carry the EXACT sign of the full 4*Nx x 4*Nx Pfaffian
    (not just the ratio P_PBC * P_APBC).
    """
    h0 = sim.build_H02D(vz, mu, 0.0)
    last_idx = sim.Nx // 2 - 1
    v_diss_factor = sim.Vdiss[last_idx][:, np.newaxis] * sim.V2D
    sc_diss_factor = sim.gamma0 * sim.SCdiss2D[last_idx][:, np.newaxis] * sim.delta_2D

    Hi = sim.Symm(h0 + sim.T1 + v_diss_factor + sc_diss_factor)
    eta = 1e-12j * np.eye(Hi.shape[0])

    # Track cumulative sign of pivot Pfaffians: pf(H_full S) = prod_{step} pf(Hi_step S2D) * pf(H_final S2D)
    cum_sign = 1.0
    for ii in range(sim.Nx // 2 - 2, -1, -1):
        piv_mat = np.real(sim.Asymm(Hi @ sim.S2D))
        pf_piv = float(np.real(pfaffian(piv_mat, method="h")))
        if pf_piv == 0.0:
            cum_sign *= 0.0
        else:
            cum_sign *= 1.0 if pf_piv > 0 else -1.0

        Hi1 = sim.Symm(np.linalg.inv(Hi + eta))
        v_diss_factor = sim.Vdiss[ii][:, np.newaxis] * sim.V2D
        sc_diss_factor = sim.gamma0 * sim.SCdiss2D[ii][:, np.newaxis] * sim.delta_2D
        Hi = sim.Symm(h0 + v_diss_factor + sc_diss_factor - sim.T2D.conj().T @ Hi1 @ sim.T2D)

    pf_obc_end = float(np.real(pfaffian(np.real(sim.Asymm(Hi @ sim.S2D)), method="h")))
    pf_pbc_end = float(np.real(pfaffian(np.real(sim.Asymm(sim.Symm(Hi + sim.T1_outer) @ sim.S2D)), method="h")))
    pf_apbc_end = float(np.real(pfaffian(np.real(sim.Asymm(sim.Symm(Hi - sim.T1_outer) @ sim.S2D)), method="h")))

    s_obc = int(np.sign(cum_sign * pf_obc_end))
    s_pbc = int(np.sign(cum_sign * pf_pbc_end))
    s_apbc = int(np.sign(cum_sign * pf_apbc_end))
    return s_obc, s_pbc, s_apbc, cum_sign * pf_obc_end, cum_sign * pf_pbc_end, cum_sign * pf_apbc_end


def lowest_eigs(H_sp: sp.csc_matrix, k: int = 8) -> tuple[np.ndarray, np.ndarray]:
    evals, evecs = spla.eigsh(H_sp, k=k, sigma=0.0, which="LM", tol=1e-12)
    order = np.argsort(evals)
    return evals[order], evecs[:, order]


def marra_metrics_from_eig(H_sp: sp.csc_matrix, evals: np.ndarray, evecs: np.ndarray, Nx: int) -> dict:
    """
    Compute Marra & Nigro (arXiv:2112.00757v2) metrics for the lowest-energy positive eigenstate:
    In basis (u_up, u_dn, v_up, v_dn)^T where H is real symmetric and C = tau_x K:
      psi_A = (I + C) psi / sqrt(2)
      psi_B = (I - C) psi / (i sqrt(2))
    Wait: since H is real, eigenvectors psi are real (up to global phase).
    Choose real gauge for psi_+ (the smallest positive eigenvalue).
    """
    pos_idx = np.where(evals >= 0)[0]
    i0 = pos_idx[np.argmin(evals[pos_idx])]
    E0 = float(evals[i0])
    E1 = float(np.sort(evals[pos_idx])[1]) if len(pos_idx) > 1 else np.nan

    psi = evecs[:, i0].copy()
    # Fix real gauge (since H is real symmetric, eigsh returns real vectors)
    psi = np.real(psi)
    psi /= np.linalg.norm(psi)

    # Reshape (Nx, 4): [u_up, u_dn, v_up, v_dn]
    psi4 = psi.reshape(Nx, 4)
    u = psi4[:, 0:2]  # (Nx, 2)
    v = psi4[:, 2:4]  # (Nx, 2)

    # Particle-hole C = tau_x K maps (u, v) -> (v*, u*) = (v, u) for real psi
    # psi_A = (psi + C psi) / sqrt(2) -> 1/sqrt(2) * (u+v, u+v)
    # psi_B = (psi - C psi) / (i sqrt(2)) -> 1/(i sqrt(2)) * (u-v, -(u-v))
    psi_A = np.zeros_like(psi4, dtype=complex)
    psi_A[:, 0:2] = (u + v) / np.sqrt(2.0)
    psi_A[:, 2:4] = (v + u) / np.sqrt(2.0)

    psi_B = np.zeros_like(psi4, dtype=complex)
    psi_B[:, 0:2] = (u - v) / (1j * np.sqrt(2.0))
    psi_B[:, 2:4] = (v - u) / (1j * np.sqrt(2.0))

    # Partial Majorana densities (normalized so sum_x rho_A = sum_x rho_B = 1)
    # Note Marra Eq. (5): |psi_A(x)|^2 = sum_sigma |u_sigma + v_sigma^*|^2 = sum_4 |psi_A(x)|^2
    rho_A = np.sum(np.abs(psi_A) ** 2, axis=1)
    rho_B = np.sum(np.abs(psi_B) ** 2, axis=1)
    rho_tot = np.sum(np.abs(psi4) ** 2, axis=1)

    # Mutual overlap Omega = sum_x |psi_A(x)| |psi_B(x)| (Marra Eq. 8)
    # Note: normalize rho_A, rho_B by their sums (= 1 if |psi_A|^2 sums to 1; actually check norm!)
    # Wait: sum_x |psi_A(x)|^2 = sum_x (|u|^2 + |v|^2 + 2 Re(u* v)) = 1 + 2 <T_x>_total.
    # For particle-hole symmetric states in a wire, <T_x>_total = <psi|tau_x|psi>/2 can be 0 when E0 != 0?
    # Let's check! <psi_+ | C | psi_+> = <psi_+ | psi_-> = 0 for E0 > 0!
    # Therefore ||psi_A||^2 = 1/2 (||psi||^2 + ||C psi||^2 + 2 Re<psi|C psi>) = 1 exactly!
    # And ||psi_B||^2 = 1 exactly!
    Omega = float(np.sum(np.sqrt(rho_A * rho_B)))

    # Transition matrix element W = -i <psi_A | H | psi_B> (Marra Eq. 9)
    psi_A_vec = psi_A.reshape(-1)
    psi_B_vec = psi_B.reshape(-1)
    W = float(np.real(-1j * np.vdot(psi_A_vec, H_sp @ psi_B_vec)))

    # Majorana pseudospin <T_x(x)>, <T_z(x)> (Marra Eq. 6)
    Tx_x = np.sum(np.real(np.conj(u) * v), axis=1)
    Tz_x = 0.5 * np.sum(np.abs(u) ** 2 - np.abs(v) ** 2, axis=1)
    Tx2 = float(np.sum(Tx_x ** 2))
    Tz2 = float(np.sum(Tz_x ** 2))

    # Spin polarization <S_x(x)>, <S_z(x)> (Marra Eq. 7)
    Sx_x = np.real(np.conj(u[:, 0]) * u[:, 1] + np.conj(v[:, 0]) * v[:, 1])
    Sz_x = 0.5 * ((np.abs(u[:, 0]) ** 2 - np.abs(u[:, 1]) ** 2) + (np.abs(v[:, 0]) ** 2 - np.abs(v[:, 1]) ** 2))
    Sx2 = float(np.sum(Sx_x ** 2))
    Sz2 = float(np.sum(Sz_x ** 2))

    # IPR of the lowest mode
    ipr = float(np.sum(rho_tot ** 2))

    # Signed Majorana polarization (Sticlet / Sedlmayr / Marra): P_M = sum_x |<T_x(x)>| * 2
    # Wait: 2 * sum_x |Tx(x)| ranges from 0 (fo-MM) to 1 (fs-MM)!
    mp_abs = float(2.0 * np.sum(np.abs(Tx_x)))

    return {
        "E0": E0,
        "E1": E1,
        "Omega": Omega,
        "W": W,
        "W_over_E1": abs(W) / E1 if E1 > 0 else np.nan,
        "Tx2": Tx2,
        "Tz2": Tz2,
        "Sx2": Sx2,
        "Sz2": Sz2,
        "mp_abs": mp_abs,
        "ipr": ipr,
        "rho_A": rho_A,
        "rho_B": rho_B,
        "Tx_x": Tx_x,
        "Tz_x": Tz_x,
    }


def main() -> None:
    data_dir = REPO_ROOT / "Outputs/Data/Tdispfaff_roi"
    st = np.load(data_dir / "state.npz")
    ds_spec = xr.open_dataset(data_dir / "spectra_and_topology.nc", engine="h5netcdf")

    t = float(st["t"])
    alpha = float(st["alpha"])
    gamma = float(st["gamma"])
    Delta0 = float(st["Delta0"])
    Ls = int(st["Ls"])
    Vdisx = np.asarray(st["Vdisx"], dtype=float)
    Z = Delta0 / (Delta0 + gamma)

    mu = 2.46
    print(f"Parameters: Ls={Ls}, t={t:.4f}, alpha={alpha:.4f}, gamma={gamma:.4f}, Delta0={Delta0:.4f}, Z={Z:.4f}")
    print(f"Vdisx stats: min={Vdisx.min():.4f}, max={Vdisx.max():.4f}, mean={Vdisx.mean():.4f}, std={Vdisx.std():.4f}")

    # Build PfaffianSimulator with exact same parameter mapping as hp.cal_pfaffian_invariant
    ax = 200.0 / alpha
    ms = 1000.0 * eta_m / (2.0 * ax ** 2 * t)
    sim = PfaffianSimulator(Nx=Ls, Ny=1, delta_N=0, ax=ax, ay=ax, ms=ms, gamma0=gamma, delta0=Delta0, method="h")
    sim.load_disorder(Vdisx)

    # 1. VERIFICATION CHECK at Vz = 0.50 meV:
    #    (a) Compare build_full_H_pfaff_basis(OBC) * Z vs kwant build_system_closed
    #    (b) Compare exact_decimation_parities vs DIRECT full 1200x1200 Pfaffian!
    vz_test = 0.50
    H_obc_test = build_full_H_pfaff_basis(sim, vz_test, mu, Vdisx, bc="OBC")
    H_pbc_test = build_full_H_pfaff_basis(sim, vz_test, mu, Vdisx, bc="PBC")
    H_apbc_test = build_full_H_pfaff_basis(sim, vz_test, mu, Vdisx, bc="APBC")

    evals_pf_obc, _ = lowest_eigs(H_obc_test, k=6)
    syst_kw = hp.build_system_closed(t=t, mu=mu, gamma=gamma, Delta0=Delta0, V_z=vz_test, alpha=alpha, Ls=Ls, Vdisx=Vdisx)
    evals_kw, _ = hp.solve_ham(syst_kw, k=6)
    evals_kw = np.sort(evals_kw)
    diff_evals = np.max(np.abs(evals_pf_obc * Z - evals_kw))
    print(f"[CHECK 1] Max |Z*E_pfaff_OBC - E_kwant_OBC| at Vz=0.50: {diff_evals:.3e} meV")

    # Direct full 1200x1200 Pfaffian check (with S_full = I_Nx (x) tau_x (x) sigma_0)
    S_site = np.array([[0, 0, 1, 0], [0, 0, 0, 1], [1, 0, 0, 0], [0, 1, 0, 0]], dtype=float)
    S_full = sp.kron(sp.eye(Ls, format="csc"), S_site, format="csc")

    s_obc_dec, s_pbc_dec, s_apbc_dec, _, _, _ = exact_decimation_parities(sim, vz_test, mu)
    for label, H_m, s_dec in [("OBC", H_obc_test, s_obc_dec), ("PBC", H_pbc_test, s_pbc_dec), ("APBC", H_apbc_test, s_apbc_dec)]:
        A_full = (H_m @ S_full).toarray()
        A_full = 0.5 * (A_full - A_full.T)
        pf_full = float(np.real(pfaffian(A_full, method="h")))
        s_full = int(np.sign(pf_full))
        print(f"[CHECK 2] {label} full 1200x1200 Pfaffian sign = {s_full:+d}, decimation sign = {s_dec:+d}, match={s_full == s_dec}")

    # Check relative sign convention between folded basis and unfolded basis (permutation sign is a fixed constant for fixed Ls!)
    # Let's check at a SECOND point (Vz = 0.64 meV and Vz = 0.74 meV) to be 100% sure ratio matches!
    for vz_c in [0.40, 0.50, 0.64, 0.74]:
        s_o, s_p, s_a, _, _, _ = exact_decimation_parities(sim, vz_c, mu)
        q_sim = sim.vPf2Dx(vz_c, mu, 1.0, gamma, 0.0)[0]
        q_dec = int(round((1.0 - s_p * s_a) / 2.0))
        print(f"[CHECK 3] Vz={vz_c:.2f}: P_OBC={s_o:+d}, P_PBC={s_p:+d}, P_APBC={s_a:+d}, Q_dec={q_dec}, Q_sim={q_sim}")

    # 2. Check exact saved dataset along Cut_3
    i_mu = int(np.argmin(np.abs(ds_spec.coords["chemical_potential"].values - mu)))
    mu_actual = float(ds_spec.coords["chemical_potential"].values[i_mu])
    vz_coarse = ds_spec.coords["zeeman_field"].values
    pf_coarse = ds_spec["pfaffian_invariant"].isel(chemical_potential=i_mu).values
    spec_coarse = ds_spec["spectrum"].isel(chemical_potential=i_mu).values
    print(f"\nDataset Cut_3 (mu_actual={mu_actual:.4f}):")
    for vz_v, pf_v, sp_v in zip(vz_coarse, pf_coarse, spec_coarse):
        sp_s = np.sort(sp_v) * 1e3
        print(f"  Vz={vz_v:.2f} meV | Q_saved={int(pf_v)} | E_OBC_saved=[{sp_s[0]:+7.2f}, {sp_s[1]:+7.2f}, {sp_s[2]:+7.2f}, {sp_s[3]:+7.2f}] ueV")

    # 3. Fine sweep along Cut_3: Vz in [0.40, 0.90] (251 points, dVz = 0.002 meV)
    vz_fine = np.linspace(0.40, 0.90, 251)
    n_pts = len(vz_fine)

    E_obc = np.zeros((n_pts, 4))   # lowest 4 positive eigenvalues (in ueV, renormalized by Z)
    E_pbc = np.zeros((n_pts, 4))
    E_apbc = np.zeros((n_pts, 4))

    P_obc = np.zeros(n_pts, dtype=int)
    P_pbc = np.zeros(n_pts, dtype=int)
    P_apbc = np.zeros(n_pts, dtype=int)
    Q_fine = np.zeros(n_pts, dtype=int)

    Omega_obc = np.zeros(n_pts)
    W_over_E1_obc = np.zeros(n_pts)
    Tx2_obc = np.zeros(n_pts)
    Tz2_obc = np.zeros(n_pts)
    Sx2_obc = np.zeros(n_pts)
    mp_abs_obc = np.zeros(n_pts)
    ipr_obc = np.zeros(n_pts)
    ipr_pbc = np.zeros(n_pts)
    ipr_apbc = np.zeros(n_pts)

    print(f"\nRunning fine sweep ({n_pts} points) at mu={mu_actual:.4f} meV...")
    for idx, vz_v in enumerate(vz_fine):
        s_o, s_p, s_a, _, _, _ = exact_decimation_parities(sim, float(vz_v), mu_actual)
        P_obc[idx] = s_o
        P_pbc[idx] = s_p
        P_apbc[idx] = s_a
        Q_fine[idx] = int(round((1.0 - s_p * s_a) / 2.0))

        H_o = build_full_H_pfaff_basis(sim, float(vz_v), mu_actual, Vdisx, bc="OBC")
        H_p = build_full_H_pfaff_basis(sim, float(vz_v), mu_actual, Vdisx, bc="PBC")
        H_a = build_full_H_pfaff_basis(sim, float(vz_v), mu_actual, Vdisx, bc="APBC")

        ev_o, vec_o = lowest_eigs(H_o, k=8)
        ev_p, vec_p = lowest_eigs(H_p, k=8)
        ev_a, vec_a = lowest_eigs(H_a, k=8)

        E_obc[idx] = np.sort(ev_o[ev_o >= 0])[:4] * Z * 1e3
        E_pbc[idx] = np.sort(ev_p[ev_p >= 0])[:4] * Z * 1e3
        E_apbc[idx] = np.sort(ev_a[ev_a >= 0])[:4] * Z * 1e3

        m_o = marra_metrics_from_eig(H_o, ev_o, vec_o, Ls)
        m_p = marra_metrics_from_eig(H_p, ev_p, vec_p, Ls)
        m_a = marra_metrics_from_eig(H_a, ev_a, vec_a, Ls)

        Omega_obc[idx] = m_o["Omega"]
        W_over_E1_obc[idx] = m_o["W_over_E1"]
        Tx2_obc[idx] = m_o["Tx2"]
        Tz2_obc[idx] = m_o["Tz2"]
        Sx2_obc[idx] = m_o["Sx2"]
        mp_abs_obc[idx] = m_o["mp_abs"]
        ipr_obc[idx] = m_o["ipr"]
        ipr_pbc[idx] = m_p["ipr"]
        ipr_apbc[idx] = m_a["ipr"]

    # Find exact parity flip points!
    def find_flips(arr, name):
        flips = np.where(arr[:-1] != arr[1:])[0]
        print(f"Parity flips in {name}:")
        for f in flips:
            print(f"  Vz in [{vz_fine[f]:.4f}, {vz_fine[f+1]:.4f}] meV: {arr[f]:+d} -> {arr[f+1]:+d} | "
                  f"E0_OBC={min(E_obc[f,0], E_obc[f+1,0]):.4e}, E0_PBC={min(E_pbc[f,0], E_pbc[f+1,0]):.4e}, E0_APBC={min(E_apbc[f,0], E_apbc[f+1,0]):.4e} ueV")
        return flips

    flips_obc = find_flips(P_obc, "P_OBC")
    flips_pbc = find_flips(P_pbc, "P_PBC")
    flips_apbc = find_flips(P_apbc, "P_APBC")
    flips_q = find_flips(Q_fine, "Q = (1 - P_PBC*P_APBC)/2")

    # 4. Local Majorana mass m(x) = sqrt((mu - Vdis(x))^2 + gamma^2) - Vz
    mu_loc = mu_actual - Vdisx
    bc_loc = np.sqrt(mu_loc ** 2 + gamma ** 2)  # local critical Zeeman field b_c(x)
    # m(x, Vz) = bc_loc(x) - Vz
    m_map = bc_loc[:, np.newaxis] - vz_fine[np.newaxis, :]  # (Ls, n_pts)
    topo_frac = np.mean(m_map < 0, axis=0)
    print(f"\nLocal critical field b_c(x) = sqrt((mu - Vdis(x))^2 + gamma^2):")
    print(f"  min(b_c)={bc_loc.min():.4f} meV, max(b_c)={bc_loc.max():.4f} meV, median={np.median(bc_loc):.4f} meV")
    for vz_pt in [0.40, 0.50, 0.64, 0.74, 0.84]:
        frac_all = np.mean(bc_loc < vz_pt) * 100
        frac_L = np.mean(bc_loc[:150] < vz_pt) * 100
        frac_R = np.mean(bc_loc[150:] < vz_pt) * 100
        print(f"  Vz={vz_pt:.2f} meV: m(x)<0 fraction = {frac_all:.1f}% total (Left half: {frac_L:.1f}%, Right half: {frac_R:.1f}%)")

    # Inspect PBC/APBC crossing eigenstates right at the Q flips!
    crossing_profiles = []
    for f in flips_q:
        vz_mid = 0.5 * (vz_fine[f] + vz_fine[f + 1])
        which_bc = "PBC" if P_pbc[f] != P_pbc[f + 1] else "APBC"
        H_c = build_full_H_pfaff_basis(sim, vz_mid, mu_actual, Vdisx, bc=which_bc)
        ev_c, vec_c = lowest_eigs(H_c, k=6)
        m_c = marra_metrics_from_eig(H_c, ev_c, vec_c, Ls)
        crossing_profiles.append((vz_mid, which_bc, m_c))
        print(f"  Crossing at Vz~{vz_mid:.4f} ({which_bc}): E0={m_c['E0']*Z*1e3:.3f} ueV, E1={m_c['E1']*Z*1e3:.3f} ueV, "
              f"Omega={m_c['Omega']:.3f}, IPR={m_c['ipr']:.4f}")

    # 5. Build comprehensive diagnostic figure in exploratory/
    fig = plt.figure(figsize=(18, 14))
    gs = fig.add_gridspec(5, 2, width_ratios=[1.35, 1.0], height_ratios=[1.1, 1.0, 0.75, 1.0, 1.1], hspace=0.35, wspace=0.25)

    # Panel A (left row 0): Linear spectra OBC vs PBC vs APBC
    ax_lin = fig.add_subplot(gs[0, 0])
    for j in range(n_pts - 1):
        if Q_fine[j] == 1:
            ax_lin.axvspan(vz_fine[j], vz_fine[j + 1], color="#e2e8f0", alpha=0.85, zorder=0)
    ax_lin.axhline(0, color="gray", ls="--", lw=0.8)
    ax_lin.plot(vz_fine, E_obc[:, 0], color="crimson", lw=1.8, label=r"OBC $\pm E_0$")
    ax_lin.plot(vz_fine, -E_obc[:, 0], color="crimson", lw=1.8)
    ax_lin.plot(vz_fine, E_obc[:, 1], color="royalblue", lw=1.2, alpha=0.7, label=r"OBC $\pm E_1$")
    ax_lin.plot(vz_fine, -E_obc[:, 1], color="royalblue", lw=1.2, alpha=0.7)
    ax_lin.plot(vz_fine, E_pbc[:, 0], color="darkorange", lw=1.4, ls="--", label=r"PBC $\pm E_0$")
    ax_lin.plot(vz_fine, -E_pbc[:, 0], color="darkorange", lw=1.4, ls="--")
    ax_lin.plot(vz_fine, E_apbc[:, 0], color="teal", lw=1.4, ls=":", label=r"APBC $\pm E_0$")
    ax_lin.plot(vz_fine, -E_apbc[:, 0], color="teal", lw=1.4, ls=":")
    for vz_m, col in [(0.50, "crimson"), (0.64, "deepskyblue"), (0.74, "limegreen"), (0.84, "gold")]:
        ax_lin.axvline(vz_m, color=col, ls="-.", lw=1.0, alpha=0.8)
    ax_lin.set_ylabel(r"Energy [$\mu$eV]")
    ax_lin.set_ylim(-50, 50)
    ax_lin.set_title(r"[EXPLORATORY] Cut_3 ($\mu = 2.46$ meV): OBC vs PBC vs APBC Spectra (Gray = $Q=-1$)", fontweight="bold")
    ax_lin.legend(loc="upper right", ncol=2, fontsize=8.5, framealpha=0.9)

    # Panel B (left row 1): Log10 |E_0| for OBC, PBC, APBC
    ax_log = fig.add_subplot(gs[1, 0], sharex=ax_lin)
    for j in range(n_pts - 1):
        if Q_fine[j] == 1:
            ax_log.axvspan(vz_fine[j], vz_fine[j + 1], color="#e2e8f0", alpha=0.85, zorder=0)
    ax_log.plot(vz_fine, np.log10(np.maximum(E_obc[:, 0], 1e-10)), color="crimson", lw=1.8, label="OBC $|E_0|$")
    ax_log.plot(vz_fine, np.log10(np.maximum(E_pbc[:, 0], 1e-10)), color="darkorange", lw=1.6, ls="--", label="PBC $|E_0|$")
    ax_log.plot(vz_fine, np.log10(np.maximum(E_apbc[:, 0], 1e-10)), color="teal", lw=1.6, ls=":", label="APBC $|E_0|$")
    ax_log.plot(vz_fine, np.log10(np.maximum(E_pbc[:, 1], 1e-10)), color="gray", lw=1.0, alpha=0.6, label="PBC $|E_1|$ (2nd mode)")
    for f in flips_pbc:
        ax_log.axvline(0.5 * (vz_fine[f] + vz_fine[f + 1]), color="darkorange", ls="-", lw=1.0, alpha=0.5)
    for f in flips_apbc:
        ax_log.axvline(0.5 * (vz_fine[f] + vz_fine[f + 1]), color="teal", ls="-", lw=1.0, alpha=0.5)
    ax_log.set_ylabel(r"$\log_{10}|E_0\,[\mu\mathrm{eV}]|$")
    ax_log.set_title("Log-Scale Lowest Eigenvalue: Exact Zero-Energy Parity Crossings (Downward Spikes)", fontweight="bold")
    ax_log.legend(loc="lower left", ncol=2, fontsize=8.5, framealpha=0.9)

    # Panel C (left row 2): Exact Parities P_OBC, P_PBC, P_APBC, and Q
    ax_par = fig.add_subplot(gs[2, 0], sharex=ax_lin)
    ax_par.step(vz_fine, P_obc + 3.0, where="mid", color="crimson", lw=1.6, label=r"$\mathcal{P}_{\mathrm{OBC}}$ (+3)")
    ax_par.step(vz_fine, P_pbc + 0.5, where="mid", color="darkorange", lw=1.6, label=r"$\mathcal{P}_{\mathrm{PBC}}$ (+0.5)")
    ax_par.step(vz_fine, P_apbc - 2.0, where="mid", color="teal", lw=1.6, label=r"$\mathcal{P}_{\mathrm{APBC}}$ (-2)")
    ax_par.step(vz_fine, (1 - 2 * Q_fine) - 4.5, where="mid", color="black", lw=2.0, label=r"$Q = \mathcal{P}_{\mathrm{PBC}}\mathcal{P}_{\mathrm{APBC}}$ (-4.5)")
    ax_par.set_yticks([3.0, 0.5, -2.0, -4.5])
    ax_par.set_yticklabels([r"$\mathcal{P}_{\mathrm{OBC}}$", r"$\mathcal{P}_{\mathrm{PBC}}$", r"$\mathcal{P}_{\mathrm{APBC}}$", r"$Q$"])
    ax_par.set_title(r"Exact Fermion Parities ($\pm 1$) vs Kitaev Pfaffian Invariant $Q$", fontweight="bold")
    ax_par.grid(axis="x", alpha=0.3)

    # Panel D (left row 3): Marra & Nigro Metrics along Cut_3 (OBC lowest mode)
    ax_mar = fig.add_subplot(gs[3, 0], sharex=ax_lin)
    for j in range(n_pts - 1):
        if Q_fine[j] == 1:
            ax_mar.axvspan(vz_fine[j], vz_fine[j + 1], color="#e2e8f0", alpha=0.85, zorder=0)
    ax_mar.plot(vz_fine, Omega_obc, color="purple", lw=1.8, label=r"Overlap $\Omega$")
    ax_mar.plot(vz_fine, W_over_E1_obc, color="darkorange", lw=1.6, label=r"$|W|/E_1$")
    ax_mar.plot(vz_fine, mp_abs_obc, color="teal", lw=1.8, label=r"Majorana Polar. $2\sum_x|\langle T_x(x)\rangle|$")
    ax_mar.plot(vz_fine, topo_frac, color="black", ls="--", lw=1.3, label=r"Frac. sites $m(x)<0$")
    ax_mar.set_ylabel("Metric [0..1]")
    ax_mar.set_ylim(-0.05, 1.05)
    ax_mar.set_title("Marra & Nigro Metrics (OBC Lowest Mode) + Local Topological Fraction", fontweight="bold")
    ax_mar.legend(loc="best", ncol=2, fontsize=8.5, framealpha=0.9)

    # Panel E (left row 4): Local Majorana mass m(x, Vz) heatmap
    ax_loc = fig.add_subplot(gs[4, 0], sharex=ax_lin)
    vmax_m = np.percentile(np.abs(m_map), 95)
    im = ax_loc.pcolormesh(vz_fine, np.arange(Ls), m_map, cmap="RdBu_r", vmin=-vmax_m, vmax=vmax_m, shading="auto")
    ax_loc.contour(vz_fine, np.arange(Ls), m_map, levels=[0.0], colors=["black"], linewidths=0.7)
    for vz_m, col in [(0.50, "crimson"), (0.64, "deepskyblue"), (0.74, "limegreen"), (0.84, "gold")]:
        ax_loc.axvline(vz_m, color=col, ls="-.", lw=1.1)
    ax_loc.set_ylabel("Site index $x$")
    ax_loc.set_xlabel(r"$V_z$ [meV]")
    ax_loc.set_title(r"Local Majorana Mass $m(x)=\sqrt{(\mu-V_{\mathrm{dis}}(x))^2+\gamma^2}-V_z$ (Blue: $m<0$ Topo, Red: $m>0$ Triv)", fontweight="bold")
    plt.colorbar(im, ax=ax_loc, pad=0.01, label=r"$m(x)$ [meV]")

    # Right Column:
    # Top right (row 0): Effective local potential Vdis(x) and local critical field b_c(x)
    ax_r0 = fig.add_subplot(gs[0, 1])
    x_sites = np.arange(Ls)
    ax_r0.plot(x_sites, bc_loc, color="navy", lw=1.3, label=r"$b_c(x) = \sqrt{(\mu-V_{\mathrm{dis}}(x))^2+\gamma^2}$")
    for vz_m, col, lbl in [(0.50, "crimson", "3A (0.50)"), (0.64, "deepskyblue", "3B (0.64)"), (0.74, "limegreen", "3C (0.74)"), (0.84, "gold", "3D (0.84)")]:
        ax_r0.axhline(vz_m, color=col, ls="--", lw=1.2, label=lbl)
    ax_r0.set_ylim(0.0, 2.2)
    ax_r0.set_ylabel(r"Energy [meV]")
    ax_r0.set_xlabel("Site index $x$")
    ax_r0.set_title(r"Local Critical Field $b_c(x)$ vs $V_z$ (Below line = Locally Topological)", fontweight="bold")
    ax_r0.legend(loc="upper right", ncol=2, fontsize=8)

    # Remaining right rows (rows 1..4): Show the PBC/APBC crossing states at the Q transitions!
    # Pick up to 4 most relevant crossings
    show_crossings = crossing_profiles[:4]
    for k_i in range(4):
        ax_rk = fig.add_subplot(gs[k_i + 1, 1])
        if k_i < len(show_crossings):
            vz_mid, which_bc, m_c = show_crossings[k_i]
            ax_rk.plot(x_sites, m_c["rho_A"], color="darkturquoise", lw=1.3, label=r"$|\psi_A(x)|^2$")
            ax_rk.plot(x_sites, m_c["rho_B"], color="darkorange", lw=1.3, label=r"$|\psi_B(x)|^2$")
            ax_rk.fill_between(x_sites, 0, m_c["Tx_x"] * 2, color="purple", alpha=0.2, label=r"$2\langle T_x(x)\rangle$")
            ax_rk.set_title(
                f"{which_bc} Crossing at $V_z \\approx {vz_mid:.3f}$ meV | "
                f"$E_0={m_c['E0']*Z*1e3:.2f}\\,\\mu$eV, $E_1={m_c['E1']*Z*1e3:.1f}\\,\\mu$eV, "
                f"$\\Omega={m_c['Omega']:.2f}$, IPR={m_c['ipr']:.3f}",
                fontsize=9.5, fontweight="bold"
            )
            ax_rk.set_ylabel("Density")
            if k_i == 3:
                ax_rk.set_xlabel("Site index $x$")
            ax_rk.legend(loc="upper right", fontsize=8, ncol=3)
        else:
            ax_rk.axis("off")

    out_fig = REPO_ROOT / "exploratory/diag_cut3_parity_marra.png"
    fig.savefig(out_fig, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved exploratory diagnostic figure: {out_fig}")


if __name__ == "__main__":
    main()
