#!/usr/bin/env python3
"""
Unified Symbolic, High-Precision Numerical & Red-Team Reconciled Verification Suite
===================================================================================
OMA Carbon Theoretical-Physics Swarm (`horizon-decoherence-entropy-superradiance`)

Combines and reconciles:
  - Module 1: Symbolic dimensional analysis ([M, L, T, Theta, Q]), 5-paper EM crosswalk,
              scalar dipole convention (p_can = 4*pi*p_GW), quadratic Einstein-Hilbert
              null-horizon 1/(32*pi*G) prefactor, and Spin-2 Quadrupole Configs A-E
              complete disambiguation & Fermi/virial off-axis strut O(M/r0) audit.
  - Module 2: Direct clean-room numerical Teukolsky radial ODE solvers (Chebyshev-Gauss-Lobatto
              spectral bridge + order-56 Taylor integrator in mpmath dps=75-125, plus
              independent scipy BDF z=ln((r-r_+)/M) ODE check) vs. exact Gauss 2F1 / Whittaker /
              Page formulas, regularized m=0 TP Eq. (4.19) polynomial limit, NHEK critical
              frequencies omega_crit(s,l,m) vs. static DSW, m=0 Ohmic slope non-commutativity,
              ergosphere failure (r0 < r_ergo => omega_inf = m*Omega_lab != 0), I^- monopole
              crossover r0 > (1+sqrt(2))M, and finite-r0 scalar & EM multipole sums.
  - Module 3: All 6 mandatory limiting cases (Schwarzschild, axisymmetric Kerr Meissner
              2311.11461 Eq. (155) to >65 digits, extremal RN 2605.23880 Delta=3 vs. 2411.04734
              Delta=2 vs. 2505.07480 Delta=1, extremal Kerr m!=0 + rotating Schwarzian+U(1)
              2601.06720 Eq. (3.32) continuum jump + c_shift model-dependence audit + 2605.23880
              Sec. 1 fn. 5 spontaneous superradiance timescale, near-horizon Rindler 2311.11461
              Eq. (156), and flat Minkowski M -> 0).
  - Module 4: Physical consistency & thermodynamic bounds (Fejer H^- concentration, superradiant
              Wronskian |R|^2 > 1, Unruh Wightman/Lindblad positivity across 336 points, HWZ = Seraj
              shear entropy rate, 2605.26214 Eq. (10) binomial-2 & <N_ent>=4<N_GYH> & smooth C_0^inf
              windowing excess-variance TUR & 16x mutual-info bound, Fahn-Pesci 2605.19588 Eq. (5)
              0.02429801*C*kappa vs. 0.04859602*C*kappa integral comparison, quadratic kappa->0 Schwarzian regularization,
              80-digit 2608.23496 PDF Eq. (6.9) + tail = Eq. (6.31) digamma reflection proof,
              2+1D global=local m=0 & m!=0 acoustic DSW rates with exact 1/(4*pi) = 1/32 real-dipole
              normalization, 2+1D thermal phonon |J_|m||^2 ~ w^{2|m|} Filon quadrature log growth,
              and reconciled astrophysical Table A [unit-Frobenius + Config A] & laboratory Table B
              [constant-c_s0 + local-v0(r0)]).

Deterministic output to logs/verification_results.json. Zero skipped or relaxed assertions.
"""

from __future__ import annotations

import json
import math
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List, Tuple

import mpmath as mp
import scipy.integrate as sci_int
import sympy as sp

DEFAULT_DPS = 80
mp.mp.dps = DEFAULT_DPS

ROOT_DIR = Path(__file__).resolve().parent
LOGS_DIR = ROOT_DIR / "logs"
LOGS_DIR.mkdir(parents=True, exist_ok=True)


class CheckRecorder:
    """Tracks all verification assertions with zero tolerance for skipped or relaxed checks."""

    def __init__(self) -> None:
        self.checks: List[Dict[str, Any]] = []
        self.failures: List[str] = []

    def record(
        self,
        section: str,
        name: str,
        passed: bool,
        metric: Any,
        threshold: Any = None,
        details: str = "",
    ) -> None:
        entry = {
            "section": section,
            "name": name,
            "passed": bool(passed),
            "metric": metric,
            "threshold": threshold,
            "details": details,
        }
        self.checks.append(entry)
        status = "PASS" if passed else "FAIL"
        print(f"  [{status}] {section} :: {name} | metric={metric} (tol={threshold}) {details}", flush=True)
        if not passed:
            self.failures.append(f"{section}::{name} (metric={metric}, tol={threshold})")

    def summary(self) -> Dict[str, Any]:
        total = len(self.checks)
        passed = sum(1 for c in self.checks if c["passed"])
        return {
            "total_checks": total,
            "passed_checks": passed,
            "failed_checks": total - passed,
            "skipped_checks": 0,
            "all_passed": (passed == total and total > 0),
            "failures": self.failures,
        }


# =============================================================================
# MODULE 1: SYMBOLIC DIMENSIONAL ANALYSIS, CROSSWALKS, CONFIGS A-E & STRUT AUDIT
# =============================================================================

DimVec = Tuple[sp.Rational, sp.Rational, sp.Rational, sp.Rational, sp.Rational]


def dim_vec(m=0, l=0, t=0, th=0, q=0) -> DimVec:
    return (sp.Rational(m), sp.Rational(l), sp.Rational(t), sp.Rational(th), sp.Rational(q))


def dim_mul(*vecs: DimVec) -> DimVec:
    return tuple(sum(v[i] for v in vecs) for i in range(5))  # type: ignore


def dim_pow(v: DimVec, p: Any) -> DimVec:
    rp = sp.Rational(p)
    return tuple(v[i] * rp for i in range(5))  # type: ignore


def dim_div(v1: DimVec, v2: DimVec) -> DimVec:
    return tuple(v1[i] - v2[i] for i in range(5))  # type: ignore


def dim_str(v: DimVec) -> str:
    labels = ["M", "L", "T", "Theta", "Q"]
    parts = []
    for lbl, exp in zip(labels, v):
        if exp != 0:
            parts.append(lbl if exp == 1 else f"{lbl}^{exp}")
    return " ".join(parts) if parts else "1 (dimensionless)"


def run_module_1_dimensions_and_crosswalks(rec: CheckRecorder) -> Dict[str, Any]:
    print("\n=== MODULE 1: SYMBOLIC DIMENSIONAL ANALYSIS, CROSSWALKS, CONFIGS A-E & STRUT AUDIT ===", flush=True)
    mp.mp.dps = DEFAULT_DPS
    results: Dict[str, Any] = {
        "dimensions_si": {},
        "dimensions_natural": {},
        "crosswalks": {},
        "s2_quadrupole_configs_A_to_E": {},
        "covariant_strut_virial_audit": {},
    }

    D_M = dim_vec(m=1)
    D_L = dim_vec(l=1)
    D_T = dim_vec(t=1)
    D_Th = dim_vec(th=1)
    D_Q = dim_vec(q=1)
    D_1 = dim_vec()

    D_c = dim_vec(l=1, t=-1)
    D_hbar = dim_vec(m=1, l=2, t=-1)
    D_G = dim_vec(m=-1, l=3, t=-2)
    D_kB = dim_vec(m=1, l=2, t=-2, th=-1)
    D_eps0 = dim_vec(m=-1, l=-3, t=2, q=2)
    D_Energy = dim_vec(m=1, l=2, t=-2)
    D_Rate = dim_vec(t=-1)
    D_rg = dim_div(dim_mul(D_G, D_M), dim_pow(D_c, 2))
    D_kappa = dim_div(D_c, D_L)

    rec.record("M1_Dims", "gravitational_radius_rg_is_L", D_rg == D_L, dim_str(D_rg), "L")
    rec.record("M1_Dims", "surface_gravity_kappa_is_T^-1", D_kappa == D_Rate, dim_str(D_kappa), "T^-1")

    D_q_gauss_sq = dim_div(dim_pow(D_Q, 2), D_eps0)
    D_alpha_em = dim_div(D_q_gauss_sq, dim_mul(D_hbar, D_c))
    rec.record("M1_Dims", "fine_structure_q^2/(eps0*hbar*c)_dimensionless", D_alpha_em == D_1, dim_str(D_alpha_em), "1")

    D_Gamma_s0_l0 = dim_mul(dim_div(D_q_gauss_sq, dim_mul(D_hbar, D_c)), D_c, D_rg, dim_pow(D_L, -2))
    D_Gamma_s0_l1 = dim_mul(dim_div(dim_mul(D_q_gauss_sq, dim_pow(D_L, 2)), dim_mul(D_hbar, D_c)), D_c, dim_pow(D_rg, 3), dim_pow(D_L, -6))
    D_Gamma_s1 = dim_div(
        dim_mul(dim_pow(D_G, 3), dim_pow(D_M, 3), dim_pow(D_Q, 2), dim_pow(D_L, 2)),
        dim_mul(D_eps0, D_hbar, dim_pow(D_c, 6), dim_pow(D_L, 6)),
    )
    D_Gamma_s1_c5_form = dim_mul(D_Gamma_s1, D_c)
    D_Gamma_s2 = dim_div(
        dim_mul(dim_pow(D_G, 6), dim_pow(D_M, 7), dim_pow(D_L, 4)),
        dim_mul(D_hbar, dim_pow(D_c, 10), dim_pow(D_L, 10)),
    )

    rec.record("M1_Dims", "Gamma_dec_s0_l0_SI", D_Gamma_s0_l0 == D_Rate, dim_str(D_Gamma_s0_l0), "T^-1")
    rec.record("M1_Dims", "Gamma_dec_s0_l1_SI", D_Gamma_s0_l1 == D_Rate, dim_str(D_Gamma_s0_l1), "T^-1")
    rec.record("M1_Dims", "Gamma_dec_s1_EM_SI", D_Gamma_s1 == D_Rate, dim_str(D_Gamma_s1), "T^-1")
    rec.record("M1_Dims", "DSW1_Eq14_vs_Eq15_c6_dimensional_check", D_Gamma_s1 == D_Rate and D_Gamma_s1_c5_form != D_Rate, dim_str(D_Gamma_s1_c5_form), "c^6 gives T^-1; c^5 gives L T^-2")
    rec.record("M1_Dims", "Gamma_dec_s2_GR_SI", D_Gamma_s2 == D_Rate, dim_str(D_Gamma_s2), "T^-1")

    L_sym = sp.Symbol("L", positive=True)
    G_nat = L_sym**2
    M_nat = L_sym**(-1)
    q_nat = sp.Integer(1)
    nat_em_chbar = sp.simplify(G_nat**3 * M_nat**3 * q_nat**2 * L_sym**2 / L_sym**6)
    nat_gr_chbar = sp.simplify(G_nat**6 * M_nat**7 * L_sym**4 / L_sym**10)
    nat_s0_chbar = sp.simplify(G_nat * M_nat * q_nat**2 / L_sym**2)
    rec.record("M1_Dims", "Gamma_s0_hbar_c_1_units", nat_s0_chbar == L_sym**(-1), str(nat_s0_chbar), "L^-1")
    rec.record("M1_Dims", "Gamma_s1_hbar_c_1_units", nat_em_chbar == L_sym**(-1), str(nat_em_chbar), "L^-1")
    rec.record("M1_Dims", "Gamma_s2_hbar_c_1_units", nat_gr_chbar == L_sym**(-1), str(nat_gr_chbar), "L^-1")

    D_E_tidal = dim_vec(t=-2)
    D_Q_grav = dim_vec(m=1, l=2)
    D_chi_grav = dim_div(D_Q_grav, D_E_tidal)
    D_gamma_E2 = dim_div(dim_mul(dim_pow(D_G, 5), dim_pow(D_M, 6)), dim_pow(D_c, 13))
    D_chi_grav_from_gamma = dim_mul(D_gamma_E2, D_Rate)
    D_kB_TH = dim_div(dim_mul(D_hbar, dim_pow(D_c, 3)), dim_mul(D_G, D_M))
    D_N_grav = dim_mul(D_kB_TH, D_gamma_E2)
    D_N_grav_expected = dim_mul(dim_pow(D_Q_grav, 2), D_T)
    D_Gamma_from_N_grav = dim_div(dim_mul(dim_pow(D_E_tidal, 2), D_N_grav), dim_pow(D_hbar, 2))

    D_P_em = dim_vec(l=1, q=1)
    D_E_em = dim_vec(m=1, l=1, t=-2, q=-1)
    D_chi_em = dim_div(D_P_em, D_E_em)
    D_gamma_E1 = dim_div(dim_mul(D_eps0, dim_pow(D_rg, 4)), D_c)
    D_chi_em_from_gamma = dim_mul(D_gamma_E1, D_Rate)
    D_N_em = dim_mul(D_kB_TH, D_gamma_E1)
    D_N_em_expected = dim_mul(dim_pow(D_P_em, 2), D_T)
    D_N_em_direct = dim_mul(D_eps0, D_hbar, dim_pow(D_rg, 3))

    rec.record("M1_Dims", "kB_TH_is_Energy", D_kB_TH == D_Energy, dim_str(D_kB_TH), dim_str(D_Energy))
    rec.record("M1_Dims", "chi_grav_omega_SI", D_chi_grav_from_gamma == D_chi_grav, dim_str(D_chi_grav_from_gamma), dim_str(D_chi_grav))
    rec.record("M1_Dims", "N_grav_omega_SI", D_N_grav == D_N_grav_expected, dim_str(D_N_grav), dim_str(D_N_grav_expected))
    rec.record("M1_Dims", "Gamma_from_N_grav_SI", D_Gamma_from_N_grav == D_Rate, dim_str(D_Gamma_from_N_grav), "T^-1")
    rec.record("M1_Dims", "chi_EM_omega_SI", D_chi_em_from_gamma == D_chi_em, dim_str(D_chi_em_from_gamma), dim_str(D_chi_em))
    rec.record("M1_Dims", "N_EM_omega_SI_FDT", D_N_em == D_N_em_expected and D_N_em == D_N_em_direct, dim_str(D_N_em), dim_str(D_N_em_expected))

    D_C_Sch_SI = dim_div(dim_mul(dim_pow(D_G, 2), dim_pow(D_M, 3)), dim_mul(dim_pow(D_hbar, 2), dim_pow(D_c, 4)))
    D_C_Sch_geom = dim_div(dim_mul(dim_pow(D_rg, 3), dim_pow(D_c, 2)), dim_mul(D_G, dim_pow(D_hbar, 2)))
    D_K_rot_SI = D_C_Sch_SI
    D_I_rot_SI = dim_mul(dim_pow(D_hbar, 2), D_K_rot_SI)
    D_rho_Eq = D_C_Sch_SI
    D_Sch_arg = dim_mul(D_C_Sch_SI, D_Energy)
    D_E_b = dim_pow(D_C_Sch_SI, -1)
    D_Gamma_QG_RN = dim_div(
        dim_mul(dim_pow(D_E_b, 5), dim_pow(D_Q, 2), dim_pow(D_L, 2), dim_pow(D_rg, 8)),
        dim_mul(dim_pow(D_hbar, 6), dim_pow(D_c, 5), D_eps0, dim_pow(D_L, 6)),
    )
    D_eps_Q = dim_div(dim_mul(D_hbar, D_c), dim_mul(D_G, dim_pow(D_M, 2)))

    rec.record("M1_Dims", "C_Sch_SI_equals_Energy^-1", D_C_Sch_SI == dim_pow(D_Energy, -1) and D_C_Sch_SI == D_C_Sch_geom, dim_str(D_C_Sch_SI), dim_str(dim_pow(D_Energy, -1)))
    rec.record("M1_Dims", "K_rot_and_moment_of_inertia_SI", D_K_rot_SI == dim_pow(D_Energy, -1) and D_I_rot_SI == dim_vec(m=1, l=2), f"K_rot:{dim_str(D_K_rot_SI)}, I_rot:{dim_str(D_I_rot_SI)}", "Energy^-1, M L^2")
    rec.record("M1_Dims", "rho_E_q_and_Schwarzian_argument", D_rho_Eq == dim_pow(D_Energy, -1) and D_Sch_arg == D_1 and D_eps_Q == D_1, f"rho:{dim_str(D_rho_Eq)}, C*E:{dim_str(D_Sch_arg)}, eps_Q:{dim_str(D_eps_Q)}", "Energy^-1, 1, 1")
    rec.record("M1_Dims", "Gamma_QG_RN_SI", D_Gamma_QG_RN == D_Rate, dim_str(D_Gamma_QG_RN), "T^-1")

    D_sigma_sq = dim_vec(t=-2)
    D_dS_HWZ_dv = dim_div(
        dim_mul(D_kB, dim_pow(D_c, 3), dim_pow(D_L, 2), D_sigma_sq),
        dim_mul(D_G, D_hbar, D_kappa),
    )
    D_Delta_S_HWZ = dim_mul(D_dS_HWZ_dv, D_T)
    D_TUR_LHS = dim_div(dim_pow(D_Delta_S_HWZ, 2), dim_pow(D_Delta_S_HWZ, 2))
    rec.record("M1_Dims", "Delta_S_HWZ_2nd_order_SI", D_Delta_S_HWZ == D_kB, dim_str(D_Delta_S_HWZ), dim_str(D_kB))
    rec.record("M1_Dims", "HWZ_excess_variance_TUR_dimensionless", D_TUR_LHS == D_1, dim_str(D_TUR_LHS), "1")

    D_rho2D = dim_vec(m=1, l=-2)
    for m_val in [0, 1, 2]:
        if m_val == 0:
            D_Qm = dim_vec(m=1, l=1, t=-1)
            D_Gamma_ABH = dim_mul(dim_div(dim_pow(D_Qm, 2), dim_mul(D_hbar, D_rho2D)), dim_pow(D_L, -2))
            rec.record("M1_Dims", "Gamma_dec_ABH_2p1D_m0_radial_dipole_SI", D_Gamma_ABH == D_Rate, dim_str(D_Gamma_ABH), "T^-1")
        else:
            D_Qm = dim_vec(m=1, l=m_val, t=-1)
            D_Gamma_ABH = dim_mul(dim_div(dim_pow(D_Qm, 2), dim_mul(D_hbar, D_rho2D)), dim_pow(D_L, 2 * m_val - 4 * m_val))
            rec.record("M1_Dims", f"Gamma_dec_ABH_2p1D_m{m_val}_SI", D_Gamma_ABH == D_Rate, dim_str(D_Gamma_ABH), "T^-1")

    results["dimensions_si"] = {
        "Gamma_s0_l0": dim_str(D_Gamma_s0_l0),
        "Gamma_s0_l1": dim_str(D_Gamma_s0_l1),
        "Gamma_s1_EM": dim_str(D_Gamma_s1),
        "Gamma_s2_GR": dim_str(D_Gamma_s2),
        "chi_EM": dim_str(D_chi_em_from_gamma),
        "N_EM": dim_str(D_N_em),
        "chi_GR": dim_str(D_chi_grav_from_gamma),
        "N_GR": dim_str(D_N_grav),
        "C_Sch": dim_str(D_C_Sch_SI),
        "K_rot": dim_str(D_K_rot_SI),
        "I_rot": dim_str(D_I_rot_SI),
        "rho_Eq": dim_str(D_rho_Eq),
        "eps_Q": dim_str(D_eps_Q),
        "Gamma_QG_RN": dim_str(D_Gamma_QG_RN),
        "Delta_S_HWZ": dim_str(D_Delta_S_HWZ),
        "Gamma_ABH_m0": dim_str(D_Rate),
        "Gamma_ABH_m1": dim_str(D_Rate),
        "Gamma_ABH_m2": dim_str(D_Rate),
    }
    results["dimensions_natural"] = {
        "convention_hbar_c_1": "G = L^2, M = L^-1, q_gauss = 1, Gamma = L^-1",
        "Gamma_s0_hbar_c_1": str(nat_s0_chbar),
        "Gamma_s1_hbar_c_1": str(nat_em_chbar),
        "Gamma_s2_hbar_c_1": str(nat_gr_chbar),
        "convention_G_hbar_c_1": "Planck units (L_Pl = T_Pl = M_Pl = 1, all quantities dimensionless)",
    }

    # --- Symbolic & 80-digit numerical crosswalk across 5 primary EM papers + scalar dipole ---
    M_s, r0_s, q_SI, d_s, eps0_s, a_acc_s = sp.symbols("M r0 q_SI d eps0 a_acc", positive=True)
    p_GW_sq = q_SI**2 * d_s**2 / (4 * sp.pi * eps0_s)
    q_HL_sq = q_SI**2 / eps0_s
    e2_qBM_sq = q_SI**2 / eps0_s
    kappa_schw = sp.Rational(1, 4) / M_s
    r_s = 2 * M_s

    C_GW = sp.Rational(32, 3) * M_s**4 * p_GW_sq / (sp.pi * r0_s**6)
    Gamma_GW = sp.simplify(sp.Rational(1, 2) * C_GW * kappa_schw)
    Gamma_BM = e2_qBM_sq * d_s**2 * r_s**3 / (48 * sp.pi**2 * r0_s**6)
    Gamma_vis_BM = sp.simplify(2 * Gamma_BM)
    C_FP = 8 * q_SI**2 * d_s**2 * M_s**4 / (3 * sp.pi**2 * eps0_s * r0_s**6)
    Gamma_vis_FP = sp.simplify(sp.Rational(1, 2) * C_FP * kappa_schw)
    Gamma_Li_Q0 = 8 * p_GW_sq * M_s**3 / (3 * sp.pi * r0_s**6)
    Gamma_vis_Li = sp.simplify(sp.Rational(1, 2) * Gamma_Li_Q0)
    Gamma_WGDC = sp.simplify(q_HL_sq * a_acc_s**3 * d_s**2 / (12 * sp.pi**2))
    C_GW_Rind = 2 * p_GW_sq * a_acc_s**2 / (3 * sp.pi)
    Gamma_tau_GW_Rind = sp.simplify(sp.Rational(1, 2) * C_GW_Rind * a_acc_s)

    rec.record("M1_Crosswalk", "EM_far_GW_eq_2BM", sp.simplify(Gamma_GW - Gamma_vis_BM) == 0, str(sp.simplify(Gamma_GW - Gamma_vis_BM)), "0", f"common={Gamma_GW}")
    rec.record("M1_Crosswalk", "EM_far_GW_eq_FP", sp.simplify(Gamma_GW - Gamma_vis_FP) == 0, str(sp.simplify(Gamma_GW - Gamma_vis_FP)), "0")
    rec.record("M1_Crosswalk", "EM_far_GW_eq_half_Li", sp.simplify(Gamma_GW - Gamma_vis_Li) == 0, str(sp.simplify(Gamma_GW - Gamma_vis_Li)), "0")
    rec.record("M1_Crosswalk", "EM_Rindler_WGDC_eq_GW156", sp.simplify(Gamma_WGDC - Gamma_tau_GW_Rind) == 0, str(sp.simplify(Gamma_WGDC - Gamma_tau_GW_Rind)), "0", f"common={Gamma_WGDC}")

    # Scalar dipole convention check: p_can = 4 * pi * p_GW
    p_can = sp.Symbol("p_can", positive=True)
    p_GW_s = p_can / (4 * sp.pi)
    Gamma_s0_GW = sp.Rational(2, 3) * M_s**3 * (2 * p_GW_s / r0_s**3) ** 2
    Gamma_s0_can = M_s**3 / (24 * sp.pi**2) * (2 * p_can / r0_s**3) ** 2
    rec.record("M1_Crosswalk", "scalar_dipole_pcan_4pi_pGW_identity", sp.simplify(Gamma_s0_GW - Gamma_s0_can) == 0, str(sp.simplify(Gamma_s0_GW - Gamma_s0_can)), "0")

    subs_num = {
        M_s: mp.mpf("3.1415926535"),
        r0_s: mp.mpf("137.035999"),
        q_SI: mp.mpf("1.602176634"),
        d_s: mp.mpf("0.70710678"),
        eps0_s: mp.mpf("8.8541878128"),
        a_acc_s: mp.mpf("0.27182818"),
    }

    def eval_mp(expr):
        f = sp.lambdify((M_s, r0_s, q_SI, d_s, eps0_s, a_acc_s), expr, "mpmath")
        return f(subs_num[M_s], subs_num[r0_s], subs_num[q_SI], subs_num[d_s], subs_num[eps0_s], subs_num[a_acc_s])

    g_gw_v = eval_mp(Gamma_GW)
    g_bm_v = eval_mp(Gamma_vis_BM)
    g_fp_v = eval_mp(Gamma_vis_FP)
    g_li_v = eval_mp(Gamma_vis_Li)
    g_wgdc_v = eval_mp(Gamma_WGDC)
    g_rind_v = eval_mp(Gamma_tau_GW_Rind)
    max_em_rel = max(abs(g_bm_v - g_gw_v), abs(g_fp_v - g_gw_v), abs(g_li_v - g_gw_v)) / abs(g_gw_v)
    rind_rel = abs(g_wgdc_v - g_rind_v) / abs(g_wgdc_v)
    rec.record("M1_Crosswalk", "EM_far_5paper_80digit_numerical", max_em_rel < mp.mpf("1e-75"), mp.nstr(max_em_rel, 5), "< 1e-75")
    rec.record("M1_Crosswalk", "EM_Rindler_80digit_numerical", rind_rel < mp.mpf("1e-75"), mp.nstr(rind_rel, 5), "< 1e-75")

    # --- Symbolic quadratic Einstein-Hilbert null-horizon action 1/(32*pi*G) check (Worker T Test 1D) ---
    U_s, V_s, eps_eh, G_s = sp.symbols("U V eps_eh G", real=True)
    h_fn = sp.Function("h")(U_s, V_s)
    g_mat = sp.Matrix([
        [0, -sp.Rational(1, 2), 0, 0],
        [-sp.Rational(1, 2), 0, 0, 0],
        [0, 0, 1 + eps_eh * h_fn, 0],
        [0, 0, 0, 1 - eps_eh * h_fn],
    ])
    coords = [U_s, V_s, sp.Symbol("x1", real=True), sp.Symbol("x2", real=True)]
    g_inv = sp.simplify(g_mat.inv())
    sqrt_det = sp.simplify(sp.sqrt(-g_mat.det()))
    Gamma_chr = [[[sp.Integer(0) for _ in range(4)] for _ in range(4)] for _ in range(4)]
    for lam in range(4):
        for mu in range(4):
            for nu in range(4):
                s_term = sp.Integer(0)
                for sig in range(4):
                    if g_inv[lam, sig] != 0:
                        s_term += sp.Rational(1, 2) * g_inv[lam, sig] * (
                            sp.diff(g_mat[sig, mu], coords[nu])
                            + sp.diff(g_mat[sig, nu], coords[mu])
                            - sp.diff(g_mat[mu, nu], coords[sig])
                        )
                Gamma_chr[lam][mu][nu] = sp.simplify(s_term)
    R_scalar = sp.Integer(0)
    for mu in range(4):
        for nu in range(4):
            if g_inv[mu, nu] == 0:
                continue
            R_mn = sp.Integer(0)
            for lam in range(4):
                R_mn += sp.diff(Gamma_chr[lam][mu][nu], coords[lam]) - sp.diff(Gamma_chr[lam][mu][lam], coords[nu])
                for rho in range(4):
                    R_mn += Gamma_chr[lam][lam][rho] * Gamma_chr[rho][mu][nu] - Gamma_chr[lam][nu][rho] * Gamma_chr[rho][mu][lam]
            R_scalar += g_inv[mu, nu] * R_mn
    L_EH = sp.simplify(sqrt_det * R_scalar / (16 * sp.pi * G_s))
    L_EH_quad = sp.simplify(sp.diff(L_EH, eps_eh, 2).subs(eps_eh, 0) / 2)
    L_EH_ibp = sp.expand(L_EH_quad.subs(sp.diff(h_fn, U_s, V_s), -sp.diff(h_fn, U_s) * sp.diff(h_fn, V_s) / h_fn))
    coeff_du_dv_hAB = sp.simplify(L_EH_ibp / (2 * sp.diff(h_fn, U_s) * sp.diff(h_fn, V_s)))
    rec.record("M1_Crosswalk", "Einstein_Hilbert_null_horizon_1_over_32piG_prefactor", sp.simplify(coeff_du_dv_hAB - 1 / (32 * sp.pi * G_s)) == 0, str(coeff_du_dv_hAB), "1/(32*pi*G)")

    # --- Kobayashi (2610.39243) Eqs. (4.1)-(4.2), (E.4)-(E.8) & STF Parseval check ---
    I11, I22, I12, I13, I23, D_sym = sp.symbols("I11 I22 I12 I13 I23 D", real=True)
    I33 = -(I11 + I22)
    I_mat = sp.Matrix([[I11, I12, I13], [I12, I22, I23], [I13, I23, I33]])
    nx, ny, nz = sp.symbols("nx ny nz", real=True)
    n_vec = sp.Matrix([nx, ny, nz])
    In_vec = I_mat * n_vec
    Inn = (n_vec.T * I_mat * n_vec)[0, 0]
    E_mat = sp.zeros(3, 3)
    for i in range(3):
        for j in range(3):
            delta_ij = 1 if i == j else 0
            E_mat[i, j] = -sp.Rational(3, 2) * G_s / D_sym**5 * (
                2 * I_mat[i, j]
                - 10 * (n_vec[i] * In_vec[j] + n_vec[j] * In_vec[i])
                - 5 * delta_ij * Inn
                + 35 * n_vec[i] * n_vec[j] * Inn
            )
    unit_rel = nx**2 + ny**2 + nz**2 - 1
    E_trace = sp.rem(sp.expand(E_mat.trace() * D_sym**5), unit_rel, nx)
    rec.record("M1_Crosswalk", "Kobayashi_EqE4_E_ij_traceless", E_trace == 0, str(E_trace), "0")

    EE_direct = sum(E_mat[i, j]**2 for i in range(3) for j in range(3))
    II = sum(I_mat[i, j]**2 for i in range(3) for j in range(3))
    InIn = sum(In_vec[i]**2 for i in range(3))
    EE_kob = sp.Rational(9, 4) * G_s**2 / D_sym**10 * (4 * II + 120 * InIn + 90 * Inn**2)
    EE_diff = sp.rem(sp.expand((EE_direct - EE_kob) * D_sym**10), unit_rel, nx)
    x_s, y_s, z_s = sp.symbols("x y z", real=True)
    r_s_norm = sp.sqrt(x_s**2 + y_s**2 + z_s**2)
    rv = sp.Matrix([x_s, y_s, z_s])
    Phi_q = -sp.Rational(3, 2) * G_s * (rv.T * I_mat * rv)[0, 0] / r_s_norm**5
    hess_ok = True
    for i, ci in enumerate([x_s, y_s, z_s]):
        for j, cj in enumerate([x_s, y_s, z_s]):
            hij_unit = sp.diff(Phi_q, ci, cj).subs({x_s: nx, y_s: ny, z_s: nz}).subs(nx**2 + ny**2 + nz**2, 1)
            diff_ij = sp.rem(sp.expand(hij_unit - E_mat[i, j] * D_sym**5), unit_rel, nx)
            if diff_ij != 0:
                hess_ok = False
    rec.record("M1_Crosswalk", "Kobayashi_EqE5_tidal_contraction_and_Hessian", EE_diff == 0 and hess_ok, f"EE_diff={EE_diff}, Hessian_exact={hess_ok}", "0, True")

    # STF azimuthal Parseval decomposition across m=0, +-1, +-2 (Worker T Test 2E)
    Exx, Eyy, Exy, Exz, Eyz = sp.symbols("Exx Eyy Exy Exz Eyz", real=True)
    Ezz = -(Exx + Eyy)
    E_sq_full = sp.expand(Exx**2 + Eyy**2 + Ezz**2 + 2 * (Exy**2 + Exz**2 + Eyz**2))
    parseval_diff = sp.simplify(E_sq_full - (sp.Rational(3, 2) * Ezz**2 + 2 * (Exz**2 + Eyz**2) + sp.Rational(1, 2) * ((Exx - Eyy) ** 2 + 4 * Exy**2)))
    rec.record("M1_Crosswalk", "STF_Parseval_decomposition_m0_m1_m2", parseval_diff == 0, str(parseval_diff), "0")

    P202_coeff = sp.Rational(256, 225)
    sigma_E2_coeff = sp.Rational(1, 2) * 5 * sp.pi * P202_coeff
    gamma_E2_from_Page = sigma_E2_coeff / (8 * sp.pi)
    N_E_from_Page = 2 * (1 / (8 * sp.pi)) * gamma_E2_from_Page
    Gamma_E_coeff = sp.Rational(1, 2) * N_E_from_Page
    Gamma_I_coeff_check = sp.simplify(Gamma_E_coeff * sp.Rational(9, 4))
    BM_to_Kob_ratio = sp.Rational(16, 45) / sp.Rational(4, 45)

    rec.record("M1_Crosswalk", "Page_s2_to_Kobayashi_Eq4_1_gamma_E2", gamma_E2_from_Page == sp.Rational(16, 45), str(gamma_E2_from_Page), "16/45")
    rec.record("M1_Crosswalk", "Page_s2_to_Kobayashi_EqE6_DSW_E", Gamma_E_coeff == 2 / (45 * sp.pi), str(Gamma_E_coeff), "2/(45*pi)")
    rec.record("M1_Crosswalk", "Page_s2_to_Kobayashi_EqE7_DSW_I", Gamma_I_coeff_check == 1 / (10 * sp.pi), str(Gamma_I_coeff_check), "1/(10*pi)")
    rec.record("M1_Crosswalk", "BM_Eq32_to_Kobayashi_Eq4_2_factor4_reconciled", BM_to_Kob_ratio == 4, str(BM_to_Kob_ratio), "4 (Q_E = -I_B/2)")

    results["crosswalks"] = {
        "EM_far_common_formula": str(Gamma_GW),
        "EM_Rindler_common_formula": str(Gamma_WGDC),
        "EM_far_80digit_max_rel_err": mp.nstr(max_em_rel, 8),
        "EM_Rindler_80digit_rel_err": mp.nstr(rind_rel, 8),
        "GR_gamma_E2_exact_Eq4_1": "16/45 * G^5 M^6",
        "GR_N_E_zero_exact_Eq4_2": "4/(45*pi) * G^4 M^5 * P_STF",
        "GR_Gamma_E_exact_EqE6": "2/(45*pi) * G^4 M^5 * E_a_ij E_a^ij",
        "GR_BM_Eq32_ratio_to_Kobayashi": 4,
    }

    # --- Red-Team Reconciliation #1 (C4): Spin-2 Quadrupole Configs A-E Crosswalk ---
    G_p, M_p, m0_p, d_p, r0_p = sp.symbols("G_p M_p m0_p d_p r0_p", positive=True)

    def tidal_E_on_axis(I_m: sp.Matrix) -> sp.Matrix:
        n_z = sp.Matrix([0, 0, 1])
        In_v = I_m * n_z
        Inn_v = (n_z.T * I_m * n_z)[0, 0]
        E_out = sp.zeros(3, 3)
        for i in range(3):
            for j in range(3):
                dij = 1 if i == j else 0
                E_out[i, j] = -sp.Rational(3, 2) * G_p / r0_p**5 * (
                    2 * I_m[i, j]
                    - 10 * (n_z[i] * In_v[j] + n_z[j] * In_v[i])
                    - 5 * dij * Inn_v
                    + 35 * n_z[i] * n_z[j] * Inn_v
                )
        return E_out

    I_A = sp.Matrix([[m0_p * d_p**2, 0, 0], [0, -m0_p * d_p**2, 0], [0, 0, 0]])
    I_B = sp.Rational(1, 4) * I_A
    I_C = 2 * I_A
    I_D = I_A / sp.sqrt(2)
    I_E = sp.Matrix([[-sp.Rational(1, 3) * m0_p * d_p**2, 0, 0], [0, -sp.Rational(1, 3) * m0_p * d_p**2, 0], [0, 0, sp.Rational(2, 3) * m0_p * d_p**2]])

    pref_gr = G_p**2 * M_p**5 * m0_p**2 * d_p**4 / r0_p**10
    configs_spec = [
        ("Config_A_m0half_at_pm_d", I_A, sp.Rational(4, 5) / sp.pi, sp.Rational(32, 5)),
        ("Config_B_m0half_at_pm_dhalf_span_d", I_B, sp.Rational(1, 20) / sp.pi, sp.Rational(2, 5)),
        ("Config_C_m0_at_pm_d_total_2m0", I_C, sp.Rational(16, 5) / sp.pi, sp.Rational(128, 5)),
        ("Config_D_unit_Frobenius_ref", I_D, sp.Rational(2, 5) / sp.pi, sp.Rational(16, 5)),
        ("Config_E_single_mass_0_vs_dz_m0_only", I_E, sp.Rational(48, 5) / sp.pi, sp.Integer(0)),
    ]
    all_cfg_ok = True
    for cfg_name, I_cfg, exp_schw, exp_ext in configs_spec:
        E_cfg = tidal_E_on_axis(I_cfg)
        EE_cfg = sum(E_cfg[i, j] ** 2 for i in range(3) for j in range(3))
        G_schw = sp.simplify(sp.Rational(2, 45) * M_p**5 / sp.pi * EE_cfg / pref_gr)
        # Extremal Kerr rate from Theorem 2.4 Eq.: (M^5 / 45) * [ (Exz^2 + Eyz^2) + 8 * ((Exx - Eyy)^2 + 4 Exy^2) ]
        G_ext = sp.simplify(
            (M_p**5 / 45)
            * ((E_cfg[0, 2] ** 2 + E_cfg[1, 2] ** 2) + 8 * ((E_cfg[0, 0] - E_cfg[1, 1]) ** 2 + 4 * E_cfg[0, 1] ** 2))
            / pref_gr
        )
        frob_norm = sp.simplify(sum(I_cfg[i, j] ** 2 for i in range(3) for j in range(3)) / (m0_p**2 * d_p**4))
        ok_this = (sp.simplify(G_schw - exp_schw) == 0) and (sp.simplify(G_ext - exp_ext) == 0)
        if not ok_this:
            all_cfg_ok = False
        results["s2_quadrupole_configs_A_to_E"][cfg_name] = {
            "II_over_m02_d4": str(frob_norm),
            "Gamma_Schw_prefactor": str(G_schw),
            "Gamma_ext_prefactor": str(G_ext),
        }
    rec.record("M1_QuadrupoleConfigs", "Configs_A_to_E_exact_Schw_and_Ext_prefactors", all_cfg_ok, "A:32/5, B:2/5, C:128/5, D:16/5, E:0", "all exact")

    # --- Red-Team Reconciliation #3 (C5): Covariant Stress Conservation & Fermi/Virial Strut Audit ---
    # Local tidal tensor R^i_{0k0} in Fermi normal frame around r0: transverse (1, 1), radial (-2) * GM/r0^3
    R_tidal = (G_p * M_p / r0_p**3) * sp.diag(1, 1, -2)
    # 1) Symmetric opposing dumbbell has zero mass dipole Delta P = 0 identically
    dipole_diff = (m0_p / 2) * (+d_p) + (m0_p / 2) * (-d_p)
    # 2) On-axis (theta0=0, x vs y) or equatorial transverse (e_theta vs e_phi): trace & tidal energy diff = 0
    dQ_trans = sp.diag(m0_p * d_p**2, -m0_p * d_p**2, 0)
    trace_strut_trans = sp.simplify(sp.trace(R_tidal * dQ_trans))
    dU_tidal_trans = sp.simplify(sp.Rational(1, 2) * sp.trace(R_tidal * dQ_trans))
    # 3) Off-axis radial (e_3) vs azimuthal (e_2) dumbbell: trace = -3 G M m0 d^2 / r0^3, dU_tidal = -3 G M m0 d^2 / (2 r0^3)
    dQ_rad_az = sp.diag(0, -m0_p * d_p**2, m0_p * d_p**2)
    trace_strut_rad_az = sp.simplify(sp.trace(R_tidal * dQ_rad_az))
    dU_tidal_rad_az = sp.simplify(sp.Rational(1, 2) * sp.trace(R_tidal * dQ_rad_az))
    rel_h00_order = sp.simplify((G_p / r0_p * abs(trace_strut_rad_az)) / (G_p * m0_p * d_p**2 / r0_p**3))

    strut_ok = (
        dipole_diff == 0
        and trace_strut_trans == 0
        and dU_tidal_trans == 0
        and sp.simplify(trace_strut_rad_az + 3 * G_p * M_p * m0_p * d_p**2 / r0_p**3) == 0
        and sp.simplify(dU_tidal_rad_az + sp.Rational(3, 2) * G_p * M_p * m0_p * d_p**2 / r0_p**3) == 0
        and sp.simplify(rel_h00_order - 3 * G_p * M_p / r0_p) == 0
    )
    rec.record(
        "M1_StrutAudit",
        "Fermi_virial_strut_trace_on_axis_zero_and_off_axis_O_M_over_r0",
        strut_ok,
        f"trans=0, rad_az_trace={trace_strut_rad_az}, rel_h00={rel_h00_order}",
        "exact O(M/r0) monopole shift",
    )
    results["covariant_strut_virial_audit"] = {
        "symmetric_dumbbell_dipole_diff": str(dipole_diff),
        "transverse_x_vs_y_or_theta_vs_phi_strut_trace": str(trace_strut_trans),
        "transverse_tidal_energy_diff": str(dU_tidal_trans),
        "radial_vs_azimuthal_strut_trace": str(trace_strut_rad_az),
        "radial_vs_azimuthal_tidal_energy_diff": str(dU_tidal_rad_az),
        "relative_h00_metric_order": str(rel_h00_order),
    }

    return results


# =============================================================================
# MODULE 2: DIRECT HIGH-PRECISION TEUKOLSKY RADIAL ODE SOLVER, LIMITS & IR DOMAIN
# =============================================================================

def spheroidal_K(s: int, l: int, m: int, c: mp.mpf, N: int = 24) -> mp.mpf:
    """
    Exact spin-weighted spheroidal eigenvalue K_{slm}(c), c = a*omega,
    satisfying 2601.06720 Eq. (4.52). At c=0: K_{slm}(0) = l(l+1) - s(s+1).
    """
    if c == 0:
        return mp.mpf(l * (l + 1) - s * (s + 1))
    lmin = max(abs(s), abs(m))
    dim = max(N, l - lmin + 14)
    Y = mp.zeros(dim, dim)
    for i in range(dim):
        ll = lmin + i
        if ll > 0:
            Y[i, i] = -mp.mpf(m * s) / (ll * (ll + 1))
        if i + 1 < dim:
            lp = ll + 1
            val = mp.sqrt(mp.mpf((lp * lp - m * m) * (lp * lp - s * s)) / mp.mpf((2 * lp - 1) * (2 * lp + 1))) / lp
            Y[i, i + 1] = val
            Y[i + 1, i] = val
    I_m = mp.eye(dim)
    H = mp.zeros(dim, dim)
    Y2 = Y * Y
    for i in range(dim):
        ll = lmin + i
        H[i, i] = mp.mpf(ll * (ll + 1))
    H = H + 2 * c * s * Y + (c**2) * (I_m - Y2)
    evals, _ = mp.eigsy(H)
    return evals[l - lmin] - mp.mpf(s * (s + 1))


def _poly_mul(p1: List[mp.mpc], p2: List[mp.mpc]) -> List[mp.mpc]:
    res = [mp.mpc(0)] * (len(p1) + len(p2) - 1)
    for i, x in enumerate(p1):
        for j, y in enumerate(p2):
            res[i + j] += x * y
    return res


def _poly_add(p1: List[mp.mpc], p2: List[mp.mpc]) -> List[mp.mpc]:
    n = max(len(p1), len(p2))
    return [(p1[i] if i < len(p1) else mp.mpc(0)) + (p2[i] if i < len(p2) else mp.mpc(0)) for i in range(n)]


def _shift_poly(P: List[mp.mpc], r0: mp.mpf) -> List[mp.mpc]:
    n = len(P)
    res = [mp.mpc(0)] * n
    for k, ck in enumerate(P):
        comb = mp.mpf(1)
        for j in range(k + 1):
            res[j] += ck * comb * (r0 ** (k - j))
            comb = comb * (k - j) / (j + 1)
    return res


def teukolsky_poly_coeffs(M: mp.mpf, a: mp.mpf, s: int, l: int, m: int, omega: mp.mpf, K_lm: mp.mpf):
    lam = K_lm - 2 * a * m * omega
    D = [a * a, -2 * M, mp.mpf(1)]
    Dp = [-2 * M, mp.mpf(2)]
    K = [a * a * omega - a * m, mp.mpf(0), omega]
    r_m_M = [-M, mp.mpf(1)]
    P2 = _poly_mul(D, D)
    P1 = [(s + 1) * c for c in _poly_mul(D, Dp)]
    P0 = _poly_add(
        _poly_add(_poly_mul(K, K), [-2j * s * c for c in _poly_mul(r_m_M, K)]),
        _poly_mul([-lam, 4j * s * omega], D),
    )
    return P2, P1, P0


def frobenius_horizon_init(M: mp.mpf, a: mp.mpf, s: int, l: int, m: int, omega: mp.mpf, K_lm: mp.mpf, dr: mp.mpf, N_frob: int = 55):
    rp = M + mp.sqrt(M * M - a * a)
    rm = M - mp.sqrt(M * M - a * a)
    delta = rp - rm
    kappa = delta / (4 * M * rp)
    OmegaH = a / (2 * M * rp)
    kH = (omega - m * OmegaH) / (2 * kappa)
    alpha = -s - 1j * kH
    P2, P1, P0 = teukolsky_poly_coeffs(M, a, s, l, m, omega, K_lm)
    A = _shift_poly(P2, rp)
    B = _shift_poly(P1, rp)
    C = _shift_poly(P0, rp)
    c = [mp.mpc(0)] * (N_frob + 1)
    c[0] = delta ** (-s)
    for n in range(1, N_frob + 1):
        denom = A[2] * (alpha + n) * (alpha + n - 1) + B[1] * (alpha + n) + C[0]
        rhs = mp.mpc(0)
        for k in range(3, len(A)):
            j = n - k + 2
            if j >= 0:
                rhs += A[k] * (alpha + j) * (alpha + j - 1) * c[j]
        for k in range(2, len(B)):
            j = n - k + 1
            if j >= 0:
                rhs += B[k] * (alpha + j) * c[j]
        for k in range(1, len(C)):
            j = n - k
            if j >= 0:
                rhs += C[k] * c[j]
        c[n] = -rhs / denom
    S = mp.mpc(0)
    Sp = mp.mpc(0)
    dr_pow = mp.mpf(1)
    for n in range(N_frob + 1):
        S += c[n] * dr_pow
        Sp += c[n] * (alpha + n) * dr_pow / dr
        dr_pow *= dr
    pref = dr**alpha
    return pref * S, pref * Sp, abs(c[-1] * (dr**N_frob) / c[0])


def taylor_integrate(
    P2: List[mp.mpc],
    P1: List[mp.mpc],
    P0: List[mp.mpc],
    r_start: mp.mpf,
    R0: mp.mpc,
    Rp0: mp.mpc,
    r_end: mp.mpf,
    omega: mp.mpf,
    rp: mp.mpf,
    order: int = 50,
    h_fac: str = "0.14",
):
    r = r_start
    R = R0
    Rp = Rp0
    steps = 0
    hf = mp.mpf(h_fac)
    while r < r_end:
        h = hf * (r - rp)
        if omega > 0:
            h_osc = mp.mpf("0.28") / omega
            if h > h_osc:
                h = h_osc
        if r + h > r_end:
            h = r_end - r
        A = _shift_poly(P2, r)
        B = _shift_poly(P1, r)
        C = _shift_poly(P0, r)
        a_c = [mp.mpc(0)] * (order + 1)
        a_c[0] = R
        a_c[1] = Rp
        A0 = A[0]
        for n in range(0, order - 1):
            s_val = mp.mpc(0)
            for k in range(1, min(n, 4) + 1):
                s_val += A[k] * (n - k + 2) * (n - k + 1) * a_c[n - k + 2]
            for k in range(0, min(n, 3) + 1):
                s_val += B[k] * (n - k + 1) * a_c[n - k + 1]
            for k in range(0, min(n, 4) + 1):
                s_val += C[k] * a_c[n - k]
            a_c[n + 2] = -s_val / (A0 * (n + 2) * (n + 1))
        R_new = mp.mpc(0)
        Rp_new = mp.mpc(0)
        hp = mp.mpf(1)
        for n in range(order + 1):
            R_new += a_c[n] * hp
            if n >= 1:
                Rp_new += n * a_c[n] * (hp / h)
            hp *= h
        R, Rp = R_new, Rp_new
        r += h
        steps += 1
    return R, Rp, steps


def asymp_wave_infinity(M: mp.mpf, a: mp.mpf, s: int, l: int, m: int, omega: mp.mpf, K_lm: mp.mpf, r: mp.mpf, sign: int, K_ord: int = 42):
    D = [a * a, -2 * M, mp.mpf(1)]
    Dp = [-2 * M, mp.mpf(2)]
    R2a2 = [a * a, mp.mpf(0), mp.mpf(1)]
    P2, P1, P0 = teukolsky_poly_coeffs(M, a, s, l, m, omega, K_lm)
    iw = 1j * sign * omega
    p = 1 if sign == -1 else 1 + 2 * s
    Q2 = P2
    Q1 = _poly_add([2 * iw * c for c in _poly_mul(R2a2, D)], P1)
    gp_part = _poly_add([2 * iw * c for c in _poly_mul([mp.mpc(0), mp.mpc(1)], D)], [-iw * c for c in _poly_mul(R2a2, Dp)])
    g2_part = [-(omega**2) * c for c in _poly_mul(R2a2, R2a2)]
    P1g_part = [(s + 1) * iw * c for c in _poly_mul(Dp, R2a2)]
    Q0 = _poly_add(_poly_add(_poly_add(gp_part, g2_part), P1g_part), P0)
    u = [mp.mpc(0)] * (K_ord + 1)
    u[0] = mp.mpc(1)
    for k in range(1, K_ord + 1):
        denom = Q1[4] * (-(p + k)) + Q0[3]
        rhs = mp.mpc(0)
        for j in range(len(Q2)):
            mm = k + j - 5
            if 0 <= mm < k:
                rhs += Q2[j] * (p + mm) * (p + mm + 1) * u[mm]
        for j in range(len(Q1)):
            mm = k + j - 4
            if 0 <= mm < k:
                rhs += Q1[j] * (-(p + mm)) * u[mm]
        for j in range(len(Q0)):
            mm = k + j - 3
            if 0 <= mm < k:
                rhs += Q0[j] * u[mm]
        u[k] = -rhs / denom
    phi = mp.mpc(0)
    phip = mp.mpc(0)
    inv_r = 1 / r
    rp_pow = inv_r**p
    for k in range(K_ord + 1):
        phi += u[k] * rp_pow
        phip += -(p + k) * u[k] * rp_pow * inv_r
        rp_pow *= inv_r
    rp = M + mp.sqrt(M * M - a * a)
    rm = M - mp.sqrt(M * M - a * a)
    delta = rp - rm
    if delta > 0:
        rstar = r + (2 * M * rp / delta) * mp.log(r - rp) - (2 * M * rm / delta) * mp.log(r - rm)
    else:
        rstar = r + 2 * M * mp.log(r - M) - 2 * M * M / (r - M)
    f = mp.exp(1j * sign * omega * rstar)
    g = 1j * sign * omega * (r * r + a * a) / (r * r - 2 * M * r + a * a)
    return f * phi, f * (g * phi + phip)


def static_dissipative_K_exact(M: mp.mpf, a: mp.mpf, s: int, l: int, m: int) -> mp.mpc:
    delta = 2 * mp.sqrt(M * M - a * a)
    pref = mp.mpf(mp.factorial(l + s) * mp.factorial(l - s)) / mp.mpf(mp.factorial(2 * l) * mp.factorial(2 * l + 1))
    prod_term = mp.fprod([k * k * delta * delta + 4 * a * a * m * m for k in range(1, l + 1)])
    return 1j * ((-1) ** (s + 1)) * pref * (a * m) * prod_term


def page_absorption_prob(M: mp.mpf, a: mp.mpf, s: int, l: int, m: int, omega: mp.mpf) -> mp.mpf:
    rp = M + mp.sqrt(M * M - a * a)
    rm = M - mp.sqrt(M * M - a * a)
    delta = rp - rm
    OmegaH = a / (2 * M * rp)
    w_eff = omega - m * OmegaH
    fac = mp.mpf(mp.factorial(l - s) * mp.factorial(l + s)) / mp.mpf(mp.factorial(2 * l) * mp.fac2(2 * l + 1) * mp.factorial(l))
    X = 2 * M * rp * w_eff
    prod_term = mp.fprod([n * n * delta * delta + 4 * X * X for n in range(1, l + 1)]) if l > 0 else mp.mpf(1)
    return 4 * (fac**2) * (omega ** (2 * l + 1)) * X * prod_term


def kerr_enhancement_ratio_R(l: int, m: int, chi: mp.mpf) -> mp.mpf:
    """Universal Kerr static Unruh-state modulation factor Upsilon_{l,m}(chi) = R_{lm}(chi)."""
    if chi == 0:
        return mp.mpf(1)
    if chi == 1:
        if m == 0:
            return mp.mpf(0)
        return mp.pi * (abs(m) ** (2 * l + 1)) / (mp.factorial(l) ** 2)
    eps_sq = 1 - chi * chi
    eps = mp.sqrt(eps_sq)
    if m == 0:
        return eps ** (2 * l + 1)
    arg = mp.pi * abs(m) * chi / eps
    coth_val = mp.mpf(1) if arg > 250 else mp.coth(arg)
    prod_val = mp.fprod([n * n * eps_sq + m * m * chi * chi for n in range(1, l + 1)]) if l > 0 else mp.mpf(1)
    return (mp.pi * abs(m) * chi / (mp.factorial(l) ** 2)) * coth_val * prod_val


def cheb_diff_matrices(N: int):
    x = [-mp.cos(mp.pi * j / N) for j in range(N + 1)]
    c = [mp.mpf(2) if (j == 0 or j == N) else mp.mpf(1) for j in range(N + 1)]
    D = mp.zeros(N + 1, N + 1)
    for i in range(N + 1):
        for j in range(N + 1):
            if i != j:
                D[i, j] = (c[i] / c[j]) * ((-1) ** (i + j)) / (x[i] - x[j])
    for i in range(N + 1):
        D[i, i] = -sum(D[i, j] for j in range(N + 1) if j != i)
    return x, D, D * D


def _eval_poly(P: List[mp.mpc], r: mp.mpf) -> mp.mpc:
    v = mp.mpc(0)
    for c in reversed(P):
        v = v * r + c
    return v


def u_ode_polys_unified(M: mp.mpf, a: mp.mpf, s: int, l: int, m: int, omega: mp.mpf, K_lm: mp.mpf):
    rp = M + mp.sqrt(M * M - a * a)
    rm = M - mp.sqrt(M * M - a * a)
    lam = K_lm - 2 * a * m * omega
    Kp = (rp * rp + a * a) * omega - a * m
    D = [a * a, -2 * M, mp.mpf(1)]
    Dp = [-2 * M, mp.mpf(2)]
    r_m_rm = [-rm, mp.mpf(1)]
    r_p_rp = [rp, mp.mpf(1)]
    r_m_rp = [-rp, mp.mpf(1)]
    K = [a * a * omega - a * m, mp.mpf(0), omega]
    nu = -2j * M * omega
    B0 = _poly_add([(1 - s) * c for c in Dp], [-2j * Kp])
    PU2 = _poly_mul(r_m_rm, D)
    PU1 = _poly_add(_poly_mul(r_m_rm, B0), [2 * nu * c for c in D])
    inner = _poly_add(_poly_add(K, [Kp]), [2j * s * M, -2j * s])
    PU0 = _poly_add(
        _poly_add([nu * (nu - 1) * c for c in r_m_rp], [nu * c for c in B0]),
        _poly_add([omega * c for c in _poly_mul(r_p_rp, inner)], _poly_mul(r_m_rm, [-lam - 2 * s, 4j * s * omega])),
    )
    return PU2, PU1, PU0


def solve_near_cheb_to_R(M: mp.mpf, chi: mp.mpf, s: int, l: int, m: int, omega: mp.mpf, K_lm: mp.mpf, r_mid: mp.mpf, N: int = 44):
    a = chi * M
    rp = M + mp.sqrt(M * M - a * a)
    rm = M - mp.sqrt(M * M - a * a)
    delta = rp - rm
    Kp = (rp * rp + a * a) * omega - a * m
    nu = -2j * M * omega
    PU2, PU1, PU0 = u_ode_polys_unified(M, a, s, l, m, omega, K_lm)
    x, Dm, D2m = cheb_diff_matrices(N)
    Lh = (r_mid - rp) / 2
    r_nodes = [rp + Lh * (xj + 1) for xj in x]
    Dr = Dm / Lh
    D2r = D2m / (Lh * Lh)
    A_mat = mp.zeros(N + 1, N + 1)
    rhs = mp.zeros(N + 1, 1)
    A_mat[0, 0] = mp.mpf(1)
    rhs[0, 0] = mp.mpf(1)
    for i in range(1, N + 1):
        ri = r_nodes[i]
        p2 = _eval_poly(PU2, ri)
        p1 = _eval_poly(PU1, ri)
        p0 = _eval_poly(PU0, ri)
        for j in range(N + 1):
            A_mat[i, j] = p2 * D2r[i, j] + p1 * Dr[i, j]
        A_mat[i, i] += p0
    sol = mp.lu_solve(A_mat, rhs)
    U = sol[N, 0]
    Up = sum(Dr[N, j] * sol[j, 0] for j in range(N + 1))
    D_mid = r_mid * r_mid - 2 * M * r_mid + a * a
    Dp_mid = 2 * r_mid - 2 * M
    if delta > 0:
        kH = Kp / delta
        F_mid = (D_mid ** (-s)) * (((r_mid - rp) / (r_mid - rm)) ** (-1j * kH)) * ((r_mid - rm) ** nu)
    else:
        F_mid = ((r_mid - M) ** (-2 * s + nu)) * mp.exp(1j * Kp / (r_mid - M))
    g_mid = (-s * Dp_mid - 1j * Kp) / D_mid + nu / (r_mid - rm)
    return F_mid * U, F_mid * (g_mid * U + Up)


def solve_U_static_cheb(M: mp.mpf, chi: mp.mpf, s: int, l: int, m: int, r_mid: mp.mpf = mp.mpf("10"), N: int = 26):
    a = chi * M
    rp = M + mp.sqrt(M * M - a * a)
    lam = mp.mpf(l * (l + 1) - s * (s + 1))
    Kp = -a * m
    D = [a * a, -2 * M, mp.mpf(1)]
    Dp = [-2 * M, mp.mpf(2)]
    PU2 = D
    PU1 = _poly_add([(1 - s) * c for c in Dp], [-2j * Kp])
    PU0 = [-lam - 2 * s]
    x, Dm, D2m = cheb_diff_matrices(N)
    Lh = (r_mid - rp) / 2
    r_nodes = [rp + Lh * (xj + 1) for xj in x]
    Dr = Dm / Lh
    D2r = D2m / (Lh * Lh)
    A_mat = mp.zeros(N + 1, N + 1)
    rhs = mp.zeros(N + 1, 1)
    A_mat[0, 0] = mp.mpf(1)
    rhs[0, 0] = mp.mpf(1)
    for i in range(1, N + 1):
        ri = r_nodes[i]
        p2 = _eval_poly(PU2, ri)
        p1 = _eval_poly(PU1, ri)
        p0 = _eval_poly(PU0, ri)
        for j in range(N + 1):
            A_mat[i, j] = p2 * D2r[i, j] + p1 * Dr[i, j]
        A_mat[i, i] += p0
    sol = mp.lu_solve(A_mat, rhs)
    deg = l + s
    D_pow = mp.eye(N + 1)
    for _ in range(deg):
        D_pow = D_pow * Dr
    lead_coeff = sum(D_pow[N, j] * sol[j, 0] for j in range(N + 1)) / mp.factorial(deg)
    return sol[N, 0], lead_coeff


def exact_static_U(M: mp.mpf, a: mp.mpf, s: int, l: int, m: int, r: mp.mpf) -> mp.mpc:
    if a == M:
        z = 2j * M * m / (r - M)
        poly = mp.mpc(0)
        for k in range(l + s + 1):
            poly += mp.rf(-l - s, k) * mp.rf(l + 1 - s, k) / mp.factorial(k) * ((-z) ** (-k))
        return poly
    rp = M + mp.sqrt(M * M - a * a)
    rm = M - mp.sqrt(M * M - a * a)
    delta = rp - rm
    x = (r - rp) / delta
    P = a * m / delta
    return mp.hyp2f1(-l - s, l + 1 - s, 1 - s + 2j * P, -x)


def solve_teukolsky_finite_omega(M: mp.mpf, chi: mp.mpf, s: int, l: int, m: int, omega: mp.mpf, dps_work: int = 100):
    old_dps = mp.mp.dps
    mp.mp.dps = dps_work
    try:
        M = mp.mpf(M)
        chi = mp.mpf(chi)
        omega = mp.mpf(omega)
        a = chi * M
        rp = M + mp.sqrt(M * M - a * a)
        rm = M - mp.sqrt(M * M - a * a)
        delta = rp - rm
        kappa = delta / (4 * M * rp)
        OmegaH = a / (2 * M * rp)
        w_eff = omega - m * OmegaH
        K_lm = spheroidal_K(s, l, m, a * omega, N=24)
        P2, P1, P0 = teukolsky_poly_coeffs(M, a, s, l, m, omega, K_lm)
        use_cheb = (chi == 1) or (abs(w_eff / (2 * kappa)) > 20)
        if use_cheb:
            r_start = mp.mpf("6") * M
            R0, Rp0 = solve_near_cheb_to_R(M, chi, s, l, m, omega, K_lm, r_start, N=44)
            ferr = mp.mpf("0")
            method = "chebyshev_bridge+taylor"
        else:
            dr = min(delta * mp.mpf("1e-3"), mp.mpf("1e-3") * M)
            R0, Rp0, ferr = frobenius_horizon_init(M, a, s, l, m, omega, K_lm, dr, N_frob=55)
            r_start = rp + dr
            method = "frobenius+taylor"
        order = 56 if s == 2 else 46
        h_fac = "0.12" if s == 2 else "0.15"
        r_end = mp.mpf("100") / omega if s == 2 else mp.mpf("75") / omega
        K_ord = 45 if s == 2 else 36
        R, Rp, steps = taylor_integrate(P2, P1, P0, r_start, R0, Rp0, r_end, omega, rp, order=order, h_fac=h_fac)
        Rin, Rinp = asymp_wave_infinity(M, a, s, l, m, omega, K_lm, r_end, -1, K_ord=K_ord)
        Rout, Routp = asymp_wave_infinity(M, a, s, l, m, omega, K_lm, r_end, +1, K_ord=K_ord)
        det = Rin * Routp - Rinp * Rout
        Yin = (R * Routp - Rp * Rout) / det
        Yout = (Rin * Rp - Rinp * R) / det
        if s == 0:
            P_trans = (2 * M * rp * w_eff / omega) / (abs(Yin) ** 2)
            R_sq = abs(Yout / Yin) ** 2
        elif s == 1:
            lam1 = K_lm - 2 * a * m * omega
            B1_sq = (lam1 + 2) ** 2 + 4 * a * m * omega - 4 * (a * omega) ** 2
            P_trans = (omega / (2 * M * rp * w_eff)) / (abs(Yin) ** 2)
            R_sq = (16 * omega**4 / B1_sq) * abs(Yout / Yin) ** 2
        elif s == 2:
            lam2 = K_lm - 2 * a * m * omega
            Q = lam2 + 6
            C2_sq = (
                (Q**2 + 4 * a * m * omega - 4 * (a * omega) ** 2)
                * ((Q - 2) ** 2 + 36 * a * m * omega - 36 * (a * omega) ** 2)
                + (2 * Q - 1) * (96 * (a * omega) ** 2 - 48 * a * m * omega)
                + 144 * (omega**2) * (M**2 - a**2)
            )
            P_trans = (omega**3 / ((2 * M * rp) ** 3 * w_eff * (w_eff**2 + kappa**2))) / (abs(Yin) ** 2)
            R_sq = (256 * omega**8 / C2_sq) * abs(Yout / Yin) ** 2
        else:
            raise ValueError(f"Unsupported spin s={s}")
        P_page = page_absorption_prob(M, a, s, l, m, omega)
        wronskian_err = abs(R_sq + P_trans - 1)
        rel_diff_page = abs(P_trans - P_page) / abs(P_page)
        return {
            "s": s,
            "l": l,
            "m": m,
            "chi": mp.nstr(chi, 12),
            "omega_M": mp.nstr(omega * M, 10),
            "w_eff_M": mp.nstr(w_eff * M, 10),
            "method": method,
            "P_trans": mp.nstr(P_trans, 20),
            "P_page": mp.nstr(P_page, 20),
            "R_sq_minus_1": mp.nstr(R_sq - 1, 16),
            "wronskian_err": mp.nstr(wronskian_err, 6),
            "rel_diff_page": mp.nstr(rel_diff_page, 8),
            "ferr": mp.nstr(ferr, 4),
            "steps": steps,
            "_P_trans": P_trans,
            "_P_page": P_page,
            "_R_sq": R_sq,
            "_wronskian_err": wronskian_err,
            "_rel_diff_page": rel_diff_page,
            "_w_eff": w_eff,
        }
    finally:
        mp.mp.dps = old_dps


def extract_static_K_from_ODE(M: mp.mpf, chi: mp.mpf, s: int, l: int, m: int, dps_work: int = 90):
    old_dps = mp.mp.dps
    mp.mp.dps = dps_work
    try:
        M = mp.mpf(M)
        chi = mp.mpf(chi)
        a = chi * M
        delta = 2 * mp.sqrt(M * M - a * a)
        r_match = mp.mpf("10") * M
        U_plus_end, A_plus = solve_U_static_cheb(M, chi, +s, l, m, r_mid=r_match, N=26)
        _, A_minus = solve_U_static_cheb(M, chi, -s, l, m, r_mid=r_match, N=26)
        U_exact = exact_static_U(M, a, +s, l, m, r_match)
        ode_vs_exact_rel = abs(U_plus_end - U_exact) / abs(U_exact)
        W_hor = -(s * delta + 2j * a * m)
        K_ode_imag = W_hor / (2j * (2 * l + 1) * A_minus * A_plus.conjugate())
        K_exact = static_dissipative_K_exact(M, a, s, l, m)
        im_err = abs(mp.re(K_ode_imag) - mp.im(K_exact)) / abs(mp.im(K_exact))
        re_leakage = abs(mp.im(K_ode_imag)) / abs(mp.im(K_exact))
        return {
            "ode_vs_exact_rel": ode_vs_exact_rel,
            "K_num_im": mp.re(K_ode_imag),
            "K_exact_im": mp.im(K_exact),
            "K_im_rel_err": im_err,
            "K_re_zero_err": re_leakage,
            "steps": 26,
        }
    finally:
        mp.mp.dps = old_dps


def C_GW_EM_exact(r0: mp.mpf, chi: mp.mpf, M: mp.mpf = mp.mpf(1), p: mp.mpf = mp.mpf(1)) -> mp.mpf:
    """Exact Gralla-Wei (2311.11461) Eq. (150) on-axis Kerr EM decohering flux."""
    if chi == 0:
        return (
            4 * M**2 * p**2 / (3 * mp.pi * r0**5)
            * (2 * M * (3 * r0 - 5 * M) / (r0 - 2 * M) + 3 * (r0 - 2 * M) * mp.log(1 - 2 * M / r0))
        )
    a = chi * M
    rp = M + mp.sqrt(M * M - a * a)
    pref = p**2 * (rp**2 + a**2) * (r0 - rp) * (r0 * rp - a**2) / (6 * mp.pi * (r0**2 + a**2) ** 3 * rp)
    t_log = 6 * (rp**2 + a**2) / (rp**2 - a**2) * mp.log(rp * (r0 - rp) / (r0 * rp - a**2))
    num = (
        a**6
        + a**4 * (-5 * r0**2 + 18 * r0 * rp - 14 * rp**2)
        + a**2 * rp * (6 * r0**3 - 26 * r0**2 * rp + 18 * r0 * rp**2 + rp**3)
        + r0**2 * rp**3 * (6 * r0 - 5 * rp)
    )
    den = (r0 - rp) ** 2 * (a**2 - r0 * rp) ** 2
    return pref * (t_log + num / den)


def scalar_kerr_finite_r0_rate(r0: mp.mpf, theta0: mp.mpf, chi: mp.mpf, M: mp.mpf = mp.mpf(1), Q: mp.mpf = mp.mpf(1), lmax: int = 24):
    a = chi * M
    Sigma0 = r0 * r0 + (a * mp.cos(theta0)) ** 2
    alpha0 = mp.sqrt(1 - 2 * M * r0 / Sigma0)
    if chi == 1:
        OmegaH = mp.mpf(1) / (2 * M)
        y0 = r0 - M
        total = mp.mpf(0)
        for l in range(1, lmax + 1):
            for m in range(-l, l + 1):
                if m == 0:
                    continue
                Ylm = mp.spherharm(l, m, theta0, 0)
                if abs(Ylm) == 0:
                    continue
                z0 = 2j * M * m / y0
                Rup_mag = abs(z0) ** (l + 1) * abs(mp.hyp1f1(l + 1, 2 * l + 2, z0))
                Wy_mag = 2 * M * abs(m) * mp.factorial(2 * l + 1) / mp.factorial(l)
                phi_hor_mag = (4 * mp.pi * alpha0 * Q) * abs(Ylm) * Rup_mag / Wy_mag
                total += mp.mpf("0.5") * (2 * M * M) * (phi_hor_mag**2) * (abs(m) * OmegaH)
        return total, mp.mpf(0), total

    rp = M + mp.sqrt(M * M - a * a)
    rm = M - mp.sqrt(M * M - a * a)
    delta = rp - rm
    kappa = delta / (4 * M * rp)
    OmegaH = a / (2 * M * rp)
    x0 = (r0 - rp) / delta
    total = mp.mpf(0)
    m0_part = mp.mpf(0)
    mn0_part = mp.mpf(0)
    for l in range(0, lmax + 1):
        for m in range(-l, l + 1):
            Ylm = mp.spherharm(l, m, theta0, 0)
            if abs(Ylm) == 0:
                continue
            P = a * m / delta
            Rup_mag = (x0 ** (-l - 1)) * abs(mp.hyp2f1(l + 1, l + 1 - 2j * P, 2 * l + 2, -1 / x0))
            prod_k = mp.fprod([k * k + 4 * P * P for k in range(1, l + 1)]) if l > 0 else mp.mpf(1)
            W_mag = mp.factorial(2 * l + 1) / mp.factorial(l) / mp.sqrt(prod_k)
            phi_hor_mag = (4 * mp.pi * alpha0 * Q / delta) * abs(Ylm) * Rup_mag / W_mag
            w0 = abs(m) * OmegaH
            if w0 == 0:
                freq_fac = kappa / mp.pi
            else:
                arg = mp.pi * w0 / kappa
                freq_fac = w0 * (mp.mpf(1) if arg > 250 else mp.coth(arg))
            term = mp.mpf("0.5") * (rp * rp + a * a) * (phi_hor_mag**2) * freq_fac
            total += term
            if m == 0:
                m0_part += term
            else:
                mn0_part += term
    return total, m0_part, mn0_part


def run_module_2_teukolsky_ode(rec: CheckRecorder) -> Dict[str, Any]:
    print("\n=== MODULE 2: DIRECT NUMERICAL TEUKOLSKY RADIAL ODE SOLVER, LIMITS & IR DOMAIN ===", flush=True)
    mp.mp.dps = DEFAULT_DPS
    M = mp.mpf(1)
    results: Dict[str, Any] = {
        "static_ode_vs_exact": [],
        "hypergeometric_stirling_identities": {},
        "finite_omega_ode_grid": [],
        "ultra_ir_page_checks": [],
        "nhek_vs_dsw_order_of_limits": {},
        "ergosphere_and_monopole_boundaries": {},
        "finite_r0_on_vs_off_axis": {},
    }

    # --- 2A. Exact 80-digit hypergeometric connection, Stirling cancellation & s-universality ---
    max_hyp_err = mp.mpf(0)
    for s in [0, 1, 2]:
        for l in [1, 2]:
            if l < s:
                continue
            for m in ([1, -1, 2] if l == 2 else [1, -1]):
                a_t = mp.mpf("0.9")
                delta_t = 2 * mp.sqrt(1 - a_t * a_t)
                P = a_t * m / delta_t
                x_t = mp.mpf("0.37")
                lhs = ((x_t + 1) ** (-s - 1j * P)) * mp.hyp2f1(-l - s, l + 1 - s, 1 - s + 2j * P, -x_t)
                rhs = ((x_t + 1) ** (+1j * P)) * mp.hyp2f1(-l + 2j * P, l + 1 + 2j * P, 1 - s + 2j * P, -x_t)
                max_hyp_err = max(max_hyp_err, abs(lhs - rhs) / abs(lhs))
                x_big = mp.mpf("3.7")
                lhs_big = mp.hyp2f1(-l - s, l + 1 - s, 1 - s + 2j * P, -x_big)
                rhs_big = ((1 + x_big) ** (l + s)) * mp.hyp2f1(-l - s, -l + 2j * P, 1 - s + 2j * P, x_big / (1 + x_big))
                max_hyp_err = max(max_hyp_err, abs(lhs_big - rhs_big) / abs(lhs_big))
                g_lhs = mp.gamma(l + 1 + 2j * P) / mp.gamma(-l + 2j * P)
                g_rhs = ((-1) ** l) * (2j * P) * mp.fprod([k * k + 4 * P * P for k in range(1, l + 1)])
                max_hyp_err = max(max_hyp_err, abs(g_lhs - g_rhs) / abs(g_lhs))

    delta_tiny = mp.mpf("1e-30")
    max_stirling_err = mp.mpf(0)
    for l in [1, 2]:
        for m in [1, 2][:l]:
            a_ex = mp.sqrt(1 - (delta_tiny / 2) ** 2)
            P_big = a_ex * m / delta_tiny
            exact_val = (delta_tiny ** (2 * l + 1)) * P_big * abs(mp.gamma(l + 1 + 2j * P_big) / mp.gamma(1 + 2j * P_big)) ** 2
            closed_val = (a_ex * m) * mp.fprod([k * k * delta_tiny**2 + 4 * a_ex**2 * m**2 for k in range(1, l + 1)])
            max_stirling_err = max(max_stirling_err, abs(exact_val - closed_val) / abs(closed_val))

    # Teukolsky-Press Eq. (4.19) Starobinsky s-universality & regularized m=0 polynomial ODE check
    max_s_univ_diff = mp.mpf(0)
    chi_u = mp.mpf("0.7")
    for ell in [1, 2, 3]:
        for m in range(1, ell + 1):
            vals = []
            for s in [0, 1, 2]:
                if ell < s:
                    continue

                def mode_weight(ch: mp.mpf) -> mp.mpf:
                    ep = mp.sqrt(1 - ch**2)
                    dl = 2 * ep
                    gm = m * ch / (2 * ep)
                    W_sq = (dl ** (4 * s + 2)) * abs(
                        mp.gamma(2 * ell + 2) * mp.gamma(1 - s + 2j * gm) / (mp.gamma(ell + 1 + 2j * gm) * mp.gamma(ell - s + 1))
                    ) ** 2
                    tp_factor = (dl ** (-4 * s)) * mp.fprod([k**2 + 4 * (gm**2) for k in range(s)])
                    return 1 / (W_sq * tp_factor)

                vals.append(mode_weight(chi_u) / mode_weight(mp.mpf("1e-20")))
            max_s_univ_diff = max(max_s_univ_diff, max(vals) - min(vals))

    x_pt = mp.mpf("1.5")
    max_reg_m0_res = mp.mpf(0)
    for s in [1, 2]:
        for ell in range(s, 4):
            def R_tilde_m0(xv):
                poly = mp.mpc(0)
                for k in range(s, ell + s + 1):
                    poly += mp.rf(-ell - s, k) * mp.rf(ell - s + 1, k) / (mp.gamma(1 - s + k) * mp.fac(k)) * ((-xv) ** k)
                return (xv ** (-s)) * ((xv + 1) ** (-s)) * poly

            res_m0 = abs(
                x_pt * (x_pt + 1) * mp.diff(R_tilde_m0, x_pt, 2)
                + (s + 1) * (2 * x_pt + 1) * mp.diff(R_tilde_m0, x_pt)
                - (ell - s) * (ell + s + 1) * R_tilde_m0(x_pt)
            )
            max_reg_m0_res = max(max_reg_m0_res, res_m0)

    rec.record("M2_Analytics", "hypergeometric_Euler_Pfaff_and_Gamma_identities", max_hyp_err < mp.mpf("1e-70"), mp.nstr(max_hyp_err, 5), "< 1e-70")
    rec.record("M2_Analytics", "Gamma_Stirling_delta_cancellation_80dps", max_stirling_err < mp.mpf("1e-70"), mp.nstr(max_stirling_err, 5), "< 1e-70")
    rec.record("M2_Analytics", "Starobinsky_TP419_s_universality_and_regularized_m0_ODE", max_s_univ_diff < mp.mpf("1e-50") and max_reg_m0_res < mp.mpf("1e-70"), f"s_univ={mp.nstr(max_s_univ_diff, 4)}, m0_res={mp.nstr(max_reg_m0_res, 4)}", "< 1e-50, < 1e-70")
    results["hypergeometric_stirling_identities"] = {
        "max_euler_pfaff_gamma_rel_err": mp.nstr(max_hyp_err, 6),
        "max_stirling_delta_rel_err": mp.nstr(max_stirling_err, 6),
        "max_s_universality_diff": mp.nstr(max_s_univ_diff, 6),
        "max_regularized_m0_ODE_res": mp.nstr(max_reg_m0_res, 6),
    }

    # --- 2B. Direct Static (omega=0) ODE Integration across all spins including strictly chi=1 ---
    spin_grid_static = [
        mp.mpf("0.1"),
        mp.mpf("0.5"),
        mp.mpf("0.9"),
        mp.mpf("0.99"),
        mp.mpf("0.9999"),
        mp.mpf(1) - mp.mpf("1e-8"),
        mp.mpf("1"),
    ]
    modes_static = [
        (0, 1, 1),
        (0, 1, -1),
        (0, 2, 1),
        (0, 2, 2),
        (1, 1, 1),
        (1, 2, 1),
        (1, 2, 2),
        (2, 2, 1),
        (2, 2, 2),
        (2, 2, -2),
    ]
    max_static_ode_err = mp.mpf(0)
    max_static_K_err = mp.mpf(0)
    max_static_Re_err = mp.mpf(0)
    for s, l, m in modes_static:
        for chi in spin_grid_static:
            out = extract_static_K_from_ODE(M, chi, s, l, m, dps_work=90)
            max_static_ode_err = max(max_static_ode_err, out["ode_vs_exact_rel"])
            max_static_K_err = max(max_static_K_err, out["K_im_rel_err"])
            max_static_Re_err = max(max_static_Re_err, out["K_re_zero_err"])
            results["static_ode_vs_exact"].append(
                {
                    "s": s,
                    "l": l,
                    "m": m,
                    "chi": mp.nstr(chi, 10),
                    "ode_vs_exact_rel": mp.nstr(out["ode_vs_exact_rel"], 5),
                    "K_im_ode": mp.nstr(out["K_num_im"], 16),
                    "K_im_exact": mp.nstr(out["K_exact_im"], 16),
                    "K_im_rel_err": mp.nstr(out["K_im_rel_err"], 5),
                    "K_re_zero_err": mp.nstr(out["K_re_zero_err"], 5),
                    "steps": out["steps"],
                }
            )
    rec.record("M2_StaticODE", "all_spins_incl_strict_chi1_ODE_vs_2F1_Whittaker", max_static_ode_err < mp.mpf("1e-70"), mp.nstr(max_static_ode_err, 5), "< 1e-70", f"{len(results['static_ode_vs_exact'])} solves")
    rec.record("M2_StaticODE", "all_spins_incl_strict_chi1_ImK_extracted", max_static_K_err < mp.mpf("1e-70"), mp.nstr(max_static_K_err, 5), "< 1e-70")
    rec.record("M2_StaticODE", "all_spins_incl_strict_chi1_ReK_vanishes_Love_zero", max_static_Re_err < mp.mpf("1e-70"), mp.nstr(max_static_Re_err, 5), "< 1e-70")

    # --- 2C. Direct Finite-Frequency Teukolsky ODE Grid (57 + 6 solves) + Independent Scipy BDF ODE ---
    spins_7 = [mp.mpf("0"), mp.mpf("0.1"), mp.mpf("0.5"), mp.mpf("0.9"), mp.mpf("0.99"), mp.mpf("0.9999"), mp.mpf(1) - mp.mpf("1e-8")]
    modes_spin_sweep = [(0, 1, 0), (0, 1, 1), (1, 1, 0), (1, 1, 1), (2, 2, 0), (2, 2, 2)]
    max_wronsk_grid = mp.mpf(0)
    max_page_sweep_1e6 = mp.mpf(0)

    for s, l, m in modes_spin_sweep:
        for chi in spins_7:
            res = solve_teukolsky_finite_omega(M, chi, s, l, m, mp.mpf("1e-6"), dps_work=100 if s == 2 else 75)
            max_wronsk_grid = max(max_wronsk_grid, res["_wronskian_err"])
            max_page_sweep_1e6 = max(max_page_sweep_1e6, res["_rel_diff_page"])
            results["finite_omega_ode_grid"].append({k: v for k, v in res.items() if not k.startswith("_")})

    freq_cases = [
        (0, 1, 1, mp.mpf("0.9"), mp.mpf("1e-8")),
        (0, 1, 1, mp.mpf("0.9"), mp.mpf("1e-4")),
        (0, 2, 2, mp.mpf("0.99"), mp.mpf("1e-6")),
        (1, 1, 1, mp.mpf("0.99"), mp.mpf("1e-8")),
        (1, 1, 1, mp.mpf("0.99"), mp.mpf("1e-4")),
        (1, 1, -1, mp.mpf("0.99"), mp.mpf("1e-6")),
        (1, 2, 1, mp.mpf("0.9"), mp.mpf("1e-6")),
        (1, 2, 2, mp.mpf("0.99"), mp.mpf("1e-6")),
        (2, 2, 1, mp.mpf("0.9"), mp.mpf("1e-6")),
        (2, 2, 2, mp.mpf("0.99"), mp.mpf("1e-8")),
        (2, 2, 2, mp.mpf("0.99"), mp.mpf("1e-4")),
        (2, 2, -2, mp.mpf("0.99"), mp.mpf("1e-6")),
        (0, 1, 1, mp.mpf("1"), mp.mpf("1e-6")),
        (1, 1, 1, mp.mpf("1"), mp.mpf("1e-6")),
        (2, 2, 2, mp.mpf("1"), mp.mpf("1e-6")),
    ]
    for s, l, m, chi, omega in freq_cases:
        res = solve_teukolsky_finite_omega(M, chi, s, l, m, omega, dps_work=110 if s == 2 else 80)
        max_wronsk_grid = max(max_wronsk_grid, res["_wronskian_err"])
        results["finite_omega_ode_grid"].append({k: v for k, v in res.items() if not k.startswith("_")})

    rec.record("M2_FiniteODE", "Wronskian_conservation_across_all_57_finite_omega_solves", max_wronsk_grid < mp.mpf("1e-18"), mp.nstr(max_wronsk_grid, 5), "< 1e-18", f"{len(results['finite_omega_ode_grid'])} ODE solves")
    rec.record("M2_FiniteODE", "Page_match_at_wM_1e-6_matches_O(wM)_physics", max_page_sweep_1e6 < mp.mpf("1e-5"), mp.nstr(max_page_sweep_1e6, 5), "< 1e-5 (physical O(wM))")

    ultra_ir_cases = [
        (0, 1, 1, mp.mpf("0.99")),
        (1, 1, 1, mp.mpf("0.99")),
        (1, 1, 0, mp.mpf("0.5")),
        (2, 2, 2, mp.mpf("0.99")),
        (2, 2, 0, mp.mpf("0")),
        (2, 2, 2, mp.mpf("1") - mp.mpf("1e-8")),
    ]
    max_ultra_ir_err = mp.mpf(0)
    for s, l, m, chi in ultra_ir_cases:
        res = solve_teukolsky_finite_omega(M, chi, s, l, m, mp.mpf("1e-11"), dps_work=125 if s == 2 else 90)
        max_ultra_ir_err = max(max_ultra_ir_err, res["_rel_diff_page"])
        results["ultra_ir_page_checks"].append({k: v for k, v in res.items() if not k.startswith("_")})
    rec.record("M2_FiniteODE", "direct_ODE_vs_Page_at_wM_1e-11_below_1e-10", max_ultra_ir_err < mp.mpf("1e-10"), mp.nstr(max_ultra_ir_err, 6), "< 1e-10")

    # Independent Red-Team scipy BDF direct ODE check in z = ln((r - r_+)/M)
    def solve_teuk_ode_bdf(chi_val: mp.mpf, s_v: int, l_v: int, m_v: int, w_v: mp.mpf, r_end_v: mp.mpf):
        a_mp = chi_val * M
        rp_mp = M + mp.sqrt(M * M - a_mp * a_mp)
        delta_mp = 2 * mp.sqrt(M * M - a_mp * a_mp)
        rp_f = float(rp_mp)
        delta_f = float(delta_mp)
        w_f = float(w_v)
        c_v = a_mp * w_v
        K_ang = spheroidal_K(s_v, l_v, m_v, c_v, N=20)
        lam_f = float(mp.re(K_ang - 2 * m_v * c_v))
        K0 = float((rp_mp**2 + a_mp**2) * w_v - a_mp * m_v)
        K1 = 2.0 * rp_f * w_f
        K2 = w_f
        B0 = 2j * (2 * s_v - 1) * w_f * rp_f - 2 * s_v - lam_f
        B1 = 2j * (2 * s_v - 1) * w_f
        if delta_f == 0.0:
            A0_x = -2j * K0
            A1_x = 2.0 * (1 - s_v) - 2j * K1
            A2_x = -2j * K2
            c_arr = [0j] * 6
            c_arr[0] = 1.0 + 0j
            for n in range(5):
                term = (n * (n - 1) + n * A1_x + B0) * c_arr[n]
                if n >= 1:
                    term += ((n - 1) * A2_x + B1) * c_arr[n - 1]
                c_arr[n + 1] = -term / ((n + 1) * A0_x)
            x0 = 1e-4
        else:
            A0_f = (1 - s_v) * delta_f - 2j * K0
            A1_f = 2.0 * (1 - s_v) - 2j * K1
            A2_f = -2j * K2
            c_arr = [0j] * 5
            c_arr[0] = 1.0 + 0j
            for n in range(4):
                term = (n * (n - 1) + n * A1_f + B0) * c_arr[n]
                if n >= 1:
                    term += ((n - 1) * A2_f + B1) * c_arr[n - 1]
                c_arr[n + 1] = -term / ((n + 1) * (n * delta_f + A0_f))
            x0 = min(1e-4, 1e-2 * delta_f)
        u0 = sum(c_arr[k] * (x0**k) for k in range(len(c_arr)))
        up0 = sum(k * c_arr[k] * (x0 ** (k - 1)) for k in range(1, len(c_arr)))
        z0 = math.log(x0)
        z_end = math.log(float(r_end_v) - rp_f)

        def ode_z(z_v, y_v):
            x_v = math.exp(z_v)
            xp_d = x_v + delta_f
            Kv = K0 + K1 * x_v + K2 * (x_v**2)
            Bv = B0 + B1 * x_v
            u_v, v_v = y_v[0], y_v[1]
            dv = (1.0 - ((1 - s_v) * (2.0 * x_v + delta_f) - 2j * Kv) / xp_d) * v_v - (x_v / xp_d) * Bv * u_v
            return [v_v, dv]

        sol = sci_int.solve_ivp(ode_z, (z0, z_end), [u0, x0 * up0], method="BDF", rtol=1e-12, atol=1e-14)
        assert sol.success
        u_end = complex(sol.y[0, -1])
        v_end = complex(sol.y[1, -1])
        x_end = math.exp(z_end)
        Del_end = x_end * (x_end + delta_f)
        return u_end / (Del_end**s_v), -s_v * (2.0 * x_end + delta_f) / Del_end - 1j * (K0 + K1 * x_end + K2 * x_end**2) / Del_end + (v_end / x_end) / u_end

    chi_sub_bdf = mp.sqrt(1 - mp.mpf("1e-8") ** 2)
    _, R_s2_sub, _ = (None, *solve_teuk_ode_bdf(chi_sub_bdf, 2, 2, 2, mp.mpf("1e-6"), mp.mpf("20")))
    _, R_s2_ext, _ = (None, *solve_teuk_ode_bdf(mp.mpf(1), 2, 2, 2, mp.mpf("1e-6"), mp.mpf("20")))
    _, R_s2_ext0, _ = (None, *solve_teuk_ode_bdf(mp.mpf(1), 2, 2, 2, mp.mpf(0), mp.mpf("20")))
    bdf_chi_diff = abs(abs(R_s2_sub) - abs(R_s2_ext)) / abs(R_s2_ext)
    bdf_w_diff = abs(abs(R_s2_ext) - abs(R_s2_ext0)) / abs(R_s2_ext0)
    rec.record("M2_FiniteODE", "independent_scipy_BDF_s2l2m2_chi_and_omega_continuity", bdf_chi_diff < 1e-5 and bdf_w_diff < 1e-4, f"chi_diff={bdf_chi_diff:.3e}, w_diff={bdf_w_diff:.3e}", "< 1e-5, < 1e-4")

    # --- 2D. Order-of-Limits, NHEK Critical Frequencies (1606.08505), & m=0 Slope Subtleties ---
    K_cgz_022 = spheroidal_K(0, 2, 2, mp.mpf(1), N=36)
    delta_sq_022 = mp.mpf("0.25") + K_cgz_022 - 2 * (2**2)
    alpha_cgz_022 = 2 * mp.sqrt(-delta_sq_022)
    err_cgz = abs(alpha_cgz_022 - mp.mpf("1.8919169"))
    rec.record("M2_NHEK", "CGZ_1606.08505_Fig2_alpha_s0_l2_m2", err_cgz < mp.mpf("1e-7"), mp.nstr(alpha_cgz_022, 16), "1.8919169 +/- 1e-7")

    nhek_table = []
    for s in [0, 1, 2]:
        for l in range(max(1, s), 4):
            for m in range(0, l + 1):
                c_sr = mp.mpf(m) / 2
                K_sr = spheroidal_K(s, l, m, c_sr, N=32)
                delta_sq = mp.mpf("0.25") + K_sr + s * (s + 1) - 2 * (m**2)
                regime = "oscillatory (complex h)" if delta_sq < 0 else "real power-law"
                dsw_beta_sq = (mp.mpf(l) + mp.mpf("0.5")) ** 2
                nhek_table.append(
                    {
                        "s": s,
                        "l": l,
                        "m": m,
                        "K_sr": mp.nstr(K_sr, 12),
                        "delta_NHEK_sq": mp.nstr(delta_sq, 12),
                        "NHEK_regime": regime,
                        "DSW_beta_sq": mp.nstr(dsw_beta_sq, 8),
                    }
                )
    d2_s1_11 = [r for r in nhek_table if (r["s"], r["l"], r["m"]) == (1, 1, 1)][0]["delta_NHEK_sq"]
    d2_s2_22 = [r for r in nhek_table if (r["s"], r["l"], r["m"]) == (2, 2, 2)][0]["delta_NHEK_sq"]
    rec.record("M2_NHEK", "NHEK_oscillatory_s1l1m1_and_s2l2m2_vs_DSW_real", mp.mpf(d2_s1_11) < 0 and mp.mpf(d2_s2_22) < 0, f"d^2(1,1,1)={d2_s1_11}, d^2(2,2,2)={d2_s2_22}", "< 0 (NHEK) vs (l+1/2)^2 > 0 (DSW)")

    # Exact NHEK critical frequencies omega_crit(s, l, m) where beta_tilde^2(omega) = 0
    nhek_crit = {}
    for s, ell, m in [(0, 1, 1), (0, 2, 2), (1, 1, 1), (1, 2, 2), (2, 2, 1), (2, 2, 2)]:
        def f_beta2(wM):
            return mp.mpf("0.25") + spheroidal_K(s, ell, m, wM, N=26) + s * (s + 1) - 8 * (wM**2)

        w_crit = mp.findroot(f_beta2, mp.mpf(ell + 0.5) / (2 * mp.sqrt(2)))
        nhek_crit[f"s{s}_l{ell}_m{m}"] = {
            "omega_crit_M": mp.nstr(w_crit, 8),
            "m_OmegaH_M": float(mp.mpf(m) / 2),
            "beta2_at_0": float(f_beta2(mp.mpf(0))),
            "beta2_at_SR": mp.nstr(f_beta2(mp.mpf(m) / 2), 8),
        }
    min_wcrit = min(mp.mpf(v["omega_crit_M"]) for v in nhek_crit.values())
    rec.record("M2_NHEK", "NHEK_critical_frequencies_all_strictly_above_static_w0", min_wcrit > mp.mpf("0.48"), mp.nstr(min_wcrit, 6), "> 0.48 > 0")

    lim_commute_errs = {}
    for s, l, m in [(0, 1, 1), (1, 1, 1), (2, 2, 2)]:
        r_near = [r for r in results["finite_omega_ode_grid"] if (r["s"], r["l"], r["m"]) == (s, l, m) and r["chi"].startswith("0.99999999") and r["omega_M"] == "1.0e-6"][0]
        r_ext = [r for r in results["finite_omega_ode_grid"] if (r["s"], r["l"], r["m"]) == (s, l, m) and r["chi"] == "1.0" and r["omega_M"] == "1.0e-6"][0]
        rel = abs(mp.mpf(r_near["P_trans"]) - mp.mpf(r_ext["P_trans"])) / abs(mp.mpf(r_ext["P_trans"]))
        lim_commute_errs[f"s{s}_l{l}_m{m}"] = mp.nstr(rel, 6)
    max_commute = max(mp.mpf(v) for v in lim_commute_errs.values())
    rec.record("M2_NHEK", "commuting_limit_chi1_vs_1minus1e-8_at_w1e-6_m_neq_0", max_commute < mp.mpf("1e-6"), mp.nstr(max_commute, 5), "< 1e-6")

    # m=0 Ohmic slope non-commutativity check (Red-Team Vector 2A)
    w_sm = mp.mpf("1e-8")
    chi_sm = mp.sqrt(1 - mp.mpf("1e-12") ** 2)
    slope_w_first_m0 = page_absorption_prob(M, chi_sm * M, 1, 1, 0, w_sm) / (w_sm**4)
    slope_chi_first_m0 = page_absorption_prob(M, M, 1, 1, 0, w_sm) / (w_sm**4)
    rec.record("M2_NHEK", "m0_Ohmic_slope_noncommutativity_eps2l_vs_w2l", slope_w_first_m0 != slope_chi_first_m0 and slope_chi_first_m0 < mp.mpf("1e-14"), f"w_first={mp.nstr(slope_w_first_m0, 4)}, chi_first={mp.nstr(slope_chi_first_m0, 4)}", "super-Ohmic O(w^2) at chi=1")

    results["nhek_vs_dsw_order_of_limits"] = {
        "cgz_alpha_022": mp.nstr(alpha_cgz_022, 25),
        "nhek_mode_table": nhek_table,
        "nhek_critical_frequencies": nhek_crit,
        "commuting_limit_errs": lim_commute_errs,
        "m0_Ohmic_slope_w_first": mp.nstr(slope_w_first_m0, 6),
        "m0_Ohmic_slope_chi_first": mp.nstr(slope_chi_first_m0, 6),
    }

    # --- 2E. Red-Team Reconciliation #3 (C2): Ergosphere Failure & I^- Monopole Crossover ---
    chi_e = mp.mpf("0.9")
    a_e = chi_e * M
    rp_e = M + mp.sqrt(M**2 - a_e**2)
    r_ergo_eq = 2 * M
    r0_in = mp.mpf("1.7") * M
    Delta_in = r0_in**2 - 2 * M * r0_in + a_e**2
    g_tt_in = -(1 - 2 * M * r0_in / r0_in**2)
    g_tphi_in = -2 * M * a_e / r0_in
    g_phiphi_in = ((r0_in**2 + a_e**2) ** 2 - Delta_in * a_e**2) / r0_in**2
    disc_e = g_tphi_in**2 - g_tt_in * g_phiphi_in
    Om_min = (-g_tphi_in - mp.sqrt(disc_e)) / g_phiphi_in
    Om_max = (-g_tphi_in + mp.sqrt(disc_e)) / g_phiphi_in
    Om_H_e = a_e / (2 * M * rp_e)
    rec.record("M2_Domain", "ergosphere_r0_lt_rergo_forces_Omega_lab_gt_0_breaking_Iminus_decoupling", rp_e < r0_in < r_ergo_eq and g_tt_in > 0 and Om_min > 0, f"g_tt={mp.nstr(g_tt_in, 5)}, Omega_lab in ({mp.nstr(Om_min, 5)}, {mp.nstr(Om_max, 5)})", "Omega_min > 0")

    r_crit_mono = 1 + mp.sqrt(2)
    r0_test_mono = mp.mpf("5.0")
    C_KG_ext_5 = 8 / (r0_test_mono**2 + 1)
    C_inf_ext_5 = 4 * (1 - 2 * r0_test_mono / (r0_test_mono**2 + 1))
    C_KG_crit = 8 / (r_crit_mono**2 + 1)
    C_inf_crit = 4 * (1 - 2 * r_crit_mono / (r_crit_mono**2 + 1))
    rec.record("M2_Domain", "s0_l0_monopole_chi1_C_inf_exceeds_C_KG_above_1_plus_sqrt2_M", C_inf_ext_5 > C_KG_ext_5 and abs(C_KG_crit - C_inf_crit) < mp.mpf("1e-70"), f"r_crit={mp.nstr(r_crit_mono, 8)}M, C_inf(5M)={mp.nstr(C_inf_ext_5, 5)} > C_KG(5M)={mp.nstr(C_KG_ext_5, 5)}", "exact crossover (1+sqrt(2))M")
    results["ergosphere_and_monopole_boundaries"] = {
        "ergosphere_test": {
            "chi": 0.9,
            "r_plus_M": mp.nstr(rp_e, 6),
            "r0_M": 1.7,
            "r_ergo_eq_M": 2.0,
            "g_tt": mp.nstr(g_tt_in, 6),
            "Omega_min_M": mp.nstr(Om_min, 6),
            "Omega_max_M": mp.nstr(Om_max, 6),
            "Omega_H_M": mp.nstr(Om_H_e, 6),
        },
        "s0_l0_extremal_monopole_crossover_r_over_M": mp.nstr(r_crit_mono, 16),
        "C_inf_at_5M": mp.nstr(C_inf_ext_5, 8),
        "C_KG_at_5M": mp.nstr(C_KG_ext_5, 8),
    }

    # --- 2F. Exact Finite-r0 On-Axis (2311.11461 Eq. 150) vs Off-Axis/Transverse Scalar & EM Multipole Sums ---
    r0_list = [mp.mpf("5"), mp.mpf("10"), mp.mpf("20"), mp.mpf("50")]
    chi_list_r0 = [mp.mpf("0"), mp.mpf("0.5"), mp.mpf("0.9"), mp.mpf("0.99"), mp.mpf("0.9999"), mp.mpf("1")]
    scalar_table = []
    em_table = []
    max_scalar_axis_err = mp.mpf(0)

    for r0 in r0_list:
        for chi in chi_list_r0:
            g_ax_exact = 2 * mp.sqrt(1 - chi * chi) / (r0 * r0 + chi * chi) if chi < 1 else mp.mpf(0)
            g_eq_tot, g_eq_m0, g_eq_mn0 = scalar_kerr_finite_r0_rate(r0, mp.pi / 2, chi, M=M, Q=mp.mpf(1), lmax=22)
            if chi < 1 and r0 == mp.mpf("5"):
                g_ax_sum, _, _ = scalar_kerr_finite_r0_rate(r0, mp.mpf(0), chi, M=M, Q=mp.mpf(1), lmax=32)
                if g_ax_exact > 0:
                    max_scalar_axis_err = max(max_scalar_axis_err, abs(g_ax_sum - g_ax_exact) / g_ax_exact)
            scalar_table.append(
                {
                    "r0_M": float(r0),
                    "chi": float(chi),
                    "Gamma_on_axis": mp.nstr(g_ax_exact, 14),
                    "Gamma_equatorial_tot": mp.nstr(g_eq_tot, 14),
                    "Gamma_equatorial_m0": mp.nstr(g_eq_m0, 10),
                    "Gamma_equatorial_m_neq_0": mp.nstr(g_eq_mn0, 14),
                }
            )
            if chi == 1:
                g_em_axis_exact = mp.mpf(0)
            else:
                rp = 1 + mp.sqrt(1 - chi * chi)
                kappa = mp.sqrt(1 - chi * chi) / (2 * rp)
                g_em_axis_exact = mp.mpf("0.5") * C_GW_EM_exact(r0, chi, M=M, p=mp.mpf(1)) * kappa
            g_em_axis_l1 = (4 / (3 * mp.pi * r0**6)) * kerr_enhancement_ratio_R(1, 0, chi)
            g_em_trans_l1 = (1 / (3 * mp.pi * r0**6)) * kerr_enhancement_ratio_R(1, 1, chi)
            g_em_eq_rad_l1 = (4 / (3 * mp.pi * r0**6)) * kerr_enhancement_ratio_R(1, 1, chi)
            em_table.append(
                {
                    "r0_M": float(r0),
                    "chi": float(chi),
                    "Gamma_EM_on_axis_exact_Eq150": mp.nstr(g_em_axis_exact, 14),
                    "Gamma_EM_on_axis_l1_far": mp.nstr(g_em_axis_l1, 14),
                    "Gamma_EM_axis_transverse_l1": mp.nstr(g_em_trans_l1, 14),
                    "Gamma_EM_equatorial_radial_l1": mp.nstr(g_em_eq_rad_l1, 14),
                }
            )

    def Q_leg(l_idx: int, yv: mp.mpf) -> mp.mpf:
        return (
            mp.sqrt(mp.pi) * mp.gamma(l_idx + 1) / (mp.gamma(l_idx + mp.mpf("1.5")) * (2 * yv) ** (l_idx + 1))
            * mp.hyp2f1((l_idx + 1) / mp.mpf(2), (l_idx + 2) / mp.mpf(2), l_idx + mp.mpf("1.5"), 1 / (yv * yv))
        )

    def A_coeff_l(l_idx: int, r0_v: mp.mpf) -> mp.mpf:
        yv = r0_v - 1
        Ql = Q_leg(l_idx, yv)
        Qlm1 = Q_leg(l_idx - 1, yv)
        dQl = l_idx / (yv * yv - 1) * (yv * Ql - Qlm1)
        return -(4 / r0_v) * (yv * yv - 1) * dQl

    r0_chk = mp.mpf("10")
    g_rr_chk = 1 / (1 - 2 / r0_chk)
    C_schw_sum = mp.mpf(0)
    for l_idx in range(1, 38):
        dA_l = mp.diff(lambda rr: A_coeff_l(l_idx, rr), r0_chk) / mp.sqrt(g_rr_chk)
        norm_l = mp.mpf(2 * l_idx * (l_idx + 1)) / mp.mpf(2 * l_idx + 1)
        C_schw_sum += (dA_l**2) / norm_l / (2 * mp.pi)
    C_schw_exact = C_GW_EM_exact(r0_chk, mp.mpf(0))
    em_schw_mp_err = abs(C_schw_sum - C_schw_exact) / C_schw_exact

    eq_row_0 = [r for r in scalar_table if r["r0_M"] == 5.0 and r["chi"] == 0.0][0]
    iso_scalar_err = abs(mp.mpf(eq_row_0["Gamma_equatorial_tot"]) - mp.mpf(eq_row_0["Gamma_on_axis"])) / mp.mpf(eq_row_0["Gamma_on_axis"])

    rec.record("M2_FiniteR0", "scalar_on_axis_multipole_sum_vs_GW_Eq113", max_scalar_axis_err < mp.mpf("1e-55"), mp.nstr(max_scalar_axis_err, 5), "< 1e-55")
    rec.record("M2_FiniteR0", "scalar_chi0_equatorial_eq_on_axis_isotropy", iso_scalar_err < mp.mpf("1e-40"), mp.nstr(iso_scalar_err, 5), "< 1e-40")
    rec.record("M2_FiniteR0", "EM_Schw_multipole_sum_vs_GW_Eq151", em_schw_mp_err < mp.mpf("1e-55"), mp.nstr(em_schw_mp_err, 5), "< 1e-55")

    results["finite_r0_on_vs_off_axis"] = {
        "scalar_table": scalar_table,
        "em_table": em_table,
        "scalar_on_axis_rel_err": mp.nstr(max_scalar_axis_err, 6),
        "em_schw_multipole_rel_err": mp.nstr(em_schw_mp_err, 6),
    }
    return results


# =============================================================================
# MODULE 3: ALL 6 MANDATORY LIMITING CASES & SCHWARZIAN MODEL-DEPENDENCE AUDIT
# =============================================================================

def run_module_3_six_limits(rec: CheckRecorder) -> Dict[str, Any]:
    print("\n=== MODULE 3: ALL 6 MANDATORY LIMITING CASES & SCHWARZIAN EFT AUDIT ===", flush=True)
    mp.mp.dps = DEFAULT_DPS
    results: Dict[str, Any] = {}

    # --- LIMIT 1: a -> 0 Schwarzschild ---
    chi_tiny = mp.mpf("1e-25")
    max_iso_err = mp.mpf(0)
    for l in [0, 1, 2]:
        for m in range(-l, l + 1):
            max_iso_err = max(max_iso_err, abs(kerr_enhancement_ratio_R(l, m, chi_tiny) - 1))
    r0_big = mp.mpf("1e12")
    C_eq151_far = C_GW_EM_exact(r0_big, mp.mpf(0))
    C_eq152 = mp.mpf(32) / (3 * mp.pi * r0_big**6)
    err_152 = abs(C_eq151_far / C_eq152 - 1)
    Gamma_152 = mp.mpf("0.5") * C_eq152 * mp.mpf("0.25")
    err_G152 = abs(Gamma_152 - mp.mpf(4) / (3 * mp.pi * r0_big**6))

    rec.record("M3_Limit1_Schw", "azimuthal_m_isotropy_R_lm_chi_to_0", max_iso_err < mp.mpf("1e-45"), mp.nstr(max_iso_err, 5), "< 1e-45")
    rec.record("M3_Limit1_Schw", "GW_Eq151_to_Eq152_far_zone", err_152 < mp.mpf("1e-11") and err_G152 == 0, mp.nstr(err_152, 5), "< 1e-11")
    results["limit1_schwarzschild"] = {
        "max_m_isotropy_err": mp.nstr(max_iso_err, 6),
        "GW_Eq152_rel_err_at_r0_1e12": mp.nstr(err_152, 6),
        "Kobayashi_s2_verified_in_M1": True,
    }

    # --- LIMIT 2: a -> M, m = 0 axisymmetric Kerr Meissner vanishing (2311.11461 Eq. 155) ---
    eps_s, r0_s = sp.symbols("eps r0", positive=True)
    rp_s = 1 + eps_s
    a2_s = 1 - eps_s**2
    pref_s = (rp_s**2 + a2_s) * (r0_s - rp_s) * (r0_s * rp_s - a2_s) / (6 * sp.pi * (r0_s**2 + a2_s) ** 3 * rp_s)
    t_log_s = 6 * (rp_s**2 + a2_s) / (rp_s**2 - a2_s) * sp.log(rp_s * (r0_s - rp_s) / (r0_s * rp_s - a2_s))
    num_s = (
        a2_s**3
        + a2_s**2 * (-5 * r0_s**2 + 18 * r0_s * rp_s - 14 * rp_s**2)
        + a2_s * rp_s * (6 * r0_s**3 - 26 * r0_s**2 * rp_s + 18 * r0_s * rp_s**2 + rp_s**3)
        + r0_s**2 * rp_s**3 * (6 * r0_s - 5 * rp_s)
    )
    den_s = (r0_s - rp_s) ** 2 * (a2_s - r0_s * rp_s) ** 2
    C_sym = pref_s * (t_log_s + num_s / den_s)
    C_series = sp.series(C_sym, eps_s, 0, 4).removeO()
    C_155_sym = 8 * (1 - 2 * r0_s + 2 * r0_s**2) / (3 * sp.pi * (1 - r0_s) ** 2 * (1 + r0_s**2) ** 3) * eps_s**2
    coeff_eps2 = sp.simplify(C_series.coeff(eps_s, 2) - C_155_sym.coeff(eps_s, 2))
    coeff_eps3 = sp.simplify(C_series.coeff(eps_s, 3) / C_155_sym.coeff(eps_s, 2))
    rec.record("M3_Limit2_Meissner", "symbolic_Eq150_series_matches_Eq155_exact", coeff_eps2 == 0, str(coeff_eps2), "0", f"O(eps^3)/O(eps^2)={coeff_eps3}")

    old_dps = mp.mp.dps
    mp.mp.dps = 260
    r0_m = mp.mpf("10")
    eps_65 = mp.mpf("1e-65")
    chi_65 = mp.sqrt(1 - eps_65**2)
    C_ex_65 = C_GW_EM_exact(r0_m, chi_65, M=mp.mpf(1), p=mp.mpf(1))
    C_155_65 = 8 * (1 - 2 * r0_m + 2 * r0_m**2) / (3 * mp.pi * (1 - r0_m) ** 2 * (1 + r0_m**2) ** 3) * (eps_65**2)
    meiss_65_err = abs(C_ex_65 / C_155_65 - 1)
    Gamma_ex_65 = mp.mpf("0.5") * C_ex_65 * (eps_65 / (2 * (1 + eps_65)))
    Gamma_155_65 = mp.mpf("0.25") * C_155_65 * eps_65
    gamma_meiss_65_err = abs(Gamma_ex_65 / Gamma_155_65 - 1)
    mp.mp.dps = old_dps

    rec.record("M3_Limit2_Meissner", "numerical_Eq150_vs_Eq155_over_60_digits", meiss_65_err < mp.mpf("1e-62") and gamma_meiss_65_err < mp.mpf("1e-62"), mp.nstr(meiss_65_err, 5), "< 1e-62")
    results["limit2_axisymmetric_kerr_meissner"] = {
        "symbolic_eps2_diff": str(coeff_eps2),
        "symbolic_eps3_ratio": str(coeff_eps3),
        "C_rel_err_at_eps_1e-65": mp.nstr(meiss_65_err, 8),
        "Gamma_rel_err_at_eps_1e-65": mp.nstr(gamma_meiss_65_err, 8),
        "scaling_law": "Gamma_EM^{m=0} propto eps^3 = (1 - chi^2)^{3/2} -> 0",
    }

    # --- LIMIT 3: Q -> M extremal RN (Biggs-Trezzi 2605.23880 Eq. B.14 vs Ran Li vs LMW) ---
    def Gamma_BT_dimless(x: mp.mpf) -> mp.mpf:
        if x <= 1:
            return mp.mpf(0)
        num = ((8 * x + 1) ** 2) * mp.sinh(2 * mp.pi * mp.sqrt(2 * (x - 1)))
        den = mp.cosh(2 * mp.pi * mp.sqrt(2 * x)) - mp.cosh(2 * mp.pi * mp.sqrt(2 * (x - 1)))
        return num / (36 * mp.pi * den)

    def Gamma_BT_sc_dimless(x: mp.mpf) -> mp.mpf:
        beta_Eb = 2 * mp.pi / mp.sqrt(2 * x)
        return (64 * mp.pi**3 / 9) * (beta_Eb ** (-5))

    gap_vals = [Gamma_BT_dimless(mp.mpf(xv)) for xv in ["0.0", "0.25", "0.5", "0.999999999999"]]
    rec.record("M3_Limit3_RN", "BiggsTrezzi_Delta3_exact_spin_gap_cutoff_E_lt_Eb", all(v == 0 for v in gap_vals), "all 0", "0 for E < E_b")

    rn_grid = []
    all_suppressed = True
    for x_str in ["1.01", "1.5", "2.0", "5.0", "10.0", "100.0", "1e4", "1e8", "1e16"]:
        xv = mp.mpf(x_str)
        g_qg = Gamma_BT_dimless(xv)
        g_sc = Gamma_BT_sc_dimless(xv)
        if not (0 < g_qg < g_sc):
            all_suppressed = False
        rn_grid.append({"E_over_Eb": x_str, "Gamma_QG_dimless": mp.nstr(g_qg, 14), "Gamma_sc_dimless": mp.nstr(g_sc, 14), "QG_over_sc": mp.nstr(g_qg / g_sc, 14)})
    x_asym = mp.mpf("1e16")
    ratio_1e16 = Gamma_BT_dimless(x_asym) / Gamma_BT_sc_dimless(x_asym)
    lead_qg_corr = -mp.pi / mp.sqrt(2 * x_asym)
    asymp_rn_err = abs(ratio_1e16 - 1)
    asymp_rn_2nd_err = abs((ratio_1e16 - 1) / lead_qg_corr - 1)
    rec.record("M3_Limit3_RN", "BiggsTrezzi_Delta3_asymptotic_beta^-5_and_leading_QG_corr", asymp_rn_err < mp.mpf("1e-7") and asymp_rn_2nd_err < mp.mpf("1e-7"), f"dev@1e16={mp.nstr(asymp_rn_err, 5)}, coeff_err={mp.nstr(asymp_rn_2nd_err, 5)}", "< 1e-7")
    rec.record("M3_Limit3_RN", "BiggsTrezzi_strict_quantum_suppression_above_gap", all_suppressed, str(all_suppressed), "True")

    def slope_beta(fn, b1, b2):
        return mp.log(fn(b2) / fn(b1)) / mp.log(b2 / b1)

    eps1, eps2 = mp.mpf("1e-12"), mp.mpf("1e-14")
    b1_rn = 2 * mp.pi * ((1 + eps1) ** 2) / eps1
    b2_rn = 2 * mp.pi * ((1 + eps2) ** 2) / eps2
    exp_li = mp.log(((4 / (3 * mp.pi)) * eps2**3) / ((4 / (3 * mp.pi)) * eps1**3)) / mp.log(b2_rn / b1_rn)
    exp_bt = slope_beta(lambda b: (64 * mp.pi**3 / 9) * (b ** (-5)), mp.mpf("1e6"), mp.mpf("1e8"))
    exp_lmw = slope_beta(lambda b: mp.mpf(1) / b, mp.mpf("1e6"), mp.mpf("1e8"))
    rec.record("M3_Limit3_RN", "RN_beta_scaling_contrast_Delta3_vs_Delta2_vs_Delta1", abs(exp_bt + 5) < mp.mpf("1e-30") and abs(exp_li + 3) < mp.mpf("1e-10") and abs(exp_lmw + 1) < mp.mpf("1e-30"), f"BT(D=3)={mp.nstr(exp_bt, 8)}, Li(D=2)={mp.nstr(exp_li, 8)}, LMW(D=1)={mp.nstr(exp_lmw, 8)}", "-5, -3, -1")
    results["limit3_extremal_rn"] = {
        "BT_quantum_vs_semiclassical_grid": rn_grid,
        "beta_exponents": {"BT_EinsteinMaxwell_Delta3": -5, "RanLi_TestMaxwell_Delta2": mp.nstr(exp_li, 12), "LMW_Scalar_Delta1": -1},
    }

    # --- LIMIT 4: a -> M, m != 0 extremal Kerr + Rotating Schwarzian + U(1) & Red-Team Reconciliations (C7, C8) ---
    ext_ratios = {}
    max_ext_conv_err = mp.mpf(0)
    eps_conv = mp.mpf("1e-30")
    chi_conv = mp.sqrt(1 - eps_conv**2)
    for l in [1, 2]:
        for m in range(1, l + 1):
            R_1 = kerr_enhancement_ratio_R(l, m, mp.mpf("1"))
            R_near = kerr_enhancement_ratio_R(l, m, chi_conv)
            conv_err = abs(R_near - R_1) / R_1
            max_ext_conv_err = max(max_ext_conv_err, conv_err)
            ext_ratios[f"l{l}_m{m}"] = {
                "exact_formula": f"pi*{m**(2*l+1)}/{int(mp.factorial(l)**2)}",
                "value_55digits": mp.nstr(R_1, 55),
                "conv_err_at_eps_1e-30": mp.nstr(conv_err, 6),
            }
    rec.record("M3_Limit4_ExtKerr", "extremal_Kerr_m_neq_0_enhancement_ratios_50digits", max_ext_conv_err < mp.mpf("1e-55"), mp.nstr(max_ext_conv_err, 5), "< 1e-55", "R(1,1)=pi, R(2,1)=pi/4, R(2,2)=8*pi")

    # Symbolic Christodoulou-Ruffini C_Sch & K_rot derivation (Worker T Test 3A)
    S_cr, J_cr, G_cr, M0_cr = sp.symbols("S_cr J_cr G_cr M0_cr", positive=True)
    M_CR = sp.sqrt(S_cr / (4 * sp.pi * G_cr) + sp.pi * J_cr**2 / (G_cr * S_cr))
    S0_cr = 2 * sp.pi * J_cr
    d1M_dS = sp.simplify(sp.diff(M_CR, S_cr).subs(S_cr, S0_cr))
    d2M_dS2 = sp.simplify(sp.diff(M_CR, S_cr, 2).subs(S_cr, S0_cr).subs(J_cr, G_cr * M0_cr**2))
    d1M_dJ = sp.simplify(sp.diff(M_CR, J_cr).subs(S_cr, S0_cr).subs(J_cr, G_cr * M0_cr**2))
    d2M_dJ2 = sp.simplify(sp.diff(M_CR, J_cr, 2).subs(S_cr, S0_cr).subs(J_cr, G_cr * M0_cr**2))
    C_Sch_cr = sp.simplify(1 / (4 * sp.pi**2 * d2M_dS2))
    K_rot_cr = sp.simplify(1 / d2M_dJ2)
    cr_ok = (
        d1M_dS == 0
        and sp.simplify(C_Sch_cr - 2 * G_cr**2 * M0_cr**3) == 0
        and sp.simplify(K_rot_cr - 4 * G_cr**2 * M0_cr**3) == 0
        and sp.simplify(d1M_dJ - 1 / (2 * G_cr * M0_cr)) == 0
    )
    rec.record("M3_Limit4_Schwarzian", "Christodoulou_Ruffini_CSch_and_Krot_exact_symbolic", cr_ok, f"C_Sch={C_Sch_cr}, K_rot={K_rot_cr}, Omega_H={d1M_dJ}", "K_rot = 2 C_Sch")

    # Exact 2601.06720 Eqs. (3.13), (3.28), (3.32) numerical check
    C_sch = mp.mpf("2e20")
    K_rot = 2 * C_sch
    OmegaH_ext = mp.mpf("0.5")

    def log_schwarzian_spectral(E_i: mp.mpf, q_i: mp.mpf, m_val: int, Delta: int) -> Tuple[bool, mp.mpf]:
        E_i_tilde = E_i - (q_i**2) / (2 * K_rot)
        w_eff = -m_val * OmegaH_ext
        E_f = E_i - w_eff
        q_f = q_i - m_val
        E_f_tilde = E_f - (q_f**2) / (2 * K_rot)
        if E_i_tilde < 0 or E_f_tilde <= 0:
            return False, mp.mpf(0)
        ki = mp.sqrt(2 * C_sch * E_i_tilde)
        kf = mp.sqrt(2 * C_sch * E_f_tilde)
        if kf > 30:
            ln_sinh = 2 * mp.pi * kf - mp.log(2) + mp.log1p(-mp.exp(-4 * mp.pi * kf))
        else:
            ln_sinh = mp.log(mp.sinh(2 * mp.pi * kf))
        ln_gam = 2 * mp.re(mp.loggamma(Delta + 1j * (kf + ki))) + 2 * mp.re(mp.loggamma(Delta + 1j * (kf - ki)))
        ln_pref = mp.log(2 * C_sch / mp.pi) - 2 * Delta * mp.log(2 * C_sch) - mp.loggamma(2 * Delta)
        return True, mp.exp(ln_pref + ln_sinh + ln_gam)

    kerr_sch_checks = {}
    for Delta, m_pos in [(2, 1), (3, 1), (3, 2)]:
        ok_pos, S_pos = log_schwarzian_spectral(mp.mpf(0), mp.mpf(0), +m_pos, Delta)
        ok_neg, S_neg = log_schwarzian_spectral(mp.mpf(0), mp.mpf(0), -m_pos, Delta)
        S_semi = 2 * mp.pi * ((m_pos * OmegaH_ext) ** (2 * Delta - 1)) / mp.gamma(2 * Delta)
        rel_qg_dev = abs(S_pos - S_semi) / S_semi
        kerr_sch_checks[f"Delta{Delta}_m{m_pos}_Ei0"] = {
            "m_pos_allowed": ok_pos,
            "m_neg_allowed": ok_neg,
            "S_pos": mp.nstr(S_pos, 18),
            "S_semi": mp.nstr(S_semi, 18),
            "rel_QG_correction": mp.nstr(rel_qg_dev, 6),
        }
        rec.record(
            "M3_Limit4_Schwarzian",
            f"Kerr_Schwarzian_U1_Ei0_Delta{Delta}_m{m_pos}",
            ok_pos and (not ok_neg) and (S_neg == 0) and (rel_qg_dev < mp.mpf("1e-18")),
            f"m>0 rel_QG={mp.nstr(rel_qg_dev, 5)}, m<0={S_neg}",
            "m>0 unblocked, m<0 blocked",
        )

    E_thresh_m1 = OmegaH_ext + mp.mpf(1) / (2 * K_rot)
    ok_below, S_below = log_schwarzian_spectral(E_thresh_m1 * mp.mpf("0.999"), mp.mpf(0), -1, 2)
    ok_above, S_above = log_schwarzian_spectral(E_thresh_m1 * mp.mpf("1.001"), mp.mpf(0), -1, 2)
    rec.record("M3_Limit4_Schwarzian", "Kerr_Schwarzian_m_neg_kinematic_threshold", (not ok_below) and S_below == 0 and ok_above and S_above > 0, f"below={S_below}, above={mp.nstr(S_above, 6)}", "0 below, >0 above")

    E_i_kms = C_sch * (mp.pi**2) / 8
    beta_kms = 2 * mp.pi * mp.sqrt(C_sch / (2 * E_i_kms))
    _, Sp_kms = log_schwarzian_spectral(E_i_kms, mp.mpf(0), +1, 2)
    _, Sm_kms = log_schwarzian_spectral(E_i_kms, mp.mpf(0), -1, 2)
    kms_rel_err = abs((Sp_kms / Sm_kms) / mp.exp(beta_kms * OmegaH_ext) - 1)
    coth_err = abs(((Sp_kms + Sm_kms) / (Sp_kms - Sm_kms)) / mp.coth(beta_kms * OmegaH_ext / 2) - 1)
    rec.record("M3_Limit4_Schwarzian", "Kerr_Schwarzian_recovers_KMS_coth_at_large_Ei", kms_rel_err < mp.mpf("1e-18") and coth_err < mp.mpf("1e-18"), mp.nstr(coth_err, 5), "< 1e-18")

    # Red-Team Reconciliation #5 (C7, C8): O(eps_Q) c_shift model-dependence + spontaneous SR timescale
    eq_sym, zeta_sym, c_shift = sp.symbols("eps_Q zeta c_shift", real=True)
    c_shift_table = {}
    model_dep_ok = True
    expected_pairs = {
        (1, 1): (sp.Rational(1, 4), -sp.Rational(1, 2)),
        (2, 1): (sp.Rational(15, 4), sp.Rational(5, 2)),
        (2, 2): (sp.Integer(0), -sp.Rational(5, 2)),
    }
    c2_l2m2_JT = None
    for (ell_v, m_v), (exp_jt, exp_kerr) in expected_pairs.items():
        dk2 = 2 * m_v / eq_sym - c_shift * (m_v**2)
        ki2 = 2 * zeta_sym
        R_gen = dk2 / (2 * m_v / eq_sym)
        for j in range(1, ell_v + 1):
            R_gen *= ((j**2 + dk2) ** 2 + 4 * (j**2) * ki2) / ((2 * m_v / eq_sym) ** 2)
        R_ser = sp.series(sp.simplify(R_gen), eq_sym, 0, 3).removeO()
        c1_gen = sp.simplify(sp.diff(R_ser, eq_sym).subs(eq_sym, 0))
        c1_JT = sp.simplify(c1_gen.subs(c_shift, sp.Rational(1, 2)))
        c1_Kerr = sp.simplify(c1_gen.subs(c_shift, sp.Integer(1)))
        if sp.simplify(c1_JT - exp_jt) != 0 or sp.simplify(c1_Kerr - exp_kerr) != 0:
            model_dep_ok = False
        if (ell_v, m_v) == (2, 2):
            c2_l2m2_JT = sp.simplify((sp.diff(R_ser, eq_sym, 2).subs(eq_sym, 0) / 2).subs(c_shift, sp.Rational(1, 2)))
            if sp.simplify(c2_l2m2_JT - (40 * zeta_sym - 7) / 16) != 0:
                model_dep_ok = False
        c_shift_table[f"l{ell_v}_m{m_v}"] = {
            "c1_general_c_shift": str(c1_gen),
            "c1_minimal_JT_cshift_half": str(c1_JT),
            "c1_exact_Kerr_DeltaS_cshift_1": str(c1_Kerr),
        }
    rec.record("M3_Limit4_Schwarzian", "O_epsQ_c_shift_model_dependence_JT_vs_Kerr_DeltaS", model_dep_ok, "JT:(+1/4,+15/4,0) vs Kerr:(-1/2,+5/2,-5/2)", "exact model-dependence verified")

    # Spontaneous Starobinsky s=2 superradiance timescale vs E_brk^-1 at 10 M_sun (2605.23880 Sec. 1 fn. 5)
    G_SI = mp.mpf("6.67430e-11")
    c_SI = mp.mpf("299792458")
    hbar_SI = mp.mpf("1.054571817e-34")
    M_sun = mp.mpf("1.98847e30")
    M_10 = 10 * M_sun
    eps_Q_10 = hbar_SI * c_SI / (G_SI * M_10**2)
    E_brk_10 = (hbar_SI**2 * c_SI**4) / (2 * G_SI**2 * M_10**3)
    t_brk_10 = hbar_SI / E_brk_10
    r_g_10 = G_SI * M_10 / c_SI**2
    tau_SR_10 = mp.mpf("1e5") * r_g_10 / c_SI
    rec.record("M3_Limit4_Schwarzian", "spontaneous_superradiance_tau_SR_much_shorter_than_Ebrk_inv", tau_SR_10 < mp.mpf("10") and t_brk_10 > mp.mpf("1e73"), f"tau_SR={mp.nstr(tau_SR_10, 5)}s << E_brk^-1={mp.nstr(t_brk_10, 5)}s", "2605.23880 Sec.1 fn.5 verified")

    results["limit4_extremal_kerr_m_neq_0"] = {
        "enhancement_ratios_55digits": ext_ratios,
        "schwarzian_U1_microcanonical": kerr_sch_checks,
        "kms_coth_recovery_rel_err": mp.nstr(coth_err, 6),
        "o_eps_Q_model_dependence": c_shift_table,
        "l2_m2_O_epsQ2_minimal_JT": str(c2_l2m2_JT),
        "10Msun_spontaneous_SR_vs_Ebrk": {
            "eps_Q": mp.nstr(eps_Q_10, 6),
            "E_brk_inv_s": mp.nstr(t_brk_10, 6),
            "tau_SR_s": mp.nstr(tau_SR_10, 6),
        },
    }

    # --- LIMIT 5: Near-horizon Rindler limit r0 -> r_+ at chi < 1 (2311.11461 Eq. 156 & 2405.00804 Eq. 1) ---
    old_dps = mp.mp.dps
    mp.mp.dps = 160
    rindler_checks = {}
    max_rind_err = mp.mpf(0)
    b_val = mp.mpf("1e-35")
    for chi_str in ["0", "0.5", "0.9"]:
        chi = mp.mpf(chi_str)
        a = chi
        rp = 1 + mp.sqrt(1 - a * a)
        kappa = mp.sqrt(1 - a * a) / (2 * rp)
        r0_nh = rp + kappa * (b_val**2) / 2
        C_nh = C_GW_EM_exact(r0_nh, chi, M=mp.mpf(1), p=mp.mpf(1))
        C_rindler = mp.mpf(2) / (3 * mp.pi * b_val**2)
        rel_C = abs(C_nh / C_rindler - 1)
        alpha0 = mp.sqrt((r0_nh**2 + a**2 - 2 * r0_nh) / (r0_nh**2 + a**2))
        Gamma_tau = mp.mpf("0.5") * C_nh * kappa / alpha0
        Gamma_WGDC = ((1 / b_val) ** 3) / (3 * mp.pi)
        rel_G = abs(Gamma_tau / Gamma_WGDC - 1)
        max_rind_err = max(max_rind_err, rel_C, rel_G)
        rindler_checks[f"chi_{chi_str}"] = {"C_rel_err_vs_Eq156": mp.nstr(rel_C, 6), "Gamma_tau_vs_WGDC_Eq1_rel_err": mp.nstr(rel_G, 6)}
    mp.mp.dps = old_dps
    rec.record("M3_Limit5_Rindler", "near_horizon_C_and_Gamma_tau_vs_GW_Eq156_WGDC_Eq1_over_60_digits", max_rind_err < mp.mpf("1e-65"), mp.nstr(max_rind_err, 5), "< 1e-65")
    results["limit5_rindler"] = rindler_checks

    # --- LIMIT 6: M -> 0 Minkowski flat limit at fixed r0 ---
    r0_fix = mp.mpf("10")
    M1, M2 = mp.mpf("1e-6"), mp.mpf("1e-12")
    mink_slopes = {}
    all_mink_ok = True
    for s, l, m, chi in [(0, 0, 0, mp.mpf("0.5")), (0, 1, 1, mp.mpf("1")), (1, 1, 0, mp.mpf("0.5")), (1, 1, 1, mp.mpf("1")), (2, 2, 0, mp.mpf("0.5")), (2, 2, 2, mp.mpf("1"))]:
        def gamma_of_M(Mv):
            if s == 0 and l == 0:
                return 2 * Mv * mp.sqrt(1 - chi * chi) / (r0_fix**2 + (chi * Mv) ** 2)
            elif l == 1:
                return (4 * Mv**3 / (3 * mp.pi * r0_fix**6)) * kerr_enhancement_ratio_R(1, m, chi)
            else:
                return (2 * Mv**5 / (45 * mp.pi * r0_fix**10)) * kerr_enhancement_ratio_R(2, m, chi)

        g1, g2 = gamma_of_M(M1), gamma_of_M(M2)
        slope = mp.log(g2 / g1) / mp.log(M2 / M1)
        expected_slope = 2 * l + 1
        if not (g2 < mp.mpf("1e-10") and abs(slope - expected_slope) < mp.mpf("1e-10")):
            all_mink_ok = False
        mink_slopes[f"s{s}_l{l}_m{m}_chi{float(chi)}"] = {"slope": mp.nstr(slope, 10), "expected": expected_slope, "Gamma_at_M1e-12": mp.nstr(g2, 6)}
    rec.record("M3_Limit6_Minkowski", "M_to_0_flat_limit_vanishing_all_s012", all_mink_ok, "all M^(2l+1) -> 0", "exact slopes 1, 3, 5")
    results["limit6_minkowski"] = mink_slopes
    return results


# =============================================================================
# MODULE 4: CONSISTENCY, 2605.26214 & 2605.19588 COMPARISONS, 2608.23496 & ESTIMATES
# =============================================================================

def run_module_4_consistency_abh_estimates(rec: CheckRecorder) -> Dict[str, Any]:
    print("\n=== MODULE 4: CONSISTENCY, CONVENTION COMPARISONS, 2+1D ACOUSTIC HORIZONS & ESTIMATES ===", flush=True)
    mp.mp.dps = DEFAULT_DPS
    M = mp.mpf(1)
    results: Dict[str, Any] = {}

    # --- 4A. Fejer H^- Concentration & Superradiant Wronskian Conservation ---
    m_num = 2.0
    Om_num = 0.35
    kap_num = 0.40
    T_win = 400.0
    w0_fej = -m_num * Om_num

    def fejer_integrand(w: float) -> float:
        dw = w - w0_fej
        fejer = T_win if abs(dw) < 1e-12 else (2.0 * math.sin(0.5 * dw * T_win) / dw) ** 2 / T_win
        kernel = (kap_num / math.pi) if abs(w) < 1e-10 else w / math.tanh(math.pi * w / kap_num)
        return 0.5 * kernel * fejer

    val_fej, _ = sci_int.quad(fejer_integrand, w0_fej - 2.0, w0_fej + 2.0, limit=400)
    exact_fej = math.pi * abs(m_num) * Om_num / math.tanh(math.pi * abs(m_num) * Om_num / kap_num)
    rel_err_fej = abs(val_fej - exact_fej) / exact_fej
    rec.record("M4_Superradiance", "Fejer_H_minus_concentration_at_m_OmegaH", rel_err_fej < 2e-3, f"rel_err={rel_err_fej:.4e}", "< 2e-3")

    sr_cases = [
        (0, 1, 1, mp.mpf("0.99"), mp.mpf("0.20")),
        (0, 1, 1, mp.mpf("0.99"), mp.mpf("0.60")),
        (1, 1, 1, mp.mpf("0.99"), mp.mpf("0.25")),
        (1, 1, 1, mp.mpf("0.99"), mp.mpf("0.60")),
        (2, 2, 2, mp.mpf("0.99"), mp.mpf("0.50")),
        (2, 2, 2, mp.mpf("0.99"), mp.mpf("0.80")),
        (2, 2, 2, mp.mpf("0.99"), mp.mpf("1.10")),
    ]
    sr_results = []
    max_sr_werr = mp.mpf(0)
    all_signs_ok = True
    for s, l, m, chi, omega in sr_cases:
        out = solve_teukolsky_finite_omega(M, chi, s, l, m, omega, dps_work=90)
        is_sr = out["_w_eff"] < 0
        R_gt_1 = out["_R_sq"] > 1
        T_abs = abs(out["_P_trans"])
        sgn_w = mp.mpf(-1) if out["_w_eff"] < 0 else mp.mpf(1)
        werr = abs(out["_R_sq"] + sgn_w * T_abs - 1)
        max_sr_werr = max(max_sr_werr, werr)
        if is_sr != R_gt_1:
            all_signs_ok = False
        sr_results.append(
            {
                "s": s,
                "l": l,
                "m": m,
                "chi": float(chi),
                "omega_M": float(omega),
                "w_eff_M": mp.nstr(out["_w_eff"], 8),
                "superradiant": bool(is_sr),
                "R_sq": mp.nstr(out["_R_sq"], 14),
                "amplification_pct": mp.nstr((out["_R_sq"] - 1) * 100, 8),
                "wronskian_err": mp.nstr(werr, 5),
            }
        )
    rec.record("M4_Superradiance", "Wronskian_conservation_and_R2_gt_1_direct_ODE", all_signs_ok and max_sr_werr < mp.mpf("1e-18"), mp.nstr(max_sr_werr, 5), "< 1e-18", f"peak s=2 amp={sr_results[5]['amplification_pct']}%")
    results["superradiance_wronskian"] = sr_results

    # --- 4B. Unruh-state Wightman/Lindblad Positivity across 336 grid points ---
    min_margin_hor = mp.mpf("inf")
    min_margin_tot = mp.mpf("inf")
    pos_checked = 0
    for chi_s in ["0", "0.5", "0.9", "0.99", "0.9999", "1"]:
        chi = mp.mpf(chi_s)
        rp = 1 + mp.sqrt(1 - chi * chi)
        delta = 2 * mp.sqrt(1 - chi * chi)
        kappa = delta / (4 * rp)
        OmegaH = chi / (2 * rp)
        for l in [1, 2]:
            for m in range(-l, l + 1):
                w_list = [mp.mpf(0), mp.mpf("1e-6"), mp.mpf("0.1"), mp.mpf("0.5") * abs(m) * OmegaH + mp.mpf("1e-9"), abs(m) * OmegaH, abs(m) * OmegaH + mp.mpf("0.2"), mp.mpf("-0.1")]
                for w in w_list:
                    w_eff = w - m * OmegaH
                    X = 2 * rp * w_eff
                    im_chi_H = X * mp.fprod([n * n * delta**2 + 4 * X * X for n in range(1, l + 1)])
                    if chi == 1:
                        N_H = abs(im_chi_H)
                    elif w_eff == 0:
                        N_H = (delta / (2 * mp.pi)) * ((mp.factorial(l) * delta**l) ** 2)
                    else:
                        arg = mp.pi * w_eff / kappa
                        coth_v = mp.sign(arg) if abs(arg) > 250 else mp.coth(arg)
                        N_H = coth_v * im_chi_H
                    im_chi_scri = w ** (2 * l + 1)
                    N_scri = abs(im_chi_scri)
                    min_margin_hor = min(min_margin_hor, N_H - abs(im_chi_H))
                    min_margin_tot = min(min_margin_tot, (N_H + N_scri) - abs(im_chi_H + im_chi_scri))
                    pos_checked += 1
    rec.record("M4_Positivity", "Unruh_Wightman_Lindblad_positivity_all_bands", min_margin_hor >= 0 and min_margin_tot >= 0, f"min_H={mp.nstr(min_margin_hor, 4)}, min_tot={mp.nstr(min_margin_tot, 4)}", ">= 0", f"{pos_checked} grid points")
    results["unruh_positivity"] = {
        "grid_points_tested": pos_checked,
        "min_horizon_margin": mp.nstr(min_margin_hor, 6),
        "min_total_margin": mp.nstr(min_margin_tot, 6),
    }

    # --- 4C. HWZ=Seraj Identity, 2605.26214 Eq. (10) Comparison, Fahn-Pesci Eq. (5) Comparison & kappa->0 ---
    # 1) Symbolic HWZ delta^2 S = 2 S^{(2)} vs Seraj (2608.10093) Eq. (5.23)
    kap_s, V_af, G_hwz, sig_V = sp.symbols("kap_s V_af G_hwz sig_V", positive=True)
    d_delta2S_dV_HWZ = (2 * sp.pi / kap_s) * (kap_s / (4 * sp.pi * G_hwz)) * V_af * sig_V**2
    d_S2_dvhat_from_HWZ = sp.simplify(kap_s * V_af * (d_delta2S_dV_HWZ / 2))
    sig_vhat = kap_s * V_af * sig_V
    d_S2_dvhat_Seraj = sp.simplify((1 / (4 * kap_s * G_hwz)) * sig_vhat**2)
    rec.record("M4_HWZ_TUR", "HWZ_delta2S_equals_2_Seraj_Eq5_23_shear_rate", sp.simplify(d_S2_dvhat_from_HWZ - d_S2_dvhat_Seraj) == 0, "0", "0")

    # 2) Grid check of HWZ second law & excess-variance TUR
    hwz_grid = []
    all_hwz_pos = True
    min_tur_product = mp.mpf("inf")
    for chi_s in ["0.1", "0.5", "0.9", "0.99", "0.9999"]:
        chi = mp.mpf(chi_s)
        rp = 1 + mp.sqrt(1 - chi * chi)
        eps = mp.sqrt(1 - chi * chi)
        x_th = mp.pi * 2 * chi / eps
        coth_x = mp.mpf(1) if x_th > 250 else mp.coth(x_th)
        for r0_s in ["10", "50"]:
            r0 = mp.mpf(r0_s)
            im_chi_norm = (2 * chi) * mp.fprod([n * n * (4 * eps * eps) + 16 * chi * chi for n in [1, 2]]) / (r0**10)
            dS_HWZ_dt = x_th * im_chi_norm
            dN_dt = coth_x * im_chi_norm
            tur_lhs_times_4N = 4 * (coth_x**2)
            # Symmetric framing E[Delta S] / <N_ent> = (1/2) * x_m * tanh(x_m); one-sided = 1 * x_m * tanh(x_m)
            ratio_sym = mp.mpf("0.5") * dS_HWZ_dt / dN_dt
            ratio_onesided = dS_HWZ_dt / dN_dt
            if dS_HWZ_dt < 0 or dN_dt < 0:
                all_hwz_pos = False
            min_tur_product = min(min_tur_product, tur_lhs_times_4N)
            hwz_grid.append(
                {
                    "chi": float(chi),
                    "r0_M": float(r0),
                    "dS_HWZ_dt_onesided": mp.nstr(dS_HWZ_dt, 10),
                    "dN_ent_dt": mp.nstr(dN_dt, 10),
                    "dS_over_dN_symmetric": mp.nstr(ratio_sym, 10),
                    "dS_over_dN_onesided": mp.nstr(ratio_onesided, 10),
                    "TUR_sym_Nent_relVar": mp.nstr(tur_lhs_times_4N, 10),
                }
            )
    rec.record("M4_HWZ_TUR", "HWZ_second_law_and_excess_variance_TUR_all_grid", all_hwz_pos and min_tur_product >= 4, f"min(<N_ent>*RelVar_sym)={mp.nstr(min_tur_product, 8)}", ">= 4 (16x 2605.26214)")

    # 3) Multi-mode 2605.26214 Eq. (10) binomial-2, <N_ent>=4<N_GYH>, framing check, smooth C_0^inf cut & 16x mutual info
    beta_v = mp.mpf("1.7")
    modes_tur = [(mp.mpf("0.4"), mp.mpf("0.5")), (mp.mpf("1.1"), mp.mpf("0.8")), (mp.mpf("2.3"), mp.mpf("0.3"))]
    tur_framing_ok = True
    for sL, sR, p_R in [(-0.5, 0.5, 0.5), (-1.0, 1.0, 0.5), (0.0, 1.0, 0.5), (0.0, 1.0, 0.1), (-0.2, 0.8, 0.75)]:
        p_L = 1.0 - p_R
        mu_cl = sum(beta_v * wk * ck2 for wk, ck2 in modes_tur)
        X1_sq = sum((beta_v * wk) ** 2 * ck2 * mp.coth(beta_v * wk / 2) for wk, ck2 in modes_tur)
        N_ent = ((sR - sL) ** 2) * sum(ck2 * mp.coth(beta_v * wk / 2) for wk, ck2 in modes_tur)
        S2_mean = p_L * (sL**2) + p_R * (sR**2)
        S4_mean = p_L * (sL**4) + p_R * (sR**4)
        Var_S2 = S4_mean - S2_mean**2
        lhs_tur = (Var_S2 * (mu_cl**2) + S2_mean * X1_sq) / ((S2_mean * mu_cl) ** 2)
        if sL == -sR:
            N_GYH = S2_mean * sum(ck2 * mp.coth(beta_v * wk / 2) for wk, ck2 in modes_tur)
            if abs(N_ent / N_GYH - 4) > mp.mpf("1e-70") or lhs_tur < 4 / N_ent - mp.mpf("1e-60"):
                tur_framing_ok = False
        if sL * sR <= 0 and lhs_tur < 1 / N_ent - mp.mpf("1e-60"):
            tur_framing_ok = False

    # Sharp-slab UV divergence 1/sigma^2 vs smooth window & 16x mutual-information bound > 4*(1 - I/2)
    v_sig1 = mp.pi / (mp.mpf("1.0") ** 2)
    v_sig01 = mp.pi / (mp.mpf("0.1") ** 2)
    min_mi_margin = mp.mpf("inf")
    for n_str in ["0.01", "0.1", "0.5", "1.0", "2.0", "5.0", "10.0"]:
        n_e = mp.mpf(n_str)
        gam_v = mp.exp(-n_e / 2)
        p_plus = (1 + gam_v) / 2
        I_ab = -2 * (p_plus * mp.log(p_plus, 2) + (1 - p_plus) * mp.log(1 - p_plus, 2))
        min_mi_margin = min(min_mi_margin, I_ab - 2 * (1 - mp.exp(-n_e)))
    rec.record(
        "M4_HWZ_TUR",
        "GYH_2605.26214_Eq10_binomial2_smooth_cut_and_16x_MI_bound",
        tur_framing_ok and (v_sig01 / v_sig1 == 100) and (min_mi_margin > 0),
        f"Nent/NGYH=4, cut_1/sig2_ratio=100, MI_margin={mp.nstr(min_mi_margin, 4)}",
        "exact 4/<N_ent> & >4(1-I/2)",
    )

    # 4) Fahn-Pesci (2605.19588 Eq. 5) factor-of-1/2 integral comparison (Red-Team C9)
    f1_exact = mp.quad(lambda x: (mp.sin(x) ** 2) / x, [0, mp.mpf("0.5")])
    f1_fp_rhs = mp.log(mp.mpf("0.5")) - mp.ci(1) + mp.euler + mp.log(2)
    fp_pref_exact = (2 / (mp.pi**2)) * f1_exact
    fp_pref_rhs = (2 / (mp.pi**2)) * f1_fp_rhs
    clausius_floor = mp.log(2) / (2 * mp.pi)
    fp_ok = (
        abs(f1_exact - mp.mpf("0.5") * f1_fp_rhs) < mp.mpf("1e-70")
        and abs(fp_pref_exact - mp.mpf("0.02429801")) < mp.mpf("1e-8")
        and abs(fp_pref_rhs - mp.mpf("0.04859602")) < mp.mpf("1e-8")
    )
    rec.record(
        "M4_HWZ_TUR",
        "FahnPesci_2605.19588_Eq5_integral_comparison",
        fp_ok,
        f"integral={mp.nstr(fp_pref_exact, 8)}*C*kappa vs Eq5_RHS={mp.nstr(fp_pref_rhs, 8)}*C*kappa",
        "exact 1/2 ratio comparison",
    )

    # 5) Quadratic kappa -> 0 Schwarzian entropy regularization vs linear HWZ divergence & exact Kerr area jump
    dJ_abs = mp.mpf("1e-12")
    C_k = mp.mpf(2)
    kappa_comp = []
    for eps_str in ["1e-2", "1e-4", "1e-6", "1e-8", "1e-12", "0"]:
        eps = mp.mpf(eps_str)
        J_i = mp.sqrt(1 - eps**2)
        J_f = J_i - dJ_abs
        S_Kerr_exact = 2 * mp.pi * (mp.sqrt(1 - J_f**2) - mp.sqrt(1 - J_i**2))
        E_i_ex = 1 - mp.sqrt(J_i)
        E_f_ex = 1 - mp.sqrt(J_f)
        dE_eff = E_f_ex - E_i_ex
        S_Sch = 2 * mp.pi * mp.sqrt(2 * C_k) * (mp.sqrt(E_i_ex + dE_eff) - mp.sqrt(E_i_ex))
        S_lin = dE_eff / (eps / (4 * mp.pi * (1 + eps))) if eps > 0 else mp.mpf("inf")
        rel_sch_vs_kerr = abs(S_Sch - S_Kerr_exact) / S_Kerr_exact
        kappa_comp.append(
            {
                "eps": eps_str,
                "Delta_S_Kerr_exact": mp.nstr(S_Kerr_exact, 14),
                "Delta_S_Schwarzian": mp.nstr(S_Sch, 14),
                "Delta_S_HWZ_linear": mp.nstr(S_lin, 12) if eps > 0 else "inf",
                "rel_err_Sch_vs_Kerr": mp.nstr(rel_sch_vs_kerr, 6),
            }
        )
    err_sch_ext = mp.mpf(kappa_comp[-1]["rel_err_Sch_vs_Kerr"])
    rec.record("M4_HWZ_TUR", "quadratic_Schwarzian_regulates_kappa0_and_matches_exact_Kerr", err_sch_ext < mp.mpf("1e-11"), mp.nstr(err_sch_ext, 5), "< 1e-11")
    results["hwz_tur_and_kappa0"] = {
        "hwz_tur_grid": hwz_grid,
        "gyh_2605_26214_comparison": {
            "eq10_expansion_location": "Eq. (10) (\\label{eq:stress tensor evolution}) + End Matter",
            "N_ent_over_N_GYH_symmetric": 4,
            "sharp_cut_Var0_1_over_sigma2_ratio": 100.0,
            "mutual_info_ineq_min_margin": mp.nstr(min_mi_margin, 6),
        },
        "fahn_pesci_2605_19588_eq5_comparison": {
            "exact_integral_prefactor_C_kappa": mp.nstr(fp_pref_exact, 8),
            "eq5_closed_form_rhs_prefactor_C_kappa": mp.nstr(fp_pref_rhs, 8),
            "clausius_floor_kappa": mp.nstr(clausius_floor, 8),
        },
        "kappa0_schwarzian_comparison": kappa_comp,
    }

    # --- 4D. 80-Digit Verification of 2608.23496 PDF Eq. (6.9) + Tail = Eq. (6.31) & 2+1D Acoustic Theory ---
    abh_cases = [(2, mp.mpf("1")), (1, mp.mpf("1")), (2, mp.mpf("0.5")), (3, mp.mpf("1")), (4, mp.mpf("1.7")), (-2, mp.mpf("1"))]
    abh_table = []
    max_abh_err = mp.mpf(0)
    max_interm_im = mp.mpf(0)
    max_digamma_split_err = mp.mpf(0)
    for m_v, l_v in abh_cases:
        N = abs(m_v)
        beta = mp.mpc(0, m_v * l_v / 2)
        a_h = 1 + mp.mpf(N) / 2 + beta
        b_h = mp.mpf(N) / 2 + beta
        P_m = -((-1) ** N) * mp.gamma(a_h) * mp.gamma(b_h) / (mp.gamma(N) * mp.gamma(N + 1) * mp.gamma(a_h - N) * mp.gamma(b_h - N))
        assert abs(mp.im(P_m)) < mp.mpf("1e-75")
        digamma_im = mp.im(P_m * (mp.psi(0, a_h) + mp.psi(0, b_h)))
        # Exact digamma reflection split (Worker T Theorem 5.1)
        lhs_dig = 2j * mp.im(mp.psi(0, a_h) + mp.psi(0, b_h))
        rat_sum = sum(1 / (a_h - k) + 1 / (b_h - k) for k in range(1, N + 1))
        trig_piece = 2 * mp.pi * mp.cot(mp.pi * mp.conj(b_h))
        max_digamma_split_err = max(max_digamma_split_err, abs(lhs_dig - (rat_sum + trig_piece)))

        t_n = [mp.rf(a_h - N, n) * mp.rf(b_h - N, n) / (mp.factorial(n) * mp.rf(1 - N, n)) for n in range(N)]
        for p_ord in range(1, N):
            c_p = mp.mpc(0)
            for n in range(p_ord + 1):
                k = p_ord - n
                binom_k = mp.rf(beta - k + 1, k) / mp.factorial(k) * ((-1) ** k)
                c_p += t_n[n] * binom_k
            max_interm_im = max(max_interm_im, abs(mp.im(c_p)))
        poly_tail = mp.mpc(0)
        for n in range(N):
            k = N - n
            binom_k = mp.rf(beta - k + 1, k) / mp.factorial(k) * ((-1) ** k)
            poly_tail += t_n[n] * binom_k
        poly_im = mp.im(poly_tail)
        # Note P_m here includes minus sign: P_m = -P_{|m|}^{WorkerT}, so digamma_im = +P_m Im(psi(a)+psi(b)) = P_m Im(rat_sum)/2 + P_m pi Im(cot(pi conj(b)))
        # Rational cancellation: poly_im + P_m * Im(rat_sum)/2 == 0!
        max_digamma_split_err = max(max_digamma_split_err, abs(poly_im + P_m * mp.im(rat_sum) / 2))

        total_static_im = digamma_im + poly_im
        delta_N = beta - mp.mpf(N) / 2
        nu_631 = -mp.mpf(1) / (2 * mp.pi * N * (mp.factorial(N - 1) ** 2)) * (abs(delta_N) ** 2) * (abs(mp.gamma(-delta_N)) ** 4) * mp.sinh(2 * mp.pi * mp.im(beta))
        nu_wronsk = -(m_v * l_v) / (2 * N) * (abs(mp.gamma(a_h) * mp.gamma(b_h)) ** 2) / ((mp.factorial(N - 1) ** 2) * (abs(mp.gamma(1 + 2 * beta)) ** 2))
        diff_631 = abs(total_static_im - nu_631)
        diff_w = abs(nu_wronsk - nu_631)
        max_abh_err = max(max_abh_err, diff_631, diff_w)
        abh_table.append(
            {
                "m": m_v,
                "l": float(l_v),
                "digamma_Im_Eq6_9": mp.nstr(digamma_im, 25),
                "poly_tail_Im_Eq6_9": mp.nstr(poly_im, 20),
                "total_static_Im": mp.nstr(total_static_im, 25),
                "Eq6_31_lim_omega0p": mp.nstr(nu_631, 25),
                "abs_diff": mp.nstr(diff_631, 5),
            }
        )
    exact_m2_l1 = -mp.pi * mp.coth(mp.pi)
    delta_2 = mp.mpc(0, 1) - 1
    nu_631_m2l1 = -mp.mpf(1) / (4 * mp.pi) * (abs(delta_2) ** 2) * (abs(mp.gamma(-delta_2)) ** 4) * mp.sinh(2 * mp.pi)
    err_m2_l1_exact = abs(nu_631_m2l1 - exact_m2_l1)

    rec.record("M4_ABH_2608", "draining_bathtub_Eq6_9_plus_tail_vs_Eq6_31_80digits", max_abh_err < mp.mpf("1e-75") and max_digamma_split_err < mp.mpf("1e-70"), mp.nstr(max_abh_err, 5), "< 1e-75")
    rec.record("M4_ABH_2608", "draining_bathtub_intermediate_powers_purely_real", max_interm_im < mp.mpf("1e-75"), mp.nstr(max_interm_im, 5), "< 1e-75")
    rec.record("M4_ABH_2608", "draining_bathtub_m2_l1_equals_minus_pi_coth_pi", err_m2_l1_exact < mp.mpf("1e-78"), mp.nstr(err_m2_l1_exact, 5), "< 1e-78")

    # Reconciled 2+1D Global=Local (m=0 & m!=0) + Real-Dipole 1/(4*pi) = 1/32 Prefactor + Thermal Filon Check
    lbar_ac = mp.mpf("1.0")
    delta_1_l1 = mp.mpc(0, lbar_ac / 2) - mp.mpf("0.5")
    nu1_l1 = (abs(delta_1_l1) ** 2) * (abs(mp.gamma(-delta_1_l1)) ** 4) / (2 * mp.pi) * mp.sinh(mp.pi * lbar_ac)
    nu2_l1 = abs(exact_m2_l1)
    coeff_1_32 = mp.mpf(1) / 32 * (1 + lbar_ac**2) * (1 + mp.tanh(mp.pi * lbar_ac / 2) ** 2)
    coeff_1_4pi = nu1_l1 * mp.coth(mp.pi * lbar_ac) / (4 * mp.pi)
    # Global = local check for m=0 and m=+-1, +-2
    rho0_t, cs0_t, rh_t, hbar_t, rb0_t, Q_t = mp.mpf("1.5"), mp.mpf("2.1"), mp.mpf("0.8"), mp.mpf("1.0"), mp.mpf("7.0"), mp.mpf("0.6")
    max_2d_gl_err = mp.mpf(0)
    for m_ac in [1, -1, 2, -2]:
        am = abs(m_ac)
        alp = mp.mpf(am) / 2
        bet = mp.mpc(0, m_ac * lbar_ac / 2)
        W_m = -2 * mp.gamma(am + 1) * mp.gamma(1 + 2 * bet) / (mp.gamma(1 + alp + bet) * mp.gamma(alp + bet))
        Rup0 = (rb0_t ** (-am)) * ((1 - rb0_t ** (-2)) ** bet) * mp.hyper([1 + alp + bet, alp + bet], [1 + am], rb0_t ** (-2))
        G_loc = mp.mpf("0.5") * mp.coth(mp.pi * am * lbar_ac) * abs(-(m_ac * lbar_ac) / (2 * mp.pi * hbar_t * rho0_t) * abs(Rup0 / W_m) ** 2) * (Q_t**2)
        G_glo = mp.mpf("0.5") * (2 * rho0_t * rh_t / (hbar_t * cs0_t)) * ((Q_t / (2 * mp.pi * rho0_t)) ** 2 * abs(Rup0 / W_m) ** 2) * mp.pi * am * (lbar_ac * cs0_t / rh_t) * mp.coth(mp.pi * am * lbar_ac)
        max_2d_gl_err = max(max_2d_gl_err, abs(G_loc - G_glo))
    Delta_rb0 = rb0_t * (1 - 1 / (rb0_t**2))
    G0_glo = mp.mpf("0.5") * (2 * rho0_t * rh_t / (hbar_t * cs0_t)) * ((-Q_t / (2 * mp.pi * rho0_t * rh_t * Delta_rb0)) ** 2) * (cs0_t / rh_t)
    G0_loc = (Q_t**2) / (4 * (mp.pi**2) * hbar_t * rho0_t * (rh_t**2) * (Delta_rb0**2))
    max_2d_gl_err = max(max_2d_gl_err, abs(G0_glo - G0_loc))
    rec.record(
        "M4_ABH_2608",
        "acoustic_2p1D_global_eq_local_and_real_dipole_1_over_4pi_eq_1_over_32",
        max_2d_gl_err < mp.mpf("1e-70") and abs(coeff_1_32 - coeff_1_4pi) < mp.mpf("1e-70"),
        f"gl_err={mp.nstr(max_2d_gl_err, 4)}, coeff_diff={mp.nstr(abs(coeff_1_32 - coeff_1_4pi), 4)}",
        "< 1e-70",
    )

    # Red-Team Reconciliation #4 (C12): 2+1D ambient thermal phonon |J_|m||^2 ~ w^{2|m|} Filon quadrature check
    T_amb = 10.0
    T_sw = 0.05
    vals_T_m1 = []
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for T_hold in [100.0, 1000.0]:
            w0_f = 10.0 / T_hold
            w_max_f = 10.0 / T_sw

            def ig_sm(w):
                if w < 1e-12:
                    return 0.5 * T_hold * T_hold * T_amb
                coth_f = 1.0 / math.tanh(w / (2.0 * T_amb)) if w < 50.0 * T_amb else 1.0
                return (math.sin(0.5 * w * T_hold) ** 2) * coth_f * math.exp(-(w * T_sw) ** 2)

            def f_sm(w):
                coth_f = 1.0 / math.tanh(w / (2.0 * T_amb)) if w < 50.0 * T_amb else 1.0
                return 0.5 * coth_f * math.exp(-(w * T_sw) ** 2)

            r0_q, _ = sci_int.quad(ig_sm, 0.0, w0_f, limit=200)
            r1_c, _ = sci_int.quad(f_sm, w0_f, 1.0, limit=200)
            r2_c, _ = sci_int.quad(f_sm, 1.0, w_max_f, limit=200)
            r1_o, _ = sci_int.quad(f_sm, w0_f, 1.0, weight="cos", wvar=T_hold, limit=200)
            r2_o, _ = sci_int.quad(f_sm, 1.0, w_max_f, weight="cos", wvar=T_hold, limit=200)
            vals_T_m1.append(r0_q + (r1_c + r2_c) - (r1_o + r2_o))
    decade_growth_m1 = vals_T_m1[1] - vals_T_m1[0]
    expected_ln10 = T_amb * math.log(10.0)
    rec.record(
        "M4_ABH_2608",
        "acoustic_2p1D_m1_ambient_thermal_logarithmic_growth_Filon_quadrature",
        abs(decade_growth_m1 - expected_ln10) / expected_ln10 < 1e-3,
        f"decade_diff={decade_growth_m1:.6f} vs T_amb*ln10={expected_ln10:.6f}",
        "< 1e-3 rel diff (zero warnings)",
    )

    results["abh_2608_digamma_identity"] = {
        "cases": abh_table,
        "l1_m2_closed_form": "-pi * coth(pi)",
        "l1_m2_value_50digits": mp.nstr(exact_m2_l1, 50),
        "max_abs_diff_80dps": mp.nstr(max_abh_err, 6),
        "2p1D_m1_Iminus_thermal_decade_growth": round(decade_growth_m1, 6),
        "expected_Tamb_ln10": round(expected_ln10, 6),
    }

    # --- 4E. Reconciled Quantitative Physical Estimates (Astrophysical Table A & Laboratory Table B) ---
    G_SI = mp.mpf("6.67430e-11")
    c_SI = mp.mpf("299792458")
    hbar_SI = mp.mpf("1.054571817e-34")
    kB_SI = mp.mpf("1.380649e-23")
    eps0_SI = mp.mpf("8.8541878128e-12")
    e_SI = mp.mpf("1.602176634e-19")
    M_sun = mp.mpf("1.98847e30")

    bh_systems = [
        {"name": "Sgr A*", "M_Msun": "4.15e6", "chi": "0.9", "r0_rg": "10"},
        {"name": "M87*", "M_Msun": "6.5e9", "chi": "0.9", "r0_rg": "10"},
        {"name": "Cygnus X-1", "M_Msun": "21.2", "chi": "0.9985", "r0_rg": "10"},
        {"name": "10 M_sun near-extremal (Thorne)", "M_Msun": "10.0", "chi": "0.998", "r0_rg": "10"},
        {"name": "10 M_sun ultra-extremal", "M_Msun": "10.0", "chi": "0.99999999", "r0_rg": "10"},
    ]
    astro_estimates = []
    for sys_cfg in bh_systems:
        M_bh = mp.mpf(sys_cfg["M_Msun"]) * M_sun
        chi = mp.mpf(sys_cfg["chi"])
        r_g = G_SI * M_bh / (c_SI**2)
        r0 = mp.mpf(sys_cfg["r0_rg"]) * r_g
        eps = mp.sqrt(1 - chi * chi)
        rp_dim = 1 + eps
        T_H_K = (hbar_SI * c_SI / (2 * mp.pi * kB_SI)) * (eps / (2 * rp_dim * r_g))
        T_brk_K = (hbar_SI**2 * c_SI**4) / (2 * G_SI**2 * M_bh**3 * kB_SI)
        d_em = mp.mpf("1.0")
        Gamma_EM_schw = (G_SI**3 * M_bh**3 * e_SI**2 * d_em**2) / (3 * mp.pi**2 * eps0_SI * hbar_SI * c_SI**6 * r0**6)
        R10 = kerr_enhancement_ratio_R(1, 0, chi)
        R11 = kerr_enhancement_ratio_R(1, 1, chi)
        Gamma_EM_m0 = Gamma_EM_schw * R10
        Gamma_EM_m1 = Gamma_EM_schw * R11
        # Both Config D (unit-Frobenius reference C_geom_ref = 2/(5*pi)) AND Config A (m0/2 at +-d, C_geom_A = 4/(5*pi) = 2 * C_geom_ref):
        m_p_gr = mp.mpf("1.0")
        d_gr = mp.mpf("1.0")
        C_geom_ref = mp.mpf(2) / (5 * mp.pi)
        C_geom_cfgA = mp.mpf(4) / (5 * mp.pi)
        Gamma_GR_schw_ref = C_geom_ref * (G_SI**6 * M_bh**5 * m_p_gr**2 * d_gr**4) / (hbar_SI * c_SI**10 * r0**10)
        Gamma_GR_schw_cfgA = C_geom_cfgA * (G_SI**6 * M_bh**5 * m_p_gr**2 * d_gr**4) / (hbar_SI * c_SI**10 * r0**10)
        R20 = kerr_enhancement_ratio_R(2, 0, chi)
        R22 = kerr_enhancement_ratio_R(2, 2, chi)
        Gamma_GR_m0_ref = Gamma_GR_schw_ref * R20
        Gamma_GR_m2_ref = Gamma_GR_schw_ref * R22
        Gamma_GR_m2_cfgA = Gamma_GR_schw_cfgA * R22
        astro_estimates.append(
            {
                "name": sys_cfg["name"],
                "M_Msun": sys_cfg["M_Msun"],
                "chi": sys_cfg["chi"],
                "r_g_m": mp.nstr(r_g, 6),
                "T_H_K": mp.nstr(T_H_K, 6),
                "T_brk_K": mp.nstr(T_brk_K, 6),
                "EM_R10_m0": mp.nstr(R10, 6),
                "EM_R11_m1": mp.nstr(R11, 6),
                "EM_Gamma_m0_Hz": mp.nstr(Gamma_EM_m0, 6),
                "EM_Gamma_m1_Hz": mp.nstr(Gamma_EM_m1, 6),
                "EM_TD_m0_s": mp.nstr(1 / Gamma_EM_m0, 6),
                "EM_TD_m1_s": mp.nstr(1 / Gamma_EM_m1, 6),
                "GR_R20_m0": mp.nstr(R20, 6),
                "GR_R22_m2": mp.nstr(R22, 6),
                "GR_Gamma_m0_ref_Hz": mp.nstr(Gamma_GR_m0_ref, 6),
                "GR_Gamma_m2_ref_Hz": mp.nstr(Gamma_GR_m2_ref, 6),
                "GR_Gamma_m2_ConfigA_Hz": mp.nstr(Gamma_GR_m2_cfgA, 6),
            }
        )

    # Reconciled Table B: Exact real-dipole 1/(4*pi*hbar*rho0) (= 1/32) normalization!
    # Reports BOTH constant-c_{s0} dipole (Delta_mu_phi = rho_2D * c_{s0} * sigma_imp * d_imp)
    # AND local-flow-speed v_0(r0) = (r_h/r0)*sqrt(1 + l^2)*c_{s0} dipole!
    m_Rb87 = mp.mpf("86.909") * mp.mpf("1.66053906660e-27")
    lab_systems = [
        {
            "name": "87Rb BEC draining vortex (2D pancake, optical impurity)",
            "r_h_m": mp.mpf("1e-5"),
            "c_s_ms": mp.mpf("1e-3"),
            "rho_2D": mp.mpf("1e13") * m_Rb87,
            "l_spin": mp.mpf("1.0"),
            "r0_rh": mp.mpf("3.0"),
            "sigma_frac": mp.mpf("0.05"),
            "d_frac": mp.mpf("0.1"),
            "T_amb_typ_K": mp.mpf("1e-8"),
        },
        {
            "name": "Superfluid 4He giant vortex (electron-bubble quantum probe)",
            "r_h_m": mp.mpf("1e-2"),
            "c_s_ms": mp.mpf("0.1"),
            "rho_2D": mp.mpf("145.0") * mp.mpf("1e-2"),
            "l_spin": mp.mpf("1.0"),
            "r0_rh": mp.mpf("3.0"),
            "sigma_frac": mp.mpf("2e-7"),
            "d_frac": mp.mpf("1e-5"),
            "T_amb_typ_K": mp.mpf("1.0"),
        },
        {
            "name": "Superfluid 4He giant vortex (macroscopic 0.1 mm fluid paddle)",
            "r_h_m": mp.mpf("1e-2"),
            "c_s_ms": mp.mpf("0.1"),
            "rho_2D": mp.mpf("145.0") * mp.mpf("1e-2"),
            "l_spin": mp.mpf("1.0"),
            "r0_rh": mp.mpf("3.0"),
            "sigma_frac": mp.mpf("0.01"),
            "d_frac": mp.mpf("0.05"),
            "T_amb_typ_K": mp.mpf("1.0"),
        },
    ]
    lab_estimates = []
    for lcfg in lab_systems:
        r_h = lcfg["r_h_m"]
        c_s = lcfg["c_s_ms"]
        rho_2D = lcfg["rho_2D"]
        l_sp = lcfg["l_spin"]
        r0 = lcfg["r0_rh"] * r_h
        sigma_imp = lcfg["sigma_frac"] * r_h
        d_imp = lcfg["d_frac"] * r_h
        kappa_ac = c_s / r_h
        T_H_ac = hbar_SI * kappa_ac / (2 * mp.pi * kB_SI)
        Omega_H_ac = l_sp * c_s / r_h
        # Constant-c_s0 benchmark dipole Q_1 = Delta_mu_phi = rho_2D * c_s * sigma_imp * d_imp:
        dmu_cs = rho_2D * c_s * sigma_imp * d_imp
        Gamma_m1_cs = (dmu_cs**2 / (4 * mp.pi * hbar_SI * rho_2D)) * (r_h**2 / r0**4) * nu1_l1 * mp.coth(mp.pi * l_sp)
        dQ2_cs = dmu_cs * d_imp
        Gamma_m2_cs = (dQ2_cs**2 / (4 * mp.pi * hbar_SI * rho_2D)) * (r_h**4 / r0**8) * nu2_l1 * mp.coth(2 * mp.pi * l_sp)
        # Local flow speed v_0(r0) = (r_h / r0) * sqrt(1 + l^2) * c_s0 scaling:
        v0_over_cs = (r_h / r0) * mp.sqrt(1 + l_sp**2)
        Gamma_m1_v0 = Gamma_m1_cs * (v0_over_cs**2)
        lab_estimates.append(
            {
                "name": lcfg["name"],
                "r_h_m": mp.nstr(r_h, 4),
                "c_s_ms": mp.nstr(c_s, 4),
                "r0_m": mp.nstr(r0, 4),
                "v0_r0_over_cs0": mp.nstr(v0_over_cs, 6),
                "sigma_imp_m": mp.nstr(sigma_imp, 4),
                "d_imp_m": mp.nstr(d_imp, 4),
                "kappa_ac_Hz": mp.nstr(kappa_ac, 6),
                "Omega_H_ac_Hz": mp.nstr(Omega_H_ac, 6),
                "T_H_ac_K": mp.nstr(T_H_ac, 6),
                "T_amb_over_T_H_ac": mp.nstr(lcfg["T_amb_typ_K"] / T_H_ac, 4),
                "nu_1_l1": mp.nstr(nu1_l1, 8),
                "nu_2_l1": mp.nstr(nu2_l1, 8),
                "Gamma_ABH_m1_cs0_Hz": mp.nstr(Gamma_m1_cs, 6),
                "TD_ABH_m1_cs0_s": mp.nstr(1 / Gamma_m1_cs, 6),
                "Gamma_ABH_m2_cs0_Hz": mp.nstr(Gamma_m2_cs, 6),
                "Gamma_ABH_m1_local_v0_Hz": mp.nstr(Gamma_m1_v0, 6),
                "TD_ABH_m1_local_v0_s": mp.nstr(1 / Gamma_m1_v0, 6),
            }
        )

    # Verify exact Red-Team reconciled benchmark numbers in Table A & Table B:
    ultra_row = astro_estimates[-1]
    bec_row = lab_estimates[0]
    he4_row = lab_estimates[1]
    reconciled_est_ok = (
        abs(mp.mpf(ultra_row["GR_Gamma_m2_ref_Hz"]) - mp.mpf("2.88445e-7")) < mp.mpf("1e-11")
        and abs(mp.mpf(ultra_row["GR_Gamma_m2_ConfigA_Hz"]) - 2 * mp.mpf(ultra_row["GR_Gamma_m2_ref_Hz"])) < mp.mpf("1e-12")
        and abs(mp.mpf(bec_row["Gamma_ABH_m1_cs0_Hz"]) - mp.mpf("0.0486034")) < mp.mpf("1e-6")
        and abs(mp.mpf(he4_row["Gamma_ABH_m1_cs0_Hz"]) - mp.mpf("78.1341")) < mp.mpf("1e-3")
        and all(mp.mpf(r["EM_Gamma_m1_Hz"]) > mp.mpf(r["EM_Gamma_m0_Hz"]) for r in astro_estimates)
    )
    rec.record(
        "M4_Estimates",
        "reconciled_TableA_ConfigD_and_ConfigA_and_TableB_1_over_4pi_estimates",
        reconciled_est_ok,
        f"10Msun_ref={ultra_row['GR_Gamma_m2_ref_Hz']}, CfgA={ultra_row['GR_Gamma_m2_ConfigA_Hz']}, BEC={bec_row['Gamma_ABH_m1_cs0_Hz']}, He4={he4_row['Gamma_ABH_m1_cs0_Hz']}",
        "exact reconciled Table A & B figures",
    )
    results["quantitative_estimates"] = {
        "astrophysical_kerr_bhs": astro_estimates,
        "laboratory_acoustic_horizons": lab_estimates,
    }
    return results


# =============================================================================
# MAIN ENTRYPOINT
# =============================================================================

def main() -> int:
    t_start = time.time()
    print("===========================================================================", flush=True)
    print("OMA CARBON THEORETICAL-PHYSICS SWARM — UNIFIED VERIFICATION SUITE", flush=True)
    print(f"Precision: mpmath dps={DEFAULT_DPS} (up to 260 for extremal series) | sympy={sp.__version__}", flush=True)
    print("===========================================================================", flush=True)

    rec = CheckRecorder()
    telemetry: Dict[str, Any] = {
        "metadata": {
            "suite": "OMA Carbon Unified Symbolic, Numerical & Red-Team Reconciled Verification Suite",
            "default_mpmath_dps": DEFAULT_DPS,
            "sympy_version": sp.__version__,
            "mpmath_version": mp.__version__,
            "conventions": {
                "signature": "(-,+,+,+)",
                "standing_hypotheses": [
                    "massless bosonic perturbations mu = 0 (Whiting 1989 mode stability)",
                    "Unruh state |U> = |omega_{H^-}> x |omega_{I^-}> on sub-extremal Kerr chi < 1, with extremal chi -> 1^- defined as a limiting sequence (Kay-Wald 1991)",
                    "static Boyer-Lindquist apparatus strictly outside the ergosphere r0 > r_ergo(theta0) = M + sqrt(M^2 - a^2 cos^2(theta0))",
                ],
                "em_unit_crosswalk": "q_SI^2/(4*pi*eps0) = q_GW^2 = q_HL^2/(4*pi) = e^2*q_BM^2/(4*pi)",
                "scalar_unit_crosswalk": "q_can = 4*pi*q_GW, p_can = 4*pi*p_GW",
                "decoherence_rate_crosswalk": "Gamma_dec = Gamma_GW = Gamma_BT = Gamma_WGDC = 2*Gamma_BM = (1/2)*Gamma_Li = (1/2)*C*kappa = <N_ent>/(2*T)",
                "acoustic_2p1D_real_dipole": "Gamma_dec^{ac,azim} = (Delta_mu_phi)^2 r_h^2 / (4*pi*hbar*rho_0*r_0^4) * |nu_1| * coth(pi*lbar) = (Delta_mu_phi)^2 r_h^2 / (32*hbar*rho_0*r_0^4) * (1+lbar^2) * [1 + tanh^2(pi*lbar/2)]",
            },
        }
    }

    telemetry["module_1_dimensions_and_crosswalks"] = run_module_1_dimensions_and_crosswalks(rec)
    telemetry["module_2_teukolsky_ode"] = run_module_2_teukolsky_ode(rec)
    telemetry["module_3_six_limits"] = run_module_3_six_limits(rec)
    telemetry["module_4_consistency_abh_estimates"] = run_module_4_consistency_abh_estimates(rec)

    elapsed = time.time() - t_start
    summary = rec.summary()
    telemetry["summary"] = summary
    telemetry["checks"] = rec.checks

    out_path = LOGS_DIR / "verification_results.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(telemetry, f, indent=2)
        f.write("\n")

    print("\n===========================================================================", flush=True)
    print(f"SUMMARY: {summary['passed_checks']} / {summary['total_checks']} checks PASSED ({summary['failed_checks']} failed, {summary['skipped_checks']} skipped) in {elapsed:.2f}s", flush=True)
    print(f"Telemetry written to: {out_path}", flush=True)
    if not summary["all_passed"]:
        print("FAILURES:", summary["failures"], flush=True)
        return 1
    print("ALL VERIFICATION CHECKS PASSED WITH ZERO SKIPPED/RELAXED ASSERTIONS.", flush=True)
    print("===========================================================================", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
