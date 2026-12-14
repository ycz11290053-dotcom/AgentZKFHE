#!/usr/bin/env python3
"""
AgentZKFHE 1.1 — Dialogue 2 (B2) Script 1:
Theoretical BGV Noise Screening + Core-SVP / HE-Standard Security Estimation.

Maps to BioZKFHE:
  - Main Paper Table III (theoretical worst-case / heuristic noise screening columns)
  - Supplementary Material Table III / E3 (Core-SVP security-performance tradeoff)

Outputs (saved under ../results/ relative to this script, or --out-dir):
  - b2_bio_calibration.csv
  - b2_security_tradeoff.csv
  - b2_theory_noise_screen.csv
  - b2_theory_summary.json
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Tuple


# ---------------------------------------------------------------------------
# 1. Exact NTT Prime Helper (verifies p == 1 (mod 2*d) and primality)
# ---------------------------------------------------------------------------

def is_prime(n: int) -> bool:
    if n < 2:
        return False
    small_primes = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37)
    for sp in small_primes:
        if n == sp:
            return True
        if n % sp == 0:
            return False
    # Deterministic Miller-Rabin for 64-bit integers
    d = n - 1
    s = 0
    while (d & 1) == 0:
        d >>= 1
        s += 1
    for a in (2, 325, 9375, 28178, 450775, 9780504, 1795265022):
        if a % n == 0:
            continue
        x = pow(a, d, n)
        if x == 1 or x == n - 1:
            continue
        for _ in range(s - 1):
            x = (x * x) % n
            if x == n - 1:
                break
        else:
            return False
    return True


def next_ntt_prime(min_value: int, ring_dim: int) -> int:
    """Return smallest prime p >= min_value satisfying p == 1 (mod 2*ring_dim)."""
    step = 2 * ring_dim
    k = max(1, (min_value - 1 + step - 1) // step)
    while True:
        cand = k * step + 1
        if cand >= min_value and is_prime(cand):
            return cand
        k += 1


# ---------------------------------------------------------------------------
# 2. Core-SVP & HE-Standard (BKZ / BDGL16) Security Estimator
# ---------------------------------------------------------------------------

def root_hermite_factor(beta: float) -> float:
    """Chen (2013) asymptotic root Hermite factor delta_0(beta)."""
    return (((math.pi * beta) ** (1.0 / beta)) * beta / (2.0 * math.pi * math.e)) ** (
        1.0 / (2.0 * (beta - 1.0))
    )


def estimate_primal_usvp(
    n: int,
    log2_q: float,
    sigma_e: float,
    sigma_s: float,
    beta_min: int = 50,
    beta_max: int = 2500,
) -> Dict[str, float]:
    """
    Primal uSVP attack (ADPS16 / Albrecht et al. lattice-estimator model).
    Uses Kannan embedding of dimension d_lat = n + m + 1 with balancing factor
    zeta = sigma_e / sigma_s and tau = sigma_e.
    """
    zeta = max(1.0, sigma_e / sigma_s)
    log2_zeta = math.log2(zeta)
    log2_sigma = math.log2(sigma_e)

    # Numerator of optimal d_lat^*: (n + 1)*log2(q) - n*log2(zeta) - log2(sigma_e)
    num = (n + 1) * log2_q - n * log2_zeta - log2_sigma

    for beta in range(beta_min, beta_max + 1):
        log2_delta = math.log2(root_hermite_factor(float(beta)))
        d_opt = math.sqrt(max(1.0, num / log2_delta))
        # Check integer neighborhood around optimal lattice dimension
        d_cands = {max(n + 2, int(math.floor(d_opt))), max(n + 2, int(math.ceil(d_opt)))}
        lhs = log2_sigma + 0.5 * math.log2(float(beta))
        best_rhs = -1e18
        best_d = n + 2
        for d_lat in d_cands:
            m = d_lat - n - 1
            rhs = (
                (2.0 * beta - d_lat - 1.0) * log2_delta
                + (m / d_lat) * log2_q
                + (n / d_lat) * log2_zeta
                + (1.0 / d_lat) * log2_sigma
            )
            if rhs > best_rhs:
                best_rhs = rhs
                best_d = d_lat
        if lhs <= best_rhs:
            rough_core_svp = 0.292 * beta
            pq_core_svp = 0.265 * beta
            # HE-Standard full classical BKZ cost (BDGL16: 0.292*beta + 16.4 + log2(8*d_lat))
            he_std_bkz = 0.292 * beta + 16.4 + math.log2(8.0 * best_d)
            return {
                "beta": float(beta),
                "d_lat": float(best_d),
                "m": float(best_d - n - 1),
                "rough_core_svp_bits": rough_core_svp,
                "pq_core_svp_bits": pq_core_svp,
                "he_std_bkz_bits": he_std_bkz,
            }

    raise RuntimeError(f"uSVP beta exceeded {beta_max} for n={n}, log2_q={log2_q}")


def estimate_dual_attack(
    n: int,
    log2_q: float,
    sigma_e: float,
    sigma_s: float,
    beta_min: int = 50,
    beta_max: int = 2500,
) -> Dict[str, float]:
    """
    Standard Dual distinguishing attack (Albrecht et al. Core-SVP model).
    Minimizes 0.292 * beta + log2(1 / eps^2) over blocksize beta.
    """
    zeta = max(1.0, sigma_e / sigma_s)
    log2_q_eff = log2_q - math.log2(zeta)
    log2_sigma = math.log2(sigma_e)

    best_rough = 1e18
    best_res: Dict[str, float] = {}
    for beta in range(beta_min, beta_max + 1):
        log2_delta = math.log2(root_hermite_factor(float(beta)))
        d_opt = max(n + 1, int(round(math.sqrt(n * log2_q_eff / log2_delta))))
        log2_ell = (d_opt - 1.0) * log2_delta + (n / d_opt) * log2_q_eff
        log2_tau_d = log2_ell + log2_sigma - log2_q
        if log2_tau_d > 8.0:
            continue
        tau_d = 2.0 ** log2_tau_d
        # Advantage eps = exp(-2 * pi^2 * tau_d^2), repetitions R ~ 1 / eps^2
        log2_reps = (4.0 * (math.pi ** 2) * (tau_d ** 2)) / math.log(2.0)
        rough_cost = 0.292 * beta + log2_reps
        if rough_cost < best_rough:
            best_rough = rough_cost
            best_res = {
                "beta": float(beta),
                "d_lat": float(d_opt),
                "m": float(d_opt - n),
                "rough_core_svp_bits": rough_cost,
                "pq_core_svp_bits": 0.265 * beta + log2_reps,
                "he_std_bkz_bits": rough_cost + 16.4 + math.log2(8.0 * d_opt),
            }
    return best_res


def estimate_lwe_security(
    n: int,
    log2_q: float,
    sigma_e: float = 3.2,
    secret_dist: str = "ternary",
) -> Dict[str, float | str]:
    """
    Evaluate both Primal uSVP and Dual attacks and take the minimum (most dangerous) attack.
    secret_dist:
      - 'ternary': SEAL BGV uniform {-1, 0, 1}, sigma_s = sqrt(2/3)
      - 'cbd2': BioZKFHE E3 proxy CenteredBinomial(2), sigma_s = 1.0
    """
    if secret_dist == "ternary":
        sigma_s = math.sqrt(2.0 / 3.0)
    elif secret_dist == "cbd2":
        sigma_s = 1.0
    else:
        raise ValueError(f"Unknown secret_dist: {secret_dist}")

    usvp = estimate_primal_usvp(n, log2_q, sigma_e, sigma_s)
    dual = estimate_dual_attack(n, log2_q, sigma_e, sigma_s)

    if usvp["rough_core_svp_bits"] <= dual["rough_core_svp_bits"]:
        dom = "uSVP"
        chosen = usvp
    else:
        dom = "Dual"
        chosen = dual

    return {
        "dominant_attack": dom,
        "beta": int(chosen["beta"]),
        "d_lat": int(chosen["d_lat"]),
        "rough_core_svp_bits": round(chosen["rough_core_svp_bits"], 2),
        "pq_core_svp_bits": round(chosen["pq_core_svp_bits"], 2),
        "he_std_bkz_bits": round(chosen["he_std_bkz_bits"], 2),
        "usvp_rough_bits": round(usvp["rough_core_svp_bits"], 2),
        "dual_rough_bits": round(dual["rough_core_svp_bits"], 2),
    }


# ---------------------------------------------------------------------------
# 3. Calibration Against BioZKFHE E3_security_bits.csv
# ---------------------------------------------------------------------------

BIO_E3_REFERENCE = [
    {"model": "FaceNet", "n": 1, "d": 8192, "p_bits": 20, "q_key_bits": 110, "bio_e3_bits": 243.66},
    {"model": "FaceNet", "n": 2, "d": 8192, "p_bits": 31, "q_key_bits": 150, "bio_e3_bits": 161.18},
    {"model": "FaceNet", "n": 3, "d": 8192, "p_bits": 46, "q_key_bits": 170, "bio_e3_bits": 135.49},
    {"model": "MobileFaceNet", "n": 1, "d": 8192, "p_bits": 21, "q_key_bits": 120, "bio_e3_bits": 217.54},
    {"model": "MobileFaceNet", "n": 2, "d": 8192, "p_bits": 40, "q_key_bits": 160, "bio_e3_bits": 147.46},
]


def run_bio_calibration() -> List[Dict[str, object]]:
    rows = []
    for ref in BIO_E3_REFERENCE:
        est = estimate_lwe_security(
            n=ref["d"],
            log2_q=float(ref["q_key_bits"]),
            sigma_e=3.2,
            secret_dist="cbd2",
        )
        diff = round(float(est["rough_core_svp_bits"]) - ref["bio_e3_bits"], 2)
        rows.append(
            {
                "model": ref["model"],
                "n_bind": ref["n"],
                "d": ref["d"],
                "q_key_bits": ref["q_key_bits"],
                "bio_lattice_estimator_bits": ref["bio_e3_bits"],
                "our_rough_core_svp_bits": est["rough_core_svp_bits"],
                "abs_diff_bits": round(abs(diff), 2),
                "signed_diff_bits": diff,
                "dominant_attack": est["dominant_attack"],
                "beta": est["beta"],
            }
        )
    return rows


# ---------------------------------------------------------------------------
# 4. AgentZKFHE 1.1 Theoretical BGV Noise Screening Model
# ---------------------------------------------------------------------------

def committee_lagrange_stats(t: int, n_com: int, delta_lcm: int) -> Dict[str, float]:
    """
    Compute worst-case subset S of size t from {1..n_com} for Route 1:
    Lambda_k(S) = delta_lcm * prod_{j in S, j != k} (-j / (k - j)).
    """
    from itertools import combinations

    worst_l1 = 0
    worst_l2 = 0.0
    worst_max = 0
    worst_subset: Tuple[int, ...] = ()
    worst_lambdas: List[int] = []

    for sub in combinations(range(1, n_com + 1), t):
        lams: List[int] = []
        for k in sub:
            num = delta_lcm
            den = 1
            for j in sub:
                if j == k:
                    continue
                num *= -j
                den *= k - j
            assert num % den == 0, f"delta_lcm={delta_lcm} does not clear denominator for {sub}"
            lams.append(num // den)
        l1 = sum(abs(x) for x in lams)
        l2 = math.sqrt(sum(x * x for x in lams))
        mx = max(abs(x) for x in lams)
        if l1 > worst_l1:
            worst_l1 = l1
            worst_l2 = l2
            worst_max = mx
            worst_subset = sub
            worst_lambdas = lams

    return {
        "t": t,
        "n_com": n_com,
        "delta_lcm": delta_lcm,
        "worst_subset": str(list(worst_subset)),
        "worst_lambdas": str(worst_lambdas),
        "max_abs_lambda": worst_max,
        "l1_norm": worst_l1,
        "l2_norm": round(worst_l2, 4),
        "log2_delta_lcm": round(math.log2(delta_lcm), 3),
        "log2_l1": round(math.log2(worst_l1), 3),
        "log2_l2": round(math.log2(worst_l2), 3),
    }


@dataclass
class NoiseScreenRow:
    profile: str
    d: int
    C_units: int
    p: int
    p_bits: float
    q_key_bits: int
    q_data_bits: int
    track: str
    route: str
    U_max: int
    H_k: int
    w_k: int
    smudge_sec_bits: int
    b_fresh_bits: float
    b_W_heur_bits: float
    b_W_worst_bits: float
    b_X_heur_bits: float
    b_X_worst_bits: float
    b_S_heur_bits: float
    b_S_worst_bits: float
    b_inner_heur_bits: float
    b_inner_worst_bits: float
    b_total_heur_bits: float
    b_total_worst_bits: float
    margin_heur_bits: float
    margin_worst_bits: float
    screen_heur_pass: str
    screen_worst_pass: str


def screen_noise_row(
    profile: str,
    d: int,
    p: int,
    q_key_bits: int,
    q_data_bits: int,
    track: str,
    route: str,
    L: int = 128,
    U_max: int = 192,
    H_k: int = 8,
    w_k: int = 8,
    sigma: float = 3.2,
    smudge_sec_bits: int = 40,
    t_com: int = 3,
    n_com: int = 5,
    delta_lcm: int = 24,
) -> NoiseScreenRow:
    """
    Canonical-embedding BGV noise screening aligned with BioZKFHE Eq.(14):
      B_fresh = 6 * p * sqrt(d) * sigma  (canonical norm of fresh v = m + p*e)
      Delta_exp = 1 in canonical embedding norm.
      Plaintext mask M in R_p (centered coeffs in [-p/2, p/2]):
        ||M||_can,heur  = (p / sqrt(12)) * sqrt(d)
        ||M||_can,worst = (p / 2) * sqrt(d)
    """
    C_units = d // L
    p_bits = math.log2(p)
    sqrt_d = math.sqrt(d)

    # 1. Fresh ciphertext canonical noise bound
    b_fresh = 6.0 * p * sqrt_d * sigma

    # 2. Weight ciphertext after initial C_units assembly + U_max incremental DeltaW
    n_w_adds = C_units + U_max
    b_W_heur = math.sqrt(n_w_adds) * b_fresh
    b_W_worst = n_w_adds * b_fresh

    # 3. Feature ciphertext (Regular track vs Hotspot backup mask track)
    m_mask_heur = (p / math.sqrt(12.0)) * sqrt_d
    m_mask_worst = (p / 2.0) * sqrt_d

    if track == "Regular":
        b_X_heur = math.sqrt(C_units) * b_fresh
        b_X_worst = C_units * b_fresh
    elif track == "Hotspot":
        b_X_heur = math.sqrt((m_mask_heur * b_fresh) ** 2 + C_units * (b_fresh ** 2))
        b_X_worst = m_mask_worst * b_fresh + C_units * b_fresh
    else:
        raise ValueError(f"Unknown track: {track}")

    # 4. Depth-1 multiplication + H_k-layer vertical accumulation -> ct_S
    b_P_heur = b_W_heur * b_X_heur
    b_P_worst = b_W_worst * b_X_worst
    b_S_heur = math.sqrt(H_k) * b_P_heur
    b_S_worst = H_k * b_P_worst

    # 5. Scheme 2: Keyless Galois folding (w_k isometric shifts) + Isolation Mask M_i
    b_fold_heur = math.sqrt(w_k) * b_S_heur
    b_fold_worst = w_k * b_S_worst
    b_inner_heur = m_mask_heur * b_fold_heur
    b_inner_worst = m_mask_worst * b_fold_worst

    # 6. Post-mask 40-bit statistical smudging + Threshold combination
    # Decryption condition: ||v*||_inf < q_data / 2  <=>  log2(2 * ||v*||) < q_data
    smudge_mult = 2.0 ** smudge_sec_bits

    if route == "Route2_Premul":
        # Quorum locked on-chain: inner term unscaled, t_com independent smudging terms added
        # Total = B_inner + (smudge_sum), dominated by smudge_sum with factor sqrt(t) / t
        b_sm_heur = math.sqrt(t_com) * smudge_mult * b_inner_heur
        b_sm_worst = t_com * smudge_mult * b_inner_worst
        b_total_heur = b_inner_heur + b_sm_heur
        b_total_worst = b_inner_worst + b_sm_worst
    elif route == "Route1_Delta24":
        # Route 1: inner term scaled by Delta_lcm=24; each share smudged above Delta_lcm*B_inner
        # then combined with worst-case integer Lagrange vector Lambda = (240, -360, 144)
        lstats = committee_lagrange_stats(t_com, n_com, delta_lcm)
        inner_scaled_heur = delta_lcm * b_inner_heur
        inner_scaled_worst = delta_lcm * b_inner_worst
        b_sm_heur = lstats["l2_norm"] * smudge_mult * inner_scaled_heur
        b_sm_worst = lstats["l1_norm"] * smudge_mult * inner_scaled_worst
        b_total_heur = inner_scaled_heur + b_sm_heur
        b_total_worst = inner_scaled_worst + b_sm_worst
    else:
        raise ValueError(f"Unknown route: {route}")

    # Include +1 bit for centered interval (-q_data/2, q_data/2) -> log2(2 * B_total)
    req_heur = math.log2(2.0 * b_total_heur)
    req_worst = math.log2(2.0 * b_total_worst)

    margin_heur = q_data_bits - req_heur
    margin_worst = q_data_bits - req_worst

    return NoiseScreenRow(
        profile=profile,
        d=d,
        C_units=C_units,
        p=p,
        p_bits=round(p_bits, 2),
        q_key_bits=q_key_bits,
        q_data_bits=q_data_bits,
        track=track,
        route=route,
        U_max=U_max,
        H_k=H_k,
        w_k=w_k,
        smudge_sec_bits=smudge_sec_bits,
        b_fresh_bits=round(math.log2(b_fresh), 2),
        b_W_heur_bits=round(math.log2(b_W_heur), 2),
        b_W_worst_bits=round(math.log2(b_W_worst), 2),
        b_X_heur_bits=round(math.log2(b_X_heur), 2),
        b_X_worst_bits=round(math.log2(b_X_worst), 2),
        b_S_heur_bits=round(math.log2(b_S_heur), 2),
        b_S_worst_bits=round(math.log2(b_S_worst), 2),
        b_inner_heur_bits=round(math.log2(b_inner_heur), 2),
        b_inner_worst_bits=round(math.log2(b_inner_worst), 2),
        b_total_heur_bits=round(req_heur, 2),
        b_total_worst_bits=round(req_worst, 2),
        margin_heur_bits=round(margin_heur, 2),
        margin_worst_bits=round(margin_worst, 2),
        screen_heur_pass="PASS" if margin_heur > 0 else "FAIL",
        screen_worst_pass="PASS" if margin_worst > 0 else "FAIL",
    )


# ---------------------------------------------------------------------------
# 5. Main Driver
# ---------------------------------------------------------------------------

def write_csv(path: Path, rows: List[Dict[str, object]]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="AgentZKFHE B2 theoretical noise & security screening")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "results",
        help="Output directory for CSV/JSON results",
    )
    args = parser.parse_args()
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    # Verify NTT primes for Config A, Config B, and No-Local-Softmax Baseline
    p_config_a = 114689  # 17-bit NTT prime for d=8192 (114689 = 7 * 16384 + 1)
    p_config_b = 163841  # 17.3-bit NTT prime for d=16384 (163841 = 5 * 32768 + 1)
    assert is_prime(p_config_a) and (p_config_a - 1) % (2 * 8192) == 0
    assert is_prime(p_config_b) and (p_config_b - 1) % (2 * 16384) == 0

    # Baseline without local Softmax normalization:
    # With D_max=64, max weight=256, max |v|=128 -> |y_rem| <= 64*256*128 = 2,097,152 -> p > 4,194,304
    p_no_norm_d64 = next_ntt_prime(2 * 64 * 256 * 128 + 1, 8192)
    # Also compute for D_max=128 (24-bit regime) for reference
    p_no_norm_d128 = next_ntt_prime(2 * 128 * 256 * 128 + 1, 8192)

    # ------------------------------------------------------------------
    # Part A: Calibration against BioZKFHE E3_security_bits.csv
    # ------------------------------------------------------------------
    cal_rows = run_bio_calibration()
    write_csv(out_dir / "b2_bio_calibration.csv", cal_rows)
    max_cal_err = max(r["abs_diff_bits"] for r in cal_rows)

    print("=" * 92)
    print("PART A: Core-SVP Estimator Calibration vs. BioZKFHE E3_security_bits.csv (malb/lattice-estimator)")
    print("=" * 92)
    print(f"{'Model':<14} {'n':>2} {'d':>5} {'q_key':>6} {'Bio_E3':>9} {'Ours':>9} {'Diff':>8} {'Attack':>7} {'beta':>6}")
    for r in cal_rows:
        print(
            f"{r['model']:<14} {r['n_bind']:>2} {r['d']:>5} {r['q_key_bits']:>6} "
            f"{r['bio_lattice_estimator_bits']:>9.2f} {r['our_rough_core_svp_bits']:>9.2f} "
            f"{r['signed_diff_bits']:>+8.2f} {r['dominant_attack']:>7} {r['beta']:>6}"
        )
    print(f"--> Max absolute discrepancy vs. BioZKFHE lattice-estimator: {max_cal_err:.2f} bits\n")

    # ------------------------------------------------------------------
    # Part B: AgentZKFHE Security Tradeoff Table (Supp Table III / E3)
    # ------------------------------------------------------------------
    sec_profiles = [
        {
            "profile": "Config_A_Main",
            "role": "Mainline (SEAL tc128)",
            "d": 8192,
            "C_units": 64,
            "p": p_config_a,
            "p_bits": round(math.log2(p_config_a), 2),
            "rns_limbs": "43+43+43+43+44",
            "q_key_bits": 216,
            "q_data_bits": 172,
            "seal_tc128_max_q": 218,
        },
        {
            "profile": "Config_A_StrictCoreSVP",
            "role": "Ref (d=8192 rough>=128b)",
            "d": 8192,
            "C_units": 64,
            "p": p_config_a,
            "p_bits": round(math.log2(p_config_a), 2),
            "rns_limbs": "44+44+44+44",
            "q_key_bits": 176,
            "q_data_bits": 132,
            "seal_tc128_max_q": 218,
        },
        {
            "profile": "Config_B_HeavyFallback",
            "role": "Hotspot & Strict Fallback",
            "d": 16384,
            "C_units": 128,
            "p": p_config_b,
            "p_bits": round(math.log2(p_config_b), 2),
            "rns_limbs": "42+42+42+42+42+45",
            "q_key_bits": 255,
            "q_data_bits": 210,
            "seal_tc128_max_q": 438,
        },
        {
            "profile": "Baseline_NoLocalNorm_D64",
            "role": "Ablation (No Softmax Norm)",
            "d": 8192,
            "C_units": 64,
            "p": p_no_norm_d64,
            "p_bits": round(math.log2(p_no_norm_d64), 2),
            "rns_limbs": "43+43+43+43+44",
            "q_key_bits": 216,
            "q_data_bits": 172,
            "seal_tc128_max_q": 218,
        },
    ]

    sec_rows = []
    for sp in sec_profiles:
        est_tern = estimate_lwe_security(sp["d"], float(sp["q_key_bits"]), 3.2, secret_dist="ternary")
        est_cbd2 = estimate_lwe_security(sp["d"], float(sp["q_key_bits"]), 3.2, secret_dist="cbd2")
        sec_rows.append(
            {
                "profile": sp["profile"],
                "role": sp["role"],
                "d": sp["d"],
                "C_units": sp["C_units"],
                "p": sp["p"],
                "p_bits": sp["p_bits"],
                "rns_limbs": sp["rns_limbs"],
                "q_key_bits": sp["q_key_bits"],
                "q_data_bits": sp["q_data_bits"],
                "seal_tc128_limit": sp["seal_tc128_max_q"],
                "seal_tc128_ok": "PASS" if sp["q_key_bits"] <= sp["seal_tc128_max_q"] else "FAIL",
                "ternary_beta": est_tern["beta"],
                "ternary_he_std_bkz_bits": est_tern["he_std_bkz_bits"],
                "ternary_rough_core_svp_bits": est_tern["rough_core_svp_bits"],
                "ternary_pq_core_svp_bits": est_tern["pq_core_svp_bits"],
                "cbd2_rough_core_svp_bits": est_cbd2["rough_core_svp_bits"],
                "dominant_attack": est_tern["dominant_attack"],
            }
        )
    write_csv(out_dir / "b2_security_tradeoff.csv", sec_rows)

    print("=" * 108)
    print("PART B: AgentZKFHE Parameter Security Tradeoff (SEAL tc128 / HE-Standard BKZ & Rough Core-SVP)")
    print("=" * 108)
    print(
        f"{'Profile':<25} {'d':>5} {'p':>9} {'q_key/q_data':>13} {'SEAL128':>8} "
        f"{'HE-Std(Tern)':>13} {'Rough(Tern)':>12} {'Rough(CBD2)':>12} {'beta':>5}"
    )
    for r in sec_rows:
        qd_str = f"{r['q_key_bits']}/{r['q_data_bits']}"
        print(
            f"{r['profile']:<25} {r['d']:>5} {r['p']:>9} {qd_str:>13} {r['seal_tc128_ok']:>8} "
            f"{r['ternary_he_std_bkz_bits']:>13.2f} {r['ternary_rough_core_svp_bits']:>12.2f} "
            f"{r['cbd2_rough_core_svp_bits']:>12.2f} {r['ternary_beta']:>5}"
        )
    print()

    # ------------------------------------------------------------------
    # Part C: Theoretical Noise Screening (Main Paper Table III)
    # ------------------------------------------------------------------
    lstats = committee_lagrange_stats(t=3, n_com=5, delta_lcm=24)
    screen_configs = [
        ("Config_A_Main", 8192, p_config_a, 216, 172, "Regular", "Route2_Premul"),
        ("Config_A_Main", 8192, p_config_a, 216, 172, "Regular", "Route1_Delta24"),
        ("Config_A_Main", 8192, p_config_a, 216, 172, "Hotspot", "Route2_Premul"),
        ("Config_A_Main", 8192, p_config_a, 216, 172, "Hotspot", "Route1_Delta24"),
        ("Config_B_HeavyFallback", 16384, p_config_b, 255, 210, "Regular", "Route2_Premul"),
        ("Config_B_HeavyFallback", 16384, p_config_b, 255, 210, "Hotspot", "Route2_Premul"),
        ("Config_B_HeavyFallback", 16384, p_config_b, 255, 210, "Hotspot", "Route1_Delta24"),
        ("Baseline_NoLocalNorm_D64", 8192, p_no_norm_d64, 216, 172, "Regular", "Route2_Premul"),
        ("Baseline_NoLocalNorm_D64", 8192, p_no_norm_d64, 216, 172, "Regular", "Route1_Delta24"),
        ("Baseline_NoLocalNorm_D64", 8192, p_no_norm_d64, 216, 172, "Hotspot", "Route2_Premul"),
        ("Baseline_NoLocalNorm_D64", 8192, p_no_norm_d64, 216, 172, "Hotspot", "Route1_Delta24"),
    ]

    noise_rows = [asdict(screen_noise_row(*cfg)) for cfg in screen_configs]
    write_csv(out_dir / "b2_theory_noise_screen.csv", noise_rows)

    print("=" * 118)
    print(
        f"PART C: Theoretical BGV Noise Screening (L=128, U_max=192, H_k=8, w_k=8, smudge=40b, "
        f"(3,5) Delta=24 worst {lstats['worst_subset']} -> Lambda={lstats['worst_lambdas']})"
    )
    print("=" * 118)
    print(
        f"{'Profile':<25} {'Track':<8} {'Route':<15} {'q_data':>6} "
        f"{'B_inner(H/W)':>14} {'Req_Tot(H/W)':>15} {'Margin(H/W)':>15} {'Screen(H/W)':>12}"
    )
    for r in noise_rows:
        bi = f"{r['b_inner_heur_bits']:.1f}/{r['b_inner_worst_bits']:.1f}"
        bt = f"{r['b_total_heur_bits']:.1f}/{r['b_total_worst_bits']:.1f}"
        mg = f"{r['margin_heur_bits']:+.1f}/{r['margin_worst_bits']:+.1f}"
        ps = f"{r['screen_heur_pass']}/{r['screen_worst_pass']}"
        print(
            f"{r['profile']:<25} {r['track']:<8} {r['route']:<15} {r['q_data_bits']:>6} "
            f"{bi:>14} {bt:>15} {mg:>15} {ps:>12}"
        )

    summary = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "primes_verified": {
            "p_config_a": p_config_a,
            "p_config_b": p_config_b,
            "p_no_norm_d64": p_no_norm_d64,
            "p_no_norm_d128": p_no_norm_d128,
        },
        "committee_route1_stats": lstats,
        "bio_calibration": cal_rows,
        "security_tradeoff": sec_rows,
        "noise_screening": noise_rows,
    }
    with (out_dir / "b2_theory_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"\n[Done] Saved CSVs and JSON to: {out_dir}")


if __name__ == "__main__":
    main()