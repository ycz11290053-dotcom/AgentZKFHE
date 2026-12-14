#!/usr/bin/env python3
"""
AgentZKFHE 1.1 — Dialogue 2 (B2) Local Table Summary Generator.

Reads CSV results pulled into ../results/ and prints clean plain-text tables
to stdout while saving a copy to ../Table_and_Fig/b2_tables_summary.txt.

Tables generated:
  - Table 1     : Theoretical Noise Screening vs. Real SEAL 4.1.2 Stress (Main Table III + E7)
  - Table 1(ext): Per-Workload SEAL 4.1.2 U=192 Breakdown (Routing_L2 / Battle_L1 / Synthetic_Worst)
  - Table 2(a)  : Scheme 2 Keyless Folding & Per-Agent Isolation Microbenchmark (with linear fit)
  - Table 2(b)  : Scheme 2 Route 1 (3,5) Anti-Poisoning & Consensus Verification (100 trials/mode)
  - Table 3(a)  : Parameter Security Tradeoff (Supp Table III / E3: SEAL tc128, HE-Std, Rough Core-SVP)
  - Table 3(b)  : Core-SVP Estimator Calibration vs. BioZKFHE E3_security_bits.csv
  - Table 3(c)  : Dynamic DeltaW Noise Accumulation Curve (u = 0 -> 192)
"""

from __future__ import annotations

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Sequence, Tuple


def read_csv(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def format_table(
    headers: Sequence[str],
    rows: Sequence[Sequence[str]],
    alignments: Sequence[str] | None = None,
) -> str:
    """Render a cleanly aligned plain-text ASCII table."""
    ncols = len(headers)
    if alignments is None:
        alignments = ["<"] * ncols

    widths = [len(h) for h in headers]
    for row in rows:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len(cell))

    def fmt_row(cells: Sequence[str]) -> str:
        parts = []
        for i, cell in enumerate(cells):
            al = alignments[i]
            parts.append(f"{cell:{al}{widths[i]}}")
        return " | ".join(parts)

    sep_top = "=" * len(fmt_row(headers))
    sep_mid = "-" * len(fmt_row(headers))
    lines = [sep_top, fmt_row(headers), sep_mid]
    for row in rows:
        lines.append(fmt_row(row))
    lines.append(sep_top)
    return "\n".join(lines)


def linear_fit_r2(xs: List[float], ys: List[float]) -> Tuple[float, float, float]:
    """Return (intercept, slope, R^2) for y = intercept + slope * x."""
    n = len(xs)
    mx = sum(xs) / n
    my = sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    slope = sxy / sxx if sxx > 0 else 0.0
    intercept = my - slope * mx
    ss_tot = sum((y - my) ** 2 for y in ys)
    ss_res = sum((y - (intercept + slope * x)) ** 2 for x, y in zip(xs, ys))
    r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 0 else 1.0
    return intercept, slope, r2


def main() -> None:
    base_dir = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="Print and save plain-text B2 summary tables")
    parser.add_argument("--results-dir", type=Path, default=base_dir / "results")
    parser.add_argument(
        "--out-file",
        type=Path,
        default=base_dir / "Table_and_Fig" / "b2_tables_summary.txt",
    )
    args = parser.parse_args()

    res_dir: Path = args.results_dir
    out_file: Path = args.out_file
    out_file.parent.mkdir(parents=True, exist_ok=True)

    theory_rows = read_csv(res_dir / "b2_theory_noise_screen.csv")
    stress_rows = read_csv(res_dir / "b2_seal_noise_stress.csv")
    fold_rows = read_csv(res_dir / "b2_scheme2_folding_bench.csv")
    poison_rows = read_csv(res_dir / "b2_poison_test.csv")
    sec_rows = read_csv(res_dir / "b2_security_tradeoff.csv")
    cal_rows = read_csv(res_dir / "b2_bio_calibration.csv")
    ucurve_rows = read_csv(res_dir / "b2_u_accum_curve.csv")

    sections: List[str] = []

    # ------------------------------------------------------------------
    # TABLE 1: Main Noise Screening vs. Real SEAL 4.1.2 Verification
    # (Maps to BioZKFHE Main Paper Table III + E7)
    # ------------------------------------------------------------------
    theory_map = {
        (r["profile"], r["track"], r["route"]): r for r in theory_rows
    }
    stress_u192 = [r for r in stress_rows if int(r["u_max"]) == 192]
    grouped_seal: Dict[Tuple[str, str, str], List[Dict[str, str]]] = defaultdict(list)
    for r in stress_u192:
        grouped_seal[(r["profile"], r["track"], r["route"])].append(r)

    ordered_keys = [
        ("Config_A_Main", "Regular", "Route2_Premul"),
        ("Config_A_Main", "Regular", "Route1_Delta24"),
        ("Config_A_Main", "Regular", "Baseline_NaiveModQ"),
        ("Config_A_Main", "Hotspot", "Route2_Premul"),
        ("Config_A_Main", "Hotspot", "Route1_Delta24"),
        ("Config_B_HeavyFallback", "Regular", "Route2_Premul"),
        ("Config_B_HeavyFallback", "Regular", "Route1_Delta24"),
        ("Config_B_HeavyFallback", "Hotspot", "Route2_Premul"),
        ("Config_B_HeavyFallback", "Hotspot", "Route1_Delta24"),
        ("Config_B_HeavyFallback", "Hotspot", "Baseline_NaiveModQ"),
        ("Baseline_NoLocalNorm_D64", "Regular", "Route2_Premul"),
        ("Baseline_NoLocalNorm_D64", "Regular", "Route1_Delta24"),
        ("Baseline_NoLocalNorm_D64", "Hotspot", "Route2_Premul"),
        ("Baseline_NoLocalNorm_D64", "Hotspot", "Route1_Delta24"),
    ]

    t1_rows: List[List[str]] = []
    for key in ordered_keys:
        prof, track, route = key
        s_list = grouped_seal.get(key, [])
        if not s_list:
            continue
        t_row = theory_map.get(key)
        d_val = s_list[0]["d"]
        p_val = s_list[0]["p"]
        qk_qd = f"{s_list[0]['q_key_bits']}/{s_list[0]['q_data_bits']}"

        if t_row:
            th_req = f"{float(t_row['b_total_heur_bits']):.1f} / {float(t_row['b_total_worst_bits']):.1f}"
            th_scr = f"{t_row['screen_heur_pass']}/{t_row['screen_worst_pass']}"
        else:
            th_req = "---"
            th_scr = "---"

        min_cts = min(int(r["seal_budget_ctS"]) for r in s_list)
        max_in = max(int(r["inner_noise_bits"]) for r in s_list)
        min_tot = min(int(r["total_noise_bits"]) for r in s_list)
        max_tot = max(int(r["total_noise_bits"]) for r in s_list)
        min_mrg = min(int(r["margin_bits"]) for r in s_list)
        max_mrg = max(int(r["margin_bits"]) for r in s_list)
        max_err = max(int(r["max_err"]) for r in s_list)
        max_leak = max(int(r["off_slot_leak"]) for r in s_list)
        statuses = {r["status"] for r in s_list}
        if statuses == {"PASS"}:
            status_str = "PASS (3/3)"
        elif "EXPLODED" in statuses:
            status_str = "EXPLODED (0/3)"
        else:
            pass_cnt = sum(1 for r in s_list if r["status"] == "PASS")
            status_str = f"OVERFLOW ({pass_cnt}/3)"

        tot_str = f"{min_tot}" if min_tot == max_tot else f"{min_tot}-{max_tot}"
        mrg_str = f"{min_mrg}" if min_mrg == max_mrg else f"{min_mrg}-{max_mrg}"

        t1_rows.append(
            [
                prof,
                d_val,
                p_val,
                qk_qd,
                track,
                route,
                th_req,
                th_scr,
                f"{min_cts}b",
                f"{max_in}b",
                f"{tot_str}b",
                f"{mrg_str}b",
                f"{max_err:,}",
                f"{max_leak:,}" if statuses == {"PASS"} else "---",
                status_str,
            ]
        )

    sections.append(
        "TABLE 1 — Theoretical Noise Screening vs. Real SEAL 4.1.2 Verification at U_max=192\n"
        "(Maps to BioZKFHE Main Table III + E7; aggregated across Routing_L2, Battle_L1, Synthetic_Worst_w8H8)\n"
        + format_table(
            [
                "Profile",
                "d",
                "p",
                "q_key/q_data",
                "Track",
                "Threshold Route",
                "Theory Req(H/W)",
                "Screen",
                "Min ctS",
                "Max InB",
                "SEAL Tot",
                "SEAL Mrg",
                "MaxErr",
                "Leak",
                "Result",
            ],
            t1_rows,
            ["<", ">", ">", ">", "<", "<", ">", "^", ">", ">", ">", ">", ">", ">", "<"],
        )
    )

    # ------------------------------------------------------------------
    # TABLE 1(ext): Full Per-Workload SEAL 4.1.2 U=192 Breakdown
    # ------------------------------------------------------------------
    t1e_rows: List[List[str]] = []
    for r in stress_u192:
        t1e_rows.append(
            [
                r["workload"],
                r["profile"],
                r["track"],
                r["route"],
                r["subset"],
                f"{r['seal_budget_ctS']}b",
                f"{r['inner_noise_bits']}b",
                f"{r['smudge_bits']}b",
                f"{r['total_noise_bits']}b",
                f"{r['margin_bits']}b",
                f"{int(r['max_err']):,}",
                f"{int(r['off_slot_leak']):,}",
                f"{float(r['comp_ms']):.2f}",
                r["status"],
            ]
        )

    sections.append(
        "TABLE 1 (Extended) — Per-Workload SEAL 4.1.2 Stress Breakdown (U_max=192, 40-bit Smudging)\n"
        + format_table(
            [
                "Workload",
                "Profile",
                "Track",
                "Route",
                "Subset",
                "ctS_bdg",
                "InB",
                "Smudge",
                "TotB",
                "Margin",
                "MaxErr",
                "Leak",
                "Comp(ms)",
                "Status",
            ],
            t1e_rows,
            ["<", "<", "<", "<", "^", ">", ">", ">", ">", ">", ">", ">", ">", "<"],
        )
    )

    # ------------------------------------------------------------------
    # TABLE 2(a): Scheme 2 Keyless Folding & Isolation Microbenchmark
    # ------------------------------------------------------------------
    t2a_rows: List[List[str]] = []
    by_prof_fold: Dict[str, List[Dict[str, str]]] = defaultdict(list)
    for r in fold_rows:
        by_prof_fold[r["profile"]].append(r)
        t2a_rows.append(
            [
                r["profile"],
                r["d"],
                r["w_k"],
                r["agents_per_block"],
                f"{float(r['public_c0_fold_ms']):.3f}",
                f"{float(r['member_block_fold_mean_ms']):.3f} +- {float(r['member_block_fold_std_ms']):.3f}",
                f"{float(r['all5_block_fold_ms']):.3f}",
                f"{float(r['per_agent_mask_smudge_mean_ms']):.3f} +- {float(r['per_agent_mask_smudge_std_ms']):.3f}",
                f"{float(r['agent_combine_r2_mean_ms']):.3f}",
                f"{float(r['agent_combine_r1_mean_ms']):.3f}",
                f"{float(r['downlink_r2_3shares_KB']):.1f}",
                f"{float(r['downlink_r1_5shares_KB']):.1f}",
            ]
        )

    fit_notes = []
    for prof, rows in by_prof_fold.items():
        xs = [float(int(r["w_k"]) - 1) for r in rows]
        ys = [float(r["member_block_fold_mean_ms"]) for r in rows]
        a, b, r2 = linear_fit_r2(xs, ys)
        iso_vals = [float(r["per_agent_mask_smudge_mean_ms"]) for r in rows]
        iso_mean = sum(iso_vals) / len(iso_vals)
        fit_notes.append(
            f"  * {prof}: BlockFold_1member(ms) = {a:.4f} + {b:.4f} * (w_k - 1)  [R^2 = {r2:.6f}] "
            f"| Per-Agent Iso+Smudge = {iso_mean:.3f} ms (w_k-invariant)"
        )

    sections.append(
        "TABLE 2(a) — Scheme 2 Keyless Galois Folding, Per-Agent Isolation & Downlink Overhead\n"
        "(AgentZKFHE-Specific; validates DP folding cost beta * B_k * (w_k - 1) and O(N) isolation invariance)\n"
        + format_table(
            [
                "Profile",
                "d",
                "w_k",
                "Agents/Blk",
                "Pub c0(ms)",
                "Fold 1-Mem(ms)",
                "Fold 5-Mem(ms)",
                "Iso+Smudge(ms)",
                "R2 Dec(ms)",
                "R1 Dec(ms)",
                "R2 DL(KB)",
                "R1 DL(KB)",
            ],
            t2a_rows,
            ["<", ">", ">", ">", ">", ">", ">", ">", ">", ">", ">", ">"],
        )
        + "\nLinearity Fit (for DP Cost Model Calibration):\n"
        + "\n".join(fit_notes)
    )

    # ------------------------------------------------------------------
    # TABLE 2(b): Route 1 Anti-Poisoning Verification
    # ------------------------------------------------------------------
    t2b_rows: List[List[str]] = []
    for r in poison_rows:
        t2b_rows.append(
            [
                r["profile"],
                r["scenario"],
                r["n_bad"],
                r["trials"],
                f"{r['anomaly_detected']}/{r['trials']} ({float(r['detection_rate_pct']):.1f}%)",
                f"{r['culprit_identified']}/{r['trials']}" if int(r["n_bad"]) == 1 else "---",
                f"{r['consensus_recovered']}/{r['trials']} ({float(r['recovery_rate_pct']):.1f}%)",
                f"{r['poison_accepted']}/{r['trials']} ({float(r['poison_accept_rate_pct']):.1f}%)",
            ]
        )

    sections.append(
        "TABLE 2(b) — Scheme 2 Route 1 (t=3, n_com=5, Delta_lcm=24) Anti-Poisoning & Majority Consensus\n"
        "(100 randomized trials per attack mode; honest consensus requires >= 4 identical C(5,3)=10 subsets)\n"
        + format_table(
            [
                "Profile",
                "Attack Scenario",
                "Bad",
                "Trials",
                "Anomaly Detected",
                "Culprit ID'd",
                "Honest Recovery",
                "Poison Accepted",
            ],
            t2b_rows,
            ["<", "<", ">", ">", ">", ">", ">", ">"],
        )
    )

    # ------------------------------------------------------------------
    # TABLE 3(a): Parameter Security Tradeoff (Supp Table III / E3)
    # ------------------------------------------------------------------
    t3a_rows: List[List[str]] = []
    for r in sec_rows:
        t3a_rows.append(
            [
                r["profile"],
                r["role"],
                r["d"],
                r["p"],
                r["rns_limbs"],
                f"{r['q_key_bits']}/{r['q_data_bits']}",
                f"{r['seal_tc128_ok']} (<={r['seal_tc128_limit']})",
                r["ternary_beta"],
                f"{float(r['ternary_he_std_bkz_bits']):.2f}",
                f"{float(r['ternary_rough_core_svp_bits']):.2f}",
                f"{float(r['ternary_pq_core_svp_bits']):.2f}",
                f"{float(r['cbd2_rough_core_svp_bits']):.2f}",
                r["dominant_attack"],
            ]
        )

    sections.append(
        "TABLE 3(a) — Parameter Security Tradeoff (Maps to BioZKFHE Supp Table III / E3)\n"
        "(Reports both HE-Standard classical BKZ [BDGL16, aligned with SEAL tc128] and conservative rough Core-SVP)\n"
        + format_table(
            [
                "Profile",
                "Role",
                "d",
                "p",
                "RNS Limbs",
                "q_key/q_data",
                "SEAL tc128",
                "beta",
                "HE-Std(Tern)",
                "Rough(Tern)",
                "PQ(Tern)",
                "Rough(CBD2)",
                "Attack",
            ],
            t3a_rows,
            ["<", "<", ">", ">", "<", ">", "^", ">", ">", ">", ">", ">", "^"],
        )
    )

    # ------------------------------------------------------------------
    # TABLE 3(b): Calibration vs. BioZKFHE E3_security_bits.csv
    # ------------------------------------------------------------------
    t3b_rows: List[List[str]] = []
    max_diff = 0.0
    for r in cal_rows:
        ad = float(r["abs_diff_bits"])
        max_diff = max(max_diff, ad)
        t3b_rows.append(
            [
                r["model"],
                r["n_bind"],
                r["d"],
                r["q_key_bits"],
                f"{float(r['bio_lattice_estimator_bits']):.2f}",
                f"{float(r['our_rough_core_svp_bits']):.2f}",
                f"{float(r['signed_diff_bits']):+.2f}",
                r["dominant_attack"],
                r["beta"],
            ]
        )

    sections.append(
        f"TABLE 3(b) — Core-SVP Estimator Calibration vs. BioZKFHE E3 (Max |Diff| = {max_diff:.2f} bits)\n"
        + format_table(
            [
                "BioZKFHE Model",
                "n",
                "d",
                "q_key",
                "Bio E3 (Est.)",
                "Ours (Rough)",
                "Diff (bits)",
                "Attack",
                "beta",
            ],
            t3b_rows,
            ["<", ">", ">", ">", ">", ">", ">", "^", ">"],
        )
    )

    # ------------------------------------------------------------------
    # TABLE 3(c): Dynamic DeltaW Accumulation Curve (u = 0 -> 192)
    # ------------------------------------------------------------------
    t3c_rows: List[List[str]] = []
    for r in ucurve_rows:
        t3c_rows.append(
            [
                r["workload"],
                r["profile"],
                r["track"],
                r["u_steps"],
                f"{r['q_data_bits']}b",
                f"{r['seal_budget_W0']}b",
                f"{r['seal_budget_ctS']}b",
                f"{r['inner_noise_bits']}b",
                f"{r['r2_total_bits']}b",
                f"{r['r2_margin_bits']}b",
                r["r2_max_err"],
                f"{r['r1_total_bits']}b",
                f"{r['r1_margin_bits']}b",
                r["r1_max_err"],
            ]
        )

    sections.append(
        "TABLE 3(c) — Dynamic Incremental DeltaW Noise Budget Evolution (u = 0 -> 192, SEAL 4.1.2)\n"
        + format_table(
            [
                "Workload",
                "Profile",
                "Track",
                "u",
                "q_data",
                "W0_bdg",
                "ctS_bdg",
                "InB",
                "R2_Tot",
                "R2_Mrg",
                "R2_Err",
                "R1_Tot",
                "R1_Mrg",
                "R1_Err",
            ],
            t3c_rows,
            ["<", "<", "<", ">", ">", ">", ">", ">", ">", ">", ">", ">", ">", ">"],
        )
    )

    full_text = "\n\n".join(sections) + "\n"
    out_file.write_text(full_text, encoding="utf-8")

    print(full_text)
    print(f"[Saved] Plain-text B2 table summary written to: {out_file}")


if __name__ == "__main__":
    main()