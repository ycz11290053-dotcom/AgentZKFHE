#!/usr/bin/env python3
"""
AgentZKFHE B4 + B5 Comprehensive Aggregation, Footprint/Soundness Accounting,
v1.0 vs v1.1 Ablation, End-to-End Pipeline Breakdown, and Cross-Round Audit.

Inputs (read-only):
  - B2: ../B2_exp2_noise_scheme2/results/b2_scheme2_folding_bench.csv
  - B3: ../B3_exp3_dbcs_cssc/results/{b3_static_scaling.csv,b3_dynamic_summary.csv,b3_dynamic_steps.csv}
  - B4: ./results/{b4_rvsa_microbench.csv,b4_parallel_scaling.csv,b4_static_rvsa_ops.csv,b4_real_workload_calib.csv}

Outputs (./results/):
  - b4_v10_vs_v11_ablation.csv
  - b4_footprint_per_block.csv
  - b4_footprint_per_session.csv
  - b4_soundness_accounting.csv
  - b4_e2e_breakdown.csv
  - b4_consistency_audit.json
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from pathlib import Path
from typing import Any

POLY_DEGREE = 8192
N_Q = 4
SOUNDNESS_BASE = 128
SOUNDNESS_SLACK = 16
COMMITTEE_CORES = 32  # Physical cores per committee server (Xeon Gold 6430)
BIO_L = 128


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise RuntimeError(f"Refusing to write empty CSV: {path}")
    fieldnames = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def human_bytes(n_bytes: float) -> str:
    val = float(n_bytes)
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if val < 1024.0 or unit == "TiB":
            return f"{val:.2f} {unit}"
        val /= 1024.0
    return f"{val:.2f} TiB"


def soundness_target(n_inst: int) -> tuple[int, int]:
    if n_inst <= 0:
        return 0, SOUNDNESS_BASE + SOUNDNESS_SLACK
    log2_loss = math.ceil(math.log2(n_inst))
    return log2_loss, SOUNDNESS_BASE + log2_loss + SOUNDNESS_SLACK


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--b2-results", default="../B2_exp2_noise_scheme2/results")
    parser.add_argument("--b3-results", default="../B3_exp3_dbcs_cssc/results")
    parser.add_argument("--b4-results", default="./results")
    args = parser.parse_args()

    b2_dir = Path(args.b2_results)
    b3_dir = Path(args.b3_results)
    b4_dir = Path(args.b4_results)

    # -------------------------------------------------------------------------
    # 1. Load all measured CSVs from B2, B3, and B4
    # -------------------------------------------------------------------------
    b2_fold_rows = read_csv(b2_dir / "b2_scheme2_folding_bench.csv")
    b3_static_rows = read_csv(b3_dir / "b3_static_scaling.csv")
    b3_dyn_sum_rows = read_csv(b3_dir / "b3_dynamic_summary.csv")
    b3_dyn_step_rows = read_csv(b3_dir / "b3_dynamic_steps.csv")

    b4_micro_rows = read_csv(b4_dir / "b4_rvsa_microbench.csv")
    b4_par_rows = read_csv(b4_dir / "b4_parallel_scaling.csv")
    b4_static_ops_rows = read_csv(b4_dir / "b4_static_rvsa_ops.csv")
    b4_calib_rows = read_csv(b4_dir / "b4_real_workload_calib.csv")

    audit: dict[str, Any] = {
        "checks": {},
        "all_passed": True,
    }

    # Audit A: verify 100% proof pass across B4 micro, parallel, and 4-limb workload runs
    micro_fail = sum(int(r["repeats"]) - int(r["passed"]) for r in b4_micro_rows)
    par_fail = sum(int(r["failed"]) for r in b4_par_rows)
    calib_fail = sum(int(r["failed_instances"]) for r in b4_calib_rows)
    calib_total = sum(int(r["total_arith_instances"]) for r in b4_calib_rows)
    audit["checks"]["b4_proof_zero_failure"] = {
        "micro_failures": micro_fail,
        "parallel_failures": par_fail,
        "workload_4limb_total_instances": calib_total,
        "workload_4limb_failures": calib_fail,
        "pass": (micro_fail == 0 and par_fail == 0 and calib_fail == 0),
    }

    # Index B2 Config A Scheme 2 timings
    b2_cfg_a = [r for r in b2_fold_rows if r["profile"] == "Config_A_Main"]
    per_agent_mask_ms = statistics.mean(float(r["per_agent_mask_smudge_mean_ms"]) for r in b2_cfg_a)
    client_combine_r2_ms = statistics.mean(float(r["agent_combine_r2_mean_ms"]) for r in b2_cfg_a)
    client_combine_r1_ms = statistics.mean(float(r["agent_combine_r1_mean_ms"]) for r in b2_cfg_a)

    # Index B3 static DBCS-DP rows
    b3_static_dbcs: dict[str, dict[str, str]] = {
        r["dataset"]: r for r in b3_static_rows if r["method"] == "DBCS-DP"
    }

    # Audit B: cross-check B4 static ops vs B3 static scaling (exact 0-deviation check)
    static_mismatches = []
    static_ops_map: dict[str, dict[str, str]] = {}
    for r in b4_static_ops_rows:
        ds = r["dataset"]
        static_ops_map[ds] = r
        if ds in b3_static_dbcs:
            b3r = b3_static_dbcs[ds]
            for f_b4, f_b3 in [
                ("total_blocks", "blocks_or_chunks"),
                ("total_layers", "layers_or_parts"),
                ("mul_ops", "he_mults"),
                ("hot_mask_ops", "he_cmults"),
            ]:
                if int(r[f_b4]) != int(b3r[f_b3]):
                    static_mismatches.append(f"{ds}.{f_b4}={r[f_b4]} != B3.{f_b3}={b3r[f_b3]}")
    audit["checks"]["b4_vs_b3_static_exact_match"] = {
        "checked_datasets": len([d for d in static_ops_map if d in b3_static_dbcs]),
        "mismatches": static_mismatches,
        "pass": len(static_mismatches) == 0,
    }

    # Index B4 microbench footprint & timing (ConfigA_q0 covers all ops x d_zk)
    micro_q0: dict[tuple[str, int], dict[str, str]] = {}
    for r in b4_micro_rows:
        if r["limb_label"] == "ConfigA_q0":
            micro_q0[(r["op"], int(r["d_zk"]))] = r

    enc_local_bytes = int(micro_q0[("asm_f16", 512)]["encrypted_proof_bytes"])
    open_local_bytes = int(micro_q0[("asm_f16", 512)]["opened_proof_bytes"])
    desc_local_bytes = int(micro_q0[("asm_f16", 512)]["descriptor_bytes"])
    opening_share_bytes = int(micro_q0[("asm_f16", 512)]["opening_share_bytes"])

    # Index B4 64-worker burst throughput (d_zk=512)
    ips_prove_64w: dict[str, float] = {}
    ips_verify_64w: dict[str, float] = {}
    ips_prove_1w: dict[str, float] = {}
    ips_verify_1w: dict[str, float] = {}
    for r in b4_par_rows:
        op = r["op"]
        w = int(r["workers"])
        if w == 64:
            ips_prove_64w[op] = float(r["prove_throughput_ips"])
            ips_verify_64w[op] = float(r["verify_throughput_ips"])
        elif w == 1:
            ips_prove_1w[op] = float(r["prove_throughput_ips"])
            ips_verify_1w[op] = float(r["verify_throughput_ips"])

    # -------------------------------------------------------------------------
    # 2. Sustained 4-limb 64-worker calibration factor from b4_real_workload_calib.csv
    # -------------------------------------------------------------------------
    calib_map: dict[str, dict[str, str]] = {r["workload"]: r for r in b4_calib_rows}
    prove_ratios: list[float] = []
    verify_ratios: list[float] = []
    calib_details: list[dict[str, Any]] = []

    def burst_predict_s(
        n_asm: float, n_mul: float, n_acc: float, asm_op: str, acc_op: str = "acc_c2", workers: int = 64
    ) -> tuple[float, float]:
        factor = N_Q * (POLY_DEGREE // 512)  # 64
        ip_p = ips_prove_64w if workers == 64 else ips_prove_1w
        ip_v = ips_verify_64w if workers == 64 else ips_verify_1w
        p_s = factor * (n_asm / ip_p[asm_op] + n_mul / ip_p["mul"] + n_acc / ip_p[acc_op])
        v_s = factor * (n_asm / ip_v[asm_op] + n_mul / ip_v["mul"] + n_acc / ip_v[acc_op])
        return p_s, v_s

    for r in b4_calib_rows:
        bp, bv = burst_predict_s(
            float(r["n_asm_ops"]),
            float(r["n_mul_ops"]),
            float(r["n_acc_ops"]),
            r["asm_op"],
            r["acc_op"],
            workers=int(r["workers"]),
        )
        mp = float(r["total_prove_wall_s"])
        mv = float(r["total_verify_wall_s"])
        prove_ratios.append(mp / bp)
        verify_ratios.append(mv / bv)
        calib_details.append(
            {
                "workload": r["workload"],
                "measured_prove_s": round(mp, 3),
                "burst_pred_prove_s": round(bp, 3),
                "ratio_prove": round(mp / bp, 4),
                "measured_verify_s": round(mv, 3),
                "burst_pred_verify_s": round(bv, 3),
                "ratio_verify": round(mv / bv, 4),
            }
        )

    rho_prove_sustained = statistics.mean(prove_ratios)
    rho_verify_sustained = statistics.mean(verify_ratios)
    max_calib_rel_err_pct = max(
        abs(d["measured_prove_s"] - rho_prove_sustained * d["burst_pred_prove_s"])
        / d["measured_prove_s"]
        * 100.0
        for d in calib_details
    )
    audit["calibration_4limb_64w"] = {
        "rho_prove_sustained": round(rho_prove_sustained, 4),
        "rho_verify_sustained": round(rho_verify_sustained, 4),
        "max_prove_calibration_rel_err_pct": round(max_calib_rel_err_pct, 3),
        "workloads": calib_details,
    }

    def calibrated_predict_s(
        n_asm: float, n_mul: float, n_acc: float, asm_op: str, acc_op: str = "acc_c2"
    ) -> tuple[float, float, float, float]:
        bp64, bv64 = burst_predict_s(n_asm, n_mul, n_acc, asm_op, acc_op, workers=64)
        bp1, _ = burst_predict_s(n_asm, n_mul, n_acc, asm_op, acc_op, workers=1)
        return (
            bp64 * rho_prove_sustained,
            bv64 * rho_verify_sustained,
            bp64,
            bp1,
        )

    # -------------------------------------------------------------------------
    # 3. Extract exact B3 30-step Dynamic DBCS-Full trace RVSA op breakdowns
    # -------------------------------------------------------------------------
    b3_dyn_sum_full: dict[str, dict[str, str]] = {
        r["dataset"]: r for r in b3_dyn_sum_rows if r["variant"] == "DBCS-Full"
    }
    dyn_step_agg: dict[str, dict[str, Any]] = {}
    dyn_mismatches = []

    for ds_name, sum_r in b3_dyn_sum_full.items():
        steps = [r for r in b3_dyn_step_rows if r["dataset"] == ds_name and r["variant"] == "DBCS-Full"]
        T = int(sum_r["T"])
        N = int(sum_r["N"])
        assert len(steps) == T, f"{ds_name}: expected {T} steps, got {len(steps)}"

        tot_active_blocks = 0
        tot_active_layers = 0
        tot_mul = 0
        tot_acc = 0
        tot_v11_f16_asm = 0
        tot_v10_asm = 0
        tot_rvsa_inst_check = 0
        tot_v10_inst = 0
        max_step_v11_inst = 0

        for st in steps:
            rvsa_inst = int(st["rvsa_micro_instances"])
            num_blocks = int(st["num_blocks"])
            active_blocks = rvsa_inst % 64
            if active_blocks == 0 and num_blocks > 0:
                active_blocks = num_blocks
            if active_blocks > num_blocks:
                dyn_mismatches.append(f"{ds_name} t={st['t']}: active_blocks={active_blocks} > num_blocks={num_blocks}")

            logical_total = (rvsa_inst - active_blocks) // 64
            active_layers = int(st["active_layers"])
            he_mults = int(st["he_mults"])
            he_cmults = int(st["he_cmults"])
            he_adds = int(st["he_adds"])

            if he_mults != active_layers:
                dyn_mismatches.append(f"{ds_name} t={st['t']}: he_mults={he_mults} != active_layers={active_layers}")

            acc_ops = max(0, active_layers - active_blocks)
            v11_asm_ops = logical_total - he_mults - acc_ops
            if v11_asm_ops < 0:
                dyn_mismatches.append(f"{ds_name} t={st['t']}: negative v11_asm_ops={v11_asm_ops}")

            # Exact binary Stage-1 ops executed on the server:
            # he_cmults (hot masks) + he_adds (Stage 1 X/W binary adds + Stage 3 vertical acc) - acc_ops
            v10_asm_ops = he_cmults + he_adds - acc_ops
            v10_inst_step = (v10_asm_ops + he_mults + acc_ops) * 64 + active_blocks

            tot_active_blocks += active_blocks
            tot_active_layers += active_layers
            tot_mul += he_mults
            tot_acc += acc_ops
            tot_v11_f16_asm += v11_asm_ops
            tot_v10_asm += v10_asm_ops
            tot_rvsa_inst_check += rvsa_inst
            tot_v10_inst += v10_inst_step
            max_step_v11_inst = max(max_step_v11_inst, rvsa_inst)

        if tot_rvsa_inst_check != int(sum_r["total_rvsa_instances"]):
            dyn_mismatches.append(
                f"{ds_name}: step sum {tot_rvsa_inst_check} != summary {sum_r['total_rvsa_instances']}"
            )

        dyn_step_agg[ds_name] = {
            "dataset": ds_name,
            "N": N,
            "T": T,
            "sum_row": sum_r,
            "tot_active_blocks": tot_active_blocks,
            "avg_active_blocks": tot_active_blocks / T,
            "tot_active_layers": tot_active_layers,
            "avg_active_layers": tot_active_layers / T,
            "tot_v11_f16_asm": tot_v11_f16_asm,
            "tot_v10_asm": tot_v10_asm,
            "tot_mul": tot_mul,
            "tot_acc": tot_acc,
            "tot_v11_inst": tot_rvsa_inst_check,
            "tot_v10_inst": tot_v10_inst,
            "avg_v11_inst": tot_rvsa_inst_check / T,
            "avg_v10_inst": tot_v10_inst / T,
            "max_step_v11_inst": max_step_v11_inst,
            "mean_sparse_skip_ratio": float(sum_r["mean_sparse_skip_ratio"]),
        }

    audit["checks"]["b4_vs_b3_dynamic_30step_exact_match"] = {
        "datasets": {
            k: {
                "T": v["T"],
                "total_v11_instances": v["tot_v11_inst"],
                "avg_v11_instances_per_step": round(v["avg_v11_inst"], 2),
                "total_v10_instances": v["tot_v10_inst"],
                "v10_to_v11_instance_reduction_x": round(v["tot_v10_inst"] / v["tot_v11_inst"], 3),
            }
            for k, v in dyn_step_agg.items()
        },
        "mismatches": dyn_mismatches,
        "pass": len(dyn_mismatches) == 0,
    }

    # -------------------------------------------------------------------------
    # 4. Generate b4_v10_vs_v11_ablation.csv (4B: v1.0 vs v1.1 F=4,8,16 Pareto)
    # -------------------------------------------------------------------------
    ablation_rows: list[dict[str, Any]] = []

    static_order = [
        "as_caida_N64",
        "as_caida_N128",
        "as_caida_N256",
        "as_caida_N512",
        "as_caida_N1024",
        "as_caida_N2048",
        "as_caida_N4096",
        "as_caida_N8192",
        "routing_L2_N64",
        "battle_L1_N64",
    ]

    for ds in static_order:
        s = static_ops_map[ds]
        N = int(s["N"])
        blks = int(s["active_blocks"])
        mul = int(s["mul_ops"])
        acc = int(s["acc_ops"])
        v10_asm = int(s["v10_asm_ops"])
        v10_k_arith = (v10_asm + mul + acc) * 64
        v10_inst_tot = v10_k_arith + blks
        v10_p_s, v10_v_s, _, v10_p1_s = calibrated_predict_s(v10_asm, mul, acc, "acc_c2", "acc_c2")
        if f"{ds}_v10_naive" in calib_map:
            v10_p_s = float(calib_map[f"{ds}_v10_naive"]["total_prove_wall_s"])
            v10_v_s = float(calib_map[f"{ds}_v10_naive"]["total_verify_wall_s"])

        for variant_label, asm_col, asm_op, calib_key in [
            ("RVSA_1.0_Naive", "v10_asm_ops", "acc_c2", f"{ds}_v10_naive"),
            ("RVSA_1.1_F4", "v11_f4_asm_ops", "asm_f4", ""),
            ("RVSA_1.1_F8", "v11_f8_asm_ops", "asm_f8", f"{ds}_v11_f8"),
            ("RVSA_1.1_F16", "v11_f16_asm_ops", "asm_f16", f"{ds}_v11_f16"),
        ]:
            asm_ops = int(s[asm_col])
            k_arith = (asm_ops + mul + acc) * 64
            inst_tot = k_arith + blks
            enc_mib = k_arith * (enc_local_bytes + desc_local_bytes) / (1024.0 ** 2)
            open_mib = k_arith * (open_local_bytes + desc_local_bytes) / (1024.0 ** 2)
            p64_s, v64_s, _, p1_s = calibrated_predict_s(asm_ops, mul, acc, asm_op, "acc_c2")
            source_tag = "calibrated_4limb_64w"
            if calib_key and calib_key in calib_map:
                p64_s = float(calib_map[calib_key]["total_prove_wall_s"])
                v64_s = float(calib_map[calib_key]["total_verify_wall_s"])
                source_tag = "measured_4limb_64w"

            ablation_rows.append(
                {
                    "scope": "static_step",
                    "dataset": ds,
                    "N": N,
                    "active_blocks": blks,
                    "variant": variant_label,
                    "asm_ops": asm_ops,
                    "mul_ops": mul,
                    "acc_ops": acc,
                    "arith_instances": k_arith,
                    "total_instances_with_bind": inst_tot,
                    "instance_reduction_vs_v10": round(v10_inst_tot / inst_tot, 3),
                    "enc_proof_MiB": round(enc_mib, 2),
                    "opened_proof_MiB": round(open_mib, 3),
                    "prove_1w_est_s": round(p1_s, 2),
                    "prove_64w_s": round(p64_s, 3),
                    "verify_64w_s": round(v64_s, 4),
                    "prove_speedup_vs_v10": round(v10_p_s / p64_s, 3),
                    "verify_speedup_vs_v10": round(v10_v_s / v64_s, 3),
                    "timing_source": source_tag,
                }
            )

    # Dynamic 30-step steady-state avg/step (RVSA 1.0 vs RVSA 1.1 F=16)
    for ds_name, da in dyn_step_agg.items():
        T = da["T"]
        blks_avg = da["avg_active_blocks"]
        mul_avg = da["tot_mul"] / T
        acc_avg = da["tot_acc"] / T
        v10_asm_avg = da["tot_v10_asm"] / T
        v11_asm_avg = da["tot_v11_f16_asm"] / T

        v10_k_avg = (v10_asm_avg + mul_avg + acc_avg) * 64.0
        v10_tot_avg = da["avg_v10_inst"]
        v10_p64, v10_v64, _, v10_p1 = calibrated_predict_s(v10_asm_avg, mul_avg, acc_avg, "acc_c2", "acc_c2")

        for variant_label, asm_avg, asm_op, tot_avg, k_avg in [
            ("RVSA_1.0_Naive", v10_asm_avg, "acc_c2", v10_tot_avg, v10_k_avg),
            ("RVSA_1.1_F16", v11_asm_avg, "asm_f16", da["avg_v11_inst"], (v11_asm_avg + mul_avg + acc_avg) * 64.0),
        ]:
            p64_s, v64_s, _, p1_s = calibrated_predict_s(asm_avg, mul_avg, acc_avg, asm_op, "acc_c2")
            enc_mib = k_avg * (enc_local_bytes + desc_local_bytes) / (1024.0 ** 2)
            open_mib = k_avg * (open_local_bytes + desc_local_bytes) / (1024.0 ** 2)
            ablation_rows.append(
                {
                    "scope": "dynamic_30step_avg",
                    "dataset": ds_name,
                    "N": da["N"],
                    "active_blocks": round(blks_avg, 2),
                    "variant": variant_label,
                    "asm_ops": round(asm_avg, 2),
                    "mul_ops": round(mul_avg, 2),
                    "acc_ops": round(acc_avg, 2),
                    "arith_instances": round(k_avg, 1),
                    "total_instances_with_bind": round(tot_avg, 1),
                    "instance_reduction_vs_v10": round(v10_tot_avg / tot_avg, 3),
                    "enc_proof_MiB": round(enc_mib, 2),
                    "opened_proof_MiB": round(open_mib, 3),
                    "prove_1w_est_s": round(p1_s, 2),
                    "prove_64w_s": round(p64_s, 3),
                    "verify_64w_s": round(v64_s, 4),
                    "prove_speedup_vs_v10": round(v10_p64 / p64_s, 3),
                    "verify_speedup_vs_v10": round(v10_v64 / v64_s, 3),
                    "timing_source": "calibrated_4limb_64w",
                }
            )

    write_csv(b4_dir / "b4_v10_vs_v11_ablation.csv", ablation_rows)

    # -------------------------------------------------------------------------
    # 5. Generate b4_footprint_per_block.csv (4C: Supp Table VI, d_ZK in {128,256,512})
    # -------------------------------------------------------------------------
    per_block_rows: list[dict[str, Any]] = []
    block_profiles = [
        # (profile_name, N, blocks, asm_ops, mul_ops, acc_ops, note)
        ("Routing_L2_N64_Static", 64, 1,
         int(static_ops_map["routing_L2_N64"]["v11_f16_asm_ops"]),
         int(static_ops_map["routing_L2_N64"]["mul_ops"]),
         int(static_ops_map["routing_L2_N64"]["acc_ops"]),
         "MARL Routing L2 (F=16)"),
        ("Battle_L1_N64_Static", 64, 1,
         int(static_ops_map["battle_L1_N64"]["v11_f16_asm_ops"]),
         int(static_ops_map["battle_L1_N64"]["mul_ops"]),
         int(static_ops_map["battle_L1_N64"]["acc_ops"]),
         "MARL Battle L1 (F=16)"),
        ("AS733_N1024_DynAvg", 1024, dyn_step_agg["as733_N1024_T30"]["avg_active_blocks"],
         dyn_step_agg["as733_N1024_T30"]["tot_v11_f16_asm"] / 30.0,
         dyn_step_agg["as733_N1024_T30"]["tot_mul"] / 30.0,
         dyn_step_agg["as733_N1024_T30"]["tot_acc"] / 30.0,
         "AS-733 30-step steady avg/step (F=16)"),
        ("as_caida_N64", 64, int(static_ops_map["as_caida_N64"]["active_blocks"]),
         int(static_ops_map["as_caida_N64"]["v11_f16_asm_ops"]),
         int(static_ops_map["as_caida_N64"]["mul_ops"]),
         int(static_ops_map["as_caida_N64"]["acc_ops"]),
         "as-caida N=64 (F=16)"),
        ("as_caida_N1024", 1024, int(static_ops_map["as_caida_N1024"]["active_blocks"]),
         int(static_ops_map["as_caida_N1024"]["v11_f16_asm_ops"]),
         int(static_ops_map["as_caida_N1024"]["mul_ops"]),
         int(static_ops_map["as_caida_N1024"]["acc_ops"]),
         "as-caida N=1024 (F=16)"),
        ("as_caida_N8192", 8192, int(static_ops_map["as_caida_N8192"]["active_blocks"]),
         int(static_ops_map["as_caida_N8192"]["v11_f16_asm_ops"]),
         int(static_ops_map["as_caida_N8192"]["mul_ops"]),
         int(static_ops_map["as_caida_N8192"]["acc_ops"]),
         "as-caida N=8192 (F=16)"),
        # BioZKFHE PVSC structural reference under matched Config A 4-limb setting (L=128 -> 128 mul + 127 acc)
        ("BioZKFHE_PVSC_Ref_L128", 8192, 1, 0, BIO_L, BIO_L - 1,
         "BioZKFHE PVSC single-block ref (L=128, n_q=4, 2L-1=255 ops/blk)"),
    ]

    for prof_name, N, blks, asm_ops, mul_ops, acc_ops, note in block_profiles:
        for d_zk in (128, 256, 512):
            n_chunk = POLY_DEGREE // d_zk
            factor = N_Q * n_chunk
            pub_asm = int(micro_q0[("asm_f16", d_zk)]["public_input_bytes"])
            pub_mul = int(micro_q0[("mul", d_zk)]["public_input_bytes"])
            pub_acc = int(micro_q0[("acc_c2", d_zk)]["public_input_bytes"])

            k_step = factor * (asm_ops + mul_ops + acc_ops)
            k_blk = k_step / blks
            enc_blk_b = k_blk * (enc_local_bytes + desc_local_bytes)
            open_blk_b = k_blk * (open_local_bytes + desc_local_bytes)
            pub_step_b = factor * (asm_ops * pub_asm + mul_ops * pub_mul + acc_ops * pub_acc)
            pub_blk_b = pub_step_b / blks

            per_block_rows.append(
                {
                    "profile": prof_name,
                    "N": N,
                    "blocks": round(blks, 2),
                    "d_ZK": d_zk,
                    "n_q": N_Q,
                    "n_chunk": n_chunk,
                    "K_per_block": round(k_blk, 1),
                    "K_per_step": round(k_step, 1),
                    "enc_per_block_bytes": int(round(enc_blk_b)),
                    "enc_per_block_human": human_bytes(enc_blk_b),
                    "opened_per_block_bytes": int(round(open_blk_b)),
                    "opened_per_block_human": human_bytes(open_blk_b),
                    "public_input_per_block_bytes": int(round(pub_blk_b)),
                    "public_input_per_block_human": human_bytes(pub_blk_b),
                    "classification": "MeasuredStructSize_4Limb",
                    "note": note,
                }
            )

    write_csv(b4_dir / "b4_footprint_per_block.csv", per_block_rows)

    # -------------------------------------------------------------------------
    # 6. Generate b4_footprint_per_session.csv (Main Table V + Supp Table VII)
    #    and b4_soundness_accounting.csv (Supp Table V)
    # -------------------------------------------------------------------------
    session_rows: list[dict[str, Any]] = []
    soundness_rows: list[dict[str, Any]] = []

    session_workloads: list[dict[str, Any]] = []
    for ds in static_order:
        s = static_ops_map[ds]
        blks = int(s["active_blocks"])
        asm_ops = int(s["v11_f16_asm_ops"])
        mul_ops = int(s["mul_ops"])
        acc_ops = int(s["acc_ops"])
        k_arith = (asm_ops + mul_ops + acc_ops) * 64
        session_workloads.append(
            {
                "profile": ds,
                "scope": "static_step",
                "N": int(s["N"]),
                "blocks": blks,
                "layers": int(s["active_layers"]),
                "asm_ops": asm_ops,
                "mul_ops": mul_ops,
                "acc_ops": acc_ops,
                "K_arith": k_arith,
                "N_inst_total": k_arith + blks,
                "K_arith_v10": (int(s["v10_asm_ops"]) + mul_ops + acc_ops) * 64,
            }
        )

    for ds_name, da in dyn_step_agg.items():
        T = da["T"]
        blks_avg = da["avg_active_blocks"]
        asm_avg = da["tot_v11_f16_asm"] / T
        mul_avg = da["tot_mul"] / T
        acc_avg = da["tot_acc"] / T
        k_avg = (asm_avg + mul_avg + acc_avg) * 64.0
        session_workloads.append(
            {
                "profile": f"{ds_name}_avg_step",
                "scope": "dynamic_avg_step",
                "N": da["N"],
                "blocks": blks_avg,
                "layers": da["avg_active_layers"],
                "asm_ops": asm_avg,
                "mul_ops": mul_avg,
                "acc_ops": acc_avg,
                "K_arith": k_avg,
                "N_inst_total": da["avg_v11_inst"],
                "K_arith_v10": (da["tot_v10_asm"] + da["tot_mul"] + da["tot_acc"]) * 64.0 / T,
            }
        )
        # Also add full 30-step episode cumulative soundness entry
        log2_ep, lam_ep = soundness_target(da["tot_v11_inst"])
        soundness_rows.append(
            {
                "profile": f"{ds_name}_30step_episode",
                "scope": "dynamic_30step_cumulative",
                "N": da["N"],
                "d_ZK": 512,
                "n_q": N_Q,
                "blocks": da["tot_active_blocks"],
                "K_arith_counted": da["tot_v11_inst"] - da["tot_active_blocks"],
                "N_inst_verified_with_bind": da["tot_v11_inst"],
                "union_bound_loss_bits": log2_ep,
                "lambda_loc_target_bits": lam_ep,
                "slack_bits": SOUNDNESS_SLACK,
            }
        )

    pub_asm_512 = int(micro_q0[("asm_f16", 512)]["public_input_bytes"])
    pub_mul_512 = int(micro_q0[("mul", 512)]["public_input_bytes"])
    pub_acc_512 = int(micro_q0[("acc_c2", 512)]["public_input_bytes"])
    bio_k_per_blk_512 = N_Q * (POLY_DEGREE // 512) * (2 * BIO_L - 1)  # 16,320

    for sw in session_workloads:
        blks = sw["blocks"]
        k_arith = sw["K_arith"]
        n_inst = int(round(sw["N_inst_total"]))
        k_per_blk = k_arith / blks
        enc_step_b = k_arith * (enc_local_bytes + desc_local_bytes)
        open_step_b = k_arith * (open_local_bytes + desc_local_bytes)
        enc_blk_b = enc_step_b / blks
        open_blk_b = open_step_b / blks
        pub_step_b = 64.0 * (
            sw["asm_ops"] * pub_asm_512 + sw["mul_ops"] * pub_mul_512 + sw["acc_ops"] * pub_acc_512
        )

        comm_t3 = k_arith * 3 * opening_share_bytes
        comm_t4 = k_arith * 4 * opening_share_bytes
        comm_t5 = k_arith * 5 * opening_share_bytes

        log2_loss, lam_target = soundness_target(n_inst)

        session_rows.append(
            {
                "profile": sw["profile"],
                "scope": sw["scope"],
                "N": sw["N"],
                "blocks": round(blks, 2),
                "active_layers": round(sw["layers"], 2),
                "d_ZK": 512,
                "n_q": N_Q,
                "K_per_block": round(k_per_blk, 1),
                "K_arith_session": round(k_arith, 1),
                "N_inst_with_bind": n_inst,
                "ratio_vs_bio_per_block": round(bio_k_per_blk_512 / k_per_blk, 2),
                "enc_per_block_MiB": round(enc_blk_b / (1024.0 ** 2), 2),
                "open_per_block_MiB": round(open_blk_b / (1024.0 ** 2), 3),
                "enc_session_GiB": round(enc_step_b / (1024.0 ** 3), 3),
                "enc_session_human": human_bytes(enc_step_b),
                "open_session_MiB": round(open_step_b / (1024.0 ** 2), 3),
                "open_session_human": human_bytes(open_step_b),
                "public_input_session_MiB": round(pub_step_b / (1024.0 ** 2), 2),
                "opening_comm_t3_MiB": round(comm_t3 / (1024.0 ** 2), 3),
                "opening_comm_t3_human": human_bytes(comm_t3),
                "opening_comm_t4_MiB": round(comm_t4 / (1024.0 ** 2), 3),
                "opening_comm_t5_MiB": round(comm_t5 / (1024.0 ** 2), 3),
                "lambda_loc_target_bits": lam_target,
            }
        )

        soundness_rows.append(
            {
                "profile": sw["profile"],
                "scope": sw["scope"],
                "N": sw["N"],
                "d_ZK": 512,
                "n_q": N_Q,
                "blocks": round(blks, 2),
                "K_arith_counted": int(round(k_arith)),
                "N_inst_verified_with_bind": n_inst,
                "union_bound_loss_bits": log2_loss,
                "lambda_loc_target_bits": lam_target,
                "slack_bits": SOUNDNESS_SLACK,
            }
        )

    # Append BioZKFHE Supp Table V reference rows (FaceNet n=3 N=100k -> M=5, K_m=16320)
    for bio_name, bio_N, bio_M in [
        ("BioZKFHE_FaceNet_n3_N100k_Ref", 100_000, 5),
        ("BioZKFHE_FaceNet_n1_N100k_Ref", 100_000, 13),
    ]:
        bio_n_inst = bio_M * (bio_k_per_blk_512 + 1)
        log2_b, lam_b = soundness_target(bio_n_inst)
        soundness_rows.append(
            {
                "profile": bio_name,
                "scope": "biozkfhe_reference",
                "N": bio_N,
                "d_ZK": 512,
                "n_q": N_Q,
                "blocks": bio_M,
                "K_arith_counted": bio_M * bio_k_per_blk_512,
                "N_inst_verified_with_bind": bio_n_inst,
                "union_bound_loss_bits": log2_b,
                "lambda_loc_target_bits": lam_b,
                "slack_bits": SOUNDNESS_SLACK,
            }
        )

    write_csv(b4_dir / "b4_footprint_per_session.csv", session_rows)
    write_csv(b4_dir / "b4_soundness_accounting.csv", soundness_rows)

    # -------------------------------------------------------------------------
    # 7. Generate b4_e2e_breakdown.csv (4D / BioZKFHE Fig. 8 dual-panel data)
    # -------------------------------------------------------------------------
    e2e_rows: list[dict[str, Any]] = []

    def build_e2e_row(
        profile: str,
        scope: str,
        N: int,
        blocks: float,
        layers: float,
        dp_plan_ms: float,
        client_enc_wall_ms: float,
        client_enc_total_ms: float,
        dbcs_asm_ms: float,
        dbcs_core_ms: float,
        dbcs_srv_ms: float,
        fold_5mem_ms: float,
        asm_ops: float,
        mul_ops: float,
        acc_ops: float,
        n_inst_total: float,
        calib_key: str,
    ) -> dict[str, Any]:
        # Scheme 2 Committee Decryption (5 members run in parallel; each member uses 32 physical cores)
        member_fold_ms = fold_5mem_ms / 5.0
        member_mask_1c_ms = N * per_agent_mask_ms
        member_mask_32c_ms = max(per_agent_mask_ms, member_mask_1c_ms / COMMITTEE_CORES)
        scheme2_r1_wall_ms = member_fold_ms + member_mask_32c_ms + client_combine_r1_ms
        scheme2_r2_wall_ms = member_fold_ms + member_mask_32c_ms + client_combine_r2_ms
        scheme2_r1_1c_ms = member_fold_ms + member_mask_1c_ms + client_combine_r1_ms

        low_latency_total_ms = dp_plan_ms + client_enc_wall_ms + dbcs_srv_ms + scheme2_r1_wall_ms

        p64_cal_s, v64_cal_s, p64_burst_s, p1_s = calibrated_predict_s(asm_ops, mul_ops, acc_ops, "asm_f16", "acc_c2")
        if calib_key and calib_key in calib_map:
            prove_s = float(calib_map[calib_key]["total_prove_wall_s"])
            verify_s = float(calib_map[calib_key]["total_verify_wall_s"])
            proof_mode = "measured_4limb_64w"
        else:
            prove_s = p64_cal_s
            verify_s = v64_cal_s
            proof_mode = "calibrated_4limb_64w"

        dominant_total_s = prove_s + verify_s
        e2e_total_s = (low_latency_total_ms / 1000.0) + dominant_total_s

        return {
            "profile": profile,
            "scope": scope,
            "N": N,
            "blocks": round(blocks, 2),
            "active_layers": round(layers, 2),
            "N_inst_with_bind": int(round(n_inst_total)),
            "dp_plan_ms": round(dp_plan_ms, 4),
            "client_enc_wall_ms": round(client_enc_wall_ms, 2),
            "client_enc_total_ms": round(client_enc_total_ms, 2),
            "dbcs_asm_ms": round(dbcs_asm_ms, 2),
            "dbcs_core_ms": round(dbcs_core_ms, 2),
            "dbcs_srv_ms": round(dbcs_srv_ms, 2),
            "scheme2_member_fold_ms": round(member_fold_ms, 2),
            "scheme2_member_mask_32c_ms": round(member_mask_32c_ms, 2),
            "scheme2_member_mask_1c_ms": round(member_mask_1c_ms, 2),
            "scheme2_client_combine_r1_ms": round(client_combine_r1_ms, 3),
            "scheme2_dec_r1_wall_ms": round(scheme2_r1_wall_ms, 2),
            "scheme2_dec_r2_wall_ms": round(scheme2_r2_wall_ms, 2),
            "scheme2_dec_r1_1c_ms": round(scheme2_r1_1c_ms, 2),
            "low_latency_total_ms": round(low_latency_total_ms, 2),
            "rvsa_prove_64w_s": round(prove_s, 3),
            "rvsa_verify_64w_s": round(verify_s, 4),
            "rvsa_prove_burst_s": round(p64_burst_s, 3),
            "rvsa_prove_1w_est_s": round(p1_s, 2),
            "dominant_total_s": round(dominant_total_s, 3),
            "e2e_total_s": round(e2e_total_s, 3),
            "prove_share_pct": round(prove_s / e2e_total_s * 100.0, 2),
            "verify_share_pct": round(verify_s / e2e_total_s * 100.0, 3),
            "low_latency_share_pct": round((low_latency_total_ms / 1000.0) / e2e_total_s * 100.0, 2),
            "proof_exec_mode": proof_mode,
        }

    for ds in static_order:
        b3r = b3_static_dbcs[ds]
        s = static_ops_map[ds]
        blks = int(s["active_blocks"])
        asm_ops = int(s["v11_f16_asm_ops"])
        mul_ops = int(s["mul_ops"])
        acc_ops = int(s["acc_ops"])
        n_inst = (asm_ops + mul_ops + acc_ops) * 64 + blks

        e2e_rows.append(
            build_e2e_row(
                profile=ds,
                scope="static_step",
                N=int(b3r["N"]),
                blocks=blks,
                layers=int(s["active_layers"]),
                dp_plan_ms=float(b3r["plan_or_dp_ms"]),
                client_enc_wall_ms=float(b3r["client_enc_per_agent_ms"]),
                client_enc_total_ms=float(b3r["client_enc_total_ms"]),
                dbcs_asm_ms=float(b3r["srv_asm_ms"]),
                dbcs_core_ms=float(b3r["srv_core_ms"]),
                dbcs_srv_ms=float(b3r["srv_total_ms"]),
                fold_5mem_ms=float(b3r["scheme2_fold_5mem_ms"]),
                asm_ops=asm_ops,
                mul_ops=mul_ops,
                acc_ops=acc_ops,
                n_inst_total=n_inst,
                calib_key=f"{ds}_v11_f16",
            )
        )

    for ds_name, da in dyn_step_agg.items():
        T = da["T"]
        N = da["N"]
        sr = da["sum_row"]
        e2e_rows.append(
            build_e2e_row(
                profile=f"{ds_name}_avg_step",
                scope="dynamic_avg_step",
                N=N,
                blocks=da["avg_active_blocks"],
                layers=da["avg_active_layers"],
                dp_plan_ms=float(sr["total_dp_plan_ms"]) / T,
                client_enc_wall_ms=float(sr["total_client_enc_ms"]) / (T * N),
                client_enc_total_ms=float(sr["total_client_enc_ms"]) / T,
                dbcs_asm_ms=float(sr["total_srv_asm_ms"]) / T,
                dbcs_core_ms=float(sr["total_srv_core_ms"]) / T,
                dbcs_srv_ms=float(sr["total_srv_ms"]) / T,
                fold_5mem_ms=float(sr["total_fold_5mem_ms"]) / T,
                asm_ops=da["tot_v11_f16_asm"] / T,
                mul_ops=da["tot_mul"] / T,
                acc_ops=da["tot_acc"] / T,
                n_inst_total=da["avg_v11_inst"],
                calib_key="",
            )
        )

    write_csv(b4_dir / "b4_e2e_breakdown.csv", e2e_rows)

    # Finalize audit status
    audit["all_passed"] = all(c["pass"] for c in audit["checks"].values())
    audit["scheme2_config_a_constants"] = {
        "per_agent_mask_smudge_ms": round(per_agent_mask_ms, 4),
        "client_combine_r2_ms": round(client_combine_r2_ms, 4),
        "client_combine_r1_ms": round(client_combine_r1_ms, 4),
        "committee_physical_cores_assumed": COMMITTEE_CORES,
    }

    audit_path = b4_dir / "b4_consistency_audit.json"
    with audit_path.open("w", encoding="utf-8") as f:
        json.dump(audit, f, indent=2)

    # -------------------------------------------------------------------------
    # 8. Print concise terminal summary for immediate inspection
    # -------------------------------------------------------------------------
    print("=" * 96)
    print("[B4 + B5 Consistency Audit & End-to-End Summary]")
    print(f"  All cross-round checks passed : {audit['all_passed']}")
    print(f"  4-limb 64w sustained factor   : prove={rho_prove_sustained:.4f}x "
          f"(max rel err={max_calib_rel_err_pct:.2f}%), verify={rho_verify_sustained:.4f}x")
    print("=" * 96)
    print(f"{'Profile':<26} {'N':>5} {'Blks':>6} {'N_inst':>8} "
          f"{'Enc(ms)':>8} {'DBCS(ms)':>9} {'Dec(ms)':>8} "
          f"{'Prove(s)':>9} {'Ver(s)':>7} {'E2E(s)':>9}  Mode")
    print("-" * 114)
    for r in e2e_rows:
        print(
            f"{r['profile']:<26} {r['N']:>5} {r['blocks']:>6} {r['N_inst_with_bind']:>8} "
            f"{r['client_enc_wall_ms']:>8.2f} {r['dbcs_srv_ms']:>9.2f} {r['scheme2_dec_r1_wall_ms']:>8.2f} "
            f"{r['rvsa_prove_64w_s']:>9.2f} {r['rvsa_verify_64w_s']:>7.3f} {r['e2e_total_s']:>9.2f}  "
            f"{r['proof_exec_mode']}"
        )
    print("=" * 114)
    print("[SAVED] b4_v10_vs_v11_ablation.csv")
    print("[SAVED] b4_footprint_per_block.csv")
    print("[SAVED] b4_footprint_per_session.csv")
    print("[SAVED] b4_soundness_accounting.csv")
    print("[SAVED] b4_e2e_breakdown.csv")
    print("[SAVED] b4_consistency_audit.json")
    return 0 if audit["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())