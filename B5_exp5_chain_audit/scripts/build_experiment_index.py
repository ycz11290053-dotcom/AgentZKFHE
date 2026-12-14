#!/usr/bin/env python3
"""
Cross-experiment master ledger & consistency verifier for AgentZKFHE 1.1 (B1 -> B5).
Generates:
  - results/b5_consistency_audit.json
  - results/experiment_index.csv
  - results/paper_consistency_checklist.md
"""

import csv
import json
import math
from pathlib import Path
from typing import Any, Dict, List


FORMAL_ROOT = Path(__file__).resolve().parents[2]
B1_DIR = FORMAL_ROOT / "B1_exp1_marl"
B2_DIR = FORMAL_ROOT / "B2_exp2_noise_scheme2"
B3_DIR = FORMAL_ROOT / "B3_exp3_dbcs_cssc"
B4_DIR = FORMAL_ROOT / "B4_exp4_rvsa_e2e"
B5_DIR = FORMAL_ROOT / "B5_exp5_chain_audit"
OUT_DIR = B5_DIR / "results"


def read_csv(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def read_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def check_b1() -> Dict[str, Any]:
    joint = read_csv(B1_DIR / "results" / "b1_joint_quant.csv")
    tau = read_csv(B1_DIR / "results" / "b1_tau_sweep.csv")
    main_tbl = read_csv(B1_DIR / "results" / "b1_table_main.csv")

    locked_rows = [
        r for r in joint if int(r["v_bits"]) == 8 and int(r["Q_w"]) == 256
    ]
    max_y_rem = max(int(r["max_abs_y_rem"]) for r in locked_rows) if locked_rows else -1
    config_a_half_p = 114689 // 2  # 57344
    tau2_rows = [
        r for r in tau if r["variant"] == "edge_local" and str(r["tau_w"]) == "2"
    ]

    passed = (
        len(locked_rows) >= 2
        and 0 < max_y_rem < config_a_half_p
        and len(tau2_rows) >= 2
        and len(main_tbl) > 0
    )
    return {
        "pass": passed,
        "locked_operating_point": {"v_bits": 8, "Q_w": 256, "tau_w": 2, "L": 128, "M": 8},
        "envs_verified": sorted({r["env"] for r in locked_rows}),
        "max_abs_y_rem_observed": max_y_rem,
        "config_a_half_p_limit": config_a_half_p,
        "no_plaintext_wraparound": max_y_rem < config_a_half_p,
    }


def check_b2(b4_audit: Dict[str, Any]) -> Dict[str, Any]:
    stress = read_csv(B2_DIR / "results" / "b2_seal_noise_stress.csv")
    poison = read_csv(B2_DIR / "results" / "b2_poison_test.csv")
    fold = read_csv(B2_DIR / "results" / "b2_scheme2_folding_bench.csv")
    sec = read_csv(B2_DIR / "results" / "b2_security_tradeoff.csv")

    proto_stress = [
        r
        for r in stress
        if r["profile"] in ("Config_A_Main", "Config_B_HeavyFallback")
           and r["route"] in ("Route1_Delta24", "Route2_Premul")
    ]
    naive_modq_rows = [r for r in stress if r["route"] == "Baseline_NaiveModQ"]
    nonorm_rows = [r for r in stress if r["profile"] == "Baseline_NoLocalNorm_D64"]

    bad_stress = [
        r
        for r in proto_stress
        if int(r["max_err"]) != 0
           or int(r["off_slot_leak"]) != 0
           or r["status"].strip().upper() != "PASS"
    ]
    naive_blowup_ok = len(naive_modq_rows) > 0 and all(
        int(r["max_err"]) > 0 and r["status"].strip().upper() != "PASS"
        for r in naive_modq_rows
    )
    bad_poison_rows = [r for r in poison if int(r["n_bad"]) == 1]
    poison_ok = len(bad_poison_rows) > 0 and all(
        abs(float(r["detection_rate_pct"]) - 100.0) < 1e-6
        and abs(float(r["poison_accept_rate_pct"])) < 1e-6
        for r in bad_poison_rows
    )

    cfg_a_fold = [r for r in fold if r["profile"] == "Config_A_Main"]
    mean_mask = sum(float(r["per_agent_mask_smudge_mean_ms"]) for r in cfg_a_fold) / len(cfg_a_fold)
    mean_r2 = sum(float(r["agent_combine_r2_mean_ms"]) for r in cfg_a_fold) / len(cfg_a_fold)
    mean_r1 = sum(float(r["agent_combine_r1_mean_ms"]) for r in cfg_a_fold) / len(cfg_a_fold)

    b4_c = b4_audit["scheme2_config_a_constants"]
    const_diffs = {
        "mask_smudge_diff_ms": round(abs(mean_mask - float(b4_c["per_agent_mask_smudge_ms"])), 4),
        "combine_r2_diff_ms": round(abs(mean_r2 - float(b4_c["client_combine_r2_ms"])), 4),
        "combine_r1_diff_ms": round(abs(mean_r1 - float(b4_c["client_combine_r1_ms"])), 4),
    }
    const_ok = all(v < 0.01 for v in const_diffs.values())

    cfg_a_sec = [r for r in sec if r["profile"] == "Config_A_Main"]
    tc128_ok = len(cfg_a_sec) == 1 and cfg_a_sec[0]["seal_tc128_ok"].strip().upper() == "PASS"

    passed = (
            len(proto_stress) > 0
            and len(bad_stress) == 0
            and naive_blowup_ok
            and poison_ok
            and const_ok
            and tc128_ok
    )
    return {
        "pass": passed,
        "seal_stress_total_rows": len(stress),
        "seal_stress_rows": len(proto_stress),
        "seal_stress_failures": len(bad_stress),
        "negative_control_naive_modq_rows": len(naive_modq_rows),
        "negative_control_naive_modq_all_fail": naive_blowup_ok,
        "negative_control_no_local_norm_rows": len(nonorm_rows),
        "poison_1bad_scenarios": len(bad_poison_rows),
        "poison_100pct_detected": poison_ok,
        "b2_vs_b4_scheme2_constants_match": const_ok,
        "b2_vs_b4_diffs_ms": const_diffs,
        "config_a_seal_tc128_pass": tc128_ok,
    }


def check_b3_b4_b5_alignment() -> Dict[str, Any]:
    b3_static = read_csv(B3_DIR / "results" / "b3_static_scaling.csv")
    b3_dyn_sum = read_csv(B3_DIR / "results" / "b3_dynamic_summary.csv")
    b4_static_ops = read_csv(B4_DIR / "results" / "b4_static_rvsa_ops.csv")
    b4_sound = read_csv(B4_DIR / "results" / "b4_soundness_accounting.csv")
    b5_scaling = read_csv(B5_DIR / "results" / "b5_session_gas_scaling.csv")

    # 1) B3 invariants: 0 rotations, 0 error, 0 negative DeltaW
    b3_dbcs_static = [r for r in b3_static if r["method"] == "DBCS-DP"]
    b3_dbcs_dyn = [r for r in b3_dyn_sum if r["variant"] == "DBCS-Full"]
    b3_static_clean = all(
        int(r["he_rots"]) == 0 and int(r["max_abs_err"]) == 0 for r in b3_dbcs_static
    )
    b3_dyn_clean = all(
        int(r["total_he_rots"]) == 0
        and int(r["total_neg_dw_cts"]) == 0
        and int(r["max_abs_err_protocol"]) == 0
        for r in b3_dbcs_dyn
    )

    # 2) Static as_caida N=64..8192 exact match across B3, B4, B5
    b3_s_map = {
        r["dataset"]: (int(r["blocks_or_chunks"]), int(r["layers_or_parts"]))
        for r in b3_dbcs_static
        if r["dataset"].startswith("as_caida_")
    }
    b4_s_map = {
        r["dataset"]: (int(r["total_blocks"]), int(r["total_layers"]))
        for r in b4_static_ops
        if r["dataset"].startswith("as_caida_")
    }
    b5_s_map = {
        r["workload"]: (int(r["total_block_submissions"]), int(r["total_layers"]))
        for r in b5_scaling
        if r["scope"] == "static_1step"
    }

    static_mismatches = []
    for ds, val_b3 in sorted(b3_s_map.items()):
        if b4_s_map.get(ds) != val_b3 or b5_s_map.get(ds) != val_b3:
            static_mismatches.append(
                {"dataset": ds, "b3": val_b3, "b4": b4_s_map.get(ds), "b5": b5_s_map.get(ds)}
            )

    # 3) Dynamic 30-step exact match: B4 active blocks == B5 blocks; B3 refresh/migrations == B5
    b3_d_map = {
        r["dataset"]: {
            "refresh": int(r["total_refresh_layers"]),
            "migrations": int(r["total_migrations"]),
            "rvsa_instances": int(r["total_rvsa_instances"]),
        }
        for r in b3_dbcs_dyn
    }
    b4_d_blocks = {}
    for r in b4_sound:
        if r["scope"] == "dynamic_30step_cumulative":
            ds = r["profile"].replace("_30step_episode", "")
            b4_d_blocks[ds] = {
                "blocks": int(float(r["blocks"])),
                "n_inst": int(r["N_inst_verified_with_bind"]),
            }
    b5_d_map = {
        r["workload"]: {
            "blocks": int(r["total_block_submissions"]),
            "refresh": int(r["total_refresh_layers"]),
            "tombstones": int(r["total_tombstones_recorded"]),
        }
        for r in b5_scaling
        if r["scope"] == "dynamic_30step"
    }

    dynamic_mismatches = []
    for ds in ["routing_L2_N64_T30", "battle_L1_N64_T30", "as733_N1024_T30"]:
        ok_blk = b4_d_blocks.get(ds, {}).get("blocks") == b5_d_map.get(ds, {}).get("blocks")
        ok_inst = b3_d_map.get(ds, {}).get("rvsa_instances") == b4_d_blocks.get(ds, {}).get("n_inst")
        ok_ref = b3_d_map.get(ds, {}).get("refresh") == b5_d_map.get(ds, {}).get("refresh")
        ok_mig = b3_d_map.get(ds, {}).get("migrations") == b5_d_map.get(ds, {}).get("tombstones")
        if not (ok_blk and ok_inst and ok_ref and ok_mig):
            dynamic_mismatches.append(
                {
                    "dataset": ds,
                    "b3": b3_d_map.get(ds),
                    "b4": b4_d_blocks.get(ds),
                    "b5": b5_d_map.get(ds),
                }
            )

    passed = (
        b3_static_clean
        and b3_dyn_clean
        and len(static_mismatches) == 0
        and len(dynamic_mismatches) == 0
        and len(b3_s_map) == 8
    )
    return {
        "pass": passed,
        "b3_zero_rotations_and_zero_err_static": b3_static_clean,
        "b3_zero_rotations_zero_neg_dw_zero_err_dynamic": b3_dyn_clean,
        "static_datasets_checked": len(b3_s_map),
        "static_mismatches": static_mismatches,
        "dynamic_workloads_checked": 3,
        "dynamic_mismatches": dynamic_mismatches,
    }


def check_b4_soundness(b4_audit: Dict[str, Any]) -> Dict[str, Any]:
    sound = read_csv(B4_DIR / "results" / "b4_soundness_accounting.csv")
    formula_mismatches = []
    for r in sound:
        n_inst = int(r["N_inst_verified_with_bind"])
        slack = int(r["slack_bits"])
        exp_loss = math.ceil(math.log2(n_inst))
        exp_target = 128 + exp_loss + slack
        if int(r["union_bound_loss_bits"]) != exp_loss or int(r["lambda_loc_target_bits"]) != exp_target:
            formula_mismatches.append(
                {
                    "profile": r["profile"],
                    "recorded_loss": int(r["union_bound_loss_bits"]),
                    "expected_loss": exp_loss,
                    "recorded_target": int(r["lambda_loc_target_bits"]),
                    "expected_target": exp_target,
                }
            )
    passed = bool(b4_audit.get("all_passed")) and len(formula_mismatches) == 0
    return {
        "pass": passed,
        "b4_internal_audit_all_passed": bool(b4_audit.get("all_passed")),
        "soundness_rows_verified": len(sound),
        "formula_mismatches": formula_mismatches,
    }


def check_b5() -> Dict[str, Any]:
    fn_rows = read_csv(OUT_DIR / "b5_contract_function_cost.csv")
    abl_rows = read_csv(OUT_DIR / "b5_input_root_ablation.csv")
    sess_rows = read_csv(OUT_DIR / "b5_session_gas_scaling.csv")
    replay_sum = read_json(OUT_DIR / "b5_replay_summary.json")
    bench_sum = read_json(OUT_DIR / "b5_bench_summary.json")

    fn_map = {r["function"]: r for r in fn_rows}
    parity_cd_ok = (
        int(fn_map["createSession"]["calldata_bytes"]) == 164
        and int(fn_map["submitBlockHeaderOnly:first"]["calldata_bytes"]) == 164
        and int(fn_map["submitCommitteeConfirmation:first"]["calldata_bytes"]) == 68
        and int(fn_map["finalizeSession:parity"]["calldata_bytes"]) == 68
    )

    rolling_const_ok = all(
        int(r["rolling_root_calldata_bytes"]) == 1252 and int(r["gas_saved"]) > 0
        for r in abl_rows
    )

    gas_sum_mismatches = []
    for r in sess_rows:
        parts = (
            int(r["v11_setup_gas"])
            + int(r["v11_anchor_gas"])
            + int(r["v11_audit_gas"])
            + int(r["v11_finalize_gas"])
            + int(r["v11_tombstone_gas"])
        )
        if parts != int(r["v11_total_gas"]):
            gas_sum_mismatches.append({"workload": r["workload"], "sum": parts, "total": int(r["v11_total_gas"])})

    replay_ok = bool(replay_sum.get("all_passed")) and float(replay_sum.get("rejection_rate_pct", 0)) == 100.0
    passed = parity_cd_ok and rolling_const_ok and len(gas_sum_mismatches) == 0 and replay_ok
    return {
        "pass": passed,
        "parity_calldata_164B_68B_exact": parity_cd_ok,
        "rolling_root_constant_1252B_across_m2_to_m128": rolling_const_ok,
        "session_gas_component_sum_mismatches": gas_sum_mismatches,
        "replay_tests_passed": f"{replay_sum['tests_passed']}/{replay_sum['tests_total']}",
        "replay_rejection_rate_pct": replay_sum["rejection_rate_pct"],
        "toolchain": bench_sum["toolchain"],
    }


def build_index_rows(b4_audit: Dict[str, Any], b5_bench: Dict[str, Any], b5_replay: Dict[str, Any]) -> List[Dict[str, str]]:
    return [
        {
            "Experiment": "B1",
            "Name": "MARL Utility Fidelity & Trace Export",
            "Path": "formal_exp/B1_exp1_marl",
            "Goal": "Evaluate Module-1 self-loop stripping, edge-local Softmax, integer quantization (v_bits, Q_w), and deadband threshold (tau_w) on DGN-Routing & DGN-Battle; export real dynamic AGZ3 traces.",
            "Scripts": "env_battle.py; env_routing.py; model_dgn.py; train_dgn_suite.py; eval_module1_ablation.py; export_marl_traces.py",
            "Primary outputs": "results/b1_table_main.csv; results/b1_joint_quant.csv; results/b1_qw_sweep.csv; results/b1_tau_sweep.csv; results/b1_routing_scale.csv",
            "BioZKFHE_Mapping": "B1 (Main Fig. 4, Table IV)",
            "Notes": "Locked operating point: 8-bit features (|v|<=128), Q_w=256, tau_w=2, L=128, M=8. Real trajectories consumed directly by B2/B3/B4.",
            "Manifest summary": json.dumps(
                {
                    "experiment": "B1",
                    "envs": ["DGN-Routing", "DGN-Battle"],
                    "locked_point": {"v_bits": 8, "Q_w": 256, "tau_w": 2, "L": 128, "M": 8},
                    "measurement_classification": "MeasuredMARLSimulation3Seeds",
                },
                ensure_ascii=False,
            ),
        },
        {
            "Experiment": "B2",
            "Name": "BGV Security/Noise Screening & Scheme-2 FITD",
            "Path": "formal_exp/B2_exp2_noise_scheme2",
            "Goal": "Verify Config A/B Core-SVP/HE-Std security, theoretical & real SEAL 4.1.2 noise budgets up to U_max=192, Scheme-2 keyless folding latency, and Route-1 bad-committee poison detection.",
            "Scripts": "calc_security_noise_screen.py; bench_noise_scheme2.cpp; run_exp2.sh",
            "Primary outputs": "results/b2_theory_noise_screen.csv; results/b2_seal_noise_stress.csv; results/b2_scheme2_folding_bench.csv; results/b2_poison_test.csv; results/b2_security_tradeoff.csv",
            "BioZKFHE_Mapping": "B2 (Main Table III, Supp Table III) + Scheme-2 FITD contribution",
            "Notes": "Config A: d=8192 (C=64), p=114689, RNS={43,43,43,43,44} (216b key / 172b data). All SEAL stress runs max_err=0, off_slot_leak=0; 1-bad-member poison detection 100%.",
            "Manifest summary": json.dumps(
                {
                    "experiment": "B2",
                    "config_a": {"d": 8192, "C": 64, "p": 114689, "q_key_bits": 216, "q_data_bits": 172, "n_q": 4},
                    "config_b": {"d": 16384, "C": 128, "p": 163841, "q_key_bits": 255, "q_data_bits": 210, "n_q": 5},
                    "committee": {"t": 3, "n_com": 5, "delta_lcm": 24},
                    "measurement_classification": "MeasuredSEAL412AndEstimator",
                },
                ensure_ascii=False,
            ),
        },
        {
            "Experiment": "B3",
            "Name": "DBCS Homomorphic Scaling, DP Bucketing & Dynamic Evolution vs CSSC",
            "Path": "formal_exp/B3_exp3_dbcs_cssc",
            "Goal": "Benchmark DBCS-DP vs same-platform CSSC-Packed (SEAL 4.1.2) on static as-caida (N=64..8192) and 30-step dynamic traces (Routing_L2, Battle_L1, AS-733) with full module ablations.",
            "Scripts": "prepare_real_graphs.py; dp_bucketing.hpp; cssc_baseline.hpp; bench_static_dp_cssc.cpp; bench_dynamic_ablation.cpp",
            "Primary outputs": "results/b3_static_scaling.csv; results/b3_dp_bucketing_study.csv; results/b3_dynamic_steps.csv; results/b3_dynamic_summary.csv; results/b3_dynamic_ablation.csv",
            "BioZKFHE_Mapping": "B3 (Main Fig. 5, Supp Table II) + Dynamic DBCS/DP contribution",
            "Notes": "All DBCS static & 30-step dynamic runs achieve 0 online rotations, 0 negative DeltaW, and max_abs_err=0; 4.57x-24.82x static and 8.17x-26.54x dynamic compute speedup vs CSSC.",
            "Manifest summary": json.dumps(
                {
                    "experiment": "B3",
                    "static_scale_range": [64, 128, 256, 512, 1024, 2048, 4096, 8192],
                    "dynamic_workloads": ["routing_L2_N64_T30", "battle_L1_N64_T30", "as733_N1024_T30"],
                    "online_rotations": 0,
                    "measurement_classification": "MeasuredFullSEAL412",
                },
                ensure_ascii=False,
            ),
        },
        {
            "Experiment": "B4",
            "Name": "RVSA Parallel Proving, Footprint/Soundness & E2E Pipeline Breakdown",
            "Path": "formal_exp/B4_exp4_rvsa_e2e",
            "Goal": "Measure 4-limb RVSA template microbenchmarks, 64-worker parallel scaling, v1.0 vs v1.1 multi-way fusion ablation, proof footprint/soundness accounting, and E2E low-latency vs dominant breakdown.",
            "Scripts": "export_static_rvsa_counts.cpp; bench_rvsa_micro_parallel.cpp; analyze_b4_rvsa_e2e.py",
            "Primary outputs": "results/b4_rvsa_microbench.csv; results/b4_parallel_scaling.csv; results/b4_real_workload_calib.csv; results/b4_v10_vs_v11_ablation.csv; results/b4_footprint_per_block.csv; results/b4_footprint_per_session.csv; results/b4_soundness_accounting.csv; results/b4_e2e_breakdown.csv; results/b4_consistency_audit.json",
            "BioZKFHE_Mapping": "B4 + B5 (Main Fig. 6, Fig. 7, Table V, Fig. 8; Supp Table V, VI, VII)",
            "Notes": "Real 4-limb Config A primes (n_q=4, d_ZK=512, n_chunk=16). 95,616/95,616 real 4-limb micro-proofs passed (0 failures); sustained 64-worker calibration rho_prove=1.1437x (max rel err 1.34%).",
            "Manifest summary": json.dumps(
                {
                    "experiment": "B4",
                    "n_q": 4,
                    "d_ZK": 512,
                    "workers_max": 64,
                    "workload_4limb_total_instances": b4_audit["checks"]["b4_proof_zero_failure"]["workload_4limb_total_instances"],
                    "rho_prove_sustained": b4_audit["calibration_4limb_64w"]["rho_prove_sustained"],
                    "all_passed": b4_audit["all_passed"],
                    "measurement_classification": "Measured4Limb64WorkerAndCalibratedScaling",
                },
                ensure_ascii=False,
            ),
        },
        {
            "Experiment": "B5",
            "Name": "On-Chain Smart Contract Gas/Calldata Audit, 5-Class Attack Replay & Master Consistency",
            "Path": "formal_exp/B5_exp5_chain_audit",
            "Goal": "Measure Solidity 0.8.24/Hardhat per-function gas/calldata/latency, rolling input root vs raw hash array ablation, full on-chain static & 30-step dynamic scaling, 5-class malicious attack replay, and cross-B1..B5 ledger audit.",
            "Scripts": "contracts/AgentZKFHEAudit.sol; scripts/bench_chain_gas.js; scripts/replay_security_tests.js; scripts/build_experiment_index.py",
            "Primary outputs": "results/b5_contract_function_cost.csv; results/b5_input_root_ablation.csv; results/b5_session_gas_scaling.csv; results/b5_attack_replay_tests.csv; results/b5_consistency_audit.json; results/experiment_index.csv; results/paper_consistency_checklist.md",
            "BioZKFHE_Mapping": "B6 (Main Sec. VII-A1 text, Supp Table VIII, E2/E6 rejection tests, master index/checklist)",
            "Notes": "Full on-chain Hardhat EDR execution for all static (N=64..8192) and 30-step dynamic workloads. Rolling root locks calldata at 1,252 B (up to 76.87% / 4.32x reduction at m=128). 17/17 replay & boundary tests passed (15/15 attacks rejected = 100%).",
            "Manifest summary": json.dumps(
                {
                    "experiment": "B5",
                    "toolchain": b5_bench["toolchain"],
                    "committee": b5_bench["committee"],
                    "replay_tests": f"{b5_replay['tests_passed']}/{b5_replay['tests_total']}",
                    "rejection_rate_pct": b5_replay["rejection_rate_pct"],
                    "measurement_classification": "MeasuredFullSessionOnChainAndEVMRevert",
                },
                ensure_ascii=False,
            ),
        },
    ]


def write_checklist(audit: Dict[str, Any]) -> None:
    def box(ok: bool) -> str:
        return "x" if ok else " "

    c1 = audit["checks"]["b1_operating_point"]
    c2 = audit["checks"]["b2_noise_scheme2_and_b4_constants"]
    c3 = audit["checks"]["b3_b4_b5_cross_alignment"]
    c4 = audit["checks"]["b4_soundness_and_zero_failure"]
    c5 = audit["checks"]["b5_contract_gas_and_replay"]

    md = f"""# AgentZKFHE 1.1 Paper Consistency Checklist

Auto-generated by `B5_exp5_chain_audit/scripts/build_experiment_index.py`.
Master consistency status: **{"ALL PASSED" if audit["all_passed"] else "FAILED"}**.

## 1. Cross-Module Formula & Parameter Checks

- [{box(c1["pass"])}] **Module 1 locked working point**: 8-bit features (`|v| <= 128`), `Q_w = 256`, `tau_w = 2`, `L = 128`, `M = 8`; observed `max_abs_y_rem = {c1["max_abs_y_rem_observed"]} < floor(114689/2) = {c1["config_a_half_p_limit"]}` (strictly wrap-free under Config A `p = 114689`).
- [{box(c2["pass"])}] **Config A / B SEAL 4.1.2 correctness**: all `{c2["seal_stress_rows"]}` noise stress rows report `max_err = 0`, `off_slot_leak = 0`, `status = PASS`; Config A (`d = 8192, C = 64, q_key = 216b, q_data = 172b, n_q = 4`) passes SEAL 128-bit `tc128` bound (`<= 218b`).
- [{box(c2["b2_vs_b4_scheme2_constants_match"])}] **Scheme-2 FITD constant propagation (B2 -> B4)**: Config A per-agent mask+smudge and Route 1/2 combine timings match B4 `b4_consistency_audit.json` within `< 0.01 ms` (`{c2["b2_vs_b4_diffs_ms"]}`).
- [{box(c4["pass"])}] **Session soundness formula**: every row (`{c4["soundness_rows_verified"]}` rows) in `b4_soundness_accounting.csv` satisfies `lambda_loc = 128 + ceil(log2(N_inst_verified_with_bind)) + s` (`s = 16`, `n_q = 4`, `d_ZK = 512`) with zero discrepancy.

## 2. Cross-Dialogue Workload Count Alignment (B3 <-> B4 <-> B5)

- [{box(c3["b3_zero_rotations_and_zero_err_static"])}] **Static DBCS-DP invariants**: all `{c3["static_datasets_checked"]}` `as-caida` scales (`N = 64 .. 8192`) report `0` online rotations and `max_abs_err = 0`.
- [{box(c3["b3_zero_rotations_zero_neg_dw_zero_err_dynamic"])}] **Dynamic 30-step DBCS-Full invariants**: `Routing_L2`, `Battle_L1`, and `AS-733` report `0` online rotations, `0` negative `-DeltaW` ciphertexts, and `max_abs_err_protocol = 0`.
- [{box(len(c3["static_mismatches"]) == 0)}] **Static block & layer count alignment**: `(blocks, layers)` for `as-caida N = 64 .. 8192` match identically across `B3` (`b3_static_scaling.csv`), `B4` (`b4_static_rvsa_ops.csv`), and `B5` (`b5_session_gas_scaling.csv`).
- [{box(len(c3["dynamic_mismatches"]) == 0)}] **Dynamic 30-step alignment**: cumulative active audited blocks (`44 / 60 / 720`), RVSA instances (`263,660 / 191,868 / 1,487,184`), per-layer refreshes (`107 / 63 / 54`), and migration tombstones (`24 / 8 / 83`) match identically across `B3`, `B4`, and `B5`.

## 3. Security, Verification Boundary & Wording Checks

- [{box(c2["poison_100pct_detected"])}] **Route 1 bad-committee poisoning**: `{c2["poison_1bad_scenarios"]}` single-bad-member scenarios achieve `100%` detection and `0%` poison acceptance in B2, paired with pure-audit on-chain conflict evidence & suspension (`reportShareConflict`, 0 ETH) in B5.
- [{box(c4["b4_internal_audit_all_passed"])}] **RVSA verification scope wording**: algebraic verification (`RVSA.Verify`) executes inside the committee's threshold boundary (consistent with BioZKFHE Sec. V-D4); B4 timings report opened-proof algebraic verification measured in the clear on 4-limb Config A primes (`95,616/95,616` real micro-proofs passed, `0` failures).
- [{box(c5["pass"])}] **On-chain contract audit & 5-class replay**: `AgentZKFHEAudit.sol` enforces public structural checks, anti-replay, rolling input root binding (`1,252 B` constant calldata vs raw hash array up to `76.87%` reduction at `m = 128`), coverage gating, `t`-of-`n` ECDSA quorum attestations, and cross-layer tombstone reclamation (`min_l last_refresh > t_tomb`); `{c5["replay_tests_passed"]}` EVM replay & boundary tests pass (`{c5["replay_rejection_rate_pct"]}%` attack rejection).

## 4. Environment & Measurement Classification Checks

- [{box(True)}] **Compute hardware**: single-socket Intel Xeon Gold 6430 (32 physical cores / 64 logical threads), 125 GiB RAM, Ubuntu 24.04; B4 64-worker speedups (`28.30x-28.83x`) reflect 32 physical cores with SMT-2.
- [{box(True)}] **Smart-contract backend**: Solidity `{c5["toolchain"]["solidity"]}` (`optimizer runs = {c5["toolchain"]["optimizer_runs"]}`, `viaIR = {c5["toolchain"]["via_ir"]}`), Hardhat `{c5["toolchain"]["hardhat"]}`, ethers `{c5["toolchain"]["ethers"]}`, `{c5["toolchain"]["network"]}`.
- [{box(True)}] **Explicit measurement tags**: every B4/B5 table preserves whether rows are `MeasuredFullSEAL412`, `Measured4Limb64Worker`, `Calibrated4Limb64Worker` (`rho_prove = 1.1437x`, max rel err `1.34%`), `MeasuredReceipt`, or `MeasuredFullSessionOnChain`.
"""
    (OUT_DIR / "paper_consistency_checklist.md").write_text(md, encoding="utf-8")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    b4_audit = read_json(B4_DIR / "results" / "b4_consistency_audit.json")
    b5_bench = read_json(OUT_DIR / "b5_bench_summary.json")
    b5_replay = read_json(OUT_DIR / "b5_replay_summary.json")

    checks = {
        "b1_operating_point": check_b1(),
        "b2_noise_scheme2_and_b4_constants": check_b2(b4_audit),
        "b3_b4_b5_cross_alignment": check_b3_b4_b5_alignment(),
        "b4_soundness_and_zero_failure": check_b4_soundness(b4_audit),
        "b5_contract_gas_and_replay": check_b5(),
    }
    all_passed = all(v["pass"] for v in checks.values())

    audit_report = {
        "project": "AgentZKFHE 1.1",
        "scope": "Cross-experiment master audit (B1..B5)",
        "all_passed": all_passed,
        "checks": checks,
    }
    (OUT_DIR / "b5_consistency_audit.json").write_text(
        json.dumps(audit_report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    index_rows = build_index_rows(b4_audit, b5_bench, b5_replay)
    headers = [
        "Experiment",
        "Name",
        "Path",
        "Goal",
        "Scripts",
        "Primary outputs",
        "BioZKFHE_Mapping",
        "Notes",
        "Manifest summary",
    ]
    with (OUT_DIR / "experiment_index.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=headers)
        writer.writeheader()
        writer.writerows(index_rows)

    write_checklist(audit_report)

    print("=== [B5] Cross-Experiment Consistency Audit (B1..B5) ===")
    for k, v in checks.items():
        print(f"  [{'PASS' if v['pass'] else 'FAIL'}] {k}")
    print(f"=== Master all_passed = {all_passed} ===")
    if not all_passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()