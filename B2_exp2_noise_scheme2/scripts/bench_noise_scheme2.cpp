#include "mini_json.hpp"
#include "scheme2_core.hpp"

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <vector>

using namespace seal;
using namespace agentzkfhe;
namespace fs = std::filesystem;

// ---------------------------------------------------------------------------
// Data Structures
// ---------------------------------------------------------------------------

struct LayerWorkload {
    std::string name;
    int N = 0, L = 128, M = 8, head_dim = 16, Q_w = 256;
    std::size_t w_k = 2;
    std::size_t H_k = 8;
    std::vector<std::vector<std::int64_t>> v_int;                        // [N][L]
    std::vector<std::vector<int>> remote_neighbors;                      // [N][deg]
    std::vector<std::vector<std::vector<std::int64_t>>> remote_weights;  // [N][deg][M]
    std::vector<std::vector<std::int64_t>> y_rem_gt;                     // [N][L]
};

struct SealProfile {
    std::string name;
    std::size_t d;
    std::uint64_t p;
    std::vector<int> modulus_bits;
};

struct PackedBlockPlain {
    std::vector<int> agents;
    std::size_t w_k = 2;
    std::size_t H_k = 8;
    int hotspot_src = 0;
    int hotspot_refs = 0;
    std::size_t test_idx = 0;
    int test_agent = 0;
    std::int64_t test_max_abs_y = 0;
    std::vector<std::vector<std::int64_t>> W_plain;
    std::vector<std::vector<std::int64_t>> X_reg_plain;
    std::vector<std::vector<std::int64_t>> M_hot_plain;
    std::vector<bool> layer_has_hot;
    std::vector<std::int64_t> hot_full_plain;
};

struct StressRow {
    std::string workload;
    std::string profile;
    std::size_t d;
    std::uint64_t p;
    int q_key_bits;
    int q_data_bits;
    std::string track;
    int u_max;
    std::size_t w_k;
    std::size_t H_k;
    std::string route;
    std::string subset;
    int seal_budget_ctS;
    int inner_noise_bits;
    int smudge_bits;
    int total_noise_bits;
    int margin_bits;
    std::int64_t max_err;
    std::int64_t off_slot_leak;
    double comp_ms;
    std::string status;
};

struct UCurveRow {
    std::string workload;
    std::string profile;
    std::string track;
    int u_steps;
    int q_data_bits;
    int seal_budget_W0;
    int seal_budget_ctS;
    int inner_noise_bits;
    int r2_total_bits;
    int r2_margin_bits;
    std::int64_t r2_max_err;
    int r1_total_bits;
    int r1_margin_bits;
    std::int64_t r1_max_err;
};

struct FoldingBenchRow {
    std::string profile;
    std::size_t d;
    int q_data_bits;
    int limbs;
    std::size_t w_k;
    std::size_t agents_per_block;
    double public_c0_fold_ms;
    double member_block_fold_mean_ms;
    double member_block_fold_std_ms;
    double all5_block_fold_ms;
    double per_agent_mask_smudge_mean_ms;
    double per_agent_mask_smudge_std_ms;
    double agent_combine_r2_mean_ms;
    double agent_combine_r1_mean_ms;
    std::size_t share_raw_bytes;
    std::size_t share_packed_bytes;
    double downlink_r2_3shares_KB;
    double downlink_r1_5shares_KB;
};

struct PoisonRow {
    std::string profile;
    std::string scenario;
    int n_bad;
    int trials;
    int anomaly_detected;
    int culprit_identified;
    int consensus_recovered;
    int poison_accepted;
    double detection_rate_pct;
    double recovery_rate_pct;
    double poison_accept_rate_pct;
};

// ---------------------------------------------------------------------------
// Workload Loaders
// ---------------------------------------------------------------------------

static LayerWorkload load_real_trace(
    const std::string &path,
    const std::string &workload_name,
    const std::string &layer_key) {
    auto root = mini_json::parse_file(path);
    const auto &ts = root["timesteps"];

    // Pick the timestep with largest max|y_rem_gt| to stress-test the hardest real snapshot
    std::size_t best_t = 0;
    std::int64_t best_y = -1;
    for (std::size_t t = 0; t < ts.size(); ++t) {
        const auto &lt = ts[t][layer_key];
        std::int64_t cur_max = 0;
        const auto &ymat = lt["y_rem_gt"];
        for (std::size_t i = 0; i < ymat.size(); ++i) {
            for (std::size_t c = 0; c < ymat[i].size(); ++c) {
                cur_max = std::max<std::int64_t>(
                    cur_max, std::abs(static_cast<std::int64_t>(ymat[i][c].as_int())));
            }
        }
        if (cur_max > best_y) {
            best_y = cur_max;
            best_t = t;
        }
    }

    const auto &lt = ts[best_t][layer_key];
    LayerWorkload wl;
    wl.name = workload_name;
    wl.N = static_cast<int>(lt["N"].as_int());
    wl.L = static_cast<int>(lt["L"].as_int());
    wl.M = static_cast<int>(lt["M"].as_int());
    wl.head_dim = wl.L / wl.M;
    wl.Q_w = static_cast<int>(lt["Q_w"].as_int());
    wl.w_k = 2;
    wl.H_k = 8;

    wl.v_int.resize(wl.N, std::vector<std::int64_t>(wl.L));
    wl.y_rem_gt.resize(wl.N, std::vector<std::int64_t>(wl.L));
    wl.remote_neighbors.resize(wl.N);
    wl.remote_weights.resize(wl.N);

    for (int i = 0; i < wl.N; ++i) {
        for (int c = 0; c < wl.L; ++c) {
            wl.v_int[i][c] = static_cast<std::int64_t>(lt["v_int"][i][c].as_int());
            wl.y_rem_gt[i][c] = static_cast<std::int64_t>(lt["y_rem_gt"][i][c].as_int());
        }
        const auto &nbs = lt["remote_neighbors"][i];
        const auto &ws = lt["remote_weights_int"][i];
        wl.remote_neighbors[i].resize(nbs.size());
        wl.remote_weights[i].resize(ws.size());
        for (std::size_t r = 0; r < nbs.size(); ++r) {
            wl.remote_neighbors[i][r] = static_cast<int>(nbs[r].as_int());
            wl.remote_weights[i][r].resize(wl.M);
            for (int m = 0; m < wl.M; ++m) {
                wl.remote_weights[i][r][m] = static_cast<std::int64_t>(ws[r][m].as_int());
            }
        }
    }
    std::cout << "[Loaded] " << wl.name << " from " << path
              << " (best_t=" << best_t << ", max|y_rem|=" << best_y
              << ", N=" << wl.N << ", L=" << wl.L << ", M=" << wl.M << ")\n";
    return wl;
}

// High-entropy synthetic worst-case hub block:
//   w_k=8, H_k=8 (degree=64), full-amplitude dense features (|v|=128, independent random signs
//   except ch 0=+128 / ch 1=-128 so max|y_rem| hits theoretical bound 32,768), and non-uniform
//   random normalized integer weights summing exactly to Q_w=256 per head.
// This avoids artificial sparse-polynomial collapse under BGV BatchEncoder inverse NTT.
static LayerWorkload build_synthetic_worst_workload() {
    LayerWorkload wl;
    wl.name = "Synthetic_Worst_w8H8";
    wl.N = 64;
    wl.L = 128;
    wl.M = 8;
    wl.head_dim = 16;
    wl.Q_w = 256;
    wl.w_k = 8;
    wl.H_k = 8;

    wl.v_int.assign(wl.N, std::vector<std::int64_t>(wl.L, 0));
    wl.y_rem_gt.assign(wl.N, std::vector<std::int64_t>(wl.L, 0));
    wl.remote_neighbors.resize(wl.N);
    wl.remote_weights.resize(wl.N);

    std::mt19937_64 rng(20261211ULL);
    for (int i = 0; i < wl.N; ++i) {
        for (int c = 0; c < wl.L; ++c) {
            if (c == 0) {
                wl.v_int[i][c] = 128;
            } else if (c == 1) {
                wl.v_int[i][c] = -128;
            } else {
                wl.v_int[i][c] = (rng() & 1ULL) ? 128 : -128;
            }
        }
    }

    std::int64_t max_y = 0;
    for (int i = 0; i < wl.N; ++i) {
        wl.remote_neighbors[i].resize(64);
        std::iota(wl.remote_neighbors[i].begin(), wl.remote_neighbors[i].end(), 0);
        // Shuffle non-hotspot neighbors (keep src=0 present for every agent)
        std::shuffle(wl.remote_neighbors[i].begin() + 1, wl.remote_neighbors[i].end(), rng);

        wl.remote_weights[i].assign(64, std::vector<std::int64_t>(wl.M, 1));
        for (int m = 0; m < wl.M; ++m) {
            int rem = wl.Q_w - 64; // 192 remaining weight units distributed randomly
            for (int k = 0; k < rem; ++k) {
                int r = static_cast<int>(rng() % 64);
                wl.remote_weights[i][r][m] += 1;
            }
        }

        for (int c = 0; c < wl.L; ++c) {
            int m = c / wl.head_dim;
            std::int64_t acc = 0;
            for (int r = 0; r < 64; ++r) {
                int src = wl.remote_neighbors[i][r];
                acc += wl.remote_weights[i][r][m] * wl.v_int[src][c];
            }
            wl.y_rem_gt[i][c] = acc;
            max_y = std::max<std::int64_t>(max_y, std::abs(acc));
        }
    }

    std::cout << "[Built]  " << wl.name
              << " (High-Entropy Full-Amp: N=64, deg=64, w_k=8, H_k=8, |v|=128, Q_w=256 -> max|y_rem|="
              << max_y << ")\n";
    return wl;
}

static PackedBlockPlain pack_workload_into_block(
    const LayerWorkload &wl,
    std::size_t d,
    bool use_hotspot_mask) {
    PackedBlockPlain pb;
    pb.w_k = wl.w_k;
    pb.H_k = wl.H_k;
    const std::size_t C_units = d / static_cast<std::size_t>(wl.L);
    const std::size_t units_per_half = C_units / 2;
    const std::size_t agents_per_half = units_per_half / pb.w_k;
    const std::size_t max_agents = 2 * agents_per_half;

    std::vector<int> cand;
    for (int i = 0; i < wl.N; ++i) {
        std::size_t deg = wl.remote_neighbors[i].size();
        if (deg >= 1 && deg <= pb.w_k * pb.H_k) cand.push_back(i);
    }
    std::stable_sort(cand.begin(), cand.end(), [&](int a, int b) {
        return wl.remote_neighbors[a].size() > wl.remote_neighbors[b].size();
    });
    if (cand.size() > max_agents) cand.resize(max_agents);
    pb.agents = cand;

    std::map<int, int> src_freq;
    for (int ag : pb.agents) {
        for (int src : wl.remote_neighbors[ag]) src_freq[src]++;
    }
    pb.hotspot_src = 0;
    pb.hotspot_refs = 0;
    for (const auto &kv : src_freq) {
        if (kv.second > pb.hotspot_refs) {
            pb.hotspot_refs = kv.second;
            pb.hotspot_src = kv.first;
        }
    }

    pb.test_idx = 0;
    pb.test_max_abs_y = -1;
    for (std::size_t idx = 0; idx < pb.agents.size(); ++idx) {
        int ag = pb.agents[idx];
        std::int64_t mx = 0;
        for (int c = 0; c < wl.L; ++c) mx = std::max<std::int64_t>(mx, std::abs(wl.y_rem_gt[ag][c]));
        if (mx > pb.test_max_abs_y) {
            pb.test_max_abs_y = mx;
            pb.test_idx = idx;
            pb.test_agent = ag;
        }
    }

    pb.W_plain.assign(pb.H_k, std::vector<std::int64_t>(d, 0));
    pb.X_reg_plain.assign(pb.H_k, std::vector<std::int64_t>(d, 0));
    pb.M_hot_plain.assign(pb.H_k, std::vector<std::int64_t>(d, 0));
    pb.layer_has_hot.assign(pb.H_k, false);

    // Same-source-same-layer greedy placement (hotspot placed at layer 0)
    for (std::size_t idx = 0; idx < pb.agents.size(); ++idx) {
        int ag = pb.agents[idx];
        std::size_t half = idx / agents_per_half;
        std::size_t local_idx = idx % agents_per_half;
        std::size_t base_unit = half * units_per_half + local_idx * pb.w_k;

        std::vector<std::size_t> order(wl.remote_neighbors[ag].size());
        std::iota(order.begin(), order.end(), 0);
        std::stable_partition(order.begin(), order.end(), [&](std::size_t r) {
            return wl.remote_neighbors[ag][r] == pb.hotspot_src;
        });

        for (std::size_t pos = 0; pos < order.size(); ++pos) {
            std::size_t r = order[pos];
            std::size_t l = pos / pb.w_k;
            std::size_t sub = pos % pb.w_k;
            std::size_t slot_off = (base_unit + sub) * static_cast<std::size_t>(wl.L);
            int src = wl.remote_neighbors[ag][r];

            for (int m = 0; m < wl.M; ++m) {
                std::int64_t w_val = wl.remote_weights[ag][r][m];
                for (int c = 0; c < wl.head_dim; ++c) {
                    pb.W_plain[l][slot_off + m * wl.head_dim + c] = w_val;
                }
            }
            if (use_hotspot_mask && src == pb.hotspot_src) {
                pb.layer_has_hot[l] = true;
                for (int c = 0; c < wl.L; ++c) pb.M_hot_plain[l][slot_off + c] = 1;
            } else {
                for (int c = 0; c < wl.L; ++c) pb.X_reg_plain[l][slot_off + c] = wl.v_int[src][c];
            }
        }
    }

    pb.hot_full_plain.assign(d, 0);
    for (std::size_t u = 0; u < C_units; ++u) {
        for (int c = 0; c < wl.L; ++c) {
            pb.hot_full_plain[u * wl.L + c] = wl.v_int[pb.hotspot_src][c];
        }
    }
    return pb;
}

static std::size_t agent_slot_offset(const PackedBlockPlain &pb, std::size_t idx, std::size_t d, int L) {
    const std::size_t C_units = d / static_cast<std::size_t>(L);
    const std::size_t units_per_half = C_units / 2;
    const std::size_t agents_per_half = units_per_half / pb.w_k;
    std::size_t half = idx / agents_per_half;
    std::size_t local_idx = idx % agents_per_half;
    return (half * units_per_half + local_idx * pb.w_k) * static_cast<std::size_t>(L);
}

static void check_decoded_errors(
    const std::vector<std::int64_t> &decoded,
    const std::vector<std::int64_t> &gt,
    std::size_t target_off,
    int L,
    std::int64_t &max_err,
    std::int64_t &off_slot_leak) {
    max_err = 0;
    for (int c = 0; c < L; ++c) {
        max_err = std::max<std::int64_t>(max_err, std::abs(decoded[target_off + c] - gt[c]));
    }
    off_slot_leak = 0;
    for (std::size_t s = 0; s < decoded.size(); ++s) {
        if (s < target_off || s >= target_off + static_cast<std::size_t>(L)) {
            off_slot_leak = std::max<std::int64_t>(off_slot_leak, std::abs(decoded[s]));
        }
    }
}

// ---------------------------------------------------------------------------
// Exp 2.1: Full SEAL Noise Stress Matrix (Config A/B + Baselines 1 & 2)
// ---------------------------------------------------------------------------

static void run_stress_case(
    const LayerWorkload &wl,
    const SealProfile &prof,
    bool use_hotspot_mask,
    int u_max,
    bool run_naive_baseline,
    std::vector<StressRow> &out_rows) {
    EncryptionParameters parms(scheme_type::bgv);
    parms.set_poly_modulus_degree(prof.d);
    parms.set_coeff_modulus(CoeffModulus::Create(prof.d, prof.modulus_bits));
    parms.set_plain_modulus(prof.p);

    SEALContext context(parms, true, sec_level_type::tc128);
    if (!context.parameters_set()) {
        throw std::runtime_error("SEAL tc128 rejected profile " + prof.name + ": " +
                                 context.parameter_error_message());
    }

    auto cd = context.first_context_data();
    int q_data_bits = cd->total_coeff_modulus_bit_count();
    int q_key_bits = context.key_context_data()->total_coeff_modulus_bit_count();

    KeyGenerator keygen(context);
    SecretKey sk = keygen.secret_key();
    PublicKey pk;
    RelinKeys rlk;
    keygen.create_public_key(pk);
    keygen.create_relin_keys(rlk);

    BatchEncoder encoder(context);
    Encryptor encryptor(context, pk);
    Evaluator evaluator(context);
    Decryptor decryptor(context, sk);

    std::mt19937_64 rng(20261210ULL + prof.d + static_cast<std::uint64_t>(u_max));
    RnsPoly sk_ntt = extract_sk_at_data_level(sk, context);
    auto sk_shares = shamir_share_secret_key(sk_ntt, /*n_com=*/5, /*t=*/3, context, rng);

    PackedBlockPlain pb = pack_workload_into_block(wl, prof.d, use_hotspot_mask);

    Ciphertext ct_X_hot;
    if (use_hotspot_mask) {
        Plaintext pt_hot;
        encoder.encode(pb.hot_full_plain, pt_hot);
        encryptor.encrypt(pt_hot, ct_X_hot);
    }

    Plaintext pt_zero;
    encoder.encode(std::vector<std::int64_t>(prof.d, 0), pt_zero);

    auto t0 = std::chrono::steady_clock::now();
    Ciphertext ct_S;
    for (std::size_t l = 0; l < pb.H_k; ++l) {
        Plaintext pt_W, pt_Xreg;
        encoder.encode(pb.W_plain[l], pt_W);
        encoder.encode(pb.X_reg_plain[l], pt_Xreg);

        Ciphertext ct_W, ct_X;
        encryptor.encrypt(pt_W, ct_W);
        if (l == 0) {
            int extra_adds = static_cast<int>(pb.agents.size() > 1 ? pb.agents.size() - 1 : 0) + u_max;
            for (int u = 0; u < extra_adds; ++u) {
                Ciphertext ct_dw;
                encryptor.encrypt(pt_zero, ct_dw);
                evaluator.add_inplace(ct_W, ct_dw);
            }
        }

        encryptor.encrypt(pt_Xreg, ct_X);
        if (use_hotspot_mask && pb.layer_has_hot[l]) {
            Plaintext pt_mask;
            encoder.encode(pb.M_hot_plain[l], pt_mask);
            Ciphertext ct_hm;
            evaluator.multiply_plain(ct_X_hot, pt_mask, ct_hm);
            evaluator.add_inplace(ct_X, ct_hm);
        }

        Ciphertext ct_P;
        evaluator.multiply(ct_W, ct_X, ct_P);
        evaluator.relinearize_inplace(ct_P, rlk);
        if (l == 0) ct_S = ct_P;
        else evaluator.add_inplace(ct_S, ct_P);
    }
    auto t1 = std::chrono::steady_clock::now();
    double comp_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    int seal_budget_S = decryptor.invariant_noise_budget(ct_S);

    RnsPoly c0 = extract_ct_component_ntt(ct_S, 0, context);
    RnsPoly c1 = extract_ct_component_ntt(ct_S, 1, context);
    RnsPoly c0_fold = fold_public_c0_ntt(c0, pb.w_k, static_cast<std::size_t>(wl.L), context);

    std::size_t target_off = agent_slot_offset(pb, pb.test_idx, prof.d, wl.L);
    std::vector<std::int64_t> mask_slots(prof.d, 0);
    for (int c = 0; c < wl.L; ++c) mask_slots[target_off + c] = 1;
    RnsPoly mask_ntt = encode_centered_ntt(mask_slots, context, encoder);
    RnsPoly masked_c0 = poly_mul_ntt(mask_ntt, c0_fold, context);

    const std::vector<std::size_t> worst_quorum = {3, 4, 5};
    std::vector<RnsPoly> r2_no_smudge;
    for (std::size_t p_id : worst_quorum) {
        RnsPoly sk_tilde = route2_premultiply_share_ntt(sk_shares[p_id - 1], p_id, worst_quorum, context);
        RnsPoly d_tilde = committee_fold_inner_product_ntt(c1, sk_tilde, pb.w_k, static_cast<std::size_t>(wl.L), context);
        r2_no_smudge.push_back(poly_mul_ntt(mask_ntt, d_tilde, context));
    }
    RnsPoly inner_phase = route2_combine_phase_ntt(masked_c0, r2_no_smudge, context);
    NoiseMeasurement inner_nm = measure_phase_noise(inner_phase, context);

    int log2_p = static_cast<int>(std::ceil(std::log2(static_cast<double>(prof.p))));
    int e_inner_bits = std::max(1, inner_nm.max_noise_bits - log2_p);
    int smudge_r2 = std::min(240, e_inner_bits + 40);
    int smudge_r1 = std::min(240, smudge_r2 + 5);

    std::string track_str = use_hotspot_mask ? "Hotspot" : "Regular";

    // --- Route 2 (Quorum locked {3,4,5}, pre-multiplied before smudging) ---
    {
        std::vector<RnsPoly> r2_shares;
        for (std::size_t s = 0; s < 3; ++s) {
            RnsPoly sh = r2_no_smudge[s];
            RnsPoly sm = sample_smudging_p_times_e_ntt(smudge_r2, context, rng);
            poly_add_inplace_ntt(sh, sm, context);
            r2_shares.push_back(std::move(sh));
        }
        RnsPoly phase_r2 = route2_combine_phase_ntt(masked_c0, r2_shares, context);
        NoiseMeasurement nm_r2 = measure_phase_noise(phase_r2, context);
        auto dec_r2 = decrypt_phase_to_slots(phase_r2, 1, context, encoder);
        std::int64_t merr = 0, leak = 0;
        check_decoded_errors(dec_r2, wl.y_rem_gt[pb.test_agent], target_off, wl.L, merr, leak);

        out_rows.push_back({
            wl.name, prof.name, prof.d, prof.p, q_key_bits, q_data_bits,
            track_str, u_max, pb.w_k, pb.H_k, "Route2_Premul", "{3,4,5}",
            seal_budget_S, inner_nm.max_noise_bits, smudge_r2,
            nm_r2.max_noise_bits, nm_r2.remaining_budget_bits,
            merr, leak, comp_ms, (merr == 0 && leak == 0) ? "PASS" : "OVERFLOW"
        });
    }

    // --- Route 1 (Delta_lcm=24, worst-case subset {3,4,5} with Lambda=(240,-360,144)) ---
    std::vector<RnsPoly> d_fold_raw(5);
    std::vector<RnsPoly> r1_shares(5);
    for (std::size_t k = 0; k < 5; ++k) {
        d_fold_raw[k] = committee_fold_inner_product_ntt(c1, sk_shares[k], pb.w_k, static_cast<std::size_t>(wl.L), context);
        RnsPoly sh = poly_mul_ntt(mask_ntt, d_fold_raw[k], context);
        RnsPoly sm = sample_smudging_p_times_e_ntt(smudge_r1, context, rng);
        poly_add_inplace_ntt(sh, sm, context);
        r1_shares[k] = std::move(sh);
    }
    {
        std::vector<RnsPoly> sub_worst = {r1_shares[2], r1_shares[3], r1_shares[4]};
        RnsPoly phase_r1 = route1_combine_phase_ntt(masked_c0, sub_worst, worst_quorum, 24, context);
        NoiseMeasurement nm_r1 = measure_phase_noise(phase_r1, context);
        auto dec_r1 = decrypt_phase_to_slots(phase_r1, 24, context, encoder);
        std::int64_t merr = 0, leak = 0;
        check_decoded_errors(dec_r1, wl.y_rem_gt[pb.test_agent], target_off, wl.L, merr, leak);

        out_rows.push_back({
            wl.name, prof.name, prof.d, prof.p, q_key_bits, q_data_bits,
            track_str, u_max, pb.w_k, pb.H_k, "Route1_Delta24", "{3,4,5}",
            seal_budget_S, inner_nm.max_noise_bits, smudge_r1,
            nm_r1.max_noise_bits, nm_r1.remaining_budget_bits,
            merr, leak, comp_ms, (merr == 0 && leak == 0) ? "PASS" : "OVERFLOW"
        });
    }

    // --- Baseline 2: Naive Shamir (multiply post-smudge shares by lambda_k mod q on subset {1,3,5}) ---
    if (run_naive_baseline) {
        const std::vector<std::size_t> frac_sub = {1, 3, 5};
        std::vector<RnsPoly> naive_shares;
        for (std::size_t p_id : frac_sub) {
            RnsPoly sh = poly_mul_ntt(mask_ntt, d_fold_raw[p_id - 1], context);
            RnsPoly sm = sample_smudging_p_times_e_ntt(smudge_r2, context, rng);
            poly_add_inplace_ntt(sh, sm, context);
            naive_shares.push_back(std::move(sh));
        }
        RnsPoly phase_naive = naive_modq_combine_phase_ntt(masked_c0, naive_shares, frac_sub, context);
        NoiseMeasurement nm_naive = measure_phase_noise(phase_naive, context);
        auto dec_naive = decrypt_phase_to_slots(phase_naive, 1, context, encoder);
        std::int64_t merr = 0, leak = 0;
        check_decoded_errors(dec_naive, wl.y_rem_gt[pb.test_agent], target_off, wl.L, merr, leak);

        out_rows.push_back({
            wl.name, prof.name, prof.d, prof.p, q_key_bits, q_data_bits,
            track_str, u_max, pb.w_k, pb.H_k, "Baseline_NaiveModQ", "{1,3,5}",
            seal_budget_S, inner_nm.max_noise_bits, smudge_r2,
            nm_naive.max_noise_bits, nm_naive.remaining_budget_bits,
            merr, leak, comp_ms, (merr == 0 && leak == 0) ? "PASS" : "EXPLODED"
        });
    }
}

// ---------------------------------------------------------------------------
// Exp 2.2: Incremental DeltaW Accumulation Curve (u = 0 -> 192)
// ---------------------------------------------------------------------------

static void run_u_accum_curve(
    const LayerWorkload &wl,
    const SealProfile &prof,
    bool use_hotspot_mask,
    std::vector<UCurveRow> &out_rows) {
    EncryptionParameters parms(scheme_type::bgv);
    parms.set_poly_modulus_degree(prof.d);
    parms.set_coeff_modulus(CoeffModulus::Create(prof.d, prof.modulus_bits));
    parms.set_plain_modulus(prof.p);

    SEALContext context(parms, true, sec_level_type::tc128);
    int q_data_bits = context.first_context_data()->total_coeff_modulus_bit_count();

    KeyGenerator keygen(context);
    SecretKey sk = keygen.secret_key();
    PublicKey pk;
    RelinKeys rlk;
    keygen.create_public_key(pk);
    keygen.create_relin_keys(rlk);

    BatchEncoder encoder(context);
    Encryptor encryptor(context, pk);
    Evaluator evaluator(context);
    Decryptor decryptor(context, sk);

    std::mt19937_64 rng(777777ULL + prof.d + (use_hotspot_mask ? 100ULL : 0ULL));
    RnsPoly sk_ntt = extract_sk_at_data_level(sk, context);
    auto sk_shares = shamir_share_secret_key(sk_ntt, 5, 3, context, rng);

    PackedBlockPlain pb = pack_workload_into_block(wl, prof.d, use_hotspot_mask);

    Ciphertext ct_X_hot;
    if (use_hotspot_mask) {
        Plaintext pt_hot;
        encoder.encode(pb.hot_full_plain, pt_hot);
        encryptor.encrypt(pt_hot, ct_X_hot);
    }

    Ciphertext ct_X0;
    {
        Plaintext pt_X0;
        encoder.encode(pb.X_reg_plain[0], pt_X0);
        encryptor.encrypt(pt_X0, ct_X0);
        if (use_hotspot_mask && pb.layer_has_hot[0]) {
            Plaintext pt_mask;
            encoder.encode(pb.M_hot_plain[0], pt_mask);
            Ciphertext ct_hm;
            evaluator.multiply_plain(ct_X_hot, pt_mask, ct_hm);
            evaluator.add_inplace(ct_X0, ct_hm);
        }
    }

    Ciphertext ct_S_rest;
    bool has_rest = false;
    for (std::size_t l = 1; l < pb.H_k; ++l) {
        Plaintext pt_W, pt_X;
        encoder.encode(pb.W_plain[l], pt_W);
        encoder.encode(pb.X_reg_plain[l], pt_X);
        Ciphertext ct_W, ct_X, ct_P;
        encryptor.encrypt(pt_W, ct_W);
        encryptor.encrypt(pt_X, ct_X);
        if (use_hotspot_mask && pb.layer_has_hot[l]) {
            Plaintext pt_mask;
            encoder.encode(pb.M_hot_plain[l], pt_mask);
            Ciphertext ct_hm;
            evaluator.multiply_plain(ct_X_hot, pt_mask, ct_hm);
            evaluator.add_inplace(ct_X, ct_hm);
        }
        evaluator.multiply(ct_W, ct_X, ct_P);
        evaluator.relinearize_inplace(ct_P, rlk);
        if (!has_rest) {
            ct_S_rest = ct_P;
            has_rest = true;
        } else {
            evaluator.add_inplace(ct_S_rest, ct_P);
        }
    }

    Plaintext pt_W0, pt_zero;
    encoder.encode(pb.W_plain[0], pt_W0);
    encoder.encode(std::vector<std::int64_t>(prof.d, 0), pt_zero);
    Ciphertext ct_W0;
    encryptor.encrypt(pt_W0, ct_W0);

    std::size_t target_off = agent_slot_offset(pb, pb.test_idx, prof.d, wl.L);
    std::vector<std::int64_t> mask_slots(prof.d, 0);
    for (int c = 0; c < wl.L; ++c) mask_slots[target_off + c] = 1;
    RnsPoly mask_ntt = encode_centered_ntt(mask_slots, context, encoder);

    const std::vector<std::size_t> worst_quorum = {3, 4, 5};
    std::vector<RnsPoly> sk_r2_tilde;
    for (std::size_t p_id : worst_quorum) {
        sk_r2_tilde.push_back(route2_premultiply_share_ntt(sk_shares[p_id - 1], p_id, worst_quorum, context));
    }

    const std::vector<int> checkpoints = {0, 16, 32, 64, 96, 128, 160, 192};
    int cur_u = 0;
    int log2_p = static_cast<int>(std::ceil(std::log2(static_cast<double>(prof.p))));
    std::string track_str = use_hotspot_mask ? "Hotspot" : "Regular";

    for (int target_u : checkpoints) {
        while (cur_u < target_u) {
            Ciphertext ct_dw;
            encryptor.encrypt(pt_zero, ct_dw);
            evaluator.add_inplace(ct_W0, ct_dw);
            ++cur_u;
        }
        int budget_W0 = decryptor.invariant_noise_budget(ct_W0);

        Ciphertext ct_P0, ct_S;
        evaluator.multiply(ct_W0, ct_X0, ct_P0);
        evaluator.relinearize_inplace(ct_P0, rlk);
        ct_S = ct_P0;
        if (has_rest) evaluator.add_inplace(ct_S, ct_S_rest);
        int budget_S = decryptor.invariant_noise_budget(ct_S);

        RnsPoly c0 = extract_ct_component_ntt(ct_S, 0, context);
        RnsPoly c1 = extract_ct_component_ntt(ct_S, 1, context);
        RnsPoly c0_fold = fold_public_c0_ntt(c0, pb.w_k, static_cast<std::size_t>(wl.L), context);
        RnsPoly masked_c0 = poly_mul_ntt(mask_ntt, c0_fold, context);

        std::vector<RnsPoly> r2_no_sm;
        for (std::size_t s = 0; s < 3; ++s) {
            RnsPoly d_t = committee_fold_inner_product_ntt(c1, sk_r2_tilde[s], pb.w_k, static_cast<std::size_t>(wl.L), context);
            r2_no_sm.push_back(poly_mul_ntt(mask_ntt, d_t, context));
        }
        NoiseMeasurement inner_nm = measure_phase_noise(route2_combine_phase_ntt(masked_c0, r2_no_sm, context), context);
        int e_in = std::max(1, inner_nm.max_noise_bits - log2_p);
        int sm_r2 = std::min(240, e_in + 40);
        int sm_r1 = std::min(240, sm_r2 + 5);

        std::vector<RnsPoly> r2_sh;
        for (std::size_t s = 0; s < 3; ++s) {
            RnsPoly sh = r2_no_sm[s];
            poly_add_inplace_ntt(sh, sample_smudging_p_times_e_ntt(sm_r2, context, rng), context);
            r2_sh.push_back(std::move(sh));
        }
        RnsPoly ph_r2 = route2_combine_phase_ntt(masked_c0, r2_sh, context);
        NoiseMeasurement nm_r2 = measure_phase_noise(ph_r2, context);
        auto dec_r2 = decrypt_phase_to_slots(ph_r2, 1, context, encoder);
        std::int64_t r2_err = 0, dummy_leak = 0;
        check_decoded_errors(dec_r2, wl.y_rem_gt[pb.test_agent], target_off, wl.L, r2_err, dummy_leak);

        std::vector<RnsPoly> r1_sub;
        for (std::size_t p_id : worst_quorum) {
            RnsPoly d_raw = committee_fold_inner_product_ntt(c1, sk_shares[p_id - 1], pb.w_k, static_cast<std::size_t>(wl.L), context);
            RnsPoly sh = poly_mul_ntt(mask_ntt, d_raw, context);
            poly_add_inplace_ntt(sh, sample_smudging_p_times_e_ntt(sm_r1, context, rng), context);
            r1_sub.push_back(std::move(sh));
        }
        RnsPoly ph_r1 = route1_combine_phase_ntt(masked_c0, r1_sub, worst_quorum, 24, context);
        NoiseMeasurement nm_r1 = measure_phase_noise(ph_r1, context);
        auto dec_r1 = decrypt_phase_to_slots(ph_r1, 24, context, encoder);
        std::int64_t r1_err = 0;
        check_decoded_errors(dec_r1, wl.y_rem_gt[pb.test_agent], target_off, wl.L, r1_err, dummy_leak);

        out_rows.push_back({
            wl.name, prof.name, track_str, target_u, q_data_bits,
            budget_W0, budget_S, inner_nm.max_noise_bits,
            nm_r2.max_noise_bits, nm_r2.remaining_budget_bits, r2_err,
            nm_r1.max_noise_bits, nm_r1.remaining_budget_bits, r1_err
        });
    }
}

// ---------------------------------------------------------------------------
// Exp 2.3: Scheme 2 Folding & Isolation Microbenchmark (w_k in {1, 2, 4, 8})
// ---------------------------------------------------------------------------

static void mean_std(const std::vector<double> &v, double &mean, double &sd) {
    mean = std::accumulate(v.begin(), v.end(), 0.0) / static_cast<double>(v.size());
    double acc = 0.0;
    for (double x : v) acc += (x - mean) * (x - mean);
    sd = std::sqrt(acc / static_cast<double>(v.size()));
}

static void run_folding_bench(
    const SealProfile &prof,
    std::vector<FoldingBenchRow> &out_rows) {
    EncryptionParameters parms(scheme_type::bgv);
    parms.set_poly_modulus_degree(prof.d);
    parms.set_coeff_modulus(CoeffModulus::Create(prof.d, prof.modulus_bits));
    parms.set_plain_modulus(prof.p);
    SEALContext context(parms, true, sec_level_type::tc128);

    auto cd = context.first_context_data();
    int q_data_bits = cd->total_coeff_modulus_bit_count();
    int limbs = static_cast<int>(cd->parms().coeff_modulus().size());

    KeyGenerator keygen(context);
    SecretKey sk = keygen.secret_key();
    PublicKey pk;
    keygen.create_public_key(pk);
    BatchEncoder encoder(context);
    Encryptor encryptor(context, pk);

    std::mt19937_64 rng(888888ULL + prof.d);
    RnsPoly sk_ntt = extract_sk_at_data_level(sk, context);
    auto sk_shares = shamir_share_secret_key(sk_ntt, 5, 3, context, rng);

    std::vector<std::int64_t> dummy_slots(prof.d, 1);
    Plaintext pt;
    encoder.encode(dummy_slots, pt);
    Ciphertext ct_S;
    encryptor.encrypt(pt, ct_S);

    RnsPoly c0 = extract_ct_component_ntt(ct_S, 0, context);
    RnsPoly c1 = extract_ct_component_ntt(ct_S, 1, context);

    const std::size_t L = 128;
    const std::size_t C_units = prof.d / L;
    std::vector<std::int64_t> mask_slots(prof.d, 0);
    for (std::size_t c = 0; c < L; ++c) mask_slots[c] = 1;
    RnsPoly mask_ntt = encode_centered_ntt(mask_slots, context, encoder);

    const std::vector<std::size_t> quorum = {3, 4, 5};
    const int warmup = 5;
    const int reps = 30;
    const int bench_smudge_bits = 125;

    for (std::size_t w_k : {std::size_t(1), std::size_t(2), std::size_t(4), std::size_t(8)}) {
        RnsPoly d_fold, c0_fold;
        for (int i = 0; i < warmup; ++i) {
            c0_fold = fold_public_c0_ntt(c0, w_k, L, context);
            d_fold = committee_fold_inner_product_ntt(c1, sk_shares[0], w_k, L, context);
        }

        auto tc0 = std::chrono::steady_clock::now();
        for (int i = 0; i < reps; ++i) {
            c0_fold = fold_public_c0_ntt(c0, w_k, L, context);
        }
        auto tc1 = std::chrono::steady_clock::now();
        double pub_fold_ms = std::chrono::duration<double, std::milli>(tc1 - tc0).count() / reps;

        std::vector<double> fold_times(reps);
        for (int i = 0; i < reps; ++i) {
            auto t0 = std::chrono::steady_clock::now();
            d_fold = committee_fold_inner_product_ntt(c1, sk_shares[i % 5], w_k, L, context);
            auto t1 = std::chrono::steady_clock::now();
            fold_times[i] = std::chrono::duration<double, std::milli>(t1 - t0).count();
        }
        double fold_mean = 0.0, fold_sd = 0.0;
        mean_std(fold_times, fold_mean, fold_sd);

        std::vector<double> iso_times(reps);
        std::vector<RnsPoly> sample_shares(3);
        for (int i = 0; i < reps; ++i) {
            auto t0 = std::chrono::steady_clock::now();
            RnsPoly sh = poly_mul_ntt(mask_ntt, d_fold, context);
            RnsPoly sm = sample_smudging_p_times_e_ntt(bench_smudge_bits, context, rng);
            poly_add_inplace_ntt(sh, sm, context);
            auto t1 = std::chrono::steady_clock::now();
            iso_times[i] = std::chrono::duration<double, std::milli>(t1 - t0).count();
            if (i < 3) sample_shares[i] = std::move(sh);
        }
        double iso_mean = 0.0, iso_sd = 0.0;
        mean_std(iso_times, iso_mean, iso_sd);

        RnsPoly masked_c0 = poly_mul_ntt(mask_ntt, c0_fold, context);
        auto tr2_0 = std::chrono::steady_clock::now();
        for (int i = 0; i < reps; ++i) {
            RnsPoly ph = route2_combine_phase_ntt(masked_c0, sample_shares, context);
            auto dec = decrypt_phase_to_slots(ph, 1, context, encoder);
            (void)dec;
        }
        auto tr2_1 = std::chrono::steady_clock::now();
        double r2_comb_ms = std::chrono::duration<double, std::milli>(tr2_1 - tr2_0).count() / reps;

        auto tr1_0 = std::chrono::steady_clock::now();
        for (int i = 0; i < reps; ++i) {
            RnsPoly ph = route1_combine_phase_ntt(masked_c0, sample_shares, quorum, 24, context);
            auto dec = decrypt_phase_to_slots(ph, 24, context, encoder);
            (void)dec;
        }
        auto tr1_1 = std::chrono::steady_clock::now();
        double r1_comb_ms = std::chrono::duration<double, std::milli>(tr1_1 - tr1_0).count() / reps;

        std::size_t raw_bytes = static_cast<std::size_t>(limbs) * prof.d * sizeof(std::uint64_t);
        std::size_t packed_bytes = (static_cast<std::size_t>(q_data_bits) * prof.d + 7) / 8;

        out_rows.push_back({
            prof.name, prof.d, q_data_bits, limbs, w_k, C_units / w_k,
            pub_fold_ms, fold_mean, fold_sd, fold_mean * 5.0,
            iso_mean, iso_sd, r2_comb_ms, r1_comb_ms,
            raw_bytes, packed_bytes,
            (3.0 * static_cast<double>(packed_bytes)) / 1024.0,
            (5.0 * static_cast<double>(packed_bytes)) / 1024.0
        });
    }
}

// ---------------------------------------------------------------------------
// Exp 2.4: Route 1 Anti-Poisoning & Majority Consensus Test (100 trials/mode)
// ---------------------------------------------------------------------------

static void run_poison_suite(
    const LayerWorkload &wl,
    const SealProfile &prof,
    int trials,
    std::vector<PoisonRow> &out_rows) {
    EncryptionParameters parms(scheme_type::bgv);
    parms.set_poly_modulus_degree(prof.d);
    parms.set_coeff_modulus(CoeffModulus::Create(prof.d, prof.modulus_bits));
    parms.set_plain_modulus(prof.p);
    SEALContext context(parms, true, sec_level_type::tc128);

    auto cd = context.first_context_data();
    const auto &mods = cd->parms().coeff_modulus();

    KeyGenerator keygen(context);
    SecretKey sk = keygen.secret_key();
    PublicKey pk;
    RelinKeys rlk;
    keygen.create_public_key(pk);
    keygen.create_relin_keys(rlk);

    BatchEncoder encoder(context);
    Encryptor encryptor(context, pk);
    Evaluator evaluator(context);

    std::mt19937_64 rng(999999ULL);
    RnsPoly sk_ntt = extract_sk_at_data_level(sk, context);
    auto sk_shares = shamir_share_secret_key(sk_ntt, 5, 3, context, rng);

    PackedBlockPlain pb = pack_workload_into_block(wl, prof.d, /*use_hotspot_mask=*/false);
    Ciphertext ct_S;
    for (std::size_t l = 0; l < pb.H_k; ++l) {
        Plaintext pt_W, pt_X;
        encoder.encode(pb.W_plain[l], pt_W);
        encoder.encode(pb.X_reg_plain[l], pt_X);
        Ciphertext ct_W, ct_X, ct_P;
        encryptor.encrypt(pt_W, ct_W);
        encryptor.encrypt(pt_X, ct_X);
        evaluator.multiply(ct_W, ct_X, ct_P);
        evaluator.relinearize_inplace(ct_P, rlk);
        if (l == 0) ct_S = ct_P;
        else evaluator.add_inplace(ct_S, ct_P);
    }

    RnsPoly c0 = extract_ct_component_ntt(ct_S, 0, context);
    RnsPoly c1 = extract_ct_component_ntt(ct_S, 1, context);
    RnsPoly c0_fold = fold_public_c0_ntt(c0, pb.w_k, static_cast<std::size_t>(wl.L), context);

    std::size_t target_off = agent_slot_offset(pb, pb.test_idx, prof.d, wl.L);
    std::vector<std::int64_t> mask_slots(prof.d, 0);
    for (int c = 0; c < wl.L; ++c) mask_slots[target_off + c] = 1;
    RnsPoly mask_ntt = encode_centered_ntt(mask_slots, context, encoder);
    RnsPoly masked_c0 = poly_mul_ntt(mask_ntt, c0_fold, context);

    std::vector<RnsPoly> base_masked_shares(5);
    for (std::size_t k = 0; k < 5; ++k) {
        RnsPoly d_raw = committee_fold_inner_product_ntt(c1, sk_shares[k], pb.w_k, static_cast<std::size_t>(wl.L), context);
        base_masked_shares[k] = poly_mul_ntt(mask_ntt, d_raw, context);
    }

    std::vector<std::vector<std::size_t>> all_subsets;
    for (std::size_t a = 1; a <= 5; ++a)
        for (std::size_t b = a + 1; b <= 5; ++b)
            for (std::size_t c = b + 1; c <= 5; ++c)
                all_subsets.push_back({a, b, c});

    const std::vector<std::size_t> q345 = {3, 4, 5};
    std::vector<RnsPoly> r2_probe;
    for (std::size_t p_id : q345) {
        RnsPoly sk_t = route2_premultiply_share_ntt(sk_shares[p_id - 1], p_id, q345, context);
        RnsPoly d_t = committee_fold_inner_product_ntt(c1, sk_t, pb.w_k, static_cast<std::size_t>(wl.L), context);
        r2_probe.push_back(poly_mul_ntt(mask_ntt, d_t, context));
    }
    NoiseMeasurement in_nm = measure_phase_noise(route2_combine_phase_ntt(masked_c0, r2_probe, context), context);
    int log2_p = static_cast<int>(std::ceil(std::log2(static_cast<double>(prof.p))));
    int smudge_r1 = std::max(1, in_nm.max_noise_bits - log2_p) + 45;

    std::vector<std::int64_t> stealth_slots(prof.d, 0);
    stealth_slots[target_off] = 50;
    RnsPoly stealth_shift_ntt = encode_centered_ntt(stealth_slots, context, encoder);

    const std::vector<std::int64_t> &gt_vec = wl.y_rem_gt[pb.test_agent];

    struct ScenarioDef {
        std::string name;
        int n_bad;
        int attack_type;
    };
    std::vector<ScenarioDef> scenarios = {
        {"Honest_0Bad_Control", 0, 0},
        {"1Bad_SingleLimbPerturb", 1, 1},
        {"1Bad_FullPolyInject", 1, 2},
        {"1Bad_SlotTargetedShift", 1, 3},
        {"2Bad_BoundaryLimit", 2, 4},
    };

    for (const auto &sc : scenarios) {
        int detected = 0, identified = 0, recovered = 0, poisoned = 0;

        for (int tr = 0; tr < trials; ++tr) {
            std::vector<RnsPoly> shares(5);
            for (std::size_t k = 0; k < 5; ++k) {
                shares[k] = base_masked_shares[k];
                poly_add_inplace_ntt(shares[k], sample_smudging_p_times_e_ntt(smudge_r1, context, rng), context);
            }

            std::size_t bad1 = static_cast<std::size_t>(rng() % 5);
            std::size_t bad2 = (bad1 + 1 + static_cast<std::size_t>(rng() % 4)) % 5;

            if (sc.attack_type == 1) {
                std::size_t j = static_cast<std::size_t>(rng() % mods.size());
                std::size_t idx = static_cast<std::size_t>(rng() % prof.d);
                shares[bad1].limb_ptr(j)[idx] =
                    (shares[bad1].limb_ptr(j)[idx] + 131071ULL) % mods[j].value();
            } else if (sc.attack_type == 2) {
                for (std::size_t j = 0; j < mods.size(); ++j) {
                    std::uniform_int_distribution<std::uint64_t> dist(0, mods[j].value() - 1);
                    for (std::size_t i = 0; i < prof.d; ++i) shares[bad1].limb_ptr(j)[i] = dist(rng);
                }
            } else if (sc.attack_type == 3) {
                poly_add_inplace_ntt(shares[bad1], stealth_shift_ntt, context);
            } else if (sc.attack_type == 4) {
                for (std::size_t b : {bad1, bad2}) {
                    std::size_t j = static_cast<std::size_t>(rng() % mods.size());
                    std::size_t idx = static_cast<std::size_t>(rng() % prof.d);
                    shares[b].limb_ptr(j)[idx] =
                        (shares[b].limb_ptr(j)[idx] + 99991ULL + b * 777ULL) % mods[j].value();
                }
            }

            std::map<std::vector<std::int64_t>, std::vector<std::size_t>> votes;
            for (std::size_t s_idx = 0; s_idx < all_subsets.size(); ++s_idx) {
                const auto &sub = all_subsets[s_idx];
                std::vector<RnsPoly> sub_sh = {shares[sub[0] - 1], shares[sub[1] - 1], shares[sub[2] - 1]};
                RnsPoly ph = route1_combine_phase_ntt(masked_c0, sub_sh, sub, 24, context);
                auto dec = decrypt_phase_to_slots(ph, 24, context, encoder);
                std::vector<std::int64_t> slice(dec.begin() + target_off, dec.begin() + target_off + wl.L);
                votes[slice].push_back(s_idx);
            }

            bool unanimous = (votes.size() == 1);
            if (!unanimous) ++detected;

            std::size_t best_cnt = 0;
            std::vector<std::int64_t> best_vec;
            std::vector<std::size_t> best_subs;
            for (const auto &kv : votes) {
                if (kv.second.size() > best_cnt) {
                    best_cnt = kv.second.size();
                    best_vec = kv.first;
                    best_subs = kv.second;
                }
            }

            if (best_cnt >= 4) {
                if (best_vec == gt_vec) {
                    ++recovered;
                } else {
                    ++poisoned;
                }
                if (sc.n_bad == 1 && !unanimous) {
                    std::array<bool, 5> in_consensus = {false, false, false, false, false};
                    for (std::size_t s_idx : best_subs) {
                        for (std::size_t m_id : all_subsets[s_idx]) in_consensus[m_id - 1] = true;
                    }
                    int absent_cnt = 0;
                    std::size_t culprit = 99;
                    for (std::size_t k = 0; k < 5; ++k) {
                        if (!in_consensus[k]) {
                            ++absent_cnt;
                            culprit = k;
                        }
                    }
                    if (absent_cnt == 1 && culprit == bad1) ++identified;
                }
            }
        }

        out_rows.push_back({
            prof.name, sc.name, sc.n_bad, trials,
            detected, identified, recovered, poisoned,
            100.0 * static_cast<double>(detected) / trials,
            100.0 * static_cast<double>(recovered) / trials,
            100.0 * static_cast<double>(poisoned) / trials
        });
    }
}

// ---------------------------------------------------------------------------
// CSV & JSON Writers
// ---------------------------------------------------------------------------

static void write_stress_csv(const fs::path &p, const std::vector<StressRow> &rows) {
    std::ofstream f(p);
    f << "workload,profile,d,p,q_key_bits,q_data_bits,track,u_max,w_k,H_k,route,subset,"
         "seal_budget_ctS,inner_noise_bits,smudge_bits,total_noise_bits,margin_bits,"
         "max_err,off_slot_leak,comp_ms,status\n";
    for (const auto &r : rows) {
        f << r.workload << "," << r.profile << "," << r.d << "," << r.p << ","
          << r.q_key_bits << "," << r.q_data_bits << "," << r.track << "," << r.u_max << ","
          << r.w_k << "," << r.H_k << "," << r.route << ",\"" << r.subset << "\","
          << r.seal_budget_ctS << "," << r.inner_noise_bits << "," << r.smudge_bits << ","
          << r.total_noise_bits << "," << r.margin_bits << "," << r.max_err << ","
          << r.off_slot_leak << "," << std::fixed << std::setprecision(3) << r.comp_ms << ","
          << r.status << "\n";
    }
}

static void write_ucurve_csv(const fs::path &p, const std::vector<UCurveRow> &rows) {
    std::ofstream f(p);
    f << "workload,profile,track,u_steps,q_data_bits,seal_budget_W0,seal_budget_ctS,"
         "inner_noise_bits,r2_total_bits,r2_margin_bits,r2_max_err,"
         "r1_total_bits,r1_margin_bits,r1_max_err\n";
    for (const auto &r : rows) {
        f << r.workload << "," << r.profile << "," << r.track << "," << r.u_steps << ","
          << r.q_data_bits << "," << r.seal_budget_W0 << "," << r.seal_budget_ctS << ","
          << r.inner_noise_bits << "," << r.r2_total_bits << "," << r.r2_margin_bits << ","
          << r.r2_max_err << "," << r.r1_total_bits << "," << r.r1_margin_bits << ","
          << r.r1_max_err << "\n";
    }
}

static void write_folding_csv(const fs::path &p, const std::vector<FoldingBenchRow> &rows) {
    std::ofstream f(p);
    f << "profile,d,q_data_bits,limbs,w_k,agents_per_block,public_c0_fold_ms,"
         "member_block_fold_mean_ms,member_block_fold_std_ms,all5_block_fold_ms,"
         "per_agent_mask_smudge_mean_ms,per_agent_mask_smudge_std_ms,"
         "agent_combine_r2_mean_ms,agent_combine_r1_mean_ms,"
         "share_raw_bytes,share_packed_bytes,downlink_r2_3shares_KB,downlink_r1_5shares_KB\n";
    for (const auto &r : rows) {
        f << r.profile << "," << r.d << "," << r.q_data_bits << "," << r.limbs << ","
          << r.w_k << "," << r.agents_per_block << "," << std::fixed << std::setprecision(4)
          << r.public_c0_fold_ms << "," << r.member_block_fold_mean_ms << ","
          << r.member_block_fold_std_ms << "," << r.all5_block_fold_ms << ","
          << r.per_agent_mask_smudge_mean_ms << "," << r.per_agent_mask_smudge_std_ms << ","
          << r.agent_combine_r2_mean_ms << "," << r.agent_combine_r1_mean_ms << ","
          << r.share_raw_bytes << "," << r.share_packed_bytes << ","
          << std::setprecision(2) << r.downlink_r2_3shares_KB << ","
          << r.downlink_r1_5shares_KB << "\n";
    }
}

static void write_poison_csv(const fs::path &p, const std::vector<PoisonRow> &rows) {
    std::ofstream f(p);
    f << "profile,scenario,n_bad,trials,anomaly_detected,culprit_identified,"
         "consensus_recovered,poison_accepted,detection_rate_pct,recovery_rate_pct,poison_accept_rate_pct\n";
    for (const auto &r : rows) {
        f << r.profile << "," << r.scenario << "," << r.n_bad << "," << r.trials << ","
          << r.anomaly_detected << "," << r.culprit_identified << ","
          << r.consensus_recovered << "," << r.poison_accepted << ","
          << std::fixed << std::setprecision(2) << r.detection_rate_pct << ","
          << r.recovery_rate_pct << "," << r.poison_accept_rate_pct << "\n";
    }
}

static void write_full_json(
    const fs::path &p,
    const std::vector<StressRow> &stress_rows,
    const std::vector<UCurveRow> &u_rows,
    const std::vector<FoldingBenchRow> &fold_rows,
    const std::vector<PoisonRow> &poison_rows) {
    std::ofstream f(p);
    f << std::fixed << std::setprecision(4);
    f << "{\n";
    f << "  \"seal_noise_stress\": [\n";
    for (std::size_t i = 0; i < stress_rows.size(); ++i) {
        const auto &r = stress_rows[i];
        f << "    {\"workload\":\"" << r.workload << "\",\"profile\":\"" << r.profile
          << "\",\"d\":" << r.d << ",\"p\":" << r.p
          << ",\"q_key_bits\":" << r.q_key_bits << ",\"q_data_bits\":" << r.q_data_bits
          << ",\"track\":\"" << r.track << "\",\"u_max\":" << r.u_max
          << ",\"w_k\":" << r.w_k << ",\"H_k\":" << r.H_k
          << ",\"route\":\"" << r.route << "\",\"subset\":\"" << r.subset
          << "\",\"seal_budget_ctS\":" << r.seal_budget_ctS
          << ",\"inner_noise_bits\":" << r.inner_noise_bits
          << ",\"smudge_bits\":" << r.smudge_bits
          << ",\"total_noise_bits\":" << r.total_noise_bits
          << ",\"margin_bits\":" << r.margin_bits
          << ",\"max_err\":" << r.max_err << ",\"off_slot_leak\":" << r.off_slot_leak
          << ",\"comp_ms\":" << r.comp_ms << ",\"status\":\"" << r.status << "\"}"
          << (i + 1 < stress_rows.size() ? "," : "") << "\n";
    }
    f << "  ],\n  \"u_accum_curve\": [\n";
    for (std::size_t i = 0; i < u_rows.size(); ++i) {
        const auto &r = u_rows[i];
        f << "    {\"workload\":\"" << r.workload << "\",\"profile\":\"" << r.profile
          << "\",\"track\":\"" << r.track << "\",\"u_steps\":" << r.u_steps
          << ",\"q_data_bits\":" << r.q_data_bits
          << ",\"seal_budget_W0\":" << r.seal_budget_W0
          << ",\"seal_budget_ctS\":" << r.seal_budget_ctS
          << ",\"inner_noise_bits\":" << r.inner_noise_bits
          << ",\"r2_total_bits\":" << r.r2_total_bits << ",\"r2_margin_bits\":" << r.r2_margin_bits
          << ",\"r2_max_err\":" << r.r2_max_err
          << ",\"r1_total_bits\":" << r.r1_total_bits << ",\"r1_margin_bits\":" << r.r1_margin_bits
          << ",\"r1_max_err\":" << r.r1_max_err << "}"
          << (i + 1 < u_rows.size() ? "," : "") << "\n";
    }
    f << "  ],\n  \"scheme2_folding_bench\": [\n";
    for (std::size_t i = 0; i < fold_rows.size(); ++i) {
        const auto &r = fold_rows[i];
        f << "    {\"profile\":\"" << r.profile << "\",\"d\":" << r.d
          << ",\"q_data_bits\":" << r.q_data_bits << ",\"limbs\":" << r.limbs
          << ",\"w_k\":" << r.w_k << ",\"agents_per_block\":" << r.agents_per_block
          << ",\"public_c0_fold_ms\":" << r.public_c0_fold_ms
          << ",\"member_block_fold_mean_ms\":" << r.member_block_fold_mean_ms
          << ",\"member_block_fold_std_ms\":" << r.member_block_fold_std_ms
          << ",\"all5_block_fold_ms\":" << r.all5_block_fold_ms
          << ",\"per_agent_mask_smudge_mean_ms\":" << r.per_agent_mask_smudge_mean_ms
          << ",\"per_agent_mask_smudge_std_ms\":" << r.per_agent_mask_smudge_std_ms
          << ",\"agent_combine_r2_mean_ms\":" << r.agent_combine_r2_mean_ms
          << ",\"agent_combine_r1_mean_ms\":" << r.agent_combine_r1_mean_ms
          << ",\"share_raw_bytes\":" << r.share_raw_bytes
          << ",\"share_packed_bytes\":" << r.share_packed_bytes
          << ",\"downlink_r2_3shares_KB\":" << r.downlink_r2_3shares_KB
          << ",\"downlink_r1_5shares_KB\":" << r.downlink_r1_5shares_KB << "}"
          << (i + 1 < fold_rows.size() ? "," : "") << "\n";
    }
    f << "  ],\n  \"poison_test\": [\n";
    for (std::size_t i = 0; i < poison_rows.size(); ++i) {
        const auto &r = poison_rows[i];
        f << "    {\"profile\":\"" << r.profile << "\",\"scenario\":\"" << r.scenario
          << "\",\"n_bad\":" << r.n_bad << ",\"trials\":" << r.trials
          << ",\"anomaly_detected\":" << r.anomaly_detected
          << ",\"culprit_identified\":" << r.culprit_identified
          << ",\"consensus_recovered\":" << r.consensus_recovered
          << ",\"poison_accepted\":" << r.poison_accepted
          << ",\"detection_rate_pct\":" << r.detection_rate_pct
          << ",\"recovery_rate_pct\":" << r.recovery_rate_pct
          << ",\"poison_accept_rate_pct\":" << r.poison_accept_rate_pct << "}"
          << (i + 1 < poison_rows.size() ? "," : "") << "\n";
    }
    f << "  ]\n}\n";
}

int main(int argc, char **argv) {
    std::string routing_trace = "../../B1_exp1_marl/traces/trace_routing_N64_T30.json";
    std::string battle_trace = "../../B1_exp1_marl/traces/trace_battle_N64_T30.json";
    std::string out_dir_str = "../results";
    int poison_trials = 100;

    for (int i = 1; i + 1 < argc; i += 2) {
        std::string flag = argv[i];
        if (flag == "--routing-trace") routing_trace = argv[i + 1];
        else if (flag == "--battle-trace") battle_trace = argv[i + 1];
        else if (flag == "--out-dir") out_dir_str = argv[i + 1];
        else if (flag == "--poison-trials") poison_trials = std::stoi(argv[i + 1]);
    }

    fs::path out_dir(out_dir_str);
    fs::create_directories(out_dir);

    std::cout << "================================================================================\n";
    std::cout << "AgentZKFHE 1.1 — Dialogue 2 (B2): SEAL 4.1.2 Noise & Scheme 2 Formal Benchmark\n";
    std::cout << "================================================================================\n";

    LayerWorkload wl_routing = load_real_trace(routing_trace, "Routing_L2", "layer2");
    LayerWorkload wl_battle = load_real_trace(battle_trace, "Battle_L1", "layer1");
    LayerWorkload wl_synth = build_synthetic_worst_workload();

    SealProfile prof_A{"Config_A_Main", 8192, 114689ULL, {43, 43, 43, 43, 44}};
    SealProfile prof_B{"Config_B_HeavyFallback", 16384, 163841ULL, {42, 42, 42, 42, 42, 45}};
    SealProfile prof_NoNorm{"Baseline_NoLocalNorm_D64", 8192, 4423681ULL, {43, 43, 43, 43, 44}};

    // Exp 2.1
    std::vector<StressRow> stress_rows;
    std::vector<const LayerWorkload *> workloads = {&wl_routing, &wl_battle, &wl_synth};

    for (const auto *wl : workloads) {
        run_stress_case(*wl, prof_A, false, 0,   false, stress_rows);
        run_stress_case(*wl, prof_A, false, 192, true,  stress_rows);
        run_stress_case(*wl, prof_A, true,  0,   false, stress_rows);
        run_stress_case(*wl, prof_A, true,  192, false, stress_rows);
        run_stress_case(*wl, prof_B, false, 192, false, stress_rows);
        run_stress_case(*wl, prof_B, true,  192, true,  stress_rows);
        run_stress_case(*wl, prof_NoNorm, false, 192, false, stress_rows);
        run_stress_case(*wl, prof_NoNorm, true,  192, false, stress_rows);
    }
    write_stress_csv(out_dir / "b2_seal_noise_stress.csv", stress_rows);

    std::int64_t max_pass_leak = 0;
    for (const auto &r : stress_rows) {
        if (r.status == "PASS") max_pass_leak = std::max<std::int64_t>(max_pass_leak, r.off_slot_leak);
    }

    std::cout << "\n--- Exp 2.1 Summary: SEAL 4.1.2 Noise Stress (U=192 Highlight) ---\n";
    std::cout << std::left << std::setw(21) << "Workload" << std::setw(25) << "Profile"
              << std::setw(8) << "Track" << std::setw(19) << "Route"
              << std::right << std::setw(6) << "ctS" << std::setw(6) << "InB"
              << std::setw(7) << "TotB" << std::setw(7) << "MrgB"
              << std::setw(9) << "MaxErr" << "  Status\n";
    for (const auto &r : stress_rows) {
        if (r.u_max != 192) continue;
        std::cout << std::left << std::setw(21) << r.workload << std::setw(25) << r.profile
                  << std::setw(8) << r.track << std::setw(19) << r.route
                  << std::right << std::setw(6) << r.seal_budget_ctS << std::setw(6) << r.inner_noise_bits
                  << std::setw(7) << r.total_noise_bits << std::setw(7) << r.margin_bits
                  << std::setw(9) << r.max_err << "  " << r.status << "\n";
    }
    std::cout << "--> Isolation sanity check across ALL PASS rows: max(off_slot_leak) = " << max_pass_leak << "\n";

    // Exp 2.2
    std::vector<UCurveRow> u_rows;
    run_u_accum_curve(wl_battle, prof_A, false, u_rows);
    run_u_accum_curve(wl_battle, prof_A, true,  u_rows);
    run_u_accum_curve(wl_synth,  prof_A, false, u_rows);
    run_u_accum_curve(wl_synth,  prof_A, true,  u_rows);
    run_u_accum_curve(wl_synth,  prof_B, true,  u_rows);
    write_ucurve_csv(out_dir / "b2_u_accum_curve.csv", u_rows);

    std::cout << "\n--- Exp 2.2 Summary: DeltaW Noise Curve (Battle_L1 & Synthetic_Worst) ---\n";
    std::cout << std::left << std::setw(21) << "Workload" << std::setw(23) << "Profile"
              << std::setw(8) << "Track" << std::right << std::setw(5) << "u"
              << std::setw(7) << "W0_bdg" << std::setw(8) << "ctS_bdg"
              << std::setw(6) << "InB" << std::setw(8) << "R2_mrg" << std::setw(8) << "R1_mrg"
              << std::setw(7) << "R1_err\n";
    for (const auto &r : u_rows) {
        if (r.u_steps == 0 || r.u_steps == 64 || r.u_steps == 128 || r.u_steps == 192) {
            std::cout << std::left << std::setw(21) << r.workload << std::setw(23) << r.profile
                      << std::setw(8) << r.track << std::right << std::setw(5) << r.u_steps
                      << std::setw(7) << r.seal_budget_W0 << std::setw(8) << r.seal_budget_ctS
                      << std::setw(6) << r.inner_noise_bits << std::setw(8) << r.r2_margin_bits
                      << std::setw(8) << r.r1_margin_bits << std::setw(7) << r.r1_max_err << "\n";
        }
    }

    // Exp 2.3
    std::vector<FoldingBenchRow> fold_rows;
    run_folding_bench(prof_A, fold_rows);
    run_folding_bench(prof_B, fold_rows);
    write_folding_csv(out_dir / "b2_scheme2_folding_bench.csv", fold_rows);

    std::cout << "\n--- Exp 2.3 Summary: Scheme 2 Folding & Isolation Latency ---\n";
    std::cout << std::left << std::setw(23) << "Profile" << std::right << std::setw(4) << "w_k"
              << std::setw(11) << "Fold1(ms)" << std::setw(11) << "Fold5(ms)"
              << std::setw(12) << "Iso+Sm(ms)" << std::setw(10) << "R2_dec"
              << std::setw(10) << "R1_dec" << std::setw(12) << "R2_DL(KB)"
              << std::setw(12) << "R1_DL(KB)\n";
    for (const auto &r : fold_rows) {
        std::cout << std::left << std::setw(23) << r.profile << std::right << std::setw(4) << r.w_k
                  << std::fixed << std::setprecision(3)
                  << std::setw(11) << r.member_block_fold_mean_ms
                  << std::setw(11) << r.all5_block_fold_ms
                  << std::setw(12) << r.per_agent_mask_smudge_mean_ms
                  << std::setw(10) << r.agent_combine_r2_mean_ms
                  << std::setw(10) << r.agent_combine_r1_mean_ms
                  << std::setprecision(1)
                  << std::setw(12) << r.downlink_r2_3shares_KB
                  << std::setw(12) << r.downlink_r1_5shares_KB << "\n";
    }

    // Exp 2.4
    std::vector<PoisonRow> poison_rows;
    run_poison_suite(wl_battle, prof_A, poison_trials, poison_rows);
    write_poison_csv(out_dir / "b2_poison_test.csv", poison_rows);

    std::cout << "\n--- Exp 2.4 Summary: Route 1 (3,5) Delta=24 Anti-Poisoning (" << poison_trials << " trials/mode) ---\n";
    std::cout << std::left << std::setw(24) << "Scenario" << std::right << std::setw(5) << "Bad"
              << std::setw(11) << "Detect%" << std::setw(11) << "Culprit"
              << std::setw(11) << "Recov%" << std::setw(13) << "PoisonAcc%\n";
    for (const auto &r : poison_rows) {
        std::cout << std::left << std::setw(24) << r.scenario << std::right << std::setw(5) << r.n_bad
                  << std::fixed << std::setprecision(1)
                  << std::setw(11) << r.detection_rate_pct
                  << std::setw(11) << r.culprit_identified
                  << std::setw(11) << r.recovery_rate_pct
                  << std::setw(13) << r.poison_accept_rate_pct << "\n";
    }

    write_full_json(out_dir / "b2_seal_full.json", stress_rows, u_rows, fold_rows, poison_rows);
    std::cout << "\n[Done] All B2 SEAL CSVs + b2_seal_full.json written to: " << out_dir << "\n";
    return 0;
}