#pragma once

#include "dp_bucketing.hpp"

#include <seal/seal.h>

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace agentzkfhe {

// ============================================================================
// Helper: Config A SEAL BGV context builder (aligned with B2 locked parameters)
//   d = 8192, p = 114689 (17-bit), RNS limbs = {43, 43, 43, 43, 44} (216-bit key, 172-bit data)
// ============================================================================
struct ConfigAParams {
    static constexpr std::size_t kPolyDegree = 8192;
    static constexpr std::uint64_t kPlainModulus = 114689ULL;
    static constexpr std::size_t kHalfSlots = kPolyDegree / 2; // 4096 per BGV row

    static seal::EncryptionParameters make_bgv_params() {
        seal::EncryptionParameters parms(seal::scheme_type::bgv);
        parms.set_poly_modulus_degree(kPolyDegree);
        parms.set_plain_modulus(kPlainModulus);
        parms.set_coeff_modulus(seal::CoeffModulus::Create(kPolyDegree, {43, 43, 43, 43, 44}));
        return parms;
    }
};

inline std::uint64_t to_mod_p(std::int64_t v, std::uint64_t p) {
    std::int64_t r = v % static_cast<std::int64_t>(p);
    if (r < 0) r += static_cast<std::int64_t>(p);
    return static_cast<std::uint64_t>(r);
}

inline std::int64_t from_mod_p_centered(std::uint64_t u, std::uint64_t p) {
    std::uint64_t half = p / 2;
    if (u > half) {
        return static_cast<std::int64_t>(u) - static_cast<std::int64_t>(p);
    }
    return static_cast<std::int64_t>(u);
}

// Measure serialized byte size of a SEAL object (exact wire/storage footprint)
template <typename SealObj>
inline std::size_t seal_serialized_bytes(const SealObj &obj) {
    std::ostringstream oss(std::ios::binary);
    obj.save(oss, seal::compr_mode_type::none);
    return static_cast<std::size_t>(oss.tellp());
}

// ============================================================================
// CSSC Format & Chunking Plan (CCSC.pdf Algorithms 2, 3, 4, 5 & Sec. 4.7)
// ============================================================================

struct CSSCChunk {
    int rows = 0;                 // height h = NNZ[start]
    int cols = 0;                 // width c = end - start
    // Flattened column-major arrays of length rows * cols (padded with -1)
    std::vector<int> col_idx;     // original source node ID, or -1 for padding
    std::vector<int> csr_edge_id; // index into GraphStep::edge_weights, or -1 for padding
};

struct CSSCPartition {
    std::vector<int> row_map;     // sorted original node IDs in this horizontal partition (<= half_slots)
    std::vector<CSSCChunk> chunks;
};

struct CSSCPlan {
    int N = 0;
    int active_rows = 0;
    int half_slots = 4096;
    std::vector<CSSCPartition> partitions;

    int total_chunks = 0;
    int total_logical_rots_per_lane = 0; // sum of HE.Rot calls in Algorithm 4 per single channel lane
    int total_cmults_per_lane = 0;       // sum of inter-chunk mask HE.CMult calls per lane
    int total_adds_per_lane = 0;
    double plan_time_ms = 0.0;
};

inline int count_totalsum_rotations(int c) {
    if (c <= 1) return 0;
    int bits = 0;
    for (int tmp = c; tmp > 0; tmp >>= 1) bits++;
    int rots = 0;
    for (int j = bits - 2; j >= 0; --j) {
        rots++; // w <- w + rot(w, e*r)
        if ((c >> j) & 1) {
            rots++; // w <- ctV + rot(w, r)
        }
    }
    return rots;
}

inline CSSCPlan build_cssc_plan(const GraphStep &step, int half_slots = 4096) {
    auto t0 = std::chrono::steady_clock::now();

    CSSCPlan plan;
    plan.N = step.N;
    plan.half_slots = half_slots;

    // Step 1 (Alg. 5): collect active rows and sort in descending order of nnzRow
    std::vector<int> active;
    active.reserve(step.N);
    for (int i = 0; i < step.N; ++i) {
        if (step.row_ptr[i + 1] > step.row_ptr[i]) {
            active.push_back(i);
        }
    }
    std::stable_sort(active.begin(), active.end(), [&](int a, int b) {
        int da = step.row_ptr[a + 1] - step.row_ptr[a];
        int db = step.row_ptr[b + 1] - step.row_ptr[b];
        if (da != db) return da > db;
        return a < b;
    });
    plan.active_rows = static_cast<int>(active.size());

    // Step 2 (Sec. 4.7): horizontal partitioning so each partition has <= half_slots rows
    for (std::size_t off = 0; off < active.size(); off += static_cast<std::size_t>(half_slots)) {
        std::size_t end = std::min(active.size(), off + static_cast<std::size_t>(half_slots));
        CSSCPartition part;
        part.row_map.assign(active.begin() + off, active.begin() + end);

        int r_part = static_cast<int>(part.row_map.size());
        int max_deg = step.row_ptr[part.row_map[0] + 1] - step.row_ptr[part.row_map[0]];

        // Compute NNZ[j] for each left-aligned column j in [0, max_deg)
        std::vector<int> col_nnz(max_deg, 0);
        for (int p = 0; p < r_part; ++p) {
            int row = part.row_map[p];
            int deg = step.row_ptr[row + 1] - step.row_ptr[row];
            for (int j = 0; j < deg; ++j) {
                col_nnz[j]++;
            }
        }

        // Step 3 (Alg. 2): greedy chunk generation enforcing padded size h * cols <= half_slots
        int col = 0;
        while (col < max_deg) {
            int start_col = col;
            int h = col_nnz[start_col];
            if (h <= 0) break;
            if (h > half_slots) {
                throw std::runtime_error("CSSC partition row count exceeds half_slots");
            }
            int num_cols = 0;
            while (col < max_deg && h * (num_cols + 1) <= half_slots) {
                num_cols++;
                col++;
            }
            if (num_cols == 0) {
                throw std::runtime_error("CSSC chunk cannot fit even a single column");
            }

            CSSCChunk ch;
            ch.rows = h;
            ch.cols = num_cols;
            ch.col_idx.assign(static_cast<std::size_t>(h) * num_cols, -1);
            ch.csr_edge_id.assign(static_cast<std::size_t>(h) * num_cols, -1);

            for (int c_off = 0; c_off < num_cols; ++c_off) {
                int j = start_col + c_off;
                int cnt = col_nnz[j];
                for (int p = 0; p < cnt; ++p) {
                    int orig_row = part.row_map[p];
                    int eidx = step.row_ptr[orig_row] + j;
                    std::size_t slot = static_cast<std::size_t>(c_off) * h + p;
                    ch.col_idx[slot] = step.col_idx[eidx];
                    ch.csr_edge_id[slot] = eidx;
                }
            }

            int rots = count_totalsum_rotations(ch.cols);
            plan.total_chunks++;
            plan.total_logical_rots_per_lane += rots;
            plan.total_adds_per_lane += rots;
            part.chunks.push_back(std::move(ch));
        }

        if (part.chunks.size() > 1) {
            plan.total_cmults_per_lane += static_cast<int>(part.chunks.size());
            plan.total_adds_per_lane += static_cast<int>(part.chunks.size()) - 1;
        }
        plan.partitions.push_back(std::move(part));
    }

    auto t1 = std::chrono::steady_clock::now();
    plan.plan_time_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return plan;
}

// ============================================================================
// Exact SEAL 4.1.2 BGV Evaluation of CSSC (Algorithm 1 & Algorithm 4)
//   pack_dual_halfrow = true  -> CSSC-Packed (2 channels per CT across 2x4096 half-rows;
//                                             weights shared across all 16 channels/head)
//   pack_dual_halfrow = false -> CSSC-Plain  (1 channel per CT; weights still shared per head)
// ============================================================================

struct CSSCRunMetrics {
    std::string mode; // "CSSC-Packed" or "CSSC-Plain"
    int N = 0;
    int L = 128;
    int M = 8;
    int num_partitions = 0;
    int chunks_per_matrix = 0;

    int matrix_cts = 0;
    int vector_cts = 0;
    int output_cts = 0;
    long long he_mults = 0;
    long long he_rots = 0;
    long long he_cmults = 0;
    long long he_adds = 0;

    double plan_ms = 0.0;
    double enc_matrix_ms = 0.0;
    double enc_vector_ms = 0.0;
    double server_mult_ms = 0.0;
    double server_rot_add_ms = 0.0;
    double server_mask_agg_ms = 0.0;
    double server_total_ms = 0.0;
    double decrypt_ms = 0.0;

    std::size_t single_ct_bytes = 0;
    double matrix_upload_MB = 0.0;
    double vector_upload_MB = 0.0;
    double total_upload_MB = 0.0;
    double server_ct_storage_MB = 0.0; // encrypted matrix + vector chunks resident during eval
    double relin_key_MB = 0.0;
    double galois_key_MB = 0.0;

    int min_noise_budget_bits = 0;
    std::int64_t max_abs_err = 0;
};

// Exact HElib totalSum doubling routine (fixes Algorithm 4 odd-bit carry: w <- ctV + rot(w, r))
inline seal::Ciphertext cssc_intra_chunk_totalsum(
    const seal::Ciphertext &ctV,
    int r,
    int c,
    const seal::Evaluator &evaluator,
    const seal::GaloisKeys &galois_keys,
    long long &rot_counter,
    long long &add_counter) {

    if (c <= 1) {
        return ctV;
    }
    seal::Ciphertext w = ctV;
    seal::Ciphertext tmp;
    int e = 1;
    int bits = 0;
    for (int t = c; t > 0; t >>= 1) bits++;

    for (int j = bits - 2; j >= 0; --j) {
        evaluator.rotate_rows(w, e * r, galois_keys, tmp);
        evaluator.add_inplace(w, tmp);
        rot_counter++;
        add_counter++;
        e *= 2;
        if ((c >> j) & 1) {
            evaluator.rotate_rows(w, r, galois_keys, tmp);
            evaluator.add(ctV, tmp, w);
            rot_counter++;
            add_counter++;
            e += 1;
        }
    }
    return w;
}

struct SEALContextBundle {
    seal::SEALContext context;
    seal::KeyGenerator keygen;
    seal::SecretKey secret_key;
    seal::PublicKey public_key;
    seal::RelinKeys relin_keys;
    seal::GaloisKeys galois_keys;
    seal::BatchEncoder encoder;
    seal::Encryptor encryptor;
    seal::Evaluator evaluator;
    seal::Decryptor decryptor;

    double relin_key_MB = 0.0;
    double galois_key_MB = 0.0;

    explicit SEALContextBundle(bool build_galois_keys)
        : context(ConfigAParams::make_bgv_params()),
          keygen(context),
          secret_key(keygen.secret_key()),
          encoder(context),
          encryptor(context, [&]() {
              keygen.create_public_key(public_key);
              return public_key;
          }()),
          evaluator(context),
          decryptor(context, secret_key) {
        keygen.create_relin_keys(relin_keys);
        relin_key_MB = static_cast<double>(seal_serialized_bytes(relin_keys)) / (1024.0 * 1024.0);
        if (build_galois_keys) {
            // Standard powers-of-two rotation keys (as in CCSC.pdf Sec. 5)
            keygen.create_galois_keys(galois_keys);
            galois_key_MB = static_cast<double>(seal_serialized_bytes(galois_keys)) / (1024.0 * 1024.0);
        }
    }
};

inline CSSCRunMetrics run_cssc_seal(
    const GraphStep &step,
    SEALContextBundle &bundle,
    bool pack_dual_halfrow = true,
    bool verify_all_channels = true) {

    const std::uint64_t p = ConfigAParams::kPlainModulus;
    const std::size_t d = ConfigAParams::kPolyDegree;
    const std::size_t half = ConfigAParams::kHalfSlots;
    const int head_dim = step.L / step.M;
    const int lanes_per_ct = pack_dual_halfrow ? 2 : 1;
    if (head_dim % lanes_per_ct != 0) {
        throw std::runtime_error("head_dim must be divisible by lanes_per_ct");
    }
    const int pairs_per_head = head_dim / lanes_per_ct;

    CSSCPlan plan = build_cssc_plan(step, static_cast<int>(half));

    CSSCRunMetrics res;
    res.mode = pack_dual_halfrow ? "CSSC-Packed" : "CSSC-Plain";
    res.N = step.N;
    res.L = step.L;
    res.M = step.M;
    res.num_partitions = static_cast<int>(plan.partitions.size());
    res.chunks_per_matrix = plan.total_chunks;
    res.plan_ms = plan.plan_time_ms;
    res.relin_key_MB = bundle.relin_key_MB;
    res.galois_key_MB = bundle.galois_key_MB;
    res.min_noise_budget_bits = 999999;

    // Flatten partition/chunk indexing for clean storage
    // Pre-encode inter-chunk binary masks per (part_idx, chunk_idx)
    std::vector<std::vector<seal::Plaintext>> pt_masks(plan.partitions.size());
    for (std::size_t pid = 0; pid < plan.partitions.size(); ++pid) {
        const auto &part = plan.partitions[pid];
        if (part.chunks.size() <= 1) continue;
        pt_masks[pid].resize(part.chunks.size());
        for (std::size_t cid = 0; cid < part.chunks.size(); ++cid) {
            int r = part.chunks[cid].rows;
            std::vector<std::uint64_t> mask_vec(d, 0ULL);
            for (int i = 0; i < r; ++i) {
                mask_vec[i] = 1ULL;
                if (pack_dual_halfrow) mask_vec[half + i] = 1ULL;
            }
            bundle.encoder.encode(mask_vec, pt_masks[pid][cid]);
        }
    }

    // ------------------------------------------------------------------------
    // Stage 1: Client A encrypts CSSC matrix chunks (shared per head m in 0..M-1)
    // ------------------------------------------------------------------------
    std::vector<std::vector<std::vector<seal::Ciphertext>>> ct_mat(
        step.M, std::vector<std::vector<seal::Ciphertext>>(plan.partitions.size()));
    std::vector<std::uint64_t> slot_buf(d, 0ULL);
    seal::Plaintext pt_tmp;

    auto t_enc_m0 = std::chrono::steady_clock::now();
    for (int m = 0; m < step.M; ++m) {
        for (std::size_t pid = 0; pid < plan.partitions.size(); ++pid) {
            const auto &part = plan.partitions[pid];
            ct_mat[m][pid].resize(part.chunks.size());
            for (std::size_t cid = 0; cid < part.chunks.size(); ++cid) {
                const auto &ch = part.chunks[cid];
                std::fill(slot_buf.begin(), slot_buf.end(), 0ULL);
                const std::size_t nslots = ch.csr_edge_id.size();
                for (std::size_t s = 0; s < nslots; ++s) {
                    int eidx = ch.csr_edge_id[s];
                    if (eidx >= 0) {
                        std::uint64_t w = to_mod_p(step.edge_weights[static_cast<std::size_t>(eidx) * step.M + m], p);
                        slot_buf[s] = w;
                        if (pack_dual_halfrow) slot_buf[half + s] = w;
                    }
                }
                bundle.encoder.encode(slot_buf, pt_tmp);
                bundle.encryptor.encrypt(pt_tmp, ct_mat[m][pid][cid]);
                res.matrix_cts++;
            }
        }
    }
    auto t_enc_m1 = std::chrono::steady_clock::now();
    res.enc_matrix_ms = std::chrono::duration<double, std::milli>(t_enc_m1 - t_enc_m0).count();

    if (res.matrix_cts > 0 && !plan.partitions.empty() && !plan.partitions[0].chunks.empty()) {
        res.single_ct_bytes = seal_serialized_bytes(ct_mat[0][0][0]);
    }

    // ------------------------------------------------------------------------
    // Stage 2 + 3 + 4: Process head by head and channel-pair by channel-pair
    // (Memory-efficient while executing 100% genuine SEAL operations for all 128 channels)
    // ------------------------------------------------------------------------
    double enc_vec_ms = 0.0;
    double srv_mult_ms = 0.0;
    double srv_rot_ms = 0.0;
    double srv_mask_ms = 0.0;
    double dec_ms = 0.0;

    std::vector<std::int64_t> y_dec(static_cast<std::size_t>(step.N) * step.L, 0);
    std::vector<std::uint64_t> dec_buf(d, 0ULL);

    for (int m = 0; m < step.M; ++m) {
        for (int g = 0; g < pairs_per_head; ++g) {
            int ch0 = m * head_dim + g * lanes_per_ct;
            int ch1 = pack_dual_halfrow ? (ch0 + 1) : -1;

            for (std::size_t pid = 0; pid < plan.partitions.size(); ++pid) {
                const auto &part = plan.partitions[pid];
                const std::size_t nch = part.chunks.size();

                // Client B: reorganize & encrypt vector chunks for (ch0 [, ch1])
                std::vector<seal::Ciphertext> ct_vec(nch);
                auto tv0 = std::chrono::steady_clock::now();
                for (std::size_t cid = 0; cid < nch; ++cid) {
                    const auto &ch = part.chunks[cid];
                    std::fill(slot_buf.begin(), slot_buf.end(), 0ULL);
                    const std::size_t nslots = ch.col_idx.size();
                    for (std::size_t s = 0; s < nslots; ++s) {
                        int src = ch.col_idx[s];
                        if (src >= 0) {
                            slot_buf[s] = to_mod_p(step.v_int[static_cast<std::size_t>(src) * step.L + ch0], p);
                            if (pack_dual_halfrow) {
                                slot_buf[half + s] = to_mod_p(step.v_int[static_cast<std::size_t>(src) * step.L + ch1], p);
                            }
                        }
                    }
                    bundle.encoder.encode(slot_buf, pt_tmp);
                    bundle.encryptor.encrypt(pt_tmp, ct_vec[cid]);
                    res.vector_cts++;
                }
                auto tv1 = std::chrono::steady_clock::now();
                enc_vec_ms += std::chrono::duration<double, std::milli>(tv1 - tv0).count();

                // Server Step 1: Elementwise HE-Mult + Relinearize
                std::vector<seal::Ciphertext> ct_prod(nch);
                auto tm0 = std::chrono::steady_clock::now();
                for (std::size_t cid = 0; cid < nch; ++cid) {
                    bundle.evaluator.multiply(ct_mat[m][pid][cid], ct_vec[cid], ct_prod[cid]);
                    bundle.evaluator.relinearize_inplace(ct_prod[cid], bundle.relin_keys);
                    res.he_mults++;
                }
                auto tm1 = std::chrono::steady_clock::now();
                srv_mult_ms += std::chrono::duration<double, std::milli>(tm1 - tm0).count();

                // Server Step 2a: Intra-chunk totalSum rotation & addition
                std::vector<seal::Ciphertext> ct_intra(nch);
                auto tr0 = std::chrono::steady_clock::now();
                for (std::size_t cid = 0; cid < nch; ++cid) {
                    const auto &ch = part.chunks[cid];
                    ct_intra[cid] = cssc_intra_chunk_totalsum(
                        ct_prod[cid], ch.rows, ch.cols,
                        bundle.evaluator, bundle.galois_keys,
                        res.he_rots, res.he_adds);
                }
                auto tr1 = std::chrono::steady_clock::now();
                srv_rot_ms += std::chrono::duration<double, std::milli>(tr1 - tr0).count();

                // Server Step 2b: Inter-chunk masking (HE-CMult) and accumulation (HE-Add)
                seal::Ciphertext ct_out;
                auto tk0 = std::chrono::steady_clock::now();
                if (nch == 1) {
                    ct_out = std::move(ct_intra[0]);
                } else {
                    for (std::size_t cid = 0; cid < nch; ++cid) {
                        bundle.evaluator.multiply_plain_inplace(ct_intra[cid], pt_masks[pid][cid]);
                        res.he_cmults++;
                        if (cid == 0) {
                            ct_out = std::move(ct_intra[0]);
                        } else {
                            bundle.evaluator.add_inplace(ct_out, ct_intra[cid]);
                            res.he_adds++;
                        }
                    }
                }
                auto tk1 = std::chrono::steady_clock::now();
                srv_mask_ms += std::chrono::duration<double, std::milli>(tk1 - tk0).count();
                res.output_cts++;

                // Decrypt & scatter via row_map for strict correctness check
                if (verify_all_channels) {
                    int nb = bundle.decryptor.invariant_noise_budget(ct_out);
                    if (nb < res.min_noise_budget_bits) res.min_noise_budget_bits = nb;

                    auto td0 = std::chrono::steady_clock::now();
                    seal::Plaintext pt_out;
                    bundle.decryptor.decrypt(ct_out, pt_out);
                    bundle.encoder.decode(pt_out, dec_buf);
                    auto td1 = std::chrono::steady_clock::now();
                    dec_ms += std::chrono::duration<double, std::milli>(td1 - td0).count();

                    const int r_part = static_cast<int>(part.row_map.size());
                    for (int p_idx = 0; p_idx < r_part; ++p_idx) {
                        int orig_row = part.row_map[p_idx];
                        y_dec[static_cast<std::size_t>(orig_row) * step.L + ch0] =
                            from_mod_p_centered(dec_buf[p_idx], p);
                        if (pack_dual_halfrow) {
                            y_dec[static_cast<std::size_t>(orig_row) * step.L + ch1] =
                                from_mod_p_centered(dec_buf[half + p_idx], p);
                        }
                    }
                }
            }
        }
    }

    res.enc_vector_ms = enc_vec_ms;
    res.server_mult_ms = srv_mult_ms;
    res.server_rot_add_ms = srv_rot_ms;
    res.server_mask_agg_ms = srv_mask_ms;
    res.server_total_ms = srv_mult_ms + srv_rot_ms + srv_mask_ms;
    res.decrypt_ms = dec_ms;

    double ct_mb = static_cast<double>(res.single_ct_bytes) / (1024.0 * 1024.0);
    res.matrix_upload_MB = res.matrix_cts * ct_mb;
    res.vector_upload_MB = res.vector_cts * ct_mb;
    res.total_upload_MB = res.matrix_upload_MB + res.vector_upload_MB;
    res.server_ct_storage_MB = res.total_upload_MB;

    if (verify_all_channels) {
        std::int64_t max_err = 0;
        for (std::size_t idx = 0; idx < y_dec.size(); ++idx) {
            std::int64_t diff = std::abs(y_dec[idx] - static_cast<std::int64_t>(step.y_rem_gt[idx]));
            if (diff > max_err) max_err = diff;
        }
        res.max_abs_err = max_err;
    }

    return res;
}

} // namespace agentzkfhe

// ============================================================================
// Optional standalone self-test (verifies SEAL 4.1.2 Config A CSSC max_err == 0)
// ============================================================================
#ifdef CSSC_BASELINE_SELF_TEST
int main(int argc, char **argv) {
    using namespace agentzkfhe;
    std::string data_dir = (argc > 1) ? argv[1] : "data/prepared";

    std::cout << "=== [CSSC Self-Test] Initializing SEAL 4.1.2 BGV Config A (with GaloisKeys) ===\n";
    auto tk0 = std::chrono::steady_clock::now();
    SEALContextBundle bundle(/*build_galois_keys=*/true);
    auto tk1 = std::chrono::steady_clock::now();
    std::cout << "  KeyGen time: " << std::fixed << std::setprecision(1)
              << std::chrono::duration<double, std::milli>(tk1 - tk0).count() << " ms"
              << " | RelinKeys=" << std::setprecision(2) << bundle.relin_key_MB << " MB"
              << " | GaloisKeys=" << bundle.galois_key_MB << " MB\n\n";

    std::vector<std::string> tests = {
        "as_caida_N64.bin",
        "as_caida_N256.bin",
        "as_caida_N512.bin",
        "routing_layer2_N64_T30.bin"
    };

    for (const auto &fname : tests) {
        auto ds = load_graph_bin(data_dir + "/" + fname);
        const auto &st = ds.steps[0];
        auto m_pack = run_cssc_seal(st, bundle, /*pack_dual_halfrow=*/true, /*verify=*/true);
        std::cout << "  [" << std::setw(26) << fname << "] " << m_pack.mode
                  << " | parts=" << m_pack.num_partitions
                  << " chunks=" << std::setw(2) << m_pack.chunks_per_matrix
                  << " | mult=" << std::setw(4) << m_pack.he_mults
                  << " rot=" << std::setw(4) << m_pack.he_rots
                  << " cmult=" << std::setw(4) << m_pack.he_cmults
                  << " | srv=" << std::fixed << std::setprecision(1) << std::setw(7) << m_pack.server_total_ms << " ms"
                  << " (mult=" << m_pack.server_mult_ms << ", rot=" << m_pack.server_rot_add_ms
                  << ", mask=" << m_pack.server_mask_agg_ms << ")"
                  << " | up=" << std::setprecision(1) << m_pack.total_upload_MB << " MB"
                  << " | nb=" << m_pack.min_noise_budget_bits << "b"
                  << " | max_err=" << m_pack.max_abs_err << "\n";
        assert(m_pack.max_abs_err == 0);
    }

    // Also verify CSSC-Plain on N=64
    auto ds64 = load_graph_bin(data_dir + "/as_caida_N64.bin");
    auto m_plain = run_cssc_seal(ds64.steps[0], bundle, /*pack_dual_halfrow=*/false, /*verify=*/true);
    std::cout << "\n  [as_caida_N64.bin] " << m_plain.mode
              << " | srv=" << std::fixed << std::setprecision(1) << m_plain.server_total_ms << " ms"
              << " | rot=" << m_plain.he_rots
              << " | up=" << m_plain.total_upload_MB << " MB"
              << " | max_err=" << m_plain.max_abs_err << "\n";
    assert(m_plain.max_abs_err == 0);

    std::cout << "\n[PASS] All CSSC SEAL 4.1.2 Config A self-tests passed with max_err = 0!\n";
    return 0;
}
#endif