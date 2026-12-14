#pragma once

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <numeric>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace agentzkfhe {

constexpr std::int32_t kGraphBinMagic = 0x41475A33; // "AGZ3"

struct GraphStep {
    int t_id = 0;
    int N = 0;
    int L = 128;
    int M = 8;
    int Q_w = 256;
    int tau_w = 2;
    int num_edges = 0;

    std::vector<std::int32_t> v_int;        // N * L
    std::vector<std::int32_t> row_ptr;      // N + 1
    std::vector<std::int32_t> col_idx;      // num_edges (sorted ascending per row)
    std::vector<std::int32_t> edge_weights; // num_edges * M
    std::vector<std::int32_t> self_weights; // N * M
    std::vector<std::int32_t> y_rem_gt;     // N * L

    std::vector<int> degrees() const {
        std::vector<int> deg(N, 0);
        for (int i = 0; i < N; ++i) {
            deg[i] = row_ptr[i + 1] - row_ptr[i];
        }
        return deg;
    }
};

struct GraphDataset {
    int T = 0;
    int N = 0;
    int L = 128;
    int M = 8;
    int Q_w = 256;
    int tau_w = 2;
    std::vector<GraphStep> steps;
};

inline GraphDataset load_graph_bin(const std::string &path) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) {
        throw std::runtime_error("Cannot open graph binary file: " + path);
    }
    std::int32_t hdr[8] = {};
    ifs.read(reinterpret_cast<char *>(hdr), sizeof(hdr));
    if (!ifs || hdr[0] != kGraphBinMagic) {
        throw std::runtime_error("Invalid AGZ3 magic in file: " + path);
    }
    GraphDataset ds;
    ds.T = hdr[2];
    ds.N = hdr[3];
    ds.L = hdr[4];
    ds.M = hdr[5];
    ds.Q_w = hdr[6];
    ds.tau_w = hdr[7];
    ds.steps.resize(ds.T);

    for (int t = 0; t < ds.T; ++t) {
        std::int32_t shdr[2] = {};
        ifs.read(reinterpret_cast<char *>(shdr), sizeof(shdr));
        if (!ifs) {
            throw std::runtime_error("Truncated step header at t=" + std::to_string(t));
        }
        GraphStep &st = ds.steps[t];
        st.t_id = shdr[0];
        st.num_edges = shdr[1];
        st.N = ds.N;
        st.L = ds.L;
        st.M = ds.M;
        st.Q_w = ds.Q_w;
        st.tau_w = ds.tau_w;

        st.v_int.resize(static_cast<std::size_t>(ds.N) * ds.L);
        st.row_ptr.resize(static_cast<std::size_t>(ds.N) + 1);
        st.col_idx.resize(static_cast<std::size_t>(st.num_edges));
        st.edge_weights.resize(static_cast<std::size_t>(st.num_edges) * ds.M);
        st.self_weights.resize(static_cast<std::size_t>(ds.N) * ds.M);
        st.y_rem_gt.resize(static_cast<std::size_t>(ds.N) * ds.L);

        ifs.read(reinterpret_cast<char *>(st.v_int.data()),
                 static_cast<std::streamsize>(st.v_int.size() * sizeof(std::int32_t)));
        ifs.read(reinterpret_cast<char *>(st.row_ptr.data()),
                 static_cast<std::streamsize>(st.row_ptr.size() * sizeof(std::int32_t)));
        if (st.num_edges > 0) {
            ifs.read(reinterpret_cast<char *>(st.col_idx.data()),
                     static_cast<std::streamsize>(st.col_idx.size() * sizeof(std::int32_t)));
            ifs.read(reinterpret_cast<char *>(st.edge_weights.data()),
                     static_cast<std::streamsize>(st.edge_weights.size() * sizeof(std::int32_t)));
        }
        ifs.read(reinterpret_cast<char *>(st.self_weights.data()),
                 static_cast<std::streamsize>(st.self_weights.size() * sizeof(std::int32_t)));
        ifs.read(reinterpret_cast<char *>(st.y_rem_gt.data()),
                 static_cast<std::streamsize>(st.y_rem_gt.size() * sizeof(std::int32_t)));
        if (!ifs) {
            throw std::runtime_error("Truncated step payload at t=" + std::to_string(t));
        }
    }
    return ds;
}

// ============================================================================
// Module 3: DP Adaptive Bucketing (exact solver + fixed/unbucketed baselines)
// ============================================================================

struct DPConfig {
    int C = 64;                           // units per ciphertext block (d / L)
    double alpha_layer_ms = 3.50;         // amortized per-layer compute cost (calibrated on-platform)
    double beta_fold_ms = 1.000;          // per-block folding slope per (w_k - 1), B2 5-member Config A = 1.000 ms
    double delta_bucket_ms = 0.25;        // per-bucket directory management overhead
    double gamma_boundary_ms = 0.05;      // boundary churn penalty per node near D_k
    int boundary_band = 1;                // R(D_k) counts nodes with deg in [D_k - band + 1, D_k]
    int K_max = 8;                        // max bucket count
    double reserve_ratio = 0.0;           // fraction of block slots reserved for dynamic growth
    std::vector<int> w_candidates = {1, 2, 4, 8, 16, 32}; // must divide C/2 to stay within one BGV half-row
};

struct BucketSpec {
    int bucket_id = 0;
    int D_lo = 1;       // inclusive lower degree bound
    int D_hi = 1;       // inclusive upper degree bound (D_k)
    int w_k = 1;        // units per agent in this bucket
    int cap_per_block = 64; // usable agent slots per block (<= C / w_k)
    int num_nodes = 0;  // active nodes assigned
    int B_k = 0;        // number of ciphertext blocks
    int H_k = 0;        // number of ciphertext layers = ceil(D_hi / w_k)
};

struct BucketPlan {
    std::string method;
    int C = 64;
    int N_total = 0;
    int N_zero_deg = 0;
    std::vector<BucketSpec> buckets;

    int total_blocks = 0;
    int total_layers = 0;          // sum_k B_k * H_k
    int total_fold_units = 0;      // sum_k B_k * (w_k - 1)
    double objective_cost = 0.0;
    double solve_time_ms = 0.0;
    double slot_utilization = 0.0; // total_edges / (total_layers * C)

    std::string summary_str() const {
        std::ostringstream oss;
        oss << "K=" << buckets.size() << " [";
        for (std::size_t k = 0; k < buckets.size(); ++k) {
            if (k > 0) oss << "; ";
            const auto &b = buckets[k];
            oss << "(" << b.D_lo << ".." << b.D_hi << ", w=" << b.w_k
                << ", n=" << b.num_nodes << ", B=" << b.B_k << ", H=" << b.H_k << ")";
        }
        oss << "]";
        return oss.str();
    }
};

inline int usable_agents_per_block(int C, int w_k, double reserve_ratio) {
    int max_agents = C / w_k;
    if (reserve_ratio <= 0.0) return std::max(1, max_agents);
    int usable = static_cast<int>(std::floor((1.0 - reserve_ratio) * max_agents + 1e-9));
    return std::max(1, std::min(max_agents, usable));
}

inline void finalize_plan_stats(BucketPlan &plan, const std::vector<int> &degs, const DPConfig &cfg) {
    plan.C = cfg.C;
    plan.N_total = static_cast<int>(degs.size());
    plan.N_zero_deg = 0;
    long long total_edges = 0;
    for (int d : degs) {
        if (d == 0) plan.N_zero_deg++;
        total_edges += d;
    }

    plan.total_blocks = 0;
    plan.total_layers = 0;
    plan.total_fold_units = 0;
    double obj = 0.0;

    for (std::size_t k = 0; k < plan.buckets.size(); ++k) {
        auto &b = plan.buckets[k];
        b.bucket_id = static_cast<int>(k);
        b.cap_per_block = usable_agents_per_block(cfg.C, b.w_k, cfg.reserve_ratio);
        b.B_k = (b.num_nodes + b.cap_per_block - 1) / b.cap_per_block;
        b.H_k = (b.D_hi + b.w_k - 1) / b.w_k;
        plan.total_blocks += b.B_k;
        plan.total_layers += b.B_k * b.H_k;
        plan.total_fold_units += b.B_k * (b.w_k - 1);
        obj += cfg.alpha_layer_ms * (b.B_k * b.H_k)
             + cfg.beta_fold_ms * (b.B_k * (b.w_k - 1))
             + cfg.delta_bucket_ms;

        if (k + 1 < plan.buckets.size() && cfg.gamma_boundary_ms > 0.0) {
            int band_lo = std::max(b.D_lo, b.D_hi - cfg.boundary_band + 1);
            int r_dk = 0;
            for (int d : degs) {
                if (d >= band_lo && d <= b.D_hi) r_dk++;
            }
            obj += cfg.gamma_boundary_ms * r_dk;
        }
    }
    plan.objective_cost = obj;
    long long total_unit_slots = static_cast<long long>(plan.total_layers) * cfg.C;
    plan.slot_utilization = (total_unit_slots > 0)
                                ? static_cast<double>(total_edges) / static_cast<double>(total_unit_slots)
                                : 0.0;
}

inline BucketPlan solve_dp_bucketing(const std::vector<int> &degs, const DPConfig &cfg) {
    auto t0 = std::chrono::steady_clock::now();

    // Filter valid w_k candidates: must divide C/2 (so every agent's w_k units stay in one BGV half-row)
    std::vector<int> valid_w;
    int half_C = cfg.C / 2;
    for (int w : cfg.w_candidates) {
        if (w >= 1 && w <= half_C && (half_C % w == 0)) {
            valid_w.push_back(w);
        }
    }
    if (valid_w.empty()) valid_w.push_back(1);

    // Collect sorted unique positive degrees and their counts
    std::map<int, int> deg_hist;
    for (int d : degs) {
        if (d > 0) deg_hist[d]++;
    }

    BucketPlan plan;
    plan.method = "DP-Adaptive";
    if (deg_hist.empty()) {
        auto t1 = std::chrono::steady_clock::now();
        plan.solve_time_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        finalize_plan_stats(plan, degs, cfg);
        return plan;
    }

    const int m = static_cast<int>(deg_hist.size());
    std::vector<int> uniq_d(m + 1, 0);
    std::vector<int> pref_cnt(m + 1, 0);
    std::vector<int> boundary_cnt(m + 1, 0);
    {
        int idx = 1;
        for (const auto &kv : deg_hist) {
            uniq_d[idx] = kv.first;
            pref_cnt[idx] = pref_cnt[idx - 1] + kv.second;
            idx++;
        }
        for (int j = 1; j <= m; ++j) {
            int band_lo = uniq_d[j] - cfg.boundary_band + 1;
            int cnt = 0;
            for (int r = j; r >= 1 && uniq_d[r] >= band_lo; --r) {
                cnt += (pref_cnt[r] - pref_cnt[r - 1]);
            }
            boundary_cnt[j] = cnt;
        }
    }

    // Precompute best single-bucket cost(i -> j) covering uniq_d[i+1 .. j]
    const double INF = std::numeric_limits<double>::infinity();
    std::vector<double> seg_cost(static_cast<std::size_t>(m + 1) * (m + 1), INF);
    std::vector<int> seg_w(static_cast<std::size_t>(m + 1) * (m + 1), 1);

    auto idx2 = [m](int i, int j) -> std::size_t {
        return static_cast<std::size_t>(i) * (m + 1) + j;
    };

    for (int i = 0; i < m; ++i) {
        for (int j = i + 1; j <= m; ++j) {
            int n_ij = pref_cnt[j] - pref_cnt[i];
            int D_hi = uniq_d[j];
            double best_c = INF;
            int best_w = valid_w[0];
            for (int w : valid_w) {
                int cap = usable_agents_per_block(cfg.C, w, cfg.reserve_ratio);
                int B = (n_ij + cap - 1) / cap;
                int H = (D_hi + w - 1) / w;
                double c = cfg.alpha_layer_ms * (B * H)
                         + cfg.beta_fold_ms * (B * (w - 1))
                         + cfg.delta_bucket_ms;
                if (c < best_c) {
                    best_c = c;
                    best_w = w;
                }
            }
            seg_cost[idx2(i, j)] = best_c;
            seg_w[idx2(i, j)] = best_w;
        }
    }

    int K_lim = std::min(cfg.K_max, m);
    std::vector<std::vector<double>> dp(K_lim + 1, std::vector<double>(m + 1, INF));
    std::vector<std::vector<int>> parent(K_lim + 1, std::vector<int>(m + 1, -1));
    dp[0][0] = 0.0;

    for (int k = 1; k <= K_lim; ++k) {
        for (int j = k; j <= m; ++j) {
            double best = INF;
            int best_i = -1;
            for (int i = k - 1; i < j; ++i) {
                if (!std::isfinite(dp[k - 1][i])) continue;
                double bpen = (k > 1 && cfg.gamma_boundary_ms > 0.0)
                                  ? cfg.gamma_boundary_ms * boundary_cnt[i]
                                  : 0.0;
                double cand = dp[k - 1][i] + bpen + seg_cost[idx2(i, j)];
                if (cand < best) {
                    best = cand;
                    best_i = i;
                }
            }
            dp[k][j] = best;
            parent[k][j] = best_i;
        }
    }

    int best_K = 1;
    double best_total = INF;
    for (int k = 1; k <= K_lim; ++k) {
        if (dp[k][m] < best_total) {
            best_total = dp[k][m];
            best_K = k;
        }
    }

    // Backtrack
    std::vector<std::pair<int, int>> ranges;
    int cur_j = m;
    for (int k = best_K; k >= 1; --k) {
        int prev_i = parent[k][cur_j];
        ranges.emplace_back(prev_i, cur_j);
        cur_j = prev_i;
    }
    std::reverse(ranges.begin(), ranges.end());

    for (std::size_t idx = 0; idx < ranges.size(); ++idx) {
        int i = ranges[idx].first;
        int j = ranges[idx].second;
        BucketSpec bs;
        bs.bucket_id = static_cast<int>(idx);
        bs.D_lo = (idx == 0) ? 1 : (uniq_d[i] + 1);
        bs.D_hi = uniq_d[j];
        bs.w_k = seg_w[idx2(i, j)];
        bs.num_nodes = pref_cnt[j] - pref_cnt[i];
        plan.buckets.push_back(bs);
    }

    auto t1 = std::chrono::steady_clock::now();
    plan.solve_time_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    finalize_plan_stats(plan, degs, cfg);
    return plan;
}

inline BucketPlan plan_unbucketed(const std::vector<int> &degs, const DPConfig &cfg, int fixed_w = 1) {
    BucketPlan plan;
    plan.method = "Unbucketed-Pad(w=" + std::to_string(fixed_w) + ")";
    int max_d = 0;
    int n_pos = 0;
    for (int d : degs) {
        if (d > 0) {
            n_pos++;
            if (d > max_d) max_d = d;
        }
    }
    if (n_pos > 0) {
        BucketSpec bs;
        bs.bucket_id = 0;
        bs.D_lo = 1;
        bs.D_hi = max_d;
        bs.w_k = fixed_w;
        bs.num_nodes = n_pos;
        plan.buckets.push_back(bs);
    }
    finalize_plan_stats(plan, degs, cfg);
    return plan;
}

inline BucketPlan plan_fixed_uniform_buckets(const std::vector<int> &degs, const DPConfig &cfg,
                                             int K_fixed, bool optimize_w = false) {
    BucketPlan plan;
    plan.method = "FixedUniform(K=" + std::to_string(K_fixed) + (optimize_w ? ",optW)" : ",w=1)");
    int max_d = 0;
    for (int d : degs) {
        if (d > max_d) max_d = d;
    }
    if (max_d == 0) {
        finalize_plan_stats(plan, degs, cfg);
        return plan;
    }
    int half_C = cfg.C / 2;
    std::vector<int> valid_w;
    for (int w : cfg.w_candidates) {
        if (w >= 1 && w <= half_C && (half_C % w == 0)) valid_w.push_back(w);
    }
    if (valid_w.empty()) valid_w.push_back(1);

    int step = std::max(1, (max_d + K_fixed - 1) / K_fixed);
    for (int k = 0; k < K_fixed; ++k) {
        int lo = k * step + 1;
        int hi = (k + 1 == K_fixed) ? max_d : std::min(max_d, (k + 1) * step);
        if (lo > max_d) break;
        int cnt = 0;
        int actual_hi = 0;
        for (int d : degs) {
            if (d >= lo && d <= hi) {
                cnt++;
                if (d > actual_hi) actual_hi = d;
            }
        }
        if (cnt == 0) continue;
        BucketSpec bs;
        bs.D_lo = lo;
        bs.D_hi = actual_hi;
        bs.num_nodes = cnt;
        if (!optimize_w) {
            bs.w_k = 1;
        } else {
            double best_c = std::numeric_limits<double>::infinity();
            int best_w = 1;
            for (int w : valid_w) {
                int cap = usable_agents_per_block(cfg.C, w, cfg.reserve_ratio);
                int B = (cnt + cap - 1) / cap;
                int H = (actual_hi + w - 1) / w;
                double c = cfg.alpha_layer_ms * (B * H) + cfg.beta_fold_ms * (B * (w - 1));
                if (c < best_c) {
                    best_c = c;
                    best_w = w;
                }
            }
            bs.w_k = best_w;
        }
        plan.buckets.push_back(bs);
    }
    finalize_plan_stats(plan, degs, cfg);
    return plan;
}

// ============================================================================
// Module 2: DBCS 1.1 Directory, Co-Source Same-Layer Packing & Dual-Track
// ============================================================================

struct DBCSDirectoryOptions {
    bool enable_hot_track = true;
    bool enable_cosource_packing = true;
    int hot_min_blocks = 2; // source referenced across >= 2 distinct blocks
    int hot_min_refs = 3;   // and total remote references >= 3
};

struct BlockDirectory {
    int global_block_id = 0;
    int bucket_id = 0;
    int local_block_id = 0;
    int w_k = 1;
    int H_k = 1;
    int C = 64;
    int cap_agents = 64;

    // agent_slots[pos] = global agent id (or -1 if clean empty, -2 if tombstone)
    std::vector<int> agent_slots;
    // layer_src[l * C + unit] = remote source node id, or -1 if empty/tombstone
    std::vector<int> layer_src;
    // layer_edge_idx[l * C + unit] = index into CSR col_idx/edge_weights, or -1
    std::vector<int> layer_edge_idx;

    // Hot sources active in each layer l (computed after dual-track classification)
    std::vector<std::vector<int>> layer_hot_sources;
    // Regular sources active in each layer l (distinct non-hot sources)
    std::vector<std::vector<int>> layer_reg_sources;
    // Distinct agents contributing non-zero weights in layer l
    std::vector<std::vector<int>> layer_weight_owners;
};

struct DBCSDirectory {
    BucketPlan plan;
    DBCSDirectoryOptions opts;
    int N = 0;
    std::vector<BlockDirectory> blocks;

    // Mapping: agent_id -> (global_block_id, local_pos); (-1, -1) if zero-degree
    std::vector<std::pair<int, int>> agent_loc;
    std::vector<bool> is_hot_source;

    // Summary counters (aligned with AgentZKFHE 1.1 accounting)
    int num_hot_sources = 0;
    int total_layers = 0;
    int hot_contaminated_layers = 0;   // layers containing >= 1 hot mask multiply
    int total_hot_mask_ops = 0;        // sum over layers of #hot_sources in layer
    int client_feat_hot_cts = 0;       // 1 replicated ct per hot source
    int client_feat_reg_cts = 0;       // sum over layers of #reg_sources in layer
    int client_weight_init_cts = 0;    // sum over layers of #active weight owners in layer
    int layer_feat_passthrough = 0;    // layers with 0 hot and 1 reg source
    int layer_weight_passthrough = 0;  // layers with 1 weight owner
};

inline DBCSDirectory build_dbcs_directory(
    const GraphStep &step,
    const BucketPlan &plan,
    const DBCSDirectoryOptions &opts = DBCSDirectoryOptions()) {

    DBCSDirectory dir;
    dir.plan = plan;
    dir.opts = opts;
    dir.N = step.N;
    dir.agent_loc.assign(step.N, {-1, -1});
    dir.is_hot_source.assign(step.N, false);

    // 1. Group agents into buckets
    const int K = static_cast<int>(plan.buckets.size());
    std::vector<std::vector<int>> bucket_agents(K);
    for (int i = 0; i < step.N; ++i) {
        int deg = step.row_ptr[i + 1] - step.row_ptr[i];
        if (deg == 0) continue;
        int assigned_k = -1;
        for (int k = 0; k < K; ++k) {
            if (deg >= plan.buckets[k].D_lo && deg <= plan.buckets[k].D_hi) {
                assigned_k = k;
                break;
            }
        }
        if (assigned_k < 0) {
            throw std::runtime_error("Agent degree " + std::to_string(deg) + " does not fit any bucket");
        }
        bucket_agents[assigned_k].push_back(i);
    }

    // 2. Partition each bucket into blocks and place edges into layers
    int gblk = 0;
    for (int k = 0; k < K; ++k) {
        const auto &bs = plan.buckets[k];
        const auto &agents = bucket_agents[k];
        int cap = bs.cap_per_block;
        int B_actual = (static_cast<int>(agents.size()) + cap - 1) / cap;

        for (int b = 0; b < B_actual; ++b) {
            BlockDirectory bd;
            bd.global_block_id = gblk;
            bd.bucket_id = k;
            bd.local_block_id = b;
            bd.w_k = bs.w_k;
            bd.H_k = bs.H_k;
            bd.C = plan.C;
            bd.cap_agents = plan.C / bs.w_k;
            bd.agent_slots.assign(bd.cap_agents, -1);
            bd.layer_src.assign(static_cast<std::size_t>(bd.H_k) * bd.C, -1);
            bd.layer_edge_idx.assign(static_cast<std::size_t>(bd.H_k) * bd.C, -1);

            int start = b * cap;
            int end = std::min(static_cast<int>(agents.size()), start + cap);
            int local_cnt = end - start;
            for (int pos = 0; pos < local_cnt; ++pos) {
                int aid = agents[start + pos];
                bd.agent_slots[pos] = aid;
                dir.agent_loc[aid] = {gblk, pos};
            }

            if (!opts.enable_cosource_packing) {
                // Baseline sequential fill by CSR neighbor order
                for (int pos = 0; pos < local_cnt; ++pos) {
                    int aid = bd.agent_slots[pos];
                    int s = step.row_ptr[aid];
                    int e = step.row_ptr[aid + 1];
                    int base_u = pos * bd.w_k;
                    for (int idx = s; idx < e; ++idx) {
                        int k_off = idx - s;
                        int l = k_off / bd.w_k;
                        int u = base_u + (k_off % bd.w_k);
                        bd.layer_src[static_cast<std::size_t>(l) * bd.C + u] = step.col_idx[idx];
                        bd.layer_edge_idx[static_cast<std::size_t>(l) * bd.C + u] = idx;
                    }
                }
            } else {
                // DBCS 1.1 Co-Source Same-Layer Greedy Packing:
                // Group references to the same high-frequency source into the same layer l
                // to minimize hot-mask contamination across layers.
                std::unordered_map<int, std::vector<std::pair<int, int>>> src_to_refs;
                for (int pos = 0; pos < local_cnt; ++pos) {
                    int aid = bd.agent_slots[pos];
                    for (int eidx = step.row_ptr[aid]; eidx < step.row_ptr[aid + 1]; ++eidx) {
                        src_to_refs[step.col_idx[eidx]].emplace_back(pos, eidx);
                    }
                }

                // Sort sources by descending local frequency, tie-break by ascending source ID
                std::vector<int> src_order;
                src_order.reserve(src_to_refs.size());
                for (const auto &kv : src_to_refs) src_order.push_back(kv.first);
                std::sort(src_order.begin(), src_order.end(), [&](int a, int b_id) {
                    auto fa = src_to_refs[a].size();
                    auto fb = src_to_refs[b_id].size();
                    if (fa != fb) return fa > fb;
                    return a < b_id;
                });

                // Track next free sub-slot in [0..w_k) for each (local_pos, layer)
                std::vector<int> used_in_layer(static_cast<std::size_t>(local_cnt) * bd.H_k, 0);
                std::vector<int> layer_load(bd.H_k, 0);

                for (int src : src_order) {
                    const auto &refs = src_to_refs[src];
                    int best_l = 0;
                    if (refs.size() > 1) {
                        // Pick layer that can accommodate the most references to this source
                        int best_fit = -1;
                        for (int l = 0; l < bd.H_k; ++l) {
                            int fit = 0;
                            for (const auto &pr : refs) {
                                int pos = pr.first;
                                if (used_in_layer[static_cast<std::size_t>(pos) * bd.H_k + l] < bd.w_k) {
                                    fit++;
                                }
                            }
                            if (fit > best_fit) {
                                best_fit = fit;
                                best_l = l;
                                if (fit == static_cast<int>(refs.size())) break;
                            }
                        }
                    }

                    for (const auto &pr : refs) {
                        int pos = pr.first;
                        int eidx = pr.second;
                        int target_l = -1;
                        if (refs.size() > 1 &&
                            used_in_layer[static_cast<std::size_t>(pos) * bd.H_k + best_l] < bd.w_k) {
                            target_l = best_l;
                        } else {
                            // Earliest layer with an open slot for this agent
                            for (int l = 0; l < bd.H_k; ++l) {
                                if (used_in_layer[static_cast<std::size_t>(pos) * bd.H_k + l] < bd.w_k) {
                                    target_l = l;
                                    break;
                                }
                            }
                        }
                        if (target_l < 0) {
                            throw std::runtime_error("Co-source packer overflowed H_k layers");
                        }
                        int sub = used_in_layer[static_cast<std::size_t>(pos) * bd.H_k + target_l]++;
                        int u = pos * bd.w_k + sub;
                        bd.layer_src[static_cast<std::size_t>(target_l) * bd.C + u] = src;
                        bd.layer_edge_idx[static_cast<std::size_t>(target_l) * bd.C + u] = eidx;
                        layer_load[target_l]++;
                    }
                }
            }

            dir.blocks.push_back(std::move(bd));
            gblk++;
        }
    }

    // 3. Global dual-track hot-source classification
    std::vector<int> src_total_refs(step.N, 0);
    std::vector<int> src_block_span(step.N, 0);
    std::vector<int> src_last_blk(step.N, -1);

    for (const auto &bd : dir.blocks) {
        for (int src : bd.layer_src) {
            if (src < 0) continue;
            src_total_refs[src]++;
            if (src_last_blk[src] != bd.global_block_id) {
                src_last_blk[src] = bd.global_block_id;
                src_block_span[src]++;
            }
        }
    }

    if (opts.enable_hot_track) {
        for (int s = 0; s < step.N; ++s) {
            if (src_block_span[s] >= opts.hot_min_blocks &&
                src_total_refs[s] >= opts.hot_min_refs) {
                dir.is_hot_source[s] = true;
                dir.num_hot_sources++;
            }
        }
    }
    dir.client_feat_hot_cts = dir.num_hot_sources;

    // 4. Populate per-layer source/weight-owner manifests and summary statistics
    for (auto &bd : dir.blocks) {
        bd.layer_hot_sources.resize(bd.H_k);
        bd.layer_reg_sources.resize(bd.H_k);
        bd.layer_weight_owners.resize(bd.H_k);
        dir.total_layers += bd.H_k;

        for (int l = 0; l < bd.H_k; ++l) {
            std::set<int> hset, rset, wset;
            const std::size_t base = static_cast<std::size_t>(l) * bd.C;
            for (int u = 0; u < bd.C; ++u) {
                int src = bd.layer_src[base + u];
                if (src >= 0) {
                    if (dir.is_hot_source[src]) hset.insert(src);
                    else rset.insert(src);
                    int pos = u / bd.w_k;
                    if (pos < bd.cap_agents && bd.agent_slots[pos] >= 0) {
                        wset.insert(bd.agent_slots[pos]);
                    }
                }
            }
            bd.layer_hot_sources[l].assign(hset.begin(), hset.end());
            bd.layer_reg_sources[l].assign(rset.begin(), rset.end());
            bd.layer_weight_owners[l].assign(wset.begin(), wset.end());

            if (!hset.empty()) {
                dir.hot_contaminated_layers++;
                dir.total_hot_mask_ops += static_cast<int>(hset.size());
            }
            dir.client_feat_reg_cts += static_cast<int>(rset.size());
            dir.client_weight_init_cts += static_cast<int>(wset.size());
            if (hset.empty() && rset.size() == 1) dir.layer_feat_passthrough++;
            if (wset.size() == 1) dir.layer_weight_passthrough++;
        }
    }

    return dir;
}

} // namespace agentzkfhe

// ============================================================================
// Optional standalone self-test:
//   g++ -O3 -std=c++17 -DDP_BUCKETING_SELF_TEST -x c++ scripts/dp_bucketing.hpp -o build/test_dp
// ============================================================================
#ifdef DP_BUCKETING_SELF_TEST
int main(int argc, char **argv) {
    using namespace agentzkfhe;

    std::cout << "=== [Self-Test 1] AgentZKFHE 1.1 Toy Example (N=4, C=4, K=2) ===\n";
    GraphStep toy;
    toy.N = 4; toy.L = 2; toy.M = 2; toy.Q_w = 10; toy.tau_w = 1;
    // Remote edges: 0->{3}; 1->{0,2}; 2->{0,1}; 3->{0,1,2}
    toy.row_ptr = {0, 1, 3, 5, 8};
    toy.col_idx = {3, 0, 2, 0, 1, 0, 1, 2};
    toy.num_edges = 8;

    DPConfig toy_cfg;
    toy_cfg.C = 4;
    toy_cfg.w_candidates = {1, 2};
    BucketPlan toy_plan;
    toy_plan.method = "ToyFixed";
    toy_plan.C = 4;
    toy_plan.buckets.push_back({0, 1, 2, 1, 4, 3, 1, 2});
    toy_plan.buckets.push_back({1, 3, 4, 2, 2, 1, 1, 2});
    finalize_plan_stats(toy_plan, toy.degrees(), toy_cfg);

    DBCSDirectoryOptions toy_opts;
    toy_opts.enable_hot_track = true;
    toy_opts.enable_cosource_packing = true;
    toy_opts.hot_min_blocks = 2;
    toy_opts.hot_min_refs = 3;

    auto toy_dir = build_dbcs_directory(toy, toy_plan, toy_opts);
    std::cout << "  Hot sources            : " << toy_dir.num_hot_sources << " (expected 1, node 0)\n";
    std::cout << "  Hot contaminated layers: " << toy_dir.hot_contaminated_layers << "/" << toy_dir.total_layers << " (expected 2/4)\n";
    std::cout << "  Client feat CTs        : " << (toy_dir.client_feat_hot_cts + toy_dir.client_feat_reg_cts) << " (expected 6)\n";
    std::cout << "  Client weight init CTs : " << toy_dir.client_weight_init_cts << " (expected 7)\n";

    assert(toy_dir.num_hot_sources == 1 && toy_dir.is_hot_source[0]);
    assert(toy_dir.hot_contaminated_layers == 2);
    assert(toy_dir.blocks[0].layer_hot_sources[1].empty());
    assert(toy_dir.blocks[1].layer_hot_sources[1].empty());
    assert(toy_dir.client_feat_hot_cts + toy_dir.client_feat_reg_cts == 6);
    assert(toy_dir.client_weight_init_cts == 7);
    std::cout << "  [PASS] Toy example exact Ground-Truth assertions matched!\n\n";

    if (argc > 1) {
        std::string data_dir = argv[1];
        std::cout << "=== [Self-Test 2] DP Bucketing Preview on as-caida (N=64..8192) ===\n";
        DPConfig cfg;
        cfg.C = 64;
        cfg.alpha_layer_ms = 3.5;
        cfg.beta_fold_ms = 1.0;
        cfg.delta_bucket_ms = 0.25;
        cfg.gamma_boundary_ms = 0.05;
        cfg.K_max = 8;

        for (int N : {64, 128, 256, 512, 1024, 2048, 4096, 8192}) {
            std::string path = data_dir + "/as_caida_N" + std::to_string(N) + ".bin";
            auto ds = load_graph_bin(path);
            auto degs = ds.steps[0].degrees();
            auto p_dp = solve_dp_bucketing(degs, cfg);
            auto p_unb = plan_unbucketed(degs, cfg, 1);
            auto p_fix = plan_fixed_uniform_buckets(degs, cfg, 4, false);
            auto dir = build_dbcs_directory(ds.steps[0], p_dp);

            std::cout << "  N=" << std::setw(4) << N
                      << " | DP_t=" << std::fixed << std::setprecision(3) << p_dp.solve_time_ms << "ms"
                      << " | Layers(DP/Fix4/Unb)=" << std::setw(4) << p_dp.total_layers
                      << "/" << std::setw(4) << p_fix.total_layers
                      << "/" << std::setw(6) << p_unb.total_layers
                      << " | Hot=" << std::setw(3) << dir.num_hot_sources
                      << " | HotLay=" << dir.hot_contaminated_layers << "/" << dir.total_layers
                      << " | " << p_dp.summary_str() << "\n";
        }
    }
    return 0;
}
#endif