// ============================================================================
// B3 Stage 3B Script 5 (v1.1): bench_dynamic_ablation.cpp
// Full Genuine Microsoft SEAL 4.1.2 BGV Config A Dynamic Multi-Step Benchmark:
//   - E3-3: 30-step Dynamic Evolution (DBCS-Full 1.1 vs CSSC-Rebuild)
//           on B1 real MARL traces (Routing_L2, Battle_L1) & AS-733 (N=1024, T=30)
//   - E3-4: 6-Variant Clean Component Ablation:
//           1. DBCS-Full       : All 1.1 mechanisms enabled
//           2. wo-Deadband     : tau_w = 0
//           3. wo-TombHyst     : immediate downward migration + -Delta-W zeroing
//           4. wo-CoSource     : Hot-Track ON, Co-Source Same-Layer Packing OFF
//           5. wo-HotTrack     : Hot-Track OFF, Co-Source Packing ON
//           6. wo-LayerRefresh : whole-block refresh on any layer hitting U_max=192
// Fixes in v1.1:
//   - Split wo-CoSource & wo-HotTrack to isolate compute/RVSA gain vs client bandwidth gain
//   - Calibrated hub threshold (min_refs=12 for N<=128, min_refs=24 for N>128)
//   - Cached public hot-mask Plaintext encodings across unchanged layers
//   - Fixed double-refresh bug after tombstone-triggered slot allocation
//   - Added peak hub upload (MB) & decentralized-equivalent CSSC upload metrics
// ============================================================================

#include "cssc_baseline.hpp"
#include "dp_bucketing.hpp"

#include <seal/seal.h>

#include <algorithm>
#include <array>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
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

namespace fs = std::filesystem;
using namespace agentzkfhe;

static double block_fold_5mem_ms(int w_k) {
    return 0.6241 + 1.0004 * static_cast<double>(std::max(0, w_k - 1));
}

struct DynamicDBCSOptions {
    std::string name = "DBCS-Full";
    bool enable_deadband = true;
    bool enable_tombstone_hysteresis = true;
    bool enable_hot_track = true;
    bool enable_cosource_packing = true;
    bool enable_layerwise_refresh = true;
    bool enable_slow_path_rebucket = true;

    int U_max = 192;
    double reserve_ratio = 0.20;
    double tomb_rebucket_thresh = 0.30;
    int hot_min_blocks = 2;
    int hot_min_refs = 24; // auto-scaled to 12 for N <= 128
    int rvsa_F = 16;
    int rvsa_nq = 4;
    int rvsa_nchunk = 16;
};

enum SlotState : int {
    SLOT_CLEAN_EMPTY = 0,
    SLOT_OCCUPIED = 1,
    SLOT_TOMBSTONE = 2
};

struct DynBlock {
    int global_block_id = 0;
    int bucket_id = 0;
    int local_block_id = 0;
    int w_k = 1;
    int H_k = 1;
    int C = 64;
    int cap_agents = 64;

    std::vector<SlotState> slot_state;
    std::vector<int> slot_agent;
    std::vector<int> slot_tomb_time;

    std::vector<int> layer_src;
    std::vector<int> layer_u;
    std::vector<int> layer_last_refresh;
    std::vector<bool> layer_mask_dirty; // invalidates cached plaintext hot masks when topology edits hit layer
    std::vector<std::unordered_map<int, seal::Plaintext>> cached_hot_masks;

    std::vector<seal::Ciphertext> ct_W;
    std::vector<bool> has_ct_W;
};

struct AgentDynCache {
    int bucket_id = -1;
    int global_block_id = -1;
    int local_pos = -1;
    std::array<std::int32_t, 8> self_w = {};
    std::unordered_map<int, std::array<std::int32_t, 8>> remote_w;
    std::unordered_map<int, std::pair<int, int>> slot_map;
};

struct WeightPieceDelta {
    int owner_agent = -1;
    int local_pos = -1;
    int w_k = 1;
    std::vector<std::array<std::int32_t, 8>> sub_deltas;
};

struct StepMetrics {
    int t = 0;
    int num_blocks = 0;
    int num_layers = 0;
    int active_layers = 0;
    int sparse_skip_layers = 0;
    int hot_sources = 0;
    int hot_layers = 0;
    int hot_mask_ops = 0;

    int deadband_intercepted = 0;
    int migrations = 0;
    int neg_dw_zero_cts = 0;
    int refresh_layers = 0;
    int rebuckets = 0;
    int tombstones_active = 0;
    int tombstones_recycled = 0;
    double tombstone_ratio = 0.0;

    int weight_upload_cts = 0;
    int feat_upload_cts = 0;
    double weight_upload_MB = 0.0;
    double feat_upload_MB = 0.0;
    double total_upload_MB = 0.0;
    double cssc_decent_equiv_W_MB = 0.0;

    double dp_or_plan_ms = 0.0;
    double client_enc_ms = 0.0;
    double srv_asm_ms = 0.0;
    double srv_core_ms = 0.0;
    double srv_total_ms = 0.0;
    double scheme2_fold_5mem_ms = 0.0;
    double srv_plus_fold_ms = 0.0;

    long long he_mults = 0;
    long long he_rots = 0;
    long long he_cmults = 0;
    long long he_adds = 0;
    long long rvsa_micro_instances = 0;

    int min_noise_budget_bits = 0;
    std::int64_t max_abs_err_protocol = 0;
    std::int64_t max_deadband_y_drift = 0;
};

struct DynamicRunSummary {
    std::string dataset;
    std::string variant;
    int N = 0;
    int T = 0;
    double total_weight_upload_MB = 0.0;
    double total_feat_upload_MB = 0.0;
    double total_upload_MB = 0.0;
    double total_cssc_decent_equiv_W_MB = 0.0;
    double avg_step_upload_KB_per_agent = 0.0;
    double max_hub_feat_upload_MB = 0.0; // peak 30-step feature upload of the single hottest source

    double total_dp_plan_ms = 0.0;
    double total_client_enc_ms = 0.0;
    double total_srv_asm_ms = 0.0;
    double total_srv_core_ms = 0.0;
    double total_srv_ms = 0.0;
    double total_fold_5mem_ms = 0.0;
    double total_srv_plus_fold_ms = 0.0;

    long long total_he_mults = 0;
    long long total_he_rots = 0;
    long long total_he_cmults = 0;
    long long total_he_adds = 0;
    long long total_rvsa_instances = 0;

    int total_deadband_hits = 0;
    int total_migrations = 0;
    int total_neg_dw_cts = 0;
    int total_refresh_layers = 0;
    int total_rebuckets = 0;
    int total_tombstones_recycled = 0;
    double mean_sparse_skip_ratio = 0.0;
    double mean_hot_layer_ratio = 0.0;
    double max_tombstone_ratio = 0.0;
    int min_noise_budget_bits = 999999;
    std::int64_t max_abs_err_protocol = 0;
    std::int64_t max_deadband_y_drift = 0;

    std::vector<StepMetrics> steps;
};

static long long rvsa_fusion_ops(int n_hot, int n_reg, int F) {
    int total = n_hot + n_reg;
    if (total == 0) return 0;
    if (n_hot == 0 && n_reg == 1) return 0; // PASS_THROUGH
    long long by_fanin = (total > 1) ? ((total - 1 + (F - 2)) / (F - 1)) : 1;
    return std::max<long long>(n_hot, by_fanin);
}

// ============================================================================
// Dynamic DBCS 1.1 Engine (Genuine SEAL 4.1.2 Execution)
// ============================================================================
class DynamicDBCSEngine {
public:
    DynamicDBCSEngine(const DynamicDBCSOptions &opts, const DPConfig &dp_cfg,
                      SEALContextBundle &bundle, double single_ct_bytes)
        : opts_(opts), dp_cfg_(dp_cfg), bundle_(bundle),
          ct_mb_(single_ct_bytes / (1024.0 * 1024.0)) {
        slot_buf_.assign(ConfigAParams::kPolyDegree, 0ULL);
        dec_buf_.assign(ConfigAParams::kPolyDegree, 0ULL);
    }

    DynamicRunSummary run_trace(const std::string &dataset_name, const GraphDataset &ds) {
        DynamicRunSummary sum;
        sum.dataset = dataset_name;
        sum.variant = opts_.name;
        sum.N = ds.N;
        sum.T = ds.T;
        sum.steps.reserve(ds.T);

        eff_hot_min_refs_ = (ds.N <= 128) ? 12 : opts_.hot_min_refs;

        agents_.assign(ds.N, AgentDynCache{});
        per_agent_feat_cts_.assign(ds.N, 0);
        blocks_.clear();
        bucket_blocks_.clear();
        initialized_ = false;

        for (int t = 0; t < ds.T; ++t) {
            StepMetrics sm = execute_step(t, ds.steps[t]);
            assert(sm.max_abs_err_protocol == 0);

            sum.total_weight_upload_MB += sm.weight_upload_MB;
            sum.total_feat_upload_MB += sm.feat_upload_MB;
            sum.total_upload_MB += sm.total_upload_MB;
            sum.total_dp_plan_ms += sm.dp_or_plan_ms;
            sum.total_client_enc_ms += sm.client_enc_ms;
            sum.total_srv_asm_ms += sm.srv_asm_ms;
            sum.total_srv_core_ms += sm.srv_core_ms;
            sum.total_srv_ms += sm.srv_total_ms;
            sum.total_fold_5mem_ms += sm.scheme2_fold_5mem_ms;
            sum.total_srv_plus_fold_ms += sm.srv_plus_fold_ms;
            sum.total_he_mults += sm.he_mults;
            sum.total_he_rots += sm.he_rots;
            sum.total_he_cmults += sm.he_cmults;
            sum.total_he_adds += sm.he_adds;
            sum.total_rvsa_instances += sm.rvsa_micro_instances;
            sum.total_deadband_hits += sm.deadband_intercepted;
            sum.total_migrations += sm.migrations;
            sum.total_neg_dw_cts += sm.neg_dw_zero_cts;
            sum.total_refresh_layers += sm.refresh_layers;
            sum.total_rebuckets += sm.rebuckets;
            sum.total_tombstones_recycled += sm.tombstones_recycled;
            if (sm.tombstone_ratio > sum.max_tombstone_ratio) sum.max_tombstone_ratio = sm.tombstone_ratio;
            if (sm.min_noise_budget_bits > 0 && sm.min_noise_budget_bits < sum.min_noise_budget_bits) {
                sum.min_noise_budget_bits = sm.min_noise_budget_bits;
            }
            if (sm.max_abs_err_protocol > sum.max_abs_err_protocol) sum.max_abs_err_protocol = sm.max_abs_err_protocol;
            if (sm.max_deadband_y_drift > sum.max_deadband_y_drift) sum.max_deadband_y_drift = sm.max_deadband_y_drift;
            sum.steps.push_back(sm);
        }

        double skip_sum = 0.0, hot_sum = 0.0;
        int skip_cnt = 0;
        for (const auto &sm : sum.steps) {
            if (sm.t > 0 && sm.num_layers > 0) {
                skip_sum += static_cast<double>(sm.sparse_skip_layers) / static_cast<double>(sm.num_layers);
                skip_cnt++;
            }
            if (sm.active_layers > 0) {
                hot_sum += static_cast<double>(sm.hot_layers) / static_cast<double>(sm.active_layers);
            }
        }
        sum.mean_sparse_skip_ratio = (skip_cnt > 0) ? (skip_sum / skip_cnt) : 0.0;
        sum.mean_hot_layer_ratio = (!sum.steps.empty()) ? (hot_sum / sum.steps.size()) : 0.0;
        sum.avg_step_upload_KB_per_agent =
            (sum.T > 0 && sum.N > 0)
                ? (sum.total_upload_MB * 1024.0 / (static_cast<double>(sum.T) * sum.N))
                : 0.0;
        int max_cts = per_agent_feat_cts_.empty()
                          ? 0
                          : *std::max_element(per_agent_feat_cts_.begin(), per_agent_feat_cts_.end());
        sum.max_hub_feat_upload_MB = static_cast<double>(max_cts) * ct_mb_;
        if (sum.min_noise_budget_bits == 999999) sum.min_noise_budget_bits = 0;
        return sum;
    }

private:
    DynamicDBCSOptions opts_;
    DPConfig dp_cfg_;
    SEALContextBundle &bundle_;
    double ct_mb_ = 0.5;
    int eff_hot_min_refs_ = 24;

    BucketPlan plan_;
    std::vector<DynBlock> blocks_;
    std::vector<std::vector<int>> bucket_blocks_;
    std::vector<AgentDynCache> agents_;
    std::vector<int> per_agent_feat_cts_;
    bool initialized_ = false;

    std::vector<std::uint64_t> slot_buf_;
    std::vector<std::uint64_t> dec_buf_;
    seal::Plaintext pt_tmp_;

    static constexpr std::uint64_t kP = ConfigAParams::kPlainModulus;

    int find_bucket_for_deg(int deg) const {
        for (std::size_t k = 0; k < plan_.buckets.size(); ++k) {
            if (deg >= plan_.buckets[k].D_lo && deg <= plan_.buckets[k].D_hi) {
                return static_cast<int>(k);
            }
        }
        return -1;
    }

    int append_clean_block(int bucket_id, int t) {
        const auto &bs = plan_.buckets[bucket_id];
        DynBlock blk;
        blk.global_block_id = static_cast<int>(blocks_.size());
        blk.bucket_id = bucket_id;
        blk.local_block_id = static_cast<int>(bucket_blocks_[bucket_id].size());
        blk.w_k = bs.w_k;
        blk.H_k = bs.H_k;
        blk.C = dp_cfg_.C;
        blk.cap_agents = dp_cfg_.C / bs.w_k;
        blk.slot_state.assign(blk.cap_agents, SLOT_CLEAN_EMPTY);
        blk.slot_agent.assign(blk.cap_agents, -1);
        blk.slot_tomb_time.assign(blk.cap_agents, -1);
        blk.layer_src.assign(static_cast<std::size_t>(blk.H_k) * blk.C, -1);
        blk.layer_u.assign(blk.H_k, 0);
        blk.layer_last_refresh.assign(blk.H_k, t);
        blk.layer_mask_dirty.assign(blk.H_k, true);
        blk.cached_hot_masks.resize(blk.H_k);
        blk.ct_W.resize(blk.H_k);
        blk.has_ct_W.assign(blk.H_k, false);

        int gbid = blk.global_block_id;
        blocks_.push_back(std::move(blk));
        bucket_blocks_[bucket_id].push_back(gbid);
        return gbid;
    }

    void full_build_at_step(int t, const GraphStep &step, StepMetrics &sm,
                            std::vector<std::vector<int>> &layer_w_rvsa_inputs,
                            std::vector<std::vector<bool>> &layer_is_refresh) {
        auto degs = step.degrees();
        DPConfig cfg = dp_cfg_;
        cfg.reserve_ratio = opts_.reserve_ratio;
        plan_ = solve_dp_bucketing(degs, cfg);
        sm.dp_or_plan_ms += plan_.solve_time_ms;

        if (!plan_.buckets.empty()) {
            auto &top = plan_.buckets.back();
            top.D_hi = std::max(top.D_hi, top.H_k * top.w_k);
        }

        DBCSDirectoryOptions dopts;
        dopts.enable_hot_track = opts_.enable_hot_track;
        dopts.enable_cosource_packing = opts_.enable_cosource_packing;
        dopts.hot_min_blocks = opts_.hot_min_blocks;
        dopts.hot_min_refs = eff_hot_min_refs_;

        DBCSDirectory dir = build_dbcs_directory(step, plan_, dopts);

        blocks_.clear();
        bucket_blocks_.assign(plan_.buckets.size(), {});
        agents_.assign(step.N, AgentDynCache{});

        blocks_.reserve(dir.blocks.size() + 4);
        for (const auto &bd : dir.blocks) {
            DynBlock blk;
            blk.global_block_id = bd.global_block_id;
            blk.bucket_id = bd.bucket_id;
            blk.local_block_id = bd.local_block_id;
            blk.w_k = bd.w_k;
            blk.H_k = bd.H_k;
            blk.C = bd.C;
            blk.cap_agents = bd.cap_agents;
            blk.slot_state.assign(blk.cap_agents, SLOT_CLEAN_EMPTY);
            blk.slot_agent.assign(blk.cap_agents, -1);
            blk.slot_tomb_time.assign(blk.cap_agents, -1);
            blk.layer_src = bd.layer_src;
            blk.layer_u.assign(blk.H_k, 0);
            blk.layer_last_refresh.assign(blk.H_k, t);
            blk.layer_mask_dirty.assign(blk.H_k, true);
            blk.cached_hot_masks.resize(blk.H_k);
            blk.ct_W.resize(blk.H_k);
            blk.has_ct_W.assign(blk.H_k, false);

            for (int pos = 0; pos < bd.cap_agents; ++pos) {
                int aid = bd.agent_slots[pos];
                if (aid >= 0) {
                    blk.slot_state[pos] = SLOT_OCCUPIED;
                    blk.slot_agent[pos] = aid;
                    agents_[aid].bucket_id = blk.bucket_id;
                    agents_[aid].global_block_id = blk.global_block_id;
                    agents_[aid].local_pos = pos;
                }
            }
            bucket_blocks_[blk.bucket_id].push_back(blk.global_block_id);
            blocks_.push_back(std::move(blk));
        }

        for (int i = 0; i < step.N; ++i) {
            for (int m = 0; m < step.M; ++m) {
                agents_[i].self_w[m] = step.self_weights[static_cast<std::size_t>(i) * step.M + m];
            }
        }
        for (const auto &bd : dir.blocks) {
            for (int l = 0; l < bd.H_k; ++l) {
                const std::size_t lbase = static_cast<std::size_t>(l) * bd.C;
                for (int u = 0; u < bd.C; ++u) {
                    int eidx = bd.layer_edge_idx[lbase + u];
                    if (eidx < 0) continue;
                    int pos = u / bd.w_k;
                    int sub = u % bd.w_k;
                    int aid = bd.agent_slots[pos];
                    int nb = bd.layer_src[lbase + u];
                    std::array<std::int32_t, 8> warr{};
                    for (int m = 0; m < step.M; ++m) {
                        warr[m] = step.edge_weights[static_cast<std::size_t>(eidx) * step.M + m];
                    }
                    agents_[aid].remote_w[nb] = warr;
                    agents_[aid].slot_map[nb] = {l, sub};
                }
            }
        }

        layer_w_rvsa_inputs.assign(blocks_.size(), {});
        layer_is_refresh.assign(blocks_.size(), {});
        const int L = step.L;
        const int M = step.M;
        const int head_dim = L / M;

        for (std::size_t bid = 0; bid < blocks_.size(); ++bid) {
            auto &blk = blocks_[bid];
            layer_w_rvsa_inputs[bid].assign(blk.H_k, 0);
            layer_is_refresh[bid].assign(blk.H_k, true);

            for (int l = 0; l < blk.H_k; ++l) {
                const std::size_t lbase = static_cast<std::size_t>(l) * blk.C;
                int owners = 0;
                for (int pos = 0; pos < blk.cap_agents; ++pos) {
                    if (blk.slot_state[pos] != SLOT_OCCUPIED) continue;
                    int aid = blk.slot_agent[pos];
                    int u_start = pos * blk.w_k;
                    bool has_edge = false;
                    for (int sub = 0; sub < blk.w_k; ++sub) {
                        if (blk.layer_src[lbase + u_start + sub] >= 0) {
                            has_edge = true;
                            break;
                        }
                    }
                    if (!has_edge) continue;

                    std::fill(slot_buf_.begin(), slot_buf_.end(), 0ULL);
                    for (int sub = 0; sub < blk.w_k; ++sub) {
                        int u = u_start + sub;
                        int nb = blk.layer_src[lbase + u];
                        if (nb < 0) continue;
                        const auto &warr = agents_[aid].remote_w.at(nb);
                        std::size_t ubase = static_cast<std::size_t>(u) * L;
                        for (int m = 0; m < M; ++m) {
                            std::uint64_t wm = to_mod_p(warr[m], kP);
                            std::fill_n(slot_buf_.data() + ubase + static_cast<std::size_t>(m) * head_dim,
                                        head_dim, wm);
                        }
                    }

                    seal::Ciphertext ct_wp;
                    auto te0 = std::chrono::steady_clock::now();
                    bundle_.encoder.encode(slot_buf_, pt_tmp_);
                    bundle_.encryptor.encrypt(pt_tmp_, ct_wp);
                    auto te1 = std::chrono::steady_clock::now();
                    sm.client_enc_ms += std::chrono::duration<double, std::milli>(te1 - te0).count();
                    sm.weight_upload_cts++;
                    owners++;

                    if (!blk.has_ct_W[l]) {
                        blk.ct_W[l] = std::move(ct_wp);
                        blk.has_ct_W[l] = true;
                    } else {
                        auto ta0 = std::chrono::steady_clock::now();
                        bundle_.evaluator.add_inplace(blk.ct_W[l], ct_wp);
                        auto ta1 = std::chrono::steady_clock::now();
                        sm.srv_asm_ms += std::chrono::duration<double, std::milli>(ta1 - ta0).count();
                        sm.he_adds++;
                    }
                }
                layer_w_rvsa_inputs[bid][l] = owners;
            }
        }
        initialized_ = true;
    }

    void refresh_layer_seal(int bid, int l, int t, int L, int M,
                            StepMetrics &sm, int &rvsa_inputs_out) {
        auto &blk = blocks_[bid];
        const int head_dim = L / M;
        const std::size_t lbase = static_cast<std::size_t>(l) * blk.C;

        blk.has_ct_W[l] = false;
        blk.layer_u[l] = 0;
        blk.layer_last_refresh[l] = t;
        int owners = 0;

        for (int pos = 0; pos < blk.cap_agents; ++pos) {
            if (blk.slot_state[pos] != SLOT_OCCUPIED) continue;
            int aid = blk.slot_agent[pos];
            int u_start = pos * blk.w_k;
            bool has_edge = false;
            for (int sub = 0; sub < blk.w_k; ++sub) {
                if (blk.layer_src[lbase + u_start + sub] >= 0) {
                    has_edge = true;
                    break;
                }
            }
            if (!has_edge) continue;

            std::fill(slot_buf_.begin(), slot_buf_.end(), 0ULL);
            for (int sub = 0; sub < blk.w_k; ++sub) {
                int u = u_start + sub;
                int nb = blk.layer_src[lbase + u];
                if (nb < 0) continue;
                const auto &warr = agents_[aid].remote_w.at(nb);
                std::size_t ubase = static_cast<std::size_t>(u) * L;
                for (int m = 0; m < M; ++m) {
                    std::uint64_t wm = to_mod_p(warr[m], kP);
                    std::fill_n(slot_buf_.data() + ubase + static_cast<std::size_t>(m) * head_dim,
                                head_dim, wm);
                }
            }

            seal::Ciphertext ct_wp;
            auto te0 = std::chrono::steady_clock::now();
            bundle_.encoder.encode(slot_buf_, pt_tmp_);
            bundle_.encryptor.encrypt(pt_tmp_, ct_wp);
            auto te1 = std::chrono::steady_clock::now();
            sm.client_enc_ms += std::chrono::duration<double, std::milli>(te1 - te0).count();
            sm.weight_upload_cts++;
            owners++;

            if (!blk.has_ct_W[l]) {
                blk.ct_W[l] = std::move(ct_wp);
                blk.has_ct_W[l] = true;
            } else {
                auto ta0 = std::chrono::steady_clock::now();
                bundle_.evaluator.add_inplace(blk.ct_W[l], ct_wp);
                auto ta1 = std::chrono::steady_clock::now();
                sm.srv_asm_ms += std::chrono::duration<double, std::milli>(ta1 - ta0).count();
                sm.he_adds++;
            }
        }
        sm.refresh_layers++;
        rvsa_inputs_out = owners;
    }

    int recycle_tombstones_in_block(int bid) {
        auto &blk = blocks_[bid];
        int min_ref = *std::min_element(blk.layer_last_refresh.begin(), blk.layer_last_refresh.end());
        int recycled = 0;
        for (int pos = 0; pos < blk.cap_agents; ++pos) {
            if (blk.slot_state[pos] == SLOT_TOMBSTONE && min_ref > blk.slot_tomb_time[pos]) {
                blk.slot_state[pos] = SLOT_CLEAN_EMPTY;
                blk.slot_agent[pos] = -1;
                blk.slot_tomb_time[pos] = -1;
                recycled++;
            }
        }
        return recycled;
    }

    // Allocate slot WITHOUT doing premature refresh (defers refresh cleanly to Pass 3 to prevent double-refresh!)
    std::pair<int, int> allocate_slot_in_bucket(
        int bucket_id, int t,
        std::vector<std::vector<int>> &layer_w_rvsa_inputs,
        std::vector<std::vector<bool>> &layer_must_refresh) {

        // 1. Existing clean empty slot
        for (int bid : bucket_blocks_[bucket_id]) {
            const auto &blk = blocks_[bid];
            for (int pos = 0; pos < blk.cap_agents; ++pos) {
                if (blk.slot_state[pos] == SLOT_CLEAN_EMPTY) {
                    return {bid, pos};
                }
            }
        }

        // 2. Recycle an older tombstone by scheduling lagging layers for ONE clean refresh in Pass 3
        for (int bid : bucket_blocks_[bucket_id]) {
            auto &blk = blocks_[bid];
            int oldest_tomb = std::numeric_limits<int>::max();
            int oldest_pos = -1;
            for (int pos = 0; pos < blk.cap_agents; ++pos) {
                if (blk.slot_state[pos] == SLOT_TOMBSTONE && blk.slot_tomb_time[pos] < t) {
                    if (blk.slot_tomb_time[pos] < oldest_tomb) {
                        oldest_tomb = blk.slot_tomb_time[pos];
                        oldest_pos = pos;
                    }
                }
            }
            if (oldest_pos >= 0) {
                for (int l = 0; l < blk.H_k; ++l) {
                    if (blk.layer_last_refresh[l] <= oldest_tomb) {
                        layer_must_refresh[bid][l] = true;
                        blk.layer_last_refresh[l] = t; // will be refreshed once in Pass 3
                    }
                }
                // All tombstones with t_tomb <= oldest_tomb are now cleanly recycled
                for (int pos = 0; pos < blk.cap_agents; ++pos) {
                    if (blk.slot_state[pos] == SLOT_TOMBSTONE && blk.slot_tomb_time[pos] <= oldest_tomb) {
                        blk.slot_state[pos] = SLOT_CLEAN_EMPTY;
                        blk.slot_agent[pos] = -1;
                        blk.slot_tomb_time[pos] = -1;
                    }
                }
                return {bid, oldest_pos};
            }
        }

        // 3. Append a fresh clean block
        int new_bid = append_clean_block(bucket_id, t);
        layer_w_rvsa_inputs.emplace_back(blocks_[new_bid].H_k, 0);
        layer_must_refresh.emplace_back(blocks_[new_bid].H_k, false);
        return {new_bid, 0};
    }

    int pick_layer_for_edge(const DynBlock &blk, int pos, int src) const {
        int u_start = pos * blk.w_k;
        int first_free = -1;
        for (int l = 0; l < blk.H_k; ++l) {
            const std::size_t lbase = static_cast<std::size_t>(l) * blk.C;
            bool has_free = false;
            for (int sub = 0; sub < blk.w_k; ++sub) {
                if (blk.layer_src[lbase + u_start + sub] < 0) {
                    has_free = true;
                    break;
                }
            }
            if (!has_free) continue;
            if (first_free < 0) first_free = l;
            if (opts_.enable_cosource_packing) {
                for (int u = 0; u < blk.C; ++u) {
                    if (blk.layer_src[lbase + u] == src) {
                        return l;
                    }
                }
            } else {
                return l;
            }
        }
        return first_free;
    }

    StepMetrics execute_step(int t, const GraphStep &step) {
        StepMetrics sm;
        sm.t = t;
        sm.min_noise_budget_bits = 999999;

        const int L = step.L;
        const int M = step.M;
        const int head_dim = L / M;

        std::vector<std::vector<int>> layer_w_rvsa_inputs;
        std::vector<std::vector<bool>> layer_must_refresh;

        bool need_rebuild = !initialized_;
        if (initialized_) {
            int max_deg = 0;
            for (int i = 0; i < step.N; ++i) {
                int d = step.row_ptr[i + 1] - step.row_ptr[i];
                if (d > max_deg) max_deg = d;
            }
            int top_cap = plan_.buckets.empty() ? 0 : plan_.buckets.back().D_hi;
            int total_slots = 0, total_tombs = 0;
            for (const auto &blk : blocks_) {
                total_slots += blk.cap_agents;
                for (SlotState st : blk.slot_state) {
                    if (st == SLOT_TOMBSTONE) total_tombs++;
                }
            }
            double tratio = (total_slots > 0) ? (static_cast<double>(total_tombs) / total_slots) : 0.0;
            if (max_deg > top_cap) {
                need_rebuild = true;
                sm.rebuckets = 1;
            } else if (opts_.enable_slow_path_rebucket && tratio > opts_.tomb_rebucket_thresh) {
                need_rebuild = true;
                sm.rebuckets = 1;
            }
        }

        if (need_rebuild) {
            full_build_at_step(t, step, sm, layer_w_rvsa_inputs, layer_must_refresh);
        } else {
            std::vector<std::vector<std::vector<WeightPieceDelta>>> pending(blocks_.size());
            layer_w_rvsa_inputs.assign(blocks_.size(), {});
            layer_must_refresh.assign(blocks_.size(), {});
            for (std::size_t b = 0; b < blocks_.size(); ++b) {
                pending[b].resize(blocks_[b].H_k);
                layer_w_rvsa_inputs[b].assign(blocks_[b].H_k, 0);
                layer_must_refresh[b].assign(blocks_[b].H_k, false);
            }

            auto ensure_pending_size = [&](int bid) {
                if (static_cast<std::size_t>(bid) >= pending.size()) {
                    pending.resize(blocks_.size());
                    for (std::size_t b = 0; b < blocks_.size(); ++b) {
                        if (pending[b].empty()) pending[b].resize(blocks_[b].H_k);
                    }
                }
            };

            struct PendingArrival {
                int aid;
                int target_bucket;
                std::vector<std::pair<int, std::array<std::int32_t, 8>>> edges;
                std::array<std::int32_t, 8> self_w;
            };
            std::vector<PendingArrival> arrivals;

            const int eff_tau_w = opts_.enable_deadband ? step.tau_w : 0;

            for (int aid = 0; aid < step.N; ++aid) {
                auto &ac = agents_[aid];
                int s = step.row_ptr[aid];
                int e = step.row_ptr[aid + 1];
                int cur_deg = e - s;

                std::array<std::int32_t, 8> cur_self{};
                for (int m = 0; m < M; ++m) {
                    cur_self[m] = step.self_weights[static_cast<std::size_t>(aid) * M + m];
                }

                std::vector<std::pair<int, std::array<std::int32_t, 8>>> cur_edges;
                cur_edges.reserve(cur_deg);
                for (int idx = s; idx < e; ++idx) {
                    std::array<std::int32_t, 8> warr{};
                    for (int m = 0; m < M; ++m) {
                        warr[m] = step.edge_weights[static_cast<std::size_t>(idx) * M + m];
                    }
                    cur_edges.emplace_back(step.col_idx[idx], warr);
                }

                bool topo_same = (static_cast<int>(ac.remote_w.size()) == cur_deg);
                int max_diff = 0;
                if (topo_same) {
                    for (int m = 0; m < M; ++m) {
                        int d = std::abs(cur_self[m] - ac.self_w[m]);
                        if (d > max_diff) max_diff = d;
                    }
                    for (const auto &pr : cur_edges) {
                        auto it = ac.remote_w.find(pr.first);
                        if (it == ac.remote_w.end()) {
                            topo_same = false;
                            break;
                        }
                        for (int m = 0; m < M; ++m) {
                            int d = std::abs(pr.second[m] - it->second[m]);
                            if (d > max_diff) max_diff = d;
                        }
                    }
                }

                if (topo_same && max_diff <= eff_tau_w) {
                    if (opts_.enable_deadband && cur_deg > 0) sm.deadband_intercepted++;
                    continue;
                }

                auto depart_old_slot = [&]() {
                    if (ac.global_block_id < 0) return;
                    auto &old_blk = blocks_[ac.global_block_id];
                    int old_pos = ac.local_pos;
                    int u_start = old_pos * old_blk.w_k;

                    if (opts_.enable_tombstone_hysteresis) {
                        old_blk.slot_state[old_pos] = SLOT_TOMBSTONE;
                        old_blk.slot_agent[old_pos] = -1;
                        old_blk.slot_tomb_time[old_pos] = t;
                        for (int l = 0; l < old_blk.H_k; ++l) {
                            const std::size_t lbase = static_cast<std::size_t>(l) * old_blk.C;
                            for (int sub = 0; sub < old_blk.w_k; ++sub) {
                                if (old_blk.layer_src[lbase + u_start + sub] >= 0) {
                                    old_blk.layer_src[lbase + u_start + sub] = -1;
                                    old_blk.layer_mask_dirty[l] = true;
                                }
                            }
                        }
                    } else {
                        std::map<int, std::vector<std::array<std::int32_t, 8>>> neg_by_layer;
                        for (const auto &kv : ac.slot_map) {
                            int nb = kv.first;
                            int l = kv.second.first;
                            int sub = kv.second.second;
                            const auto &old_w = ac.remote_w.at(nb);
                            bool nz = false;
                            for (int m = 0; m < M; ++m) if (old_w[m] != 0) nz = true;
                            if (nz) {
                                auto &vec = neg_by_layer[l];
                                if (vec.empty()) vec.assign(old_blk.w_k, std::array<std::int32_t, 8>{});
                                for (int m = 0; m < M; ++m) vec[sub][m] = -old_w[m];
                            }
                            old_blk.layer_src[static_cast<std::size_t>(l) * old_blk.C + u_start + sub] = -1;
                            old_blk.layer_mask_dirty[l] = true;
                        }
                        for (auto &lkv : neg_by_layer) {
                            WeightPieceDelta wp;
                            wp.owner_agent = aid;
                            wp.local_pos = old_pos;
                            wp.w_k = old_blk.w_k;
                            wp.sub_deltas = std::move(lkv.second);
                            pending[ac.global_block_id][lkv.first].push_back(std::move(wp));
                            sm.neg_dw_zero_cts++;
                        }
                        old_blk.slot_state[old_pos] = SLOT_CLEAN_EMPTY;
                        old_blk.slot_agent[old_pos] = -1;
                        old_blk.slot_tomb_time[old_pos] = -1;
                    }
                    ac.bucket_id = -1;
                    ac.global_block_id = -1;
                    ac.local_pos = -1;
                    ac.remote_w.clear();
                    ac.slot_map.clear();
                };

                if (cur_deg == 0) {
                    depart_old_slot();
                    ac.self_w = cur_self;
                    continue;
                }

                bool must_migrate = false;
                if (ac.global_block_id < 0) {
                    must_migrate = true;
                } else {
                    const auto &cur_bs = plan_.buckets[ac.bucket_id];
                    if (cur_deg > cur_bs.D_hi) {
                        must_migrate = true;
                    } else if (!opts_.enable_tombstone_hysteresis && cur_deg < cur_bs.D_lo) {
                        must_migrate = true;
                    }
                }

                if (must_migrate) {
                    if (ac.global_block_id >= 0) {
                        depart_old_slot();
                        sm.migrations++;
                    }
                    int target_k = find_bucket_for_deg(cur_deg);
                    if (target_k < 0) {
                        throw std::runtime_error("Degree " + std::to_string(cur_deg) + " has no bucket");
                    }
                    arrivals.push_back({aid, target_k, std::move(cur_edges), cur_self});
                    continue;
                }

                // In-place update
                int bid = ac.global_block_id;
                int pos = ac.local_pos;
                auto &blk = blocks_[bid];
                int u_start = pos * blk.w_k;

                std::vector<std::vector<std::array<std::int32_t, 8>>> old_grid(
                    blk.H_k, std::vector<std::array<std::int32_t, 8>>(blk.w_k, std::array<std::int32_t, 8>{}));
                for (const auto &kv : ac.slot_map) {
                    old_grid[kv.second.first][kv.second.second] = ac.remote_w.at(kv.first);
                }

                std::unordered_map<int, std::array<std::int32_t, 8>> cur_map;
                cur_map.reserve(cur_edges.size() * 2 + 1);
                for (const auto &pr : cur_edges) cur_map[pr.first] = pr.second;

                std::vector<int> to_delete;
                for (const auto &kv : ac.slot_map) {
                    if (cur_map.find(kv.first) == cur_map.end()) to_delete.push_back(kv.first);
                }
                for (int nb : to_delete) {
                    auto loc = ac.slot_map[nb];
                    blk.layer_src[static_cast<std::size_t>(loc.first) * blk.C + u_start + loc.second] = -1;
                    blk.layer_mask_dirty[loc.first] = true;
                    ac.slot_map.erase(nb);
                    ac.remote_w.erase(nb);
                }

                for (const auto &pr : cur_edges) {
                    int nb = pr.first;
                    if (ac.slot_map.find(nb) != ac.slot_map.end()) {
                        ac.remote_w[nb] = pr.second;
                    } else {
                        int target_l = pick_layer_for_edge(blk, pos, nb);
                        if (target_l < 0) throw std::runtime_error("In-place edge insertion overflowed H_k");
                        const std::size_t lbase = static_cast<std::size_t>(target_l) * blk.C;
                        int target_sub = -1;
                        for (int sub = 0; sub < blk.w_k; ++sub) {
                            if (blk.layer_src[lbase + u_start + sub] < 0) {
                                target_sub = sub;
                                break;
                            }
                        }
                        assert(target_sub >= 0);
                        blk.layer_src[lbase + u_start + target_sub] = nb;
                        blk.layer_mask_dirty[target_l] = true;
                        ac.slot_map[nb] = {target_l, target_sub};
                        ac.remote_w[nb] = pr.second;
                    }
                }
                ac.self_w = cur_self;

                std::vector<std::vector<std::array<std::int32_t, 8>>> new_grid(
                    blk.H_k, std::vector<std::array<std::int32_t, 8>>(blk.w_k, std::array<std::int32_t, 8>{}));
                for (const auto &kv : ac.slot_map) {
                    new_grid[kv.second.first][kv.second.second] = ac.remote_w.at(kv.first);
                }

                for (int l = 0; l < blk.H_k; ++l) {
                    bool any_nz = false;
                    std::vector<std::array<std::int32_t, 8>> dvec(blk.w_k, std::array<std::int32_t, 8>{});
                    for (int sub = 0; sub < blk.w_k; ++sub) {
                        for (int m = 0; m < M; ++m) {
                            std::int32_t diff = new_grid[l][sub][m] - old_grid[l][sub][m];
                            dvec[sub][m] = diff;
                            if (diff != 0) any_nz = true;
                        }
                    }
                    if (any_nz) {
                        WeightPieceDelta wp;
                        wp.owner_agent = aid;
                        wp.local_pos = pos;
                        wp.w_k = blk.w_k;
                        wp.sub_deltas = std::move(dvec);
                        pending[bid][l].push_back(std::move(wp));
                    }
                }
            }

            // Pass 2: Place incoming migrants cleanly
            for (auto &arr : arrivals) {
                auto loc = allocate_slot_in_bucket(arr.target_bucket, t, layer_w_rvsa_inputs, layer_must_refresh);
                int bid = loc.first;
                int pos = loc.second;
                ensure_pending_size(bid);

                auto &blk = blocks_[bid];
                blk.slot_state[pos] = SLOT_OCCUPIED;
                blk.slot_agent[pos] = arr.aid;
                blk.slot_tomb_time[pos] = -1;

                auto &ac = agents_[arr.aid];
                ac.bucket_id = arr.target_bucket;
                ac.global_block_id = bid;
                ac.local_pos = pos;
                ac.self_w = arr.self_w;
                ac.remote_w.clear();
                ac.slot_map.clear();

                int u_start = pos * blk.w_k;
                std::map<int, std::vector<std::array<std::int32_t, 8>>> pos_by_layer;

                for (const auto &pr : arr.edges) {
                    int nb = pr.first;
                    int target_l = pick_layer_for_edge(blk, pos, nb);
                    if (target_l < 0) throw std::runtime_error("Migrant placement overflowed H_k");
                    const std::size_t lbase = static_cast<std::size_t>(target_l) * blk.C;
                    int target_sub = -1;
                    for (int sub = 0; sub < blk.w_k; ++sub) {
                        if (blk.layer_src[lbase + u_start + sub] < 0) {
                            target_sub = sub;
                            break;
                        }
                    }
                    assert(target_sub >= 0);
                    blk.layer_src[lbase + u_start + target_sub] = nb;
                    blk.layer_mask_dirty[target_l] = true;
                    ac.slot_map[nb] = {target_l, target_sub};
                    ac.remote_w[nb] = pr.second;

                    bool nz = false;
                    for (int m = 0; m < M; ++m) if (pr.second[m] != 0) nz = true;
                    if (nz) {
                        auto &vec = pos_by_layer[target_l];
                        if (vec.empty()) vec.assign(blk.w_k, std::array<std::int32_t, 8>{});
                        vec[target_sub] = pr.second;
                    }
                }

                for (auto &lkv : pos_by_layer) {
                    WeightPieceDelta wp;
                    wp.owner_agent = arr.aid;
                    wp.local_pos = pos;
                    wp.w_k = blk.w_k;
                    wp.sub_deltas = std::move(lkv.second);
                    pending[bid][lkv.first].push_back(std::move(wp));
                }
            }

            // Pass 3: Single unified refresh-or-DeltaW decision per (block, layer) — ZERO double refresh!
            for (std::size_t bid = 0; bid < blocks_.size(); ++bid) {
                auto &blk = blocks_[bid];
                bool any_layer_hit_umax = false;

                for (int l = 0; l < blk.H_k; ++l) {
                    int k_upd = static_cast<int>(pending[bid][l].size());
                    if (k_upd > 0 && blk.layer_u[l] + k_upd >= opts_.U_max) {
                        layer_must_refresh[bid][l] = true;
                        any_layer_hit_umax = true;
                    }
                }
                if (any_layer_hit_umax && !opts_.enable_layerwise_refresh) {
                    // Ablation w/o Layer-Wise Refresh: refresh ALL layers of this block!
                    for (int l = 0; l < blk.H_k; ++l) {
                        layer_must_refresh[bid][l] = true;
                    }
                }

                for (int l = 0; l < blk.H_k; ++l) {
                    if (layer_must_refresh[bid][l]) {
                        int rvsa_in = 0;
                        refresh_layer_seal(static_cast<int>(bid), l, t, L, M, sm, rvsa_in);
                        layer_w_rvsa_inputs[bid][l] = rvsa_in;
                        continue;
                    }

                    const auto &plist = pending[bid][l];
                    if (plist.empty()) {
                        sm.sparse_skip_layers++;
                        layer_w_rvsa_inputs[bid][l] = 0;
                        continue;
                    }

                    int prev_term = blk.has_ct_W[l] ? 1 : 0;
                    layer_w_rvsa_inputs[bid][l] = prev_term + static_cast<int>(plist.size());

                    for (const auto &wp : plist) {
                        std::fill(slot_buf_.begin(), slot_buf_.end(), 0ULL);
                        int u_start = wp.local_pos * wp.w_k;
                        for (int sub = 0; sub < wp.w_k; ++sub) {
                            std::size_t ubase = static_cast<std::size_t>(u_start + sub) * L;
                            for (int m = 0; m < M; ++m) {
                                std::int32_t dv = wp.sub_deltas[sub][m];
                                if (dv == 0) continue;
                                std::uint64_t mod_v = to_mod_p(dv, kP);
                                std::fill_n(slot_buf_.data() + ubase + static_cast<std::size_t>(m) * head_dim,
                                            head_dim, mod_v);
                            }
                        }

                        seal::Ciphertext ct_dw;
                        auto te0 = std::chrono::steady_clock::now();
                        bundle_.encoder.encode(slot_buf_, pt_tmp_);
                        bundle_.encryptor.encrypt(pt_tmp_, ct_dw);
                        auto te1 = std::chrono::steady_clock::now();
                        sm.client_enc_ms += std::chrono::duration<double, std::milli>(te1 - te0).count();
                        sm.weight_upload_cts++;

                        if (!blk.has_ct_W[l]) {
                            blk.ct_W[l] = std::move(ct_dw);
                            blk.has_ct_W[l] = true;
                        } else {
                            auto ta0 = std::chrono::steady_clock::now();
                            bundle_.evaluator.add_inplace(blk.ct_W[l], ct_dw);
                            auto ta1 = std::chrono::steady_clock::now();
                            sm.srv_asm_ms += std::chrono::duration<double, std::milli>(ta1 - ta0).count();
                            sm.he_adds++;
                        }
                        blk.layer_u[l]++;
                    }
                }

                sm.tombstones_recycled += recycle_tombstones_in_block(static_cast<int>(bid));
            }
        }

        // --------------------------------------------------------------------
        // Phase D: Dual-Track Hot Classification, Feature Assembly & Core Multiply-Sum
        // --------------------------------------------------------------------
        std::vector<int> src_total_refs(step.N, 0);
        std::vector<int> src_block_span(step.N, 0);
        std::vector<int> src_last_blk(step.N, -1);
        for (const auto &blk : blocks_) {
            for (int src : blk.layer_src) {
                if (src < 0) continue;
                src_total_refs[src]++;
                if (src_last_blk[src] != blk.global_block_id) {
                    src_last_blk[src] = blk.global_block_id;
                    src_block_span[src]++;
                }
            }
        }

        std::vector<bool> is_hot(step.N, false);
        std::unordered_map<int, seal::Ciphertext> ct_hot_map;
        if (opts_.enable_hot_track) {
            for (int s = 0; s < step.N; ++s) {
                if (src_block_span[s] >= opts_.hot_min_blocks && src_total_refs[s] >= eff_hot_min_refs_) {
                    is_hot[s] = true;
                    sm.hot_sources++;
                }
            }
            if (sm.hot_sources > 0) {
                auto th0 = std::chrono::steady_clock::now();
                for (int s = 0; s < step.N; ++s) {
                    if (!is_hot[s]) continue;
                    const std::int32_t *v_ptr = step.v_int.data() + static_cast<std::size_t>(s) * L;
                    for (int u = 0; u < dp_cfg_.C; ++u) {
                        std::size_t ubase = static_cast<std::size_t>(u) * L;
                        for (int c = 0; c < L; ++c) {
                            slot_buf_[ubase + c] = to_mod_p(v_ptr[c], kP);
                        }
                    }
                    bundle_.encoder.encode(slot_buf_, pt_tmp_);
                    seal::Ciphertext ct_h;
                    bundle_.encryptor.encrypt(pt_tmp_, ct_h);
                    ct_hot_map.emplace(s, std::move(ct_h));
                    sm.feat_upload_cts++;
                    per_agent_feat_cts_[s]++;
                }
                auto th1 = std::chrono::steady_clock::now();
                sm.client_enc_ms += std::chrono::duration<double, std::milli>(th1 - th0).count();
            }
        }

        std::vector<std::int64_t> y_dec(static_cast<std::size_t>(step.N) * L, 0);
        int total_agent_slots = 0;
        const long long chunk_factor = static_cast<long long>(opts_.rvsa_nq) * opts_.rvsa_nchunk;

        for (std::size_t bid = 0; bid < blocks_.size(); ++bid) {
            auto &blk = blocks_[bid];
            sm.num_blocks++;
            sm.num_layers += blk.H_k;
            total_agent_slots += blk.cap_agents;
            for (SlotState st : blk.slot_state) {
                if (st == SLOT_TOMBSTONE) sm.tombstones_active++;
            }

            seal::Ciphertext ct_S;
            bool has_S = false;
            int blk_active_layers = 0;
            long long blk_logical_ops = 0;

            for (int l = 0; l < blk.H_k; ++l) {
                const std::size_t lbase = static_cast<std::size_t>(l) * blk.C;
                std::set<int> hset, rset;
                for (int u = 0; u < blk.C; ++u) {
                    int src = blk.layer_src[lbase + u];
                    if (src < 0) continue;
                    if (is_hot[src]) hset.insert(src);
                    else rset.insert(src);
                }
                if ((hset.empty() && rset.empty()) || !blk.has_ct_W[l]) {
                    continue;
                }

                sm.active_layers++;
                blk_active_layers++;
                if (!hset.empty()) {
                    sm.hot_layers++;
                    sm.hot_mask_ops += static_cast<int>(hset.size());
                }

                blk_logical_ops += rvsa_fusion_ops(static_cast<int>(hset.size()),
                                                   static_cast<int>(rset.size()), opts_.rvsa_F);
                blk_logical_ops += rvsa_fusion_ops(0, layer_w_rvsa_inputs[bid][l], opts_.rvsa_F);

                if (blk.layer_mask_dirty[l]) {
                    blk.cached_hot_masks[l].clear();
                    blk.layer_mask_dirty[l] = false;
                }

                seal::Ciphertext ct_X;
                bool has_X = false;

                // Hot-track masked extraction with per-layer cached plaintext mask encoding
                for (int src : hset) {
                    auto it_m = blk.cached_hot_masks[l].find(src);
                    if (it_m == blk.cached_hot_masks[l].end()) {
                        std::fill(slot_buf_.begin(), slot_buf_.end(), 0ULL);
                        for (int u = 0; u < blk.C; ++u) {
                            if (blk.layer_src[lbase + u] == src) {
                                std::fill_n(slot_buf_.data() + static_cast<std::size_t>(u) * L, L, 1ULL);
                            }
                        }
                        seal::Plaintext pt_m;
                        auto te0 = std::chrono::steady_clock::now();
                        bundle_.encoder.encode(slot_buf_, pt_m);
                        auto te1 = std::chrono::steady_clock::now();
                        sm.srv_asm_ms += std::chrono::duration<double, std::milli>(te1 - te0).count();
                        it_m = blk.cached_hot_masks[l].emplace(src, std::move(pt_m)).first;
                    }

                    auto ta0 = std::chrono::steady_clock::now();
                    seal::Ciphertext ct_masked;
                    bundle_.evaluator.multiply_plain(ct_hot_map.at(src), it_m->second, ct_masked);
                    sm.he_cmults++;
                    if (!has_X) {
                        ct_X = std::move(ct_masked);
                        has_X = true;
                    } else {
                        bundle_.evaluator.add_inplace(ct_X, ct_masked);
                        sm.he_adds++;
                    }
                    auto ta1 = std::chrono::steady_clock::now();
                    sm.srv_asm_ms += std::chrono::duration<double, std::milli>(ta1 - ta0).count();
                }

                // Regular-track feature pieces
                for (int src : rset) {
                    const std::int32_t *v_ptr = step.v_int.data() + static_cast<std::size_t>(src) * L;
                    std::fill(slot_buf_.begin(), slot_buf_.end(), 0ULL);
                    for (int u = 0; u < blk.C; ++u) {
                        if (blk.layer_src[lbase + u] == src) {
                            std::size_t ubase = static_cast<std::size_t>(u) * L;
                            for (int c = 0; c < L; ++c) {
                                slot_buf_[ubase + c] = to_mod_p(v_ptr[c], kP);
                            }
                        }
                    }
                    seal::Ciphertext ct_piece;
                    auto te0 = std::chrono::steady_clock::now();
                    bundle_.encoder.encode(slot_buf_, pt_tmp_);
                    bundle_.encryptor.encrypt(pt_tmp_, ct_piece);
                    auto te1 = std::chrono::steady_clock::now();
                    sm.client_enc_ms += std::chrono::duration<double, std::milli>(te1 - te0).count();
                    sm.feat_upload_cts++;
                    per_agent_feat_cts_[src]++;

                    if (!has_X) {
                        ct_X = std::move(ct_piece);
                        has_X = true;
                    } else {
                        auto ta0 = std::chrono::steady_clock::now();
                        bundle_.evaluator.add_inplace(ct_X, ct_piece);
                        auto ta1 = std::chrono::steady_clock::now();
                        sm.srv_asm_ms += std::chrono::duration<double, std::milli>(ta1 - ta0).count();
                        sm.he_adds++;
                    }
                }

                // Core Depth-1 Zero-Rotation Multiply + Relinearize + Vertical Add
                auto tc0 = std::chrono::steady_clock::now();
                seal::Ciphertext ct_P;
                bundle_.evaluator.multiply(blk.ct_W[l], ct_X, ct_P);
                bundle_.evaluator.relinearize_inplace(ct_P, bundle_.relin_keys);
                sm.he_mults++;
                blk_logical_ops += 1;

                if (!has_S) {
                    ct_S = std::move(ct_P);
                    has_S = true;
                } else {
                    bundle_.evaluator.add_inplace(ct_S, ct_P);
                    sm.he_adds++;
                }
                auto tc1 = std::chrono::steady_clock::now();
                sm.srv_core_ms += std::chrono::duration<double, std::milli>(tc1 - tc0).count();
            }

            if (has_S) {
                if (blk_active_layers > 1) blk_logical_ops += (blk_active_layers - 1);
                sm.rvsa_micro_instances += blk_logical_ops * chunk_factor + 1;
                sm.scheme2_fold_5mem_ms += block_fold_5mem_ms(blk.w_k);

                int nb = bundle_.decryptor.invariant_noise_budget(ct_S);
                if (nb < sm.min_noise_budget_bits) sm.min_noise_budget_bits = nb;

                seal::Plaintext pt_S;
                bundle_.decryptor.decrypt(ct_S, pt_S);
                bundle_.encoder.decode(pt_S, dec_buf_);

                for (int pos = 0; pos < blk.cap_agents; ++pos) {
                    if (blk.slot_state[pos] != SLOT_OCCUPIED) continue;
                    int aid = blk.slot_agent[pos];
                    int u_start = pos * blk.w_k;
                    for (int c = 0; c < L; ++c) {
                        std::uint64_t sum_mod = 0ULL;
                        for (int sub = 0; sub < blk.w_k; ++sub) {
                            sum_mod += dec_buf_[static_cast<std::size_t>(u_start + sub) * L + c];
                            if (sum_mod >= kP) sum_mod -= kP;
                        }
                        y_dec[static_cast<std::size_t>(aid) * L + c] = from_mod_p_centered(sum_mod, kP);
                    }
                }
            }
        }

        // Strict Protocol-Exact Ground Truth Verification
        std::int64_t max_proto_err = 0;
        std::int64_t max_raw_drift = 0;
        for (int aid = 0; aid < step.N; ++aid) {
            std::vector<std::int64_t> y_proto(L, 0);
            for (const auto &kv : agents_[aid].remote_w) {
                int nb = kv.first;
                const auto &warr = kv.second;
                const std::int32_t *v_ptr = step.v_int.data() + static_cast<std::size_t>(nb) * L;
                for (int m = 0; m < M; ++m) {
                    std::int64_t wm = warr[m];
                    int c0 = m * head_dim;
                    for (int off = 0; off < head_dim; ++off) {
                        y_proto[c0 + off] += wm * static_cast<std::int64_t>(v_ptr[c0 + off]);
                    }
                }
            }
            for (int c = 0; c < L; ++c) {
                std::size_t idx = static_cast<std::size_t>(aid) * L + c;
                std::int64_t perr = std::abs(y_dec[idx] - y_proto[c]);
                if (perr > max_proto_err) max_proto_err = perr;
                std::int64_t rerr = std::abs(y_dec[idx] - static_cast<std::int64_t>(step.y_rem_gt[idx]));
                if (rerr > max_raw_drift) max_raw_drift = rerr;
            }
        }

        sm.tombstone_ratio = (total_agent_slots > 0)
                                 ? (static_cast<double>(sm.tombstones_active) / total_agent_slots)
                                 : 0.0;
        sm.weight_upload_MB = static_cast<double>(sm.weight_upload_cts) * ct_mb_;
        sm.feat_upload_MB = static_cast<double>(sm.feat_upload_cts) * ct_mb_;
        sm.total_upload_MB = sm.weight_upload_MB + sm.feat_upload_MB;
        sm.srv_total_ms = sm.srv_asm_ms + sm.srv_core_ms;
        sm.srv_plus_fold_ms = sm.srv_total_ms + sm.scheme2_fold_5mem_ms;
        sm.max_abs_err_protocol = max_proto_err;
        sm.max_deadband_y_drift = max_raw_drift;
        if (sm.min_noise_budget_bits == 999999) sm.min_noise_budget_bits = 0;
        return sm;
    }
};

// ============================================================================
// CSSC-Rebuild Multi-Step Runner (Genuine SEAL 4.1.2 + Decentralized Equiv Metric)
// ============================================================================
static DynamicRunSummary run_cssc_rebuild_trace(
    const std::string &dataset_name,
    const GraphDataset &ds,
    SEALContextBundle &bundle,
    double ct_mb) {

    DynamicRunSummary sum;
    sum.dataset = dataset_name;
    sum.variant = "CSSC-Rebuild";
    sum.N = ds.N;
    sum.T = ds.T;
    sum.steps.reserve(ds.T);

    for (int t = 0; t < ds.T; ++t) {
        CSSCPlan cplan = build_cssc_plan(ds.steps[t], static_cast<int>(ConfigAParams::kHalfSlots));
        // Count how many (agent, chunk) pairs are non-empty if weights are held privately per agent
        long long decent_chunk_slices = 0;
        for (const auto &part : cplan.partitions) {
            for (const auto &ch : part.chunks) {
                decent_chunk_slices += ch.rows; // top ch.rows agents appear in this chunk
            }
        }
        double decent_W_MB = static_cast<double>(decent_chunk_slices * ds.M) * ct_mb;

        CSSCRunMetrics cm = run_cssc_seal(ds.steps[t], bundle, /*pack_dual_halfrow=*/true, /*verify=*/true);
        assert(cm.max_abs_err == 0);

        StepMetrics sm;
        sm.t = t;
        sm.num_blocks = cm.chunks_per_matrix;
        sm.num_layers = cm.num_partitions;
        sm.active_layers = cm.num_partitions;
        sm.weight_upload_cts = cm.matrix_cts;
        sm.feat_upload_cts = cm.vector_cts;
        sm.weight_upload_MB = cm.matrix_upload_MB;
        sm.feat_upload_MB = cm.vector_upload_MB;
        sm.total_upload_MB = cm.total_upload_MB;
        sm.cssc_decent_equiv_W_MB = decent_W_MB;
        sm.dp_or_plan_ms = cm.plan_ms;
        sm.client_enc_ms = cm.enc_matrix_ms + cm.enc_vector_ms;
        sm.srv_asm_ms = 0.0;
        sm.srv_core_ms = cm.server_total_ms;
        sm.srv_total_ms = cm.server_total_ms;
        sm.scheme2_fold_5mem_ms = 0.0;
        sm.srv_plus_fold_ms = cm.server_total_ms;
        sm.he_mults = cm.he_mults;
        sm.he_rots = cm.he_rots;
        sm.he_cmults = cm.he_cmults;
        sm.he_adds = cm.he_adds;
        sm.min_noise_budget_bits = cm.min_noise_budget_bits;
        sm.max_abs_err_protocol = cm.max_abs_err;
        sm.max_deadband_y_drift = 0;

        sum.total_weight_upload_MB += sm.weight_upload_MB;
        sum.total_feat_upload_MB += sm.feat_upload_MB;
        sum.total_upload_MB += sm.total_upload_MB;
        sum.total_cssc_decent_equiv_W_MB += decent_W_MB;
        sum.total_dp_plan_ms += sm.dp_or_plan_ms;
        sum.total_client_enc_ms += sm.client_enc_ms;
        sum.total_srv_core_ms += sm.srv_core_ms;
        sum.total_srv_ms += sm.srv_total_ms;
        sum.total_srv_plus_fold_ms += sm.srv_plus_fold_ms;
        sum.total_he_mults += sm.he_mults;
        sum.total_he_rots += sm.he_rots;
        sum.total_he_cmults += sm.he_cmults;
        sum.total_he_adds += sm.he_adds;
        if (sm.min_noise_budget_bits < sum.min_noise_budget_bits) {
            sum.min_noise_budget_bits = sm.min_noise_budget_bits;
        }
        sum.steps.push_back(sm);
    }

    sum.avg_step_upload_KB_per_agent =
        (sum.T > 0 && sum.N > 0)
            ? (sum.total_upload_MB * 1024.0 / (static_cast<double>(sum.T) * sum.N))
            : 0.0;
    if (sum.min_noise_budget_bits == 999999) sum.min_noise_budget_bits = 0;
    return sum;
}

int main(int argc, char **argv) {
    std::string data_dir = "data/prepared";
    std::string out_dir = "results";

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--data-dir" && i + 1 < argc) data_dir = argv[++i];
        else if (arg == "--out-dir" && i + 1 < argc) out_dir = argv[++i];
    }
    fs::create_directories(out_dir);

    std::cout << "================================================================================\n";
    std::cout << "[B3 Stage 3B v1.1] Dynamic Evolution (E3-3) & 6-Variant Ablation (E3-4)\n";
    std::cout << "  SEAL 4.1.2 BGV Config A | Genuine 30-step execution | U_max = 192\n";
    std::cout << "================================================================================\n" << std::flush;

    SEALContextBundle bundle(/*build_galois_keys=*/true);

    seal::Plaintext pt0;
    std::vector<std::uint64_t> z(ConfigAParams::kPolyDegree, 0ULL);
    bundle.encoder.encode(z, pt0);
    seal::Ciphertext ct0;
    bundle.encryptor.encrypt(pt0, ct0);
    double single_ct_bytes = static_cast<double>(seal_serialized_bytes(ct0));
    double ct_mb = single_ct_bytes / (1024.0 * 1024.0);

    DPConfig dp_cfg;
    dp_cfg.C = 64;
    dp_cfg.alpha_layer_ms = 4.270;
    dp_cfg.beta_fold_ms = 1.0004;
    dp_cfg.delta_bucket_ms = 0.25;
    dp_cfg.gamma_boundary_ms = 0.05;
    dp_cfg.K_max = 8;

    std::ofstream f_steps(out_dir + "/b3_dynamic_steps.csv");
    f_steps << "dataset,variant,t,num_blocks,num_layers,active_layers,sparse_skip_layers,"
            << "hot_sources,hot_layers,deadband_hits,migrations,neg_dw_cts,refresh_layers,rebuckets,"
            << "tombstones_active,tombstones_recycled,tombstone_ratio,"
            << "weight_upload_cts,feat_upload_cts,weight_upload_MB,feat_upload_MB,total_upload_MB,"
            << "cssc_decent_equiv_W_MB,dp_plan_ms,client_enc_ms,srv_asm_ms,srv_core_ms,srv_total_ms,"
            << "scheme2_fold_5mem_ms,srv_plus_fold_ms,he_mults,he_rots,he_cmults,he_adds,"
            << "rvsa_micro_instances,min_noise_budget_bits,max_abs_err_protocol,max_deadband_y_drift\n";

    std::ofstream f_sum(out_dir + "/b3_dynamic_summary.csv");
    f_sum << "dataset,variant,N,T,total_weight_upload_MB,total_feat_upload_MB,total_upload_MB,"
          << "total_cssc_decent_equiv_W_MB,avg_step_upload_KB_per_agent,max_hub_feat_upload_MB,"
          << "total_dp_plan_ms,total_client_enc_ms,"
          << "total_srv_asm_ms,total_srv_core_ms,total_srv_ms,total_fold_5mem_ms,total_srv_plus_fold_ms,"
          << "speedup_vs_cssc_srv,speedup_vs_cssc_with_fold,"
          << "total_he_mults,total_he_rots,total_he_cmults,total_he_adds,total_rvsa_instances,"
          << "total_deadband_hits,total_migrations,total_neg_dw_cts,total_refresh_layers,"
          << "total_rebuckets,total_tombstones_recycled,mean_sparse_skip_ratio,mean_hot_layer_ratio,"
          << "max_tombstone_ratio,min_noise_budget_bits,max_abs_err_protocol,max_deadband_y_drift\n";

    std::ofstream f_ablat(out_dir + "/b3_dynamic_ablation.csv");
    f_ablat << "dataset,variant,N,T,total_weight_upload_MB,total_feat_upload_MB,total_upload_MB,"
            << "max_hub_feat_upload_MB,weight_ratio_vs_full,feat_ratio_vs_full,hub_feat_ratio_vs_full,"
            << "total_srv_ms,total_srv_plus_fold_ms,srv_ratio_vs_full,"
            << "total_he_cmults,total_rvsa_instances,rvsa_ratio_vs_full,"
            << "total_deadband_hits,total_migrations,total_neg_dw_cts,total_refresh_layers,"
            << "mean_sparse_skip_ratio,mean_hot_layer_ratio,max_abs_err_protocol\n";

    auto dump_steps = [&](const DynamicRunSummary &s) {
        for (const auto &sm : s.steps) {
            f_steps << s.dataset << "," << s.variant << "," << sm.t << ","
                    << sm.num_blocks << "," << sm.num_layers << "," << sm.active_layers << ","
                    << sm.sparse_skip_layers << "," << sm.hot_sources << "," << sm.hot_layers << ","
                    << sm.deadband_intercepted << "," << sm.migrations << "," << sm.neg_dw_zero_cts << ","
                    << sm.refresh_layers << "," << sm.rebuckets << ","
                    << sm.tombstones_active << "," << sm.tombstones_recycled << ","
                    << std::fixed << std::setprecision(4) << sm.tombstone_ratio << ","
                    << sm.weight_upload_cts << "," << sm.feat_upload_cts << ","
                    << std::setprecision(2) << sm.weight_upload_MB << "," << sm.feat_upload_MB << ","
                    << sm.total_upload_MB << "," << sm.cssc_decent_equiv_W_MB << ","
                    << std::setprecision(3) << sm.dp_or_plan_ms << ","
                    << std::setprecision(2) << sm.client_enc_ms << "," << sm.srv_asm_ms << ","
                    << sm.srv_core_ms << "," << sm.srv_total_ms << ","
                    << sm.scheme2_fold_5mem_ms << "," << sm.srv_plus_fold_ms << ","
                    << sm.he_mults << "," << sm.he_rots << "," << sm.he_cmults << "," << sm.he_adds << ","
                    << sm.rvsa_micro_instances << "," << sm.min_noise_budget_bits << ","
                    << sm.max_abs_err_protocol << "," << sm.max_deadband_y_drift << "\n";
        }
        f_steps.flush();
    };

    auto dump_summary = [&](const DynamicRunSummary &s, double cssc_srv_ms) {
        double sp_srv = (s.total_srv_ms > 0.0 && cssc_srv_ms > 0.0) ? (cssc_srv_ms / s.total_srv_ms) : 0.0;
        double sp_fold = (s.total_srv_plus_fold_ms > 0.0 && cssc_srv_ms > 0.0)
                             ? (cssc_srv_ms / s.total_srv_plus_fold_ms) : 0.0;
        f_sum << s.dataset << "," << s.variant << "," << s.N << "," << s.T << ","
              << std::fixed << std::setprecision(2)
              << s.total_weight_upload_MB << "," << s.total_feat_upload_MB << "," << s.total_upload_MB << ","
              << s.total_cssc_decent_equiv_W_MB << "," << s.avg_step_upload_KB_per_agent << ","
              << s.max_hub_feat_upload_MB << "," << std::setprecision(3) << s.total_dp_plan_ms << ","
              << std::setprecision(2) << s.total_client_enc_ms << ","
              << s.total_srv_asm_ms << "," << s.total_srv_core_ms << "," << s.total_srv_ms << ","
              << s.total_fold_5mem_ms << "," << s.total_srv_plus_fold_ms << ","
              << std::setprecision(3) << sp_srv << "," << sp_fold << ","
              << s.total_he_mults << "," << s.total_he_rots << "," << s.total_he_cmults << ","
              << s.total_he_adds << "," << s.total_rvsa_instances << ","
              << s.total_deadband_hits << "," << s.total_migrations << "," << s.total_neg_dw_cts << ","
              << s.total_refresh_layers << "," << s.total_rebuckets << "," << s.total_tombstones_recycled << ","
              << std::setprecision(4) << s.mean_sparse_skip_ratio << "," << s.mean_hot_layer_ratio << ","
              << s.max_tombstone_ratio << "," << s.min_noise_budget_bits << ","
              << s.max_abs_err_protocol << "," << s.max_deadband_y_drift << "\n";
        f_sum.flush();
    };

    auto dump_ablation = [&](const DynamicRunSummary &s, const DynamicRunSummary &full) {
        double wr = (full.total_weight_upload_MB > 0.0) ? (s.total_weight_upload_MB / full.total_weight_upload_MB) : 0.0;
        double fr = (full.total_feat_upload_MB > 0.0) ? (s.total_feat_upload_MB / full.total_feat_upload_MB) : 0.0;
        double hr = (full.max_hub_feat_upload_MB > 0.0) ? (s.max_hub_feat_upload_MB / full.max_hub_feat_upload_MB) : 0.0;
        double sr = (full.total_srv_plus_fold_ms > 0.0) ? (s.total_srv_plus_fold_ms / full.total_srv_plus_fold_ms) : 0.0;
        double rr = (full.total_rvsa_instances > 0)
                        ? (static_cast<double>(s.total_rvsa_instances) / full.total_rvsa_instances) : 0.0;
        f_ablat << s.dataset << "," << s.variant << "," << s.N << "," << s.T << ","
                << std::fixed << std::setprecision(2)
                << s.total_weight_upload_MB << "," << s.total_feat_upload_MB << "," << s.total_upload_MB << ","
                << s.max_hub_feat_upload_MB << ","
                << std::setprecision(3) << wr << "," << fr << "," << hr << ","
                << std::setprecision(2) << s.total_srv_ms << "," << s.total_srv_plus_fold_ms << ","
                << std::setprecision(3) << sr << ","
                << s.total_he_cmults << "," << s.total_rvsa_instances << "," << rr << ","
                << s.total_deadband_hits << "," << s.total_migrations << "," << s.total_neg_dw_cts << ","
                << s.total_refresh_layers << ","
                << std::setprecision(4) << s.mean_sparse_skip_ratio << "," << s.mean_hot_layer_ratio << ","
                << s.max_abs_err_protocol << "\n";
        f_ablat.flush();
    };

    auto make_ablation_suite = []() -> std::vector<DynamicDBCSOptions> {
        std::vector<DynamicDBCSOptions> v;
        DynamicDBCSOptions base;
        base.name = "DBCS-Full";
        v.push_back(base);

        DynamicDBCSOptions no_db = base;
        no_db.name = "wo-Deadband";
        no_db.enable_deadband = false;
        v.push_back(no_db);

        DynamicDBCSOptions no_th = base;
        no_th.name = "wo-TombHyst";
        no_th.enable_tombstone_hysteresis = false;
        v.push_back(no_th);

        DynamicDBCSOptions no_cs = base;
        no_cs.name = "wo-CoSource";
        no_cs.enable_cosource_packing = false; // Hot-Track stays ON!
        v.push_back(no_cs);

        DynamicDBCSOptions no_ht = base;
        no_ht.name = "wo-HotTrack";
        no_ht.enable_hot_track = false;        // Co-Source stays ON!
        v.push_back(no_ht);

        DynamicDBCSOptions no_lr = base;
        no_lr.name = "wo-LayerRefresh";
        no_lr.enable_layerwise_refresh = false;
        v.push_back(no_lr);
        return v;
    };

    struct DynTask {
        std::string name;
        std::string filename;
    };
    std::vector<DynTask> tasks = {
        {"routing_L2_N64_T30", "routing_layer2_N64_T30.bin"},
        {"battle_L1_N64_T30",  "battle_layer1_N64_T30.bin"},
        {"as733_N1024_T30",    "as733_mid30_N1024_T30.bin"},
    };

    auto ablations = make_ablation_suite();

    for (const auto &task : tasks) {
        std::cout << "\n--------------------------------------------------------------------------------\n";
        std::cout << "[Dataset] " << task.name << " (" << task.filename << ")\n";
        std::cout << "--------------------------------------------------------------------------------\n" << std::flush;

        GraphDataset ds = load_graph_bin(data_dir + "/" + task.filename);

        std::cout << "  Running CSSC-Rebuild (T=" << ds.T << " genuine SEAL steps)..." << std::flush;
        DynamicRunSummary s_cssc = run_cssc_rebuild_trace(task.name, ds, bundle, ct_mb);
        double cssc_srv_ms = s_cssc.total_srv_ms;
        dump_steps(s_cssc);
        dump_summary(s_cssc, cssc_srv_ms);
        std::cout << " DONE | srv=" << std::fixed << std::setprecision(1) << s_cssc.total_srv_ms
                  << " ms | rots=" << s_cssc.total_he_rots
                  << " | W_up(2P/Dec)=" << s_cssc.total_weight_upload_MB << "/" << s_cssc.total_cssc_decent_equiv_W_MB << " MB"
                  << " | X_up=" << s_cssc.total_feat_upload_MB << " MB"
                  << " | nb=" << s_cssc.min_noise_budget_bits << "b | err=" << s_cssc.max_abs_err_protocol << "\n" << std::flush;

        DynamicRunSummary s_full;
        for (std::size_t idx = 0; idx < ablations.size(); ++idx) {
            DynamicDBCSEngine engine(ablations[idx], dp_cfg, bundle, single_ct_bytes);
            DynamicRunSummary s = engine.run_trace(task.name, ds);
            if (idx == 0) {
                s_full = s;
                dump_steps(s);
            }
            dump_summary(s, cssc_srv_ms);
            dump_ablation(s, s_full);

            double sp_fold = (cssc_srv_ms > 0.0 && s.total_srv_plus_fold_ms > 0.0)
                                 ? (cssc_srv_ms / s.total_srv_plus_fold_ms) : 0.0;
            std::cout << "  [" << std::setw(15) << s.variant << "]"
                      << " +fold=" << std::fixed << std::setprecision(1) << std::setw(8) << s.total_srv_plus_fold_ms << "ms"
                      << " (" << std::setprecision(2) << std::setw(5) << sp_fold << "x)"
                      << " | W_up=" << std::setprecision(1) << std::setw(7) << s.total_weight_upload_MB << "MB"
                      << " X_up=" << std::setw(7) << s.total_feat_upload_MB << "MB"
                      << " hubMax=" << std::setw(6) << s.max_hub_feat_upload_MB << "MB"
                      << " | skip=" << std::setprecision(1) << std::setw(4) << (s.mean_sparse_skip_ratio * 100.0) << "%"
                      << " hotL=" << std::setw(4) << (s.mean_hot_layer_ratio * 100.0) << "%"
                      << " cmul=" << std::setw(5) << s.total_he_cmults
                      << " | db=" << std::setw(5) << s.total_deadband_hits
                      << " mig=" << std::setw(3) << s.total_migrations
                      << " ref=" << std::setw(3) << s.total_refresh_layers
                      << " | rvsa=" << std::setw(7) << s.total_rvsa_instances
                      << " | err=" << s.max_abs_err_protocol << "\n" << std::flush;
        }
    }

    std::cout << "\n================================================================================\n";
    std::cout << "[STAGE 3B v1.1 COMPLETED] All 30-step genuine SEAL runs verified max_abs_err == 0!\n";
    std::cout << "================================================================================\n";
    return 0;
}