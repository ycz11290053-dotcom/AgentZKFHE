#include "dp_bucketing.hpp"

#include <algorithm>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace agentzkfhe;

namespace {

static long long rvsa_fusion_ops(int n_hot, int n_reg, int F) {
    int total = n_hot + n_reg;
    if (total == 0) return 0;
    if (n_hot == 0 && n_reg == 1) return 0; // PASS_THROUGH
    long long by_fanin = (total > 1) ? ((total - 1 + (F - 2)) / (F - 1)) : 1;
    return std::max<long long>(n_hot, by_fanin);
}

// RVSA 1.0 naive binary assembly chain (exact match to small example Sec. 2):
// - each hot source requires 1 mask-mult proof;
// - summing `total` pieces requires max(0, total - 1) binary-add proofs (1 piece -> 0 ops).
static long long rvsa_v10_stage1_ops(int n_hot, int n_reg) {
    int total = n_hot + n_reg;
    if (total == 0) return 0;
    long long mask_ops = n_hot;
    long long add_ops = (total > 1) ? (total - 1) : 0;
    return mask_ops + add_ops;
}

struct StaticRvsaStats {
    std::string dataset;
    std::string bin_file;
    int N = 0;
    int E_dir = 0;
    int max_deg = 0;
    int total_blocks = 0;
    int active_blocks = 0;
    int total_layers = 0;
    int active_layers = 0;
    int max_block_layers = 0;
    long long hot_mask_ops = 0;
    long long feat_passthrough_layers = 0;
    long long weight_passthrough_layers = 0;

    // Logical op counts per step (before multiplying by n_q * n_chunk)
    long long v10_asm_ops = 0;     // mask + binary add ops in Stage 1
    long long v11_f4_asm_ops = 0;
    long long v11_f8_asm_ops = 0;
    long long v11_f16_asm_ops = 0;
    long long mul_ops = 0;         // Stage 2: 1 per active layer
    long long acc_ops = 0;         // Stage 3: sum_b max(0, active_layers_b - 1)
    long long bind_instances = 0;  // 1 per active block

    // Per-block average / max logical ops (for Supp Table VI)
    long long max_block_v11_f16_ops = 0;
};

StaticRvsaStats analyze_static_dataset(
    const std::string &name,
    const std::string &bin_path,
    const DPConfig &dp_cfg,
    const DBCSDirectoryOptions &dir_opts)
{
    GraphDataset ds = load_graph_bin(bin_path);
    if (ds.steps.empty()) {
        throw std::runtime_error("empty dataset: " + bin_path);
    }
    const GraphStep &st = ds.steps[0];
    auto degs = st.degrees();
    BucketPlan plan = solve_dp_bucketing(degs, dp_cfg);
    DBCSDirectory dir = build_dbcs_directory(st, plan, dir_opts);

    StaticRvsaStats s;
    s.dataset = name;
    s.bin_file = bin_path;
    s.N = st.N;
    s.E_dir = st.num_edges;
    s.max_deg = degs.empty() ? 0 : *std::max_element(degs.begin(), degs.end());
    s.total_blocks = static_cast<int>(dir.blocks.size());
    s.total_layers = dir.total_layers;

    for (const auto &blk : dir.blocks) {
        if (blk.H_k > s.max_block_layers) s.max_block_layers = blk.H_k;
        int blk_active_layers = 0;
        long long blk_v11_f16 = 0;

        for (int l = 0; l < blk.H_k; ++l) {
            const int n_hot = static_cast<int>(blk.layer_hot_sources[l].size());
            const int n_reg = static_cast<int>(blk.layer_reg_sources[l].size());
            const int n_w = static_cast<int>(blk.layer_weight_owners[l].size());

            if ((n_hot == 0 && n_reg == 0) || n_w == 0) {
                continue;
            }
            blk_active_layers++;
            s.active_layers++;
            s.hot_mask_ops += n_hot;
            if (n_hot == 0 && n_reg == 1) s.feat_passthrough_layers++;
            if (n_w == 1) s.weight_passthrough_layers++;

            long long v10_x = rvsa_v10_stage1_ops(n_hot, n_reg);
            long long v10_w = rvsa_v10_stage1_ops(0, n_w);
            s.v10_asm_ops += (v10_x + v10_w);

            long long f4_x = rvsa_fusion_ops(n_hot, n_reg, 4);
            long long f4_w = rvsa_fusion_ops(0, n_w, 4);
            s.v11_f4_asm_ops += (f4_x + f4_w);

            long long f8_x = rvsa_fusion_ops(n_hot, n_reg, 8);
            long long f8_w = rvsa_fusion_ops(0, n_w, 8);
            s.v11_f8_asm_ops += (f8_x + f8_w);

            long long f16_x = rvsa_fusion_ops(n_hot, n_reg, 16);
            long long f16_w = rvsa_fusion_ops(0, n_w, 16);
            s.v11_f16_asm_ops += (f16_x + f16_w);

            s.mul_ops += 1;
            blk_v11_f16 += (f16_x + f16_w + 1);
        }

        if (blk_active_layers > 0) {
            s.active_blocks++;
            s.bind_instances += 1;
            long long blk_acc = (blk_active_layers > 1) ? (blk_active_layers - 1) : 0;
            s.acc_ops += blk_acc;
            blk_v11_f16 += blk_acc;
            if (blk_v11_f16 > s.max_block_v11_f16_ops) {
                s.max_block_v11_f16_ops = blk_v11_f16;
            }
        }
    }
    return s;
}

} // namespace

int main(int argc, char **argv) {
    std::string data_dir = "../B3_exp3_dbcs_cssc/data/prepared";
    std::string out_dir = "./results";

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--data-dir" && i + 1 < argc) data_dir = argv[++i];
        else if (arg == "--out-dir" && i + 1 < argc) out_dir = argv[++i];
    }

    // Exact B3 Config A DPConfig & DBCSDirectoryOptions (from b3_calibration_summary.json)
    DPConfig dp_cfg;
    dp_cfg.C = 64;
    dp_cfg.alpha_layer_ms = 4.2700;
    dp_cfg.beta_fold_ms = 1.0004;
    dp_cfg.delta_bucket_ms = 0.25;
    dp_cfg.gamma_boundary_ms = 0.05;
    dp_cfg.K_max = 8;

    DBCSDirectoryOptions dir_opts;
    dir_opts.enable_hot_track = true;
    dir_opts.enable_cosource_packing = true;
    dir_opts.hot_min_blocks = 2;
    dir_opts.hot_min_refs = 16;

    const std::vector<std::pair<std::string, std::string>> datasets = {
        {"as_caida_N64",    data_dir + "/as_caida_N64.bin"},
        {"as_caida_N128",   data_dir + "/as_caida_N128.bin"},
        {"as_caida_N256",   data_dir + "/as_caida_N256.bin"},
        {"as_caida_N512",   data_dir + "/as_caida_N512.bin"},
        {"as_caida_N1024",  data_dir + "/as_caida_N1024.bin"},
        {"as_caida_N2048",  data_dir + "/as_caida_N2048.bin"},
        {"as_caida_N4096",  data_dir + "/as_caida_N4096.bin"},
        {"as_caida_N8192",  data_dir + "/as_caida_N8192.bin"},
        {"routing_L2_N64",  data_dir + "/routing_layer2_N64_T30.bin"},
        {"battle_L1_N64",   data_dir + "/battle_layer1_N64_T30.bin"},
        {"as733_t0_N1024",  data_dir + "/as733_mid30_N1024_T30.bin"}
    };

    std::vector<StaticRvsaStats> all_stats;
    all_stats.reserve(datasets.size());

    std::cout << std::left << std::setw(17) << "dataset"
              << std::right << std::setw(6) << "N"
              << std::setw(6) << "blks"
              << std::setw(7) << "layers"
              << std::setw(7) << "mults"
              << std::setw(7) << "cmult"
              << std::setw(9) << "v10_asm"
              << std::setw(8) << "f4_asm"
              << std::setw(8) << "f8_asm"
              << std::setw(8) << "f16_asm"
              << std::setw(8) << "acc"
              << std::setw(10) << "inst_v10"
              << std::setw(10) << "inst_f16"
              << std::setw(8) << "red_x" << "\n";

    constexpr long long kChunkFactor = 4LL * 16LL; // n_q=4, d_zk=512 -> n_chunk=16

    for (const auto &kv : datasets) {
        auto st = analyze_static_dataset(kv.first, kv.second, dp_cfg, dir_opts);
        long long inst_v10 = (st.v10_asm_ops + st.mul_ops + st.acc_ops) * kChunkFactor + st.bind_instances;
        long long inst_f16 = (st.v11_f16_asm_ops + st.mul_ops + st.acc_ops) * kChunkFactor + st.bind_instances;
        double red = static_cast<double>(inst_v10) / static_cast<double>(inst_f16);

        std::cout << std::left << std::setw(17) << st.dataset
                  << std::right << std::setw(6) << st.N
                  << std::setw(6) << st.total_blocks
                  << std::setw(7) << st.total_layers
                  << std::setw(7) << st.mul_ops
                  << std::setw(7) << st.hot_mask_ops
                  << std::setw(9) << st.v10_asm_ops
                  << std::setw(8) << st.v11_f4_asm_ops
                  << std::setw(8) << st.v11_f8_asm_ops
                  << std::setw(8) << st.v11_f16_asm_ops
                  << std::setw(8) << st.acc_ops
                  << std::setw(10) << inst_v10
                  << std::setw(10) << inst_f16
                  << std::fixed << std::setprecision(2) << std::setw(7) << red << "x\n";
        all_stats.push_back(st);
    }

    // 1) Save full static RVSA op table
    const std::string ops_csv = out_dir + "/b4_static_rvsa_ops.csv";
    std::ofstream fops(ops_csv);
    fops << "dataset,N,E_dir,max_deg,total_blocks,active_blocks,total_layers,active_layers,"
         << "max_block_layers,hot_mask_ops,feat_passthrough_layers,weight_passthrough_layers,"
         << "v10_asm_ops,v11_f4_asm_ops,v11_f8_asm_ops,v11_f16_asm_ops,mul_ops,acc_ops,"
         << "bind_instances,max_block_v11_f16_ops\n";
    for (const auto &s : all_stats) {
        fops << s.dataset << "," << s.N << "," << s.E_dir << "," << s.max_deg << ","
             << s.total_blocks << "," << s.active_blocks << ","
             << s.total_layers << "," << s.active_layers << ","
             << s.max_block_layers << "," << s.hot_mask_ops << ","
             << s.feat_passthrough_layers << "," << s.weight_passthrough_layers << ","
             << s.v10_asm_ops << "," << s.v11_f4_asm_ops << ","
             << s.v11_f8_asm_ops << "," << s.v11_f16_asm_ops << ","
             << s.mul_ops << "," << s.acc_ops << ","
             << s.bind_instances << "," << s.max_block_v11_f16_ops << "\n";
    }
    std::cout << "[SAVED] " << ops_csv << "\n";

    // 2) Export genuine 4-limb 64-worker calibration specs for bench_rvsa_micro_parallel --mode workload
    auto find_stat = [&](const std::string &name) -> const StaticRvsaStats & {
        for (const auto &s : all_stats) {
            if (s.dataset == name) return s;
        }
        throw std::runtime_error("dataset not found: " + name);
    };

    const auto &s_rout = find_stat("routing_L2_N64");
    const auto &s_bat  = find_stat("battle_L1_N64");
    const auto &s_c64  = find_stat("as_caida_N64");
    const auto &s_c256 = find_stat("as_caida_N256");

    const std::string spec_csv = out_dir + "/b4_workload_specs.csv";
    std::ofstream fsp(spec_csv);
    fsp << "workload,asm_op,acc_op,d_zk,workers,n_asm_ops,n_mul_ops,n_acc_ops,n_bind_instances\n";
    // Genuine full-graph 4-limb 64-worker runs:
    fsp << "routing_L2_N64_v11_f16,asm_f16,acc_c2,512,64,"
        << s_rout.v11_f16_asm_ops << "," << s_rout.mul_ops << "," << s_rout.acc_ops << "," << s_rout.bind_instances << "\n";
    fsp << "battle_L1_N64_v11_f16,asm_f16,acc_c2,512,64,"
        << s_bat.v11_f16_asm_ops << "," << s_bat.mul_ops << "," << s_bat.acc_ops << "," << s_bat.bind_instances << "\n";
    fsp << "as_caida_N64_v11_f16,asm_f16,acc_c2,512,64,"
        << s_c64.v11_f16_asm_ops << "," << s_c64.mul_ops << "," << s_c64.acc_ops << "," << s_c64.bind_instances << "\n";
    fsp << "as_caida_N64_v11_f8,asm_f8,acc_c2,512,64,"
        << s_c64.v11_f8_asm_ops << "," << s_c64.mul_ops << "," << s_c64.acc_ops << "," << s_c64.bind_instances << "\n";
    // Conservative RVSA 1.0 binary-chain genuine calibration (prices every 1.0 binary add & mask op at acc_c2)
    fsp << "as_caida_N64_v10_naive,acc_c2,acc_c2,512,64,"
        << s_c64.v10_asm_ops << "," << s_c64.mul_ops << "," << s_c64.acc_ops << "," << s_c64.bind_instances << "\n";
    fsp << "as_caida_N256_v11_f16,asm_f16,acc_c2,512,64,"
        << s_c256.v11_f16_asm_ops << "," << s_c256.mul_ops << "," << s_c256.acc_ops << "," << s_c256.bind_instances << "\n";
    std::cout << "[SAVED] " << spec_csv << "\n";
    return 0;
}