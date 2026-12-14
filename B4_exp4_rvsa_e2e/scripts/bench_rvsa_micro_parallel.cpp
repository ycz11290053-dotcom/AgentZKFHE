#include "rvsa_gadgets.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <pthread.h>
#include <sstream>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

namespace {

constexpr std::size_t kMaxWorkers = 128;

// Silence stdout (where lattice-zksnark prints internal timing lines) while keeping stderr visible.
class StdoutSilencer {
public:
    StdoutSilencer() {
        saved_fd_ = dup(STDOUT_FILENO);
        int devnull = open("/dev/null", O_WRONLY);
        if (devnull >= 0) {
            dup2(devnull, STDOUT_FILENO);
            close(devnull);
        }
    }
    ~StdoutSilencer() {
        if (saved_fd_ >= 0) {
            dup2(saved_fd_, STDOUT_FILENO);
            close(saved_fd_);
        }
    }
private:
    int saved_fd_ = -1;
};

struct MicroRow {
    std::string limb_label;
    std::size_t limb_index = 0;
    std::uint64_t prime = 0;
    std::string op;
    std::size_t d_zk = 0;
    std::size_t repeats = 0;
    std::size_t passed = 0;
    std::size_t qap_constraints = 0;
    std::size_t qap_variables = 0;
    std::size_t qap_inputs = 0;
    std::size_t primary_input_size = 0;
    std::size_t encrypted_proof_bytes = 0;
    std::size_t opened_proof_bytes = 0;
    std::size_t public_input_bytes = 0;
    std::size_t descriptor_bytes = 192;
    std::size_t opening_share_bytes = 40;
    double setup_ms = 0.0;
    double prove_mean_ms = 0.0;
    double prove_std_ms = 0.0;
    double verify_mean_ms = 0.0;
    double verify_std_ms = 0.0;
};

struct WorkerStats {
    std::size_t assigned = 0;
    std::size_t completed = 0;
    std::size_t passed = 0;
    std::size_t failed = 0;
    double prove_ms_sum = 0.0;
    double verify_ms_sum = 0.0;
};

struct SharedBlock {
    pthread_barrier_t start_prove;
    pthread_barrier_t end_prove;
    pthread_barrier_t end_verify;
    WorkerStats workers[kMaxWorkers];
};

struct ParallelRow {
    std::string limb_label;
    std::string op;
    std::size_t d_zk = 0;
    std::size_t total_tasks = 0;
    std::size_t workers = 1;
    std::size_t passed = 0;
    std::size_t failed = 0;
    double setup_ms = 0.0;
    double prove_wall_ms = 0.0;
    double verify_wall_ms = 0.0;
    double prove_cpu_sum_ms = 0.0;
    double verify_cpu_sum_ms = 0.0;
    double prove_throughput_ips = 0.0;
    double verify_throughput_ips = 0.0;
    double speedup_vs_1w = 1.0;
};

struct WorkloadSpec {
    std::string name;
    std::string asm_op;
    std::string acc_op;
    std::size_t d_zk = 512;
    std::size_t workers = 64;
    std::size_t n_asm_ops = 0;
    std::size_t n_mul_ops = 0;
    std::size_t n_acc_ops = 0;
    std::size_t n_bind_instances = 0;
};

struct WorkloadResult {
    WorkloadSpec spec;
    std::size_t total_arith_instances = 0;
    std::size_t passed_instances = 0;
    std::size_t failed_instances = 0;
    double setup_ms = 0.0;
    double asm_prove_wall_ms = 0.0;
    double mul_prove_wall_ms = 0.0;
    double acc_prove_wall_ms = 0.0;
    double total_prove_wall_ms = 0.0;
    double total_verify_wall_ms = 0.0;
};

double calc_mean(const std::vector<double> &v) {
    if (v.empty()) return 0.0;
    double s = std::accumulate(v.begin(), v.end(), 0.0);
    return s / static_cast<double>(v.size());
}

double calc_std(const std::vector<double> &v, double mean) {
    if (v.size() <= 1) return 0.0;
    double sq = 0.0;
    for (double x : v) {
        double d = x - mean;
        sq += d * d;
    }
    return std::sqrt(sq / static_cast<double>(v.size() - 1));
}

template <typename Params>
MicroRow run_micro_single(const std::string &op, std::size_t d_zk, std::size_t repeats) {
    using ppT = typename Params::pp;
    using cpT = typename Params::cp;
    using FieldT = libff::Fr<ppT>;

    MicroRow row;
    row.limb_label = Params::label;
    row.limb_index = Params::limb_index;
    row.prime = Params::p_int;
    row.op = op;
    row.d_zk = d_zk;
    row.repeats = repeats;

    std::vector<double> prove_samples;
    std::vector<double> verify_samples;
    prove_samples.reserve(repeats);
    verify_samples.reserve(repeats);

    {
        StdoutSilencer silencer;
        rvsa::init_params<Params>();
        auto ex = rvsa::build_template_example<FieldT>(op, d_zk);
        auto fm = rvsa::compute_footprint<Params>(ex);

        row.qap_constraints = fm.qap_constraints;
        row.qap_variables = fm.qap_variables;
        row.qap_inputs = fm.qap_inputs;
        row.primary_input_size = fm.primary_input_size;
        row.encrypted_proof_bytes = fm.encrypted_proof_bytes;
        row.opened_proof_bytes = fm.opened_proof_bytes;
        row.public_input_bytes = fm.public_input_bytes;
        row.descriptor_bytes = fm.descriptor_bytes;
        row.opening_share_bytes = fm.opening_share_bytes;

        libsnark::r1cs_lattice_snark_crs<ppT, cpT, Params> crs;
        libsnark::r1cs_lattice_snark_verification_key<ppT, cpT, Params> vk;
        auto ts0 = std::chrono::steady_clock::now();
        libsnark::r1cs_lattice_snark_generator<ppT, cpT, Params>(
            ex.constraint_system, crs, vk);
        auto ts1 = std::chrono::steady_clock::now();
        row.setup_ms = std::chrono::duration<double, std::milli>(ts1 - ts0).count();

        // 1 warmup run (untimed)
        {
            auto wp = libsnark::r1cs_lattice_snark_prove<ppT, cpT, Params>(
                crs, ex.primary_input, ex.auxiliary_input);
            bool wok = libsnark::r1cs_lattice_snark_verify<ppT, cpT>(
                vk, ex.primary_input, wp);
            if (!wok) {
                throw std::runtime_error("warmup verify failed for " + op);
            }
        }

        for (std::size_t r = 0; r < repeats; ++r) {
            auto tp0 = std::chrono::steady_clock::now();
            auto proof = libsnark::r1cs_lattice_snark_prove<ppT, cpT, Params>(
                crs, ex.primary_input, ex.auxiliary_input);
            auto tp1 = std::chrono::steady_clock::now();
            bool ok = libsnark::r1cs_lattice_snark_verify<ppT, cpT>(
                vk, ex.primary_input, proof);
            auto tp2 = std::chrono::steady_clock::now();

            prove_samples.push_back(
                std::chrono::duration<double, std::milli>(tp1 - tp0).count());
            verify_samples.push_back(
                std::chrono::duration<double, std::milli>(tp2 - tp1).count());
            if (ok) {
                row.passed++;
            }
        }
    }

    row.prove_mean_ms = calc_mean(prove_samples);
    row.prove_std_ms = calc_std(prove_samples, row.prove_mean_ms);
    row.verify_mean_ms = calc_mean(verify_samples);
    row.verify_std_ms = calc_std(verify_samples, row.verify_mean_ms);

    std::cerr << "[MICRO] " << row.limb_label << " op=" << row.op
              << " d_zk=" << row.d_zk
              << " cons=" << row.qap_constraints
              << " vars=" << row.qap_variables
              << " prove=" << std::fixed << std::setprecision(2) << row.prove_mean_ms
              << "+/-" << row.prove_std_ms << "ms"
              << " verify=" << std::setprecision(3) << row.verify_mean_ms << "ms"
              << " pass=" << row.passed << "/" << row.repeats << "\n";
    return row;
}

template <typename Params>
ParallelRow run_parallel_batch(
    const std::string &op,
    std::size_t d_zk,
    std::size_t total_tasks,
    std::size_t requested_workers)
{
    using ppT = typename Params::pp;
    using cpT = typename Params::cp;
    using FieldT = libff::Fr<ppT>;
    using ProofT = libsnark::r1cs_lattice_snark_proof<ppT, cpT, Params>;

    ParallelRow res;
    res.limb_label = Params::label;
    res.op = op;
    res.d_zk = d_zk;
    res.total_tasks = total_tasks;

    if (total_tasks == 0) {
        res.workers = requested_workers;
        return res;
    }

    const std::size_t workers = std::min({requested_workers, total_tasks, kMaxWorkers});
    res.workers = workers;

    rvsa::init_params<Params>();

    libsnark::r1cs_example<FieldT> ex;
    libsnark::r1cs_lattice_snark_crs<ppT, cpT, Params> crs;
    libsnark::r1cs_lattice_snark_verification_key<ppT, cpT, Params> vk;

    {
        StdoutSilencer silencer;
        ex = rvsa::build_template_example<FieldT>(op, d_zk);
        auto ts0 = std::chrono::steady_clock::now();
        libsnark::r1cs_lattice_snark_generator<ppT, cpT, Params>(
            ex.constraint_system, crs, vk);
        auto ts1 = std::chrono::steady_clock::now();
        res.setup_ms = std::chrono::duration<double, std::milli>(ts1 - ts0).count();
    }

    if (workers == 1) {
        StdoutSilencer silencer;
        std::vector<ProofT> proofs;
        proofs.reserve(total_tasks);

        auto tp0 = std::chrono::steady_clock::now();
        for (std::size_t i = 0; i < total_tasks; ++i) {
            proofs.emplace_back(
                libsnark::r1cs_lattice_snark_prove<ppT, cpT, Params>(
                    crs, ex.primary_input, ex.auxiliary_input));
        }
        auto tp1 = std::chrono::steady_clock::now();

        for (std::size_t i = 0; i < total_tasks; ++i) {
            bool ok = libsnark::r1cs_lattice_snark_verify<ppT, cpT>(
                vk, ex.primary_input, proofs[i]);
            if (ok) res.passed++;
            else res.failed++;
        }
        auto tp2 = std::chrono::steady_clock::now();

        res.prove_wall_ms = std::chrono::duration<double, std::milli>(tp1 - tp0).count();
        res.verify_wall_ms = std::chrono::duration<double, std::milli>(tp2 - tp1).count();
        res.prove_cpu_sum_ms = res.prove_wall_ms;
        res.verify_cpu_sum_ms = res.verify_wall_ms;
        res.prove_throughput_ips = static_cast<double>(total_tasks) * 1000.0 / res.prove_wall_ms;
        res.verify_throughput_ips = static_cast<double>(total_tasks) * 1000.0 / res.verify_wall_ms;
        return res;
    }

    // Multi-process fork + mmap with process-shared barriers (clean separation of prove vs verify)
    void *mem = mmap(
        nullptr, sizeof(SharedBlock),
        PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0);
    if (mem == MAP_FAILED) {
        throw std::runtime_error("mmap failed for SharedBlock");
    }
    auto *sb = static_cast<SharedBlock *>(mem);
    std::memset(sb, 0, sizeof(SharedBlock));

    pthread_barrierattr_t battr;
    pthread_barrierattr_init(&battr);
    pthread_barrierattr_setpshared(&battr, PTHREAD_PROCESS_SHARED);
    pthread_barrier_init(&sb->start_prove, &battr, static_cast<unsigned>(workers + 1));
    pthread_barrier_init(&sb->end_prove, &battr, static_cast<unsigned>(workers + 1));
    pthread_barrier_init(&sb->end_verify, &battr, static_cast<unsigned>(workers + 1));
    pthread_barrierattr_destroy(&battr);

    const std::size_t base_count = total_tasks / workers;
    const std::size_t rem_count = total_tasks % workers;

    std::vector<pid_t> pids;
    pids.reserve(workers);
    std::cerr.flush();

    for (std::size_t w = 0; w < workers; ++w) {
        const std::size_t my_tasks = base_count + (w < rem_count ? 1 : 0);
        pid_t pid = fork();
        if (pid < 0) {
            throw std::runtime_error("fork failed");
        }
        if (pid == 0) {
            // Child process: silence stdout to avoid multi-process contention
            int devnull = open("/dev/null", O_WRONLY);
            if (devnull >= 0) {
                dup2(devnull, STDOUT_FILENO);
                close(devnull);
            }

            WorkerStats local{};
            local.assigned = my_tasks;
            std::vector<ProofT> proofs;
            proofs.reserve(my_tasks);

            pthread_barrier_wait(&sb->start_prove);
            auto tp0 = std::chrono::steady_clock::now();
            try {
                for (std::size_t i = 0; i < my_tasks; ++i) {
                    proofs.emplace_back(
                        libsnark::r1cs_lattice_snark_prove<ppT, cpT, Params>(
                            crs, ex.primary_input, ex.auxiliary_input));
                }
            } catch (...) {
                local.failed = my_tasks;
            }
            auto tp1 = std::chrono::steady_clock::now();
            local.prove_ms_sum = std::chrono::duration<double, std::milli>(tp1 - tp0).count();

            pthread_barrier_wait(&sb->end_prove);
            auto tv0 = std::chrono::steady_clock::now();
            try {
                for (std::size_t i = 0; i < proofs.size(); ++i) {
                    bool ok = libsnark::r1cs_lattice_snark_verify<ppT, cpT>(
                        vk, ex.primary_input, proofs[i]);
                    local.completed++;
                    if (ok) local.passed++;
                    else local.failed++;
                }
            } catch (...) {
                local.failed = my_tasks - local.passed;
            }
            auto tv1 = std::chrono::steady_clock::now();
            local.verify_ms_sum = std::chrono::duration<double, std::milli>(tv1 - tv0).count();

            sb->workers[w] = local;
            pthread_barrier_wait(&sb->end_verify);
            _exit(0);
        }
        pids.push_back(pid);
    }

    pthread_barrier_wait(&sb->start_prove);
    auto wall_p0 = std::chrono::steady_clock::now();

    pthread_barrier_wait(&sb->end_prove);
    auto wall_p1 = std::chrono::steady_clock::now();

    pthread_barrier_wait(&sb->end_verify);
    auto wall_v1 = std::chrono::steady_clock::now();

    for (pid_t pid : pids) {
        int status = 0;
        waitpid(pid, &status, 0);
    }

    res.prove_wall_ms = std::chrono::duration<double, std::milli>(wall_p1 - wall_p0).count();
    res.verify_wall_ms = std::chrono::duration<double, std::milli>(wall_v1 - wall_p1).count();
    for (std::size_t w = 0; w < workers; ++w) {
        res.passed += sb->workers[w].passed;
        res.failed += sb->workers[w].failed;
        res.prove_cpu_sum_ms += sb->workers[w].prove_ms_sum;
        res.verify_cpu_sum_ms += sb->workers[w].verify_ms_sum;
    }
    res.prove_throughput_ips = static_cast<double>(total_tasks) * 1000.0 / res.prove_wall_ms;
    res.verify_throughput_ips = static_cast<double>(total_tasks) * 1000.0 / res.verify_wall_ms;

    pthread_barrier_destroy(&sb->start_prove);
    pthread_barrier_destroy(&sb->end_prove);
    pthread_barrier_destroy(&sb->end_verify);
    munmap(mem, sizeof(SharedBlock));
    return res;
}

template <typename Params>
void accum_limb_workload(
    const WorkloadSpec &spec,
    WorkloadResult &out)
{
    const std::size_t n_chunk = rvsa::ceil_div(rvsa::kPolyDegree, spec.d_zk);

    auto run_one = [&](const std::string &op, std::size_t logical_ops, double &bucket_ms) {
        if (logical_ops == 0) return;
        const std::size_t tasks = logical_ops * n_chunk;
        auto pr = run_parallel_batch<Params>(op, spec.d_zk, tasks, spec.workers);
        out.total_arith_instances += tasks;
        out.passed_instances += pr.passed;
        out.failed_instances += pr.failed;
        out.setup_ms += pr.setup_ms;
        bucket_ms += pr.prove_wall_ms;
        out.total_prove_wall_ms += pr.prove_wall_ms;
        out.total_verify_wall_ms += pr.verify_wall_ms;
    };

    run_one(spec.asm_op, spec.n_asm_ops, out.asm_prove_wall_ms);
    run_one("mul", spec.n_mul_ops, out.mul_prove_wall_ms);
    run_one(spec.acc_op, spec.n_acc_ops, out.acc_prove_wall_ms);
}

void write_micro_csv(const std::string &path, const std::vector<MicroRow> &rows) {
    std::ofstream ofs(path);
    ofs << "limb_label,limb_index,prime,op,d_zk,repeats,passed,"
        << "qap_constraints,qap_variables,qap_inputs,primary_input_size,"
        << "encrypted_proof_bytes,opened_proof_bytes,public_input_bytes,"
        << "descriptor_bytes,opening_share_bytes,"
        << "setup_ms,prove_mean_ms,prove_std_ms,verify_mean_ms,verify_std_ms\n";
    ofs << std::fixed;
    for (const auto &r : rows) {
        ofs << r.limb_label << "," << r.limb_index << "," << r.prime << ","
            << r.op << "," << r.d_zk << "," << r.repeats << "," << r.passed << ","
            << r.qap_constraints << "," << r.qap_variables << "," << r.qap_inputs << ","
            << r.primary_input_size << "," << r.encrypted_proof_bytes << ","
            << r.opened_proof_bytes << "," << r.public_input_bytes << ","
            << r.descriptor_bytes << "," << r.opening_share_bytes << ","
            << std::setprecision(3) << r.setup_ms << ","
            << r.prove_mean_ms << "," << r.prove_std_ms << ","
            << std::setprecision(4) << r.verify_mean_ms << "," << r.verify_std_ms << "\n";
    }
}

void write_parallel_csv(const std::string &path, const std::vector<ParallelRow> &rows) {
    std::ofstream ofs(path);
    ofs << "limb_label,op,d_zk,total_tasks,workers,passed,failed,"
        << "setup_ms,prove_wall_ms,verify_wall_ms,prove_cpu_sum_ms,verify_cpu_sum_ms,"
        << "prove_throughput_ips,verify_throughput_ips,speedup_vs_1w\n";
    ofs << std::fixed;
    for (const auto &r : rows) {
        ofs << r.limb_label << "," << r.op << "," << r.d_zk << ","
            << r.total_tasks << "," << r.workers << "," << r.passed << "," << r.failed << ","
            << std::setprecision(3) << r.setup_ms << ","
            << r.prove_wall_ms << "," << r.verify_wall_ms << ","
            << r.prove_cpu_sum_ms << "," << r.verify_cpu_sum_ms << ","
            << std::setprecision(4) << r.prove_throughput_ips << ","
            << r.verify_throughput_ips << "," << std::setprecision(3) << r.speedup_vs_1w << "\n";
    }
}

std::vector<WorkloadSpec> load_workload_specs(const std::string &csv_path) {
    std::ifstream ifs(csv_path);
    if (!ifs.is_open()) {
        throw std::runtime_error("cannot open workload spec CSV: " + csv_path);
    }
    std::vector<WorkloadSpec> specs;
    std::string line;
    bool first = true;
    while (std::getline(ifs, line)) {
        if (line.empty()) continue;
        if (first) {
            first = false;
            continue;
        }
        std::stringstream ss(line);
        std::string tok;
        std::vector<std::string> cols;
        while (std::getline(ss, tok, ',')) {
            cols.push_back(tok);
        }
        if (cols.size() < 9) continue;
        WorkloadSpec s;
        s.name = cols[0];
        s.asm_op = cols[1];
        s.acc_op = cols[2];
        s.d_zk = std::stoull(cols[3]);
        s.workers = std::stoull(cols[4]);
        s.n_asm_ops = std::stoull(cols[5]);
        s.n_mul_ops = std::stoull(cols[6]);
        s.n_acc_ops = std::stoull(cols[7]);
        s.n_bind_instances = std::stoull(cols[8]);
        specs.push_back(s);
    }
    return specs;
}

void write_workload_csv(const std::string &path, const std::vector<WorkloadResult> &rows) {
    std::ofstream ofs(path);
    ofs << "workload,asm_op,acc_op,d_zk,workers,n_asm_ops,n_mul_ops,n_acc_ops,n_bind_instances,"
        << "total_arith_instances,passed_instances,failed_instances,"
        << "setup_ms,asm_prove_wall_ms,mul_prove_wall_ms,acc_prove_wall_ms,"
        << "total_prove_wall_ms,total_verify_wall_ms,total_prove_wall_s,total_verify_wall_s\n";
    ofs << std::fixed;
    for (const auto &r : rows) {
        ofs << r.spec.name << "," << r.spec.asm_op << "," << r.spec.acc_op << ","
            << r.spec.d_zk << "," << r.spec.workers << ","
            << r.spec.n_asm_ops << "," << r.spec.n_mul_ops << ","
            << r.spec.n_acc_ops << "," << r.spec.n_bind_instances << ","
            << r.total_arith_instances << "," << r.passed_instances << "," << r.failed_instances << ","
            << std::setprecision(3) << r.setup_ms << ","
            << r.asm_prove_wall_ms << "," << r.mul_prove_wall_ms << "," << r.acc_prove_wall_ms << ","
            << r.total_prove_wall_ms << "," << r.total_verify_wall_ms << ","
            << std::setprecision(4) << (r.total_prove_wall_ms / 1000.0) << ","
            << (r.total_verify_wall_ms / 1000.0) << "\n";
    }
}

void run_mode_micro(const std::string &out_dir, std::size_t repeats) {
    std::vector<MicroRow> rows;
    const std::vector<std::string> all_ops = {"acc_c2", "acc_c3", "mul", "asm_f4", "asm_f8", "asm_f16"};
    const std::vector<std::size_t> d_zks = {128, 256, 512};

    std::cerr << "=== Running Mode: micro (Config A q0 full sweep + q1..q3 d_zk=512 validation) ===\n";
    for (std::size_t d_zk : d_zks) {
        for (const auto &op : all_ops) {
            rows.push_back(run_micro_single<rvsa::ConfigAQ0>(op, d_zk, repeats));
        }
    }

    const std::vector<std::string> limb_check_ops = {"acc_c2", "mul", "asm_f16"};
    const std::size_t limb_repeats = std::min<std::size_t>(repeats, 3);
    for (const auto &op : limb_check_ops) {
        rows.push_back(run_micro_single<rvsa::ConfigAQ1>(op, 512, limb_repeats));
        rows.push_back(run_micro_single<rvsa::ConfigAQ2>(op, 512, limb_repeats));
        rows.push_back(run_micro_single<rvsa::ConfigAQ3>(op, 512, limb_repeats));
    }

    const std::string out_csv = out_dir + "/b4_rvsa_microbench.csv";
    write_micro_csv(out_csv, rows);
    std::cerr << "[SAVED] " << out_csv << " (" << rows.size() << " rows)\n";
}

void run_mode_parallel(const std::string &out_dir, std::size_t n_tasks) {
    std::vector<ParallelRow> rows;
    const std::size_t d_zk = 512;

    std::cerr << "=== Running Mode: parallel (d_zk=" << d_zk << ", tasks=" << n_tasks << ") ===\n";

    // Full strong-scaling sweep for the 3 core RVSA 1.1 templates
    const std::vector<std::string> sweep_ops = {"acc_c2", "mul", "asm_f16"};
    const std::vector<std::size_t> sweep_workers = {1, 8, 16, 32, 64};

    for (const auto &op : sweep_ops) {
        double base_1w_ms = 0.0;
        for (std::size_t w : sweep_workers) {
            auto r = run_parallel_batch<rvsa::ConfigAQ0>(op, d_zk, n_tasks, w);
            if (w == 1) base_1w_ms = r.prove_wall_ms;
            r.speedup_vs_1w = (r.prove_wall_ms > 0.0) ? (base_1w_ms / r.prove_wall_ms) : 0.0;
            std::cerr << "[PAR] op=" << op << " w=" << w
                      << " prove_wall=" << std::fixed << std::setprecision(2) << r.prove_wall_ms << "ms"
                      << " verify_wall=" << r.verify_wall_ms << "ms"
                      << " ips=" << std::setprecision(2) << r.prove_throughput_ips
                      << " speedup=" << std::setprecision(2) << r.speedup_vs_1w << "x"
                      << " pass=" << r.passed << "/" << r.total_tasks << "\n";
            rows.push_back(r);
        }
    }

    // 1w vs 64w calibration for additional templates (asm_f4, asm_f8, acc_c3)
    const std::vector<std::string> extra_ops = {"acc_c3", "asm_f4", "asm_f8"};
    for (const auto &op : extra_ops) {
        double base_1w_ms = 0.0;
        for (std::size_t w : std::vector<std::size_t>{1, 64}) {
            auto r = run_parallel_batch<rvsa::ConfigAQ0>(op, d_zk, n_tasks, w);
            if (w == 1) base_1w_ms = r.prove_wall_ms;
            r.speedup_vs_1w = (r.prove_wall_ms > 0.0) ? (base_1w_ms / r.prove_wall_ms) : 0.0;
            std::cerr << "[PAR] op=" << op << " w=" << w
                      << " prove_wall=" << std::fixed << std::setprecision(2) << r.prove_wall_ms << "ms"
                      << " verify_wall=" << r.verify_wall_ms << "ms"
                      << " ips=" << std::setprecision(2) << r.prove_throughput_ips
                      << " speedup=" << std::setprecision(2) << r.speedup_vs_1w << "x"
                      << " pass=" << r.passed << "/" << r.total_tasks << "\n";
            rows.push_back(r);
        }
    }

    const std::string out_csv = out_dir + "/b4_parallel_scaling.csv";
    write_parallel_csv(out_csv, rows);
    std::cerr << "[SAVED] " << out_csv << " (" << rows.size() << " rows)\n";
}

void run_mode_workload(const std::string &out_dir, const std::string &spec_csv) {
    auto specs = load_workload_specs(spec_csv);
    std::vector<WorkloadResult> results;
    results.reserve(specs.size());

    std::cerr << "=== Running Mode: workload (full 4-limb real calibration, "
              << specs.size() << " specs) ===\n";

    for (const auto &sp : specs) {
        WorkloadResult wr;
        wr.spec = sp;
        accum_limb_workload<rvsa::ConfigAQ0>(sp, wr);
        accum_limb_workload<rvsa::ConfigAQ1>(sp, wr);
        accum_limb_workload<rvsa::ConfigAQ2>(sp, wr);
        accum_limb_workload<rvsa::ConfigAQ3>(sp, wr);

        std::cerr << "[WORKLOAD] " << sp.name
                  << " w=" << sp.workers
                  << " inst=" << wr.total_arith_instances
                  << " prove_wall=" << std::fixed << std::setprecision(3) << (wr.total_prove_wall_ms / 1000.0) << "s"
                  << " verify_wall=" << (wr.total_verify_wall_ms / 1000.0) << "s"
                  << " pass=" << wr.passed_instances << "/" << wr.total_arith_instances << "\n";
        results.push_back(wr);
    }

    const std::string out_csv = out_dir + "/b4_real_workload_calib.csv";
    write_workload_csv(out_csv, results);
    std::cerr << "[SAVED] " << out_csv << " (" << results.size() << " rows)\n";
}

} // namespace

int main(int argc, char **argv) {
    std::string mode = "micro_parallel";
    std::string out_dir = "./results";
    std::string spec_csv = "./results/b4_workload_specs.csv";
    std::size_t repeats = 5;
    std::size_t parallel_tasks = 256;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        auto need = [&](const char *name) -> std::string {
            if (i + 1 >= argc) throw std::runtime_error(std::string("missing value for ") + name);
            return argv[++i];
        };
        if (arg == "--mode") mode = need("--mode");
        else if (arg == "--out-dir") out_dir = need("--out-dir");
        else if (arg == "--spec-csv") spec_csv = need("--spec-csv");
        else if (arg == "--repeats") repeats = std::stoull(need("--repeats"));
        else if (arg == "--tasks") parallel_tasks = std::stoull(need("--tasks"));
        else if (arg == "--help" || arg == "-h") {
            std::cerr << "Usage: " << argv[0]
                      << " [--mode micro|parallel|micro_parallel|workload]"
                      << " [--out-dir ./results] [--spec-csv ./results/b4_workload_specs.csv]"
                      << " [--repeats 5] [--tasks 256]\n";
            return 0;
        } else {
            throw std::runtime_error("unknown arg: " + arg);
        }
    }

    if (mode == "micro") {
        run_mode_micro(out_dir, repeats);
    } else if (mode == "parallel") {
        run_mode_parallel(out_dir, parallel_tasks);
    } else if (mode == "micro_parallel") {
        run_mode_micro(out_dir, repeats);
        run_mode_parallel(out_dir, parallel_tasks);
    } else if (mode == "workload") {
        run_mode_workload(out_dir, spec_csv);
    } else {
        throw std::runtime_error("invalid --mode: " + mode);
    }
    return 0;
}