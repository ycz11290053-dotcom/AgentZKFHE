#pragma once

#include <lwe/snark/r1cs_lattice_snark.hpp>
#include <lwe/tests/common.hpp>
#include <vfhe/gadgets/tests.cpp>

#include <cassert>
#include <cmath>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace rvsa {

using ftype = std::uint64_t;
using uint128_t = LWE::uint128_t;

constexpr std::size_t kPolyDegree = 8192;
constexpr std::size_t kDefaultDZk = 512;
constexpr std::size_t kNumLimbs = 4;

// Same 128-bit lattice-zkSNARK rescaling modulus used by BioZKFHE for 40..45-bit RNS primes.
constexpr uint128_t kRescaleQ123 = (static_cast<uint128_t>(385620886376883ULL) << 36);

// Exact SEAL 4.1.2 Config A data-layer 43-bit RNS primes: CoeffModulus::Create(8192, {43,43,43,43,44})
constexpr ftype kConfigAQ0 = 8796092399617ULL;
constexpr ftype kConfigAQ1 = 8796092661761ULL;
constexpr ftype kConfigAQ2 = 8796092792833ULL;
constexpr ftype kConfigAQ3 = 8796092858369ULL;

template <ftype P>
class RvsaFieldPP {};

#define DEFINE_RVSA_FIELD(PRIME, GENERATOR, ROOT, TWO_ADICITY)            \
template <>                                                               \
class RvsaFieldPP<PRIME> {                                                \
public:                                                                   \
    using Fp_type = libsnark::Field<ftype, PRIME>;                        \
    static LWERandomness::PseudoRandomGenerator *prg;                     \
    static LWERandomness::DiscreteGaussian *dg;                           \
    static void init_public_params() {                                    \
        Fp_type::prg = RvsaFieldPP<PRIME>::prg;                           \
        Fp_type::dg = RvsaFieldPP<PRIME>::dg;                             \
        Fp_type::multiplicative_generator = Fp_type(GENERATOR);           \
        Fp_type::root_of_unity = Fp_type(ROOT);                           \
        Fp_type::s = TWO_ADICITY;                                         \
    }                                                                     \
};                                                                        \
inline LWERandomness::PseudoRandomGenerator *RvsaFieldPP<PRIME>::prg = nullptr; \
inline LWERandomness::DiscreteGaussian *RvsaFieldPP<PRIME>::dg = nullptr;

DEFINE_RVSA_FIELD(kConfigAQ0, 5ULL, 1700839974288ULL, 15)
DEFINE_RVSA_FIELD(kConfigAQ1, 3ULL, 4424531134717ULL, 15)
DEFINE_RVSA_FIELD(kConfigAQ2, 7ULL, 6715822730865ULL, 15)
DEFINE_RVSA_FIELD(kConfigAQ3, 3ULL, 7914521669138ULL, 15)

#undef DEFINE_RVSA_FIELD

#define DEFINE_RVSA_PARAM(NAME, LABEL, LIMB_IDX, PRIME)                    \
class NAME {                                                               \
public:                                                                    \
    static constexpr const char *label = LABEL;                            \
    static constexpr std::size_t limb_index = LIMB_IDX;                    \
    static constexpr ftype p_int = PRIME;                                  \
    static constexpr std::uint64_t seal_plain_modulus = 114689ULL;         \
    static constexpr std::uint64_t seal_poly_modulus_degree = kPolyDegree; \
    static constexpr std::uint64_t seal_coeff_modulus = PRIME;             \
    static constexpr std::uint64_t q_log = 123;                            \
    static constexpr uint128_t q_int = (static_cast<uint128_t>(1) << q_log); \
    static constexpr uint128_t rescale_q = kRescaleQ123;                   \
    static constexpr std::uint32_t query_num = 21;                         \
    static constexpr std::uint32_t tau = 5;                                \
    static constexpr std::uint32_t pt_dim = query_num * LWE::query_size;   \
    static constexpr std::uint32_t n = 4700;                               \
    static constexpr double width = 34.0;                                  \
    using pp = RvsaFieldPP<p_int>;                                         \
    using cp = Ring_common_pp<q_int>;                                      \
};

DEFINE_RVSA_PARAM(ConfigAQ0, "ConfigA_q0", 0, kConfigAQ0)
DEFINE_RVSA_PARAM(ConfigAQ1, "ConfigA_q1", 1, kConfigAQ1)
DEFINE_RVSA_PARAM(ConfigAQ2, "ConfigA_q2", 2, kConfigAQ2)
DEFINE_RVSA_PARAM(ConfigAQ3, "ConfigA_q3", 3, kConfigAQ3)

#undef DEFINE_RVSA_PARAM

inline std::size_t ceil_div(std::size_t a, std::size_t b) {
    return (a + b - 1) / b;
}

template <typename Params>
void init_params() {
    using ppT = typename Params::pp;
    using cpT = typename Params::cp;

    static std::unique_ptr<LWERandomness::PseudoRandomGenerator> s_prg;
    static std::unique_ptr<LWERandomness::DiscreteGaussian> s_dg;

    if (!s_prg) {
        s_prg = std::make_unique<LWERandomness::PseudoRandomGenerator>();
        s_dg = std::make_unique<LWERandomness::DiscreteGaussian>(
            Params::width, LWE::expand, *s_prg);
    }
    libff::inhibit_profiling_info = true;
    libff::inhibit_profiling_counters = true;
    public_params_init<ppT, cpT>(s_prg.get(), s_dg.get());
}

/**
 * RVSA 1.1 Multi-Way Linear Fusion Gadget R_j^{asm}(F):
 *   Y^{(b)} = mask_vec \odot X_0^{(b)} + \sum_{r=1}^{F-1} X_r^{(b)}  (mod q^{(j)}),  b in {0, 1}
 *
 * - Lane 0 supports dynamic public hotspot plaintext mask multiplication (2 * d_zk mult constraints).
 * - Lanes 1..F-1 are regular ciphertext pieces linearly accumulated without extra mult gates
 *   (idle lanes set to zero; total constraints fixed at 4 * d_zk independent of F).
 * - Public input contains (mask_vec, output) = 3 * d_zk field elements; the F input ciphertext
 *   chunks and intermediate masked products stay in auxiliary_input (witness-hidden).
 */
template <typename FieldT>
class rvsa_asm_gadget : public libsnark::gadget<FieldT> {
public:
    std::vector<vector_mult_gadget<FieldT>> mask_mult_gadgets;
    std::vector<vector_add_gadget<FieldT>> add_gadgets;
    std::vector<libsnark::pb_variable_array<FieldT>> masked_lane0;

    rvsa_asm_gadget(
        libsnark::protoboard<FieldT> &pb,
        const std::string &annotation_prefix = "")
        : libsnark::gadget<FieldT>(pb, annotation_prefix) {}

    void initialize(
        const libsnark::pb_variable_array<FieldT> &mask_vec,
        const std::vector<pb_ciphertext<FieldT>> &inputs,
        const pb_ciphertext<FieldT> &output)
    {
        assert(!inputs.empty());
        assert(output.size() == 2);
        const std::size_t d_zk = mask_vec.size();
        assert(d_zk > 0);
        for (const auto &ct : inputs) {
            assert(ct.size() == 2);
            assert(ct[0].size() == d_zk);
            assert(ct[1].size() == d_zk);
        }
        assert(output[0].size() == d_zk);
        assert(output[1].size() == d_zk);

        masked_lane0.resize(2);
        for (std::size_t b = 0; b < 2; ++b) {
            masked_lane0[b].allocate(this->pb, d_zk);
            mask_mult_gadgets.emplace_back(
                this->pb, mask_vec, inputs[0][b], masked_lane0[b]);

            std::vector<libsnark::pb_variable_array<FieldT>> add_inputs;
            add_inputs.reserve(inputs.size());
            add_inputs.push_back(masked_lane0[b]);
            for (std::size_t r = 1; r < inputs.size(); ++r) {
                add_inputs.push_back(inputs[r][b]);
            }
            add_gadgets.emplace_back(this->pb, add_inputs, output[b]);
        }
    }

    void generate_r1cs_constraints() {
        for (auto &g : mask_mult_gadgets) {
            g.generate_r1cs_constraints();
        }
        for (auto &g : add_gadgets) {
            g.generate_r1cs_constraints();
        }
    }

    void generate_r1cs_witness() {
        for (auto &g : mask_mult_gadgets) {
            g.generate_r1cs_witness();
        }
        for (auto &g : add_gadgets) {
            g.generate_r1cs_witness();
        }
    }
};

template <typename FieldT>
libsnark::r1cs_example<FieldT> build_rvsa_asm_example(
    std::size_t d_zk,
    std::size_t fanin)
{
    if (fanin < 2) {
        throw std::invalid_argument("fanin must be >= 2");
    }
    libsnark::protoboard<FieldT> pb;

    // Allocate primary inputs first: mask_vec (d_zk) + output (2 * d_zk) = 3 * d_zk.
    libsnark::pb_variable_array<FieldT> mask_vec;
    mask_vec.allocate(pb, d_zk);

    pb_ciphertext<FieldT> output;
    output.allocate(pb, 2, d_zk);

    // Allocate private witness ciphertext inputs (F x 2 x d_zk).
    std::vector<pb_ciphertext<FieldT>> inputs(fanin);
    for (std::size_t r = 0; r < fanin; ++r) {
        inputs[r].allocate(pb, 2, d_zk);
    }

    rvsa_asm_gadget<FieldT> g(pb);
    g.initialize(mask_vec, inputs, output);
    g.generate_r1cs_constraints();

    for (std::size_t i = 0; i < d_zk; ++i) {
        pb.val(mask_vec[i]) = FieldT::random_element();
        for (std::size_t r = 0; r < fanin; ++r) {
            pb.val(inputs[r][0][i]) = FieldT::random_element();
            pb.val(inputs[r][1][i]) = FieldT::random_element();
        }
    }

    g.generate_r1cs_witness();

    pb.set_input_sizes(3 * d_zk);
    if (!pb.is_satisfied()) {
        throw std::runtime_error("rvsa_asm_gadget R1CS is not satisfied");
    }

    return libsnark::r1cs_example<FieldT>(
        pb.get_constraint_system(),
        pb.primary_input(),
        pb.auxiliary_input());
}

/**
 * Unified template builder across all RVSA 1.1 and BioZKFHE reference templates:
 *   - "asm_f4"  : R_j^{asm}(F=4)
 *   - "asm_f8"  : R_j^{asm}(F=8)
 *   - "asm_f16" : R_j^{asm}(F=16)  [Main RVSA 1.1 config]
 *   - "mul"     : R_j^{mul}        [ct_mult_gadget, BioZKFHE compatible]
 *   - "acc_c2"  : R_j^{acc/out}    [2-comp relinearized ct_add_gadget, RVSA Stage 3]
 *   - "acc_c3"  : BioZKFHE 3-comp ct_add_gadget reference
 */
template <typename FieldT>
libsnark::r1cs_example<FieldT> build_template_example(
    const std::string &op,
    std::size_t d_zk)
{
    if (op == "asm_f4") {
        return build_rvsa_asm_example<FieldT>(d_zk, 4);
    }
    if (op == "asm_f8") {
        return build_rvsa_asm_example<FieldT>(d_zk, 8);
    }
    if (op == "asm_f16") {
        return build_rvsa_asm_example<FieldT>(d_zk, 16);
    }
    if (op == "mul") {
        return test_ct_mult_gadget<FieldT>(d_zk);
    }
    if (op == "acc_c2") {
        return test_ct_add_gadget<FieldT>(d_zk, 2);
    }
    if (op == "acc_c3") {
        return test_ct_add_gadget<FieldT>(d_zk, 3);
    }
    throw std::invalid_argument("unknown RVSA template op: " + op);
}

struct FootprintMetrics {
    std::size_t qap_variables = 0;
    std::size_t qap_inputs = 0;
    std::size_t qap_constraints = 0;
    std::size_t primary_input_size = 0;
    std::size_t q_log = 0;
    std::size_t ring_element_bytes = 0;
    std::size_t field_element_bytes = 0;
    std::size_t proof_ring_elements = 0;
    std::size_t opened_field_elements = 0;
    std::size_t encrypted_proof_bytes = 0;
    std::size_t opened_proof_bytes = 0;
    std::size_t public_input_bytes = 0;
    std::size_t descriptor_bytes = 192;   // Aligned with BioZKFHE E1
    std::size_t opening_share_bytes = 40; // Aligned with BioZKFHE E1
};

template <typename Params, typename FieldT>
FootprintMetrics compute_footprint(const libsnark::r1cs_example<FieldT> &ex) {
    FootprintMetrics fm;
    fm.qap_variables = ex.constraint_system.num_variables();
    fm.qap_inputs = ex.constraint_system.num_inputs();
    fm.qap_constraints = ex.constraint_system.num_constraints();
    fm.primary_input_size = ex.primary_input.size();
    fm.q_log = Params::q_log;
    fm.ring_element_bytes = ceil_div(Params::q_log, 8);
    fm.field_element_bytes = ceil_div(
        static_cast<std::size_t>(std::ceil(std::log2(static_cast<long double>(Params::p_int)))),
        8);
    fm.proof_ring_elements = Params::n + Params::pt_dim + Params::tau;
    fm.opened_field_elements = Params::pt_dim;
    fm.encrypted_proof_bytes = fm.proof_ring_elements * fm.ring_element_bytes;
    fm.opened_proof_bytes = fm.opened_field_elements * fm.field_element_bytes;
    fm.public_input_bytes = fm.primary_input_size * fm.field_element_bytes;
    return fm;
}

} // namespace rvsa