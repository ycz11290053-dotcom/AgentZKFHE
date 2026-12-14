#pragma once

#include <seal/seal.h>
#include <seal/util/galois.h>
#include <seal/util/ntt.h>
#include <seal/util/polyarithsmallmod.h>
#include <seal/util/rns.h>
#include <seal/util/uintarith.h>
#include <seal/util/uintarithsmallmod.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>

namespace agentzkfhe {

struct RnsPoly {
    std::size_t limbs = 0;
    std::size_t d = 0;
    std::vector<std::uint64_t> data; // limb-major: limb j at [j*d .. (j+1)*d)

    RnsPoly() = default;
    RnsPoly(std::size_t limbs_, std::size_t d_)
        : limbs(limbs_), d(d_), data(limbs_ * d_, 0ULL) {}

    std::uint64_t *limb_ptr(std::size_t j) { return data.data() + j * d; }
    const std::uint64_t *limb_ptr(std::size_t j) const { return data.data() + j * d; }
};

struct NoiseMeasurement {
    int max_noise_bits = 0;
    int q_data_bits = 0;
    int remaining_budget_bits = 0;
};

inline std::uint64_t signed_mod_q(std::int64_t val, const seal::Modulus &mod) {
    std::uint64_t q = mod.value();
    if (val >= 0) {
        return static_cast<std::uint64_t>(val) % q;
    }
    std::uint64_t mag = static_cast<std::uint64_t>(-(val + 1)) + 1ULL;
    mag %= q;
    return mag == 0 ? 0ULL : (q - mag);
}

inline RnsPoly extract_ct_component_ntt(
    const seal::Ciphertext &ct,
    std::size_t comp_idx,
    const seal::SEALContext &context) {
    if (!ct.is_ntt_form()) {
        throw std::runtime_error("Expected BGV ciphertext in NTT form");
    }
    auto cd = context.get_context_data(ct.parms_id());
    if (!cd) throw std::runtime_error("Invalid ciphertext parms_id");
    std::size_t limbs = cd->parms().coeff_modulus().size();
    std::size_t d = cd->parms().poly_modulus_degree();
    if (comp_idx >= ct.size()) throw std::runtime_error("Ciphertext component index out of range");

    RnsPoly out(limbs, d);
    const std::uint64_t *src = ct.data(comp_idx);
    std::copy(src, src + limbs * d, out.data.begin());
    return out;
}

inline RnsPoly extract_sk_at_data_level(
    const seal::SecretKey &sk,
    const seal::SEALContext &context) {
    auto cd = context.first_context_data();
    std::size_t limbs = cd->parms().coeff_modulus().size();
    std::size_t d = cd->parms().poly_modulus_degree();
    RnsPoly out(limbs, d);
    const std::uint64_t *src = sk.data().data();
    std::copy(src, src + limbs * d, out.data.begin());
    return out;
}

// Genuine (t, n_com) Shamir secret sharing over R_q in NTT domain with evaluation points 1..n_com
inline std::vector<RnsPoly> shamir_share_secret_key(
    const RnsPoly &sk_ntt,
    std::size_t n_com,
    std::size_t t,
    const seal::SEALContext &context,
    std::mt19937_64 &rng) {
    if (t == 0 || t > n_com) throw std::runtime_error("Invalid threshold parameters");
    auto cd = context.first_context_data();
    const auto &mods = cd->parms().coeff_modulus();
    std::size_t limbs = sk_ntt.limbs;
    std::size_t d = sk_ntt.d;

    std::vector<RnsPoly> coeffs(t, RnsPoly(limbs, d));
    coeffs[0] = sk_ntt;
    for (std::size_t m = 1; m < t; ++m) {
        for (std::size_t j = 0; j < limbs; ++j) {
            std::uniform_int_distribution<std::uint64_t> dist(0, mods[j].value() - 1);
            std::uint64_t *dst = coeffs[m].limb_ptr(j);
            for (std::size_t i = 0; i < d; ++i) {
                dst[i] = dist(rng);
            }
        }
    }

    std::vector<RnsPoly> shares(n_com, RnsPoly(limbs, d));
    for (std::size_t p_idx = 0; p_idx < n_com; ++p_idx) {
        std::uint64_t z = static_cast<std::uint64_t>(p_idx + 1);
        for (std::size_t j = 0; j < limbs; ++j) {
            const auto &mod = mods[j];
            std::uint64_t *dst = shares[p_idx].limb_ptr(j);
            const std::uint64_t *c0 = coeffs[0].limb_ptr(j);
            std::copy(c0, c0 + d, dst);

            std::uint64_t z_pow = 1ULL;
            for (std::size_t m = 1; m < t; ++m) {
                z_pow = seal::util::multiply_uint_mod(z_pow, z, mod);
                const std::uint64_t *cm = coeffs[m].limb_ptr(j);
                for (std::size_t i = 0; i < d; ++i) {
                    std::uint64_t term = seal::util::multiply_uint_mod(cm[i], z_pow, mod);
                    dst[i] = seal::util::add_uint_mod(dst[i], term, mod);
                }
            }
        }
    }
    return shares;
}

// Encode slot vector (e.g., isolation mask M_i) with centered coeffs in (-p/2, p/2] lifted to R_q NTT
inline RnsPoly encode_centered_ntt(
    const std::vector<std::int64_t> &slots,
    const seal::SEALContext &context,
    seal::BatchEncoder &encoder) {
    auto cd = context.first_context_data();
    const auto &mods = cd->parms().coeff_modulus();
    const auto &ntt_tables = cd->small_ntt_tables();
    std::uint64_t p = cd->parms().plain_modulus().value();
    std::uint64_t p_half = p / 2;
    std::size_t limbs = mods.size();
    std::size_t d = cd->parms().poly_modulus_degree();

    seal::Plaintext pt;
    encoder.encode(slots, pt);

    RnsPoly out(limbs, d);
    for (std::size_t j = 0; j < limbs; ++j) {
        std::uint64_t q = mods[j].value();
        std::uint64_t *dst = out.limb_ptr(j);
        for (std::size_t i = 0; i < d; ++i) {
            std::uint64_t coeff = (i < pt.coeff_count()) ? pt[i] : 0ULL;
            if (coeff > p_half) {
                dst[i] = q - (p - coeff);
            } else {
                dst[i] = coeff;
            }
        }
        seal::util::ntt_negacyclic_harvey(seal::util::CoeffIter(dst), ntt_tables[j]);
    }
    return out;
}

inline RnsPoly poly_mul_ntt(
    const RnsPoly &a,
    const RnsPoly &b,
    const seal::SEALContext &context) {
    auto cd = context.first_context_data();
    const auto &mods = cd->parms().coeff_modulus();
    RnsPoly out(a.limbs, a.d);
    for (std::size_t j = 0; j < a.limbs; ++j) {
        seal::util::dyadic_product_coeffmod(
            a.limb_ptr(j), b.limb_ptr(j), a.d, mods[j], out.limb_ptr(j));
    }
    return out;
}

inline void poly_add_inplace_ntt(
    RnsPoly &acc,
    const RnsPoly &rhs,
    const seal::SEALContext &context) {
    auto cd = context.first_context_data();
    const auto &mods = cd->parms().coeff_modulus();
    for (std::size_t j = 0; j < acc.limbs; ++j) {
        seal::util::add_poly_coeffmod(
            acc.limb_ptr(j), rhs.limb_ptr(j), acc.d, mods[j], acc.limb_ptr(j));
    }
}

inline RnsPoly apply_keyless_galois_ntt(
    const RnsPoly &in_ntt,
    int left_shift_steps,
    const seal::SEALContext &context) {
    if (left_shift_steps == 0) return in_ntt;
    auto cd = context.first_context_data();
    const auto *galois_tool = cd->galois_tool();
    std::uint32_t elt = galois_tool->get_elt_from_step(left_shift_steps);

    RnsPoly out(in_ntt.limbs, in_ntt.d);
    for (std::size_t j = 0; j < in_ntt.limbs; ++j) {
        galois_tool->apply_galois_ntt(
            seal::util::ConstCoeffIter(in_ntt.limb_ptr(j)),
            elt,
            seal::util::CoeffIter(out.limb_ptr(j)));
    }
    return out;
}

// Public side: c0_fold = sum_{s=0}^{w_k-1} psi_{s * unit_len}(c0)
inline RnsPoly fold_public_c0_ntt(
    const RnsPoly &c0_ntt,
    std::size_t w_k,
    std::size_t unit_len,
    const seal::SEALContext &context) {
    RnsPoly acc = c0_ntt;
    for (std::size_t s = 1; s < w_k; ++s) {
        RnsPoly rot = apply_keyless_galois_ntt(c0_ntt, static_cast<int>(s * unit_len), context);
        poly_add_inplace_ntt(acc, rot, context);
    }
    return acc;
}

// Committee side (block-level shared): d_k^fold = sum_{s=0}^{w_k-1} psi(c1) * psi(sk_share)
inline RnsPoly committee_fold_inner_product_ntt(
    const RnsPoly &c1_ntt,
    const RnsPoly &sk_share_ntt,
    std::size_t w_k,
    std::size_t unit_len,
    const seal::SEALContext &context) {
    RnsPoly acc = poly_mul_ntt(c1_ntt, sk_share_ntt, context);
    for (std::size_t s = 1; s < w_k; ++s) {
        int step = static_cast<int>(s * unit_len);
        RnsPoly c1_rot = apply_keyless_galois_ntt(c1_ntt, step, context);
        RnsPoly sk_rot = apply_keyless_galois_ntt(sk_share_ntt, step, context);
        RnsPoly prod = poly_mul_ntt(c1_rot, sk_rot, context);
        poly_add_inplace_ntt(acc, prod, context);
    }
    return acc;
}

// Sample genuine multi-precision signed smudging polynomial p * e_sm in (-p*2^B, p*2^B) mod R_q
inline RnsPoly sample_smudging_p_times_e_ntt(
    int smudge_bits,
    const seal::SEALContext &context,
    std::mt19937_64 &rng) {
    if (smudge_bits < 0 || smudge_bits > 255) {
        throw std::runtime_error("smudge_bits out of supported range [0, 255]");
    }
    auto cd = context.first_context_data();
    const auto &mods = cd->parms().coeff_modulus();
    const auto &ntt_tables = cd->small_ntt_tables();
    std::uint64_t p = cd->parms().plain_modulus().value();
    std::size_t limbs = mods.size();
    std::size_t d = cd->parms().poly_modulus_degree();

    RnsPoly out(limbs, d);
    if (smudge_bits == 0) return out;

    const int full_words = smudge_bits / 64;
    const int rem_bits = smudge_bits % 64;
    const std::uint64_t top_mask = (rem_bits == 0) ? 0ULL : ((1ULL << rem_bits) - 1ULL);

    std::vector<std::uint64_t> p_mod_q(limbs);
    for (std::size_t j = 0; j < limbs; ++j) {
        p_mod_q[j] = p % mods[j].value();
    }

    for (std::size_t i = 0; i < d; ++i) {
        std::array<std::uint64_t, 4> mag = {0ULL, 0ULL, 0ULL, 0ULL};
        for (int w = 0; w < full_words; ++w) {
            mag[w] = rng();
        }
        if (rem_bits > 0) {
            mag[full_words] = rng() & top_mask;
        }
        bool neg = (rng() & 1ULL) != 0ULL;

        for (std::size_t j = 0; j < limbs; ++j) {
            std::uint64_t q = mods[j].value();
            std::uint64_t rem = 0ULL;
            for (int w = 3; w >= 0; --w) {
                unsigned __int128 cur = (static_cast<unsigned __int128>(rem) << 64) | mag[w];
                rem = static_cast<std::uint64_t>(cur % q);
            }
            if (neg && rem != 0ULL) {
                rem = q - rem;
            }
            out.limb_ptr(j)[i] = seal::util::multiply_uint_mod(rem, p_mod_q[j], mods[j]);
        }
    }

    for (std::size_t j = 0; j < limbs; ++j) {
        seal::util::ntt_negacyclic_harvey(seal::util::CoeffIter(out.limb_ptr(j)), ntt_tables[j]);
    }
    return out;
}

// Compute exact integer Lagrange coefficients Lambda_k(S) = delta_lcm * lambda_k(S)
inline std::vector<std::int64_t> route1_lagrange_integers(
    const std::vector<std::size_t> &subset_1based,
    std::int64_t delta_lcm) {
    std::vector<std::int64_t> out;
    out.reserve(subset_1based.size());
    for (std::size_t k : subset_1based) {
        __int128 num = delta_lcm;
        __int128 den = 1;
        for (std::size_t j : subset_1based) {
            if (j == k) continue;
            num *= -static_cast<__int128>(j);
            den *= (static_cast<__int128>(k) - static_cast<__int128>(j));
        }
        if (num % den != 0) {
            throw std::runtime_error("delta_lcm does not clear Lagrange denominator");
        }
        out.push_back(static_cast<std::int64_t>(num / den));
    }
    return out;
}

// Compute Lagrange coefficient lambda_k(S) mod q_j
inline std::uint64_t lagrange_coeff_mod_q(
    std::size_t party_1based,
    const std::vector<std::size_t> &subset_1based,
    const seal::Modulus &mod) {
    std::uint64_t q = mod.value();
    std::uint64_t num = 1ULL;
    std::uint64_t den = 1ULL;
    for (std::size_t other : subset_1based) {
        if (other == party_1based) continue;
        std::uint64_t neg_other = (q - (other % q)) % q;
        num = seal::util::multiply_uint_mod(num, neg_other, mod);
        std::uint64_t diff = (party_1based > other)
                                 ? (party_1based - other) % q
                                 : (q - ((other - party_1based) % q)) % q;
        den = seal::util::multiply_uint_mod(den, diff, mod);
    }
    std::uint64_t inv_den = 0ULL;
    if (!seal::util::try_invert_uint_mod(den, mod, inv_den)) {
        throw std::runtime_error("Lagrange denominator not invertible mod q_j");
    }
    return seal::util::multiply_uint_mod(num, inv_den, mod);
}

// Route 2: Pre-multiply secret share s_k by lambda_k(S) mod q_j BEFORE ciphertext multiply & smudging
inline RnsPoly route2_premultiply_share_ntt(
    const RnsPoly &sk_share_ntt,
    std::size_t party_1based,
    const std::vector<std::size_t> &quorum_1based,
    const seal::SEALContext &context) {
    auto cd = context.first_context_data();
    const auto &mods = cd->parms().coeff_modulus();
    RnsPoly out(sk_share_ntt.limbs, sk_share_ntt.d);

    for (std::size_t j = 0; j < sk_share_ntt.limbs; ++j) {
        const auto &mod = mods[j];
        std::uint64_t lam = lagrange_coeff_mod_q(party_1based, quorum_1based, mod);
        const std::uint64_t *src = sk_share_ntt.limb_ptr(j);
        std::uint64_t *dst = out.limb_ptr(j);
        for (std::size_t i = 0; i < sk_share_ntt.d; ++i) {
            dst[i] = seal::util::multiply_uint_mod(src[i], lam, mod);
        }
    }
    return out;
}

// Baseline 2 (Naive Shamir in Lattice FHE): multiply post-smudge shares by lambda_k(S) mod q_j
// When subset has non-unit denominator (e.g., {1,3,5} with den=4,8), inv_den mod q blows up p*e_sm to ~q/2!
inline RnsPoly naive_modq_combine_phase_ntt(
    const RnsPoly &masked_c0_ntt,
    const std::vector<RnsPoly> &post_smudge_shares,
    const std::vector<std::size_t> &subset_1based,
    const seal::SEALContext &context) {
    auto cd = context.first_context_data();
    const auto &mods = cd->parms().coeff_modulus();

    RnsPoly phase = masked_c0_ntt;
    for (std::size_t j = 0; j < masked_c0_ntt.limbs; ++j) {
        const auto &mod = mods[j];
        std::uint64_t *dst = phase.limb_ptr(j);
        for (std::size_t s = 0; s < subset_1based.size(); ++s) {
            std::uint64_t lam_q = lagrange_coeff_mod_q(subset_1based[s], subset_1based, mod);
            const std::uint64_t *mu = post_smudge_shares[s].limb_ptr(j);
            for (std::size_t i = 0; i < masked_c0_ntt.d; ++i) {
                std::uint64_t term = seal::util::multiply_uint_mod(mu[i], lam_q, mod);
                dst[i] = seal::util::add_uint_mod(dst[i], term, mod);
            }
        }
    }
    return phase;
}

// Route 1 combination: v* = delta_lcm * (M_i * c0_fold) + sum_{k in S} Lambda_k(S) * mu_{k,i}
inline RnsPoly route1_combine_phase_ntt(
    const RnsPoly &masked_c0_ntt,
    const std::vector<RnsPoly> &shares_for_subset,
    const std::vector<std::size_t> &subset_1based,
    std::int64_t delta_lcm,
    const seal::SEALContext &context) {
    auto cd = context.first_context_data();
    const auto &mods = cd->parms().coeff_modulus();
    auto lambdas = route1_lagrange_integers(subset_1based, delta_lcm);

    RnsPoly phase(masked_c0_ntt.limbs, masked_c0_ntt.d);
    for (std::size_t j = 0; j < masked_c0_ntt.limbs; ++j) {
        const auto &mod = mods[j];
        std::uint64_t delta_q = signed_mod_q(delta_lcm, mod);
        const std::uint64_t *c0 = masked_c0_ntt.limb_ptr(j);
        std::uint64_t *dst = phase.limb_ptr(j);
        for (std::size_t i = 0; i < masked_c0_ntt.d; ++i) {
            dst[i] = seal::util::multiply_uint_mod(c0[i], delta_q, mod);
        }
        for (std::size_t s = 0; s < subset_1based.size(); ++s) {
            std::uint64_t lam_q = signed_mod_q(lambdas[s], mod);
            const std::uint64_t *mu = shares_for_subset[s].limb_ptr(j);
            for (std::size_t i = 0; i < masked_c0_ntt.d; ++i) {
                std::uint64_t term = seal::util::multiply_uint_mod(mu[i], lam_q, mod);
                dst[i] = seal::util::add_uint_mod(dst[i], term, mod);
            }
        }
    }
    return phase;
}

// Route 2 combination: v* = (M_i * c0_fold) + sum_{k in S} mu_tilde_{k,i}
inline RnsPoly route2_combine_phase_ntt(
    const RnsPoly &masked_c0_ntt,
    const std::vector<RnsPoly> &shares_for_quorum,
    const seal::SEALContext &context) {
    RnsPoly phase = masked_c0_ntt;
    for (const auto &mu : shares_for_quorum) {
        poly_add_inplace_ntt(phase, mu, context);
    }
    return phase;
}

// Measure exact infinity-norm bit count of phase (m + p*e mod q_data) via SEAL CRT composition
inline NoiseMeasurement measure_phase_noise(
    const RnsPoly &phase_ntt,
    const seal::SEALContext &context) {
    auto cd = context.first_context_data();
    const auto &ntt_tables = cd->small_ntt_tables();
    std::size_t limbs = phase_ntt.limbs;
    std::size_t d = phase_ntt.d;

    std::vector<std::uint64_t> buf = phase_ntt.data;
    for (std::size_t j = 0; j < limbs; ++j) {
        seal::util::inverse_ntt_negacyclic_harvey(
            seal::util::CoeffIter(buf.data() + j * d), ntt_tables[j]);
    }

    auto pool = seal::MemoryManager::GetPool();
    cd->rns_tool()->base_q()->compose_array(buf.data(), d, pool);

    const std::uint64_t *total_q = cd->total_coeff_modulus();
    std::vector<std::uint64_t> half_q(limbs, 0ULL);
    seal::util::right_shift_uint(total_q, 1, limbs, half_q.data());

    std::vector<std::uint64_t> mag(limbs, 0ULL);
    int max_bits = 0;
    for (std::size_t i = 0; i < d; ++i) {
        const std::uint64_t *coeff = buf.data() + i * limbs;
        if (seal::util::is_greater_than_or_equal_uint(coeff, half_q.data(), limbs)) {
            seal::util::sub_uint(total_q, coeff, limbs, mag.data());
        } else {
            std::copy(coeff, coeff + limbs, mag.data());
        }
        int bits = seal::util::get_significant_bit_count_uint(mag.data(), limbs);
        if (bits > max_bits) max_bits = bits;
    }

    NoiseMeasurement nm;
    nm.max_noise_bits = max_bits;
    nm.q_data_bits = cd->total_coeff_modulus_bit_count();
    nm.remaining_budget_bits = (nm.q_data_bits - 1) - max_bits;
    return nm;
}

// Decrypt combined phase_ntt to centered int64 slot vector (with optional delta_lcm^{-1} mod p)
inline std::vector<std::int64_t> decrypt_phase_to_slots(
    const RnsPoly &phase_ntt,
    std::int64_t delta_lcm,
    const seal::SEALContext &context,
    seal::BatchEncoder &encoder) {
    auto cd = context.first_context_data();
    const auto &ntt_tables = cd->small_ntt_tables();
    const auto &plain_mod = cd->parms().plain_modulus();
    std::size_t limbs = phase_ntt.limbs;
    std::size_t d = phase_ntt.d;

    std::vector<std::uint64_t> buf = phase_ntt.data;
    for (std::size_t j = 0; j < limbs; ++j) {
        seal::util::inverse_ntt_negacyclic_harvey(
            seal::util::CoeffIter(buf.data() + j * d), ntt_tables[j]);
    }

    seal::Plaintext pt(d);
    pt.resize(d);
    auto pool = seal::MemoryManager::GetPool();
    cd->rns_tool()->decrypt_modt(
        seal::util::RNSIter(buf.data(), d),
        seal::util::CoeffIter(pt.data()),
        pool);

    if (delta_lcm != 1) {
        std::uint64_t inv_delta = 0ULL;
        std::uint64_t delta_p = signed_mod_q(delta_lcm, plain_mod);
        if (!seal::util::try_invert_uint_mod(delta_p, plain_mod, inv_delta)) {
            throw std::runtime_error("delta_lcm not invertible modulo plain_modulus");
        }
        for (std::size_t i = 0; i < d; ++i) {
            pt[i] = seal::util::multiply_uint_mod(pt[i], inv_delta, plain_mod);
        }
    }

    std::vector<std::int64_t> decoded;
    encoder.decode(pt, decoded);
    return decoded;
}

} // namespace agentzkfhe