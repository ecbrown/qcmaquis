/**
 * @file
 * @copyright This code is licensed under the 3-clause BSD license.
 *            Copyright ETH Zurich, Department of Chemistry and Applied
 * Biosciences, Reiher Group. See LICENSE.txt for details.
 */

#ifndef MAQUIS_DMRG_SA_GASSCF_DRIVER_HPP
#define MAQUIS_DMRG_SA_GASSCF_DRIVER_HPP

#include <algorithm>
#include <cmath>
#include <complex>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include "dmrg/models/MolecularHamiltonians/gas_constraints.hpp"
#include "dmrg/utils/DmrgParameters.h"

namespace maquis {
namespace gas {

template <typename ScalarType>
struct SAGasscfRootResult {
  int root_index = 0;
  double weight = 1.0;
  ScalarType energy = ScalarType{};
  int n_active = 0;
  // Dense row-major active 1-RDM [n_active * n_active]
  std::vector<ScalarType> rdm1;
  // Dense row-major active 2-RDM [n_active^4] in chemist (pq|rs) order
  std::vector<ScalarType> rdm2;
};

template <typename ScalarType>
struct SAGasscfResult {
  GasConfig gas_config;
  int n_states = 1;
  int n_active = 0;
  std::vector<double> weights;
  ScalarType state_averaged_energy = ScalarType{};
  std::vector<SAGasscfRootResult<ScalarType>> roots;
  std::vector<ScalarType> sa_rdm1;
  std::vector<ScalarType> sa_rdm2;
};

inline std::vector<double> parse_sa_weights(
    int n_states, const std::string& raw_weights
) {
  if (n_states < 1) {
    throw std::runtime_error("sa_nstates must be >= 1");
  }
  std::vector<double> weights;
  if (!raw_weights.empty()) {
    std::string norm = raw_weights;
    std::replace(norm.begin(), norm.end(), ',', ' ');
    std::replace(norm.begin(), norm.end(), ';', ' ');
    std::istringstream iss(norm);
    double w = 0.0;
    while (iss >> w) {
      if (!std::isfinite(w) || w < 0.0) {
        throw std::runtime_error("State-averaging weights must be finite >= 0");
      }
      weights.push_back(w);
    }
    if (static_cast<int>(weights.size()) != n_states) {
      throw std::runtime_error(
          "sa_weights length must equal sa_nstates"
      );
    }
  } else {
    weights.assign(n_states, 1.0 / static_cast<double>(n_states));
  }
  const double sum = std::accumulate(weights.begin(), weights.end(), 0.0);
  if (sum <= 0.0) {
    throw std::runtime_error("Sum of state-averaging weights must be > 0");
  }
  for (double& w : weights) {
    w /= sum;
  }
  return weights;
}

template <typename ScalarType>
inline ScalarType conj_scalar(const ScalarType& v) {
  if constexpr (std::is_same_v<ScalarType, std::complex<double>> ||
                std::is_same_v<ScalarType, std::complex<float>>) {
    return std::conj(v);
  } else {
    return v;
  }
}

template <typename ScalarType>
inline std::vector<ScalarType> unpack_1rdm_dense(
    int n_active,
    const std::pair<std::vector<std::vector<int>>, std::vector<ScalarType>>& meas
) {
  std::vector<ScalarType> dm1(static_cast<std::size_t>(n_active) * n_active, ScalarType{});
  const auto& idx = meas.first;
  const auto& val = meas.second;
  for (std::size_t k = 0; k < idx.size(); ++k) {
    const int p = idx[k][0];
    const int q = idx[k][1];
    if (p < 0 || p >= n_active || q < 0 || q >= n_active) continue;
    dm1[static_cast<std::size_t>(p) * n_active + q] = val[k];
    if (p != q) {
      dm1[static_cast<std::size_t>(q) * n_active + p] = conj_scalar(val[k]);
    }
  }
  return dm1;
}

template <typename ScalarType>
inline std::vector<ScalarType> unpack_2rdm_dense_chemist(
    int n_active,
    const std::pair<std::vector<std::vector<int>>, std::vector<ScalarType>>& meas,
    bool is_relativistic = false
) {
  const std::size_t n = static_cast<std::size_t>(n_active);
  const std::size_t n4 = n * n * n * n;
  std::vector<ScalarType> dm2(n4, ScalarType{});
  const auto& idx = meas.first;
  const auto& val = meas.second;
  const auto set_chem = [&](int p, int q, int r, int s, ScalarType v) {
    dm2[((static_cast<std::size_t>(p) * n + q) * n + r) * n + s] = v;
  };
  for (std::size_t k = 0; k < idx.size(); ++k) {
    const int p = idx[k][0];
    const int q = idx[k][1];
    const int r = idx[k][2];
    const int s = idx[k][3];
    if (p < 0 || p >= n_active || q < 0 || q >= n_active || r < 0 ||
        r >= n_active || s < 0 || s >= n_active) {
      continue;
    }
    const ScalarType v = val[k];
    const ScalarType vc = conj_scalar(v);
    if (is_relativistic) {
      // Relativistic 4c (U1DG) stores positionsORD = {p1, p2, p3, p4} for
      // <c^+_{p1} c^+_{p3} c_{p4} c_{p2}>, which is directly chemist (p1,p2|p3,p4).
      set_chem(p, q, r, s, v);
      set_chem(r, s, p, q, v);
      set_chem(r, q, p, s, -v);
      set_chem(p, s, r, q, -v);
      set_chem(q, p, s, r, vc);
      set_chem(s, r, q, p, vc);
      set_chem(s, p, q, r, -vc);
      set_chem(q, r, s, p, -vc);
    } else {
      // Scalar (SU2U1 / TwoU1) stores (p0, p1, p2, p3) for
      // <c^+_{p0} c^+_{p1} c_{p2} c_{p3}> -> chemist (p0, p3 | p1, p2).
      // Only the four equal elements <p0+ p1+ p2 p3> = <p1+ p0+ p3 p2> =
      // <p2+ p3+ p0 p1> = <p3+ p2+ p1 p0> are set; the images that also swap
      // p2 and p3 are equal for two-electron singlets only.
      set_chem(p, s, q, r, v);
      set_chem(q, r, p, s, v);
      set_chem(s, p, r, q, vc);
      set_chem(r, q, s, p, vc);
    }
  }
  return dm2;
}

template <typename ScalarType>
inline void accumulate_state_averaged_rdms(SAGasscfResult<ScalarType>& res) {
  const std::size_t n = static_cast<std::size_t>(res.n_active);
  res.sa_rdm1.assign(n * n, ScalarType{});
  res.sa_rdm2.assign(n * n * n * n, ScalarType{});
  res.state_averaged_energy = ScalarType{};
  for (const auto& r : res.roots) {
    const double w = r.weight;
    res.state_averaged_energy += static_cast<ScalarType>(w) * r.energy;
    for (std::size_t i = 0; i < res.sa_rdm1.size() && i < r.rdm1.size(); ++i) {
      res.sa_rdm1[i] += static_cast<ScalarType>(w) * r.rdm1[i];
    }
    for (std::size_t i = 0; i < res.sa_rdm2.size() && i < r.rdm2.size(); ++i) {
      res.sa_rdm2[i] += static_cast<ScalarType>(w) * r.rdm2[i];
    }
  }
}

template <typename ScalarType>
struct PreBOSAGasscfSpeciesResult {
  int species_index = 0;
  std::string symbol = "e-";
  bool is_fermion = true;
  int n_particles = 0;
  int n_active = 0;
  int n_e_active = 0;
  // Intra-species active 1-RDM [n_active^2]
  std::vector<ScalarType> rdm1;
  // Intra-species active 2-RDM [n_active^4] in chemist (pq|rs) order
  std::vector<ScalarType> rdm2;
  // Inter-species pair 2-RDM Gamma^{e alpha}_{pq,rs} [n_e_active^2 * n_active^2]
  // where p,q label electronic orbitals (species 0) and r,s label species alpha.
  std::vector<ScalarType> ea_2rdm;
};

template <typename ScalarType>
struct PreBOSAGasscfRootResult {
  int root_index = 0;
  double weight = 1.0;
  ScalarType energy = ScalarType{};
  std::vector<PreBOSAGasscfSpeciesResult<ScalarType>> species;
};

template <typename ScalarType>
struct PreBOSAGasscfResult {
  PreBOGasConfig gas_config;
  int n_states = 1;
  std::vector<double> weights;
  ScalarType state_averaged_energy = ScalarType{};
  std::vector<PreBOSAGasscfRootResult<ScalarType>> roots;
  std::vector<PreBOSAGasscfSpeciesResult<ScalarType>> sa_species;
};

template <typename ScalarType>
inline std::vector<ScalarType> unpack_prebo_ea_2rdm_dense(
    int e_species_idx,
    int alpha_species_idx,
    int n_e_orb,
    int n_sp_orb,
    const std::pair<std::vector<std::vector<int>>, std::vector<ScalarType>>& meas
) {
  const std::size_t ne = static_cast<std::size_t>(n_e_orb);
  const std::size_t na = static_cast<std::size_t>(n_sp_orb);
  std::vector<ScalarType> ea(ne * ne * na * na, ScalarType{});
  const auto& idx = meas.first;
  const auto& val = meas.second;
  for (std::size_t k = 0; k < idx.size(); ++k) {
    if (idx[k].size() < 6) continue;
    const int nt_a = idx[k][0];
    const int nt_b = idx[k][1];
    const int p = idx[k][2];
    const int q = idx[k][3];
    const int r = idx[k][4];
    const int s = idx[k][5];
    if (nt_a == e_species_idx && nt_b == alpha_species_idx) {
      if (p < 0 || p >= n_e_orb || q < 0 || q >= n_e_orb ||
          r < 0 || r >= n_sp_orb || s < 0 || s >= n_sp_orb) {
        continue;
      }
      ea[(((static_cast<std::size_t>(p) * ne + q) * na + r) * na) + s] = val[k];
    } else if (nt_a == alpha_species_idx && nt_b == e_species_idx) {
      if (p < 0 || p >= n_sp_orb || q < 0 || q >= n_sp_orb ||
          r < 0 || r >= n_e_orb || s < 0 || s >= n_e_orb) {
        continue;
      }
      ea[(((static_cast<std::size_t>(r) * ne + s) * na + p) * na) + q] = val[k];
    }
  }
  return ea;
}

template <typename ScalarType>
inline void accumulate_prebo_state_averaged_rdms(
    PreBOSAGasscfResult<ScalarType>& res
) {
  res.state_averaged_energy = ScalarType{};
  if (res.roots.empty()) return;
  const std::size_t n_sp = res.roots.front().species.size();
  res.sa_species.resize(n_sp);
  for (std::size_t s = 0; s < n_sp; ++s) {
    const auto& proto = res.roots.front().species[s];
    auto& dst = res.sa_species[s];
    dst.species_index = proto.species_index;
    dst.symbol = proto.symbol;
    dst.is_fermion = proto.is_fermion;
    dst.n_particles = proto.n_particles;
    dst.n_active = proto.n_active;
    dst.n_e_active = proto.n_e_active;
    dst.rdm1.assign(proto.rdm1.size(), ScalarType{});
    dst.rdm2.assign(proto.rdm2.size(), ScalarType{});
    dst.ea_2rdm.assign(proto.ea_2rdm.size(), ScalarType{});
  }
  for (const auto& root : res.roots) {
    const ScalarType w = static_cast<ScalarType>(root.weight);
    res.state_averaged_energy += w * root.energy;
    for (std::size_t s = 0; s < n_sp && s < root.species.size(); ++s) {
      const auto& src = root.species[s];
      auto& dst = res.sa_species[s];
      for (std::size_t i = 0; i < dst.rdm1.size() && i < src.rdm1.size(); ++i) {
        dst.rdm1[i] += w * src.rdm1[i];
      }
      for (std::size_t i = 0; i < dst.rdm2.size() && i < src.rdm2.size(); ++i) {
        dst.rdm2[i] += w * src.rdm2[i];
      }
      for (std::size_t i = 0; i < dst.ea_2rdm.size() && i < src.ea_2rdm.size(); ++i) {
        dst.ea_2rdm[i] += w * src.ea_2rdm[i];
      }
    }
  }
}

}  // namespace gas
}  // namespace maquis

#endif
