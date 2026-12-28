/**
 * @file
 * @copyright This code is licensed under the 3-clause BSD license.
 *            Copyright ETH Zurich, Department of Chemistry and Applied
 * Biosciences, Reiher Group. See LICENSE.txt for details.
 */

#ifndef MAQUIS_DMRG_GAS_CONSTRAINTS_HPP
#define MAQUIS_DMRG_GAS_CONSTRAINTS_HPP

#include <algorithm>
#include <cctype>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "dmrg/block_matrix/indexing.h"
#include "dmrg/block_matrix/symmetry.h"
#include "dmrg/utils/BaseParameters.h"

namespace maquis {
namespace gas {

constexpr int kMaxGasSubspaces = 8;

struct GasSubspaceSpec {
  int id = 0;
  int n_sites = 0;
  int n_min = 0;
  int n_max = 0;
  int site_begin = 0;
  int site_end = 0;
};

struct GasConfig {
  int n_gas = 1;
  int total_sites = 0;
  int total_electrons = 0;
  bool cumulative = false;
  bool inter_gas_rotations = true;
  bool is_relativistic = false;
  std::vector<GasSubspaceSpec> spaces;
  std::vector<int> site_to_gas;

  bool active() const { return n_gas >= 1 && !spaces.empty(); }

  int gas_of_site(int site) const {
    if (site < 0 || site >= static_cast<int>(site_to_gas.size())) {
      return 0;
    }
    return site_to_gas[site];
  }

  /**
   * @brief Compute cumulative min/max bounds for electrons in prefix [0, site_count).
   */
  std::pair<int, int> prefix_electron_bounds(int site_count) const {
    if (spaces.empty() || site_count <= 0) {
      return {0, 0};
    }
    const int max_occ_per_site = is_relativistic ? 1 : 2;
    int pref_min = 0;
    int pref_max = 0;
    int rem_sites = site_count;
    for (const auto& sp : spaces) {
      if (rem_sites <= 0) break;
      const int take = std::min(rem_sites, sp.n_sites);
      if (cumulative) {
        if (take == sp.n_sites) {
          pref_min = sp.n_min;
          pref_max = sp.n_max;
        } else {
          const int prev_min = (sp.id > 0) ? spaces[sp.id - 1].n_min : 0;
          const int prev_max = (sp.id > 0) ? spaces[sp.id - 1].n_max : 0;
          const int local_min = std::max(0, sp.n_min - prev_max);
          const int local_max = std::min(max_occ_per_site * sp.n_sites, sp.n_max - prev_min);
          const int unocc_tail = max_occ_per_site * (sp.n_sites - take);
          pref_min = std::max(pref_min, prev_min + std::max(0, local_min - unocc_tail));
          pref_max = std::min(pref_max + max_occ_per_site * take, prev_max + local_max);
        }
      } else {
        if (take == sp.n_sites) {
          pref_min += sp.n_min;
          pref_max += sp.n_max;
        } else {
          const int unocc_tail = max_occ_per_site * (sp.n_sites - take);
          pref_min += std::max(0, sp.n_min - unocc_tail);
          pref_max += std::min(sp.n_max, max_occ_per_site * take);
        }
      }
      rem_sites -= take;
    }
    pref_min = std::max(0, std::min(pref_min, total_electrons));
    pref_max = std::max(pref_min, std::min(pref_max, total_electrons));
    return {pref_min, pref_max};
  }
};

inline std::vector<int> parse_int_list(const std::string& raw);

/** @brief What a run with more than one GAS subspace is told. */
inline constexpr const char* kGasRefusal =
    "GAS occupation restrictions are refused: the sweeps do not apply them, so a "
    "run with more than one GAS subspace gave the result of the unrestricted "
    "active space. Use one subspace.";

/**
 * @brief Refuse occupation restrictions that the sweeps do not apply.
 *
 * The bounds only filter the sectors of the starting MPS; the sweeps open every
 * sector again.  More than one subspace, for the electrons (n_gas) or for any
 * PreBO species (PreBO_GAS_n_gas), is therefore refused before a calculation.
 */
inline void refuse_gas_restrictions(const BaseParameters& parms) {
  if (parms.is_set("n_gas") && parms["n_gas"].template as<int>() > 1) {
    throw std::runtime_error(kGasRefusal);
  }
  if (parms.is_set("PreBO_GAS_n_gas")) {
    for (const int n_gas : parse_int_list(parms["PreBO_GAS_n_gas"].str())) {
      if (n_gas > 1) throw std::runtime_error(kGasRefusal);
    }
  }
}

inline std::vector<int> parse_int_list(const std::string& raw) {
  std::vector<int> out;
  if (raw.empty()) return out;
  std::string norm = raw;
  std::replace(norm.begin(), norm.end(), ',', ' ');
  std::replace(norm.begin(), norm.end(), ';', ' ');
  std::istringstream iss(norm);
  int val = 0;
  while (iss >> val) {
    out.push_back(val);
  }
  return out;
}

inline GasConfig parse_gas_config(
    const BaseParameters& parms, int total_sites, int total_electrons
) {
  GasConfig cfg;
  cfg.total_sites = total_sites;
  cfg.total_electrons = total_electrons;

  if (parms.is_set("symmetry")) {
    const std::string sym = parms["symmetry"].str();
    if (sym == "u1dg") cfg.is_relativistic = true;
  }

  int n_gas = 1;
  if (parms.is_set("n_gas")) {
    n_gas = parms["n_gas"].template as<int>();
  }
  if (n_gas < 1 || n_gas > kMaxGasSubspaces) {
    throw std::runtime_error(
        "DMRG-SA-GASSCF requires 1 <= n_gas <= 8 (got " +
        std::to_string(n_gas) + ")"
    );
  }
  cfg.n_gas = n_gas;

  if (parms.is_set("gas_mode")) {
    const std::string mode = parms["gas_mode"].str();
    if (mode == "cumulative") {
      cfg.cumulative = true;
    } else if (mode == "subspace" || mode.empty()) {
      cfg.cumulative = false;
    } else {
      throw std::runtime_error("Unknown gas_mode: " + mode);
    }
  }

  if (parms.is_set("gas_inter_rotations")) {
    cfg.inter_gas_rotations = parms["gas_inter_rotations"].template as<bool>();
  }

  std::vector<int> spaces_vec;
  if (parms.is_set("gas_spaces")) {
    spaces_vec = parse_int_list(parms["gas_spaces"].str());
  }
  if (spaces_vec.empty()) {
    if (n_gas == 1) {
      spaces_vec.push_back(total_sites);
    } else {
      throw std::runtime_error(
          "gas_spaces must be specified when n_gas > 1"
      );
    }
  }
  if (static_cast<int>(spaces_vec.size()) != n_gas) {
    throw std::runtime_error(
        "gas_spaces length (" + std::to_string(spaces_vec.size()) +
        ") must equal n_gas (" + std::to_string(n_gas) + ")"
    );
  }
  int sum_sites = 0;
  for (int s : spaces_vec) {
    if (s <= 0) {
      throw std::runtime_error("Every GAS subspace must contain >= 1 site");
    }
    sum_sites += s;
  }
  if (sum_sites != total_sites) {
    throw std::runtime_error(
        "Sum of gas_spaces (" + std::to_string(sum_sites) +
        ") must equal L (" + std::to_string(total_sites) + ")"
    );
  }

  std::vector<int> gmin_vec;
  std::vector<int> gmax_vec;
  if (parms.is_set("gas_min")) {
    gmin_vec = parse_int_list(parms["gas_min"].str());
  }
  if (parms.is_set("gas_max")) {
    gmax_vec = parse_int_list(parms["gas_max"].str());
  }
  if (gmin_vec.empty() && n_gas == 1) {
    gmin_vec.push_back(total_electrons);
  }
  if (gmax_vec.empty() && n_gas == 1) {
    gmax_vec.push_back(total_electrons);
  }
  if (static_cast<int>(gmin_vec.size()) != n_gas ||
      static_cast<int>(gmax_vec.size()) != n_gas) {
    throw std::runtime_error(
        "gas_min and gas_max lengths must equal n_gas (" +
        std::to_string(n_gas) + ")"
    );
  }

  const int max_occ_per_site = cfg.is_relativistic ? 1 : 2;
  int offset = 0;
  int sum_min = 0;
  int sum_max = 0;
  cfg.spaces.reserve(n_gas);
  cfg.site_to_gas.assign(total_sites, 0);
  for (int g = 0; g < n_gas; ++g) {
    GasSubspaceSpec sp;
    sp.id = g;
    sp.n_sites = spaces_vec[g];
    sp.n_min = gmin_vec[g];
    sp.n_max = gmax_vec[g];
    sp.site_begin = offset;
    sp.site_end = offset + sp.n_sites;
    if (sp.n_min < 0 || sp.n_max < sp.n_min) {
      throw std::runtime_error(
          "Invalid GAS occupation bounds in subspace " + std::to_string(g)
      );
    }
    if (!cfg.cumulative && sp.n_max > max_occ_per_site * sp.n_sites) {
      throw std::runtime_error(
          "gas_max exceeds orbital capacity in GAS subspace " +
          std::to_string(g)
      );
    }
    if (cfg.cumulative) {
      const int prev_min = (g > 0) ? cfg.spaces[g - 1].n_min : 0;
      const int prev_max = (g > 0) ? cfg.spaces[g - 1].n_max : 0;
      if (sp.n_min < prev_min || sp.n_max < prev_max) {
        throw std::runtime_error(
            "Cumulative GAS bounds must be non-decreasing at subspace " +
            std::to_string(g)
        );
      }
      const int cum_cap = max_occ_per_site * sp.site_end;
      if (sp.n_max > cum_cap) {
        throw std::runtime_error(
            "Cumulative gas_max exceeds capacity at subspace " +
            std::to_string(g)
        );
      }
    } else {
      sum_min += sp.n_min;
      sum_max += sp.n_max;
    }
    for (int p = sp.site_begin; p < sp.site_end; ++p) {
      cfg.site_to_gas[p] = g;
    }
    cfg.spaces.push_back(sp);
    offset = sp.site_end;
  }

  if (cfg.cumulative) {
    if (total_electrons < cfg.spaces.back().n_min ||
        total_electrons > cfg.spaces.back().n_max) {
      throw std::runtime_error(
          "Total electrons (" + std::to_string(total_electrons) +
          ") incompatible with cumulative GAS bounds"
      );
    }
  } else {
    if (total_electrons < sum_min || total_electrons > sum_max) {
      throw std::runtime_error(
          "Total electrons (" + std::to_string(total_electrons) +
          ") outside [sum(gas_min), sum(gas_max)] = [" +
          std::to_string(sum_min) + ", " + std::to_string(sum_max) + "]"
      );
    }
  }
  return cfg;
}

template <class SymmGroup>
inline int gas_particle_count(const typename SymmGroup::charge& c) {
  return static_cast<int>(SymmGroup::particleNumber(c));
}

template <class SymmGroup>
inline void filter_gas_bond_sectors(
    std::vector<Index<SymmGroup>>& allowed, const GasConfig& cfg
) {
  if (!cfg.active() || cfg.n_gas <= 1 ||
      static_cast<int>(allowed.size()) != cfg.total_sites + 1) {
    return;
  }
  for (int bond = 1; bond < cfg.total_sites; ++bond) {
    const auto bounds = cfg.prefix_electron_bounds(bond);
    const int n_lo = bounds.first;
    const int n_hi = bounds.second;
    for (auto it = allowed[bond].begin(); it != allowed[bond].end();) {
      const int n_elec = gas_particle_count<SymmGroup>(it->first);
      if (n_elec < n_lo || n_elec > n_hi) {
        it = allowed[bond].erase(it);
      } else {
        ++it;
      }
    }
  }
}

inline bool is_valid_gas_occupations(
    const std::vector<int>& site_electrons, const GasConfig& cfg
) {
  if (!cfg.active() ||
      static_cast<int>(site_electrons.size()) != cfg.total_sites) {
    return false;
  }
  int tot = 0;
  int running = 0;
  for (const auto& sp : cfg.spaces) {
    int sub_n = 0;
    for (int p = sp.site_begin; p < sp.site_end; ++p) {
      sub_n += site_electrons[p];
    }
    running += sub_n;
    tot += sub_n;
    if (cfg.cumulative) {
      if (running < sp.n_min || running > sp.n_max) return false;
    } else {
      if (sub_n < sp.n_min || sub_n > sp.n_max) return false;
    }
  }
  return tot == cfg.total_electrons;
}

/**
 * @brief Build a valid GAS-compliant occupation vector in hf_occ encoding
 *        (1=empty, 2=down, 3=up, 4=doubly occupied).
 */
inline std::vector<std::size_t> build_gas_hf_occupations(
    const GasConfig& cfg, int spin2
) {
  std::vector<int> occ_e(cfg.total_sites, 0);
  if (!cfg.active()) return {};

  int rem_e = cfg.total_electrons;
  std::vector<int> sub_min(cfg.n_gas, 0), sub_max(cfg.n_gas, 0),
      sub_n(cfg.n_gas, 0);
  const int max_per_site = cfg.is_relativistic ? 1 : 2;

  if (cfg.cumulative) {
    for (int g = 0; g < cfg.n_gas; ++g) {
      const int prev_min = (g > 0) ? cfg.spaces[g - 1].n_min : 0;
      const int prev_max = (g > 0) ? cfg.spaces[g - 1].n_max : 0;
      sub_min[g] = std::max(0, cfg.spaces[g].n_min - prev_max);
      sub_max[g] = std::min(
          max_per_site * cfg.spaces[g].n_sites, cfg.spaces[g].n_max - prev_min
      );
      sub_n[g] = std::min(sub_min[g], rem_e);
      rem_e -= sub_n[g];
    }
  } else {
    for (int g = 0; g < cfg.n_gas; ++g) {
      sub_min[g] = cfg.spaces[g].n_min;
      sub_max[g] = std::min(max_per_site * cfg.spaces[g].n_sites, cfg.spaces[g].n_max);
      sub_n[g] = sub_min[g];
      rem_e -= sub_n[g];
    }
  }
  for (int g = 0; g < cfg.n_gas && rem_e > 0; ++g) {
    const int add = std::min(rem_e, sub_max[g] - sub_n[g]);
    sub_n[g] += add;
    rem_e -= add;
  }

  for (int g = 0; g < cfg.n_gas; ++g) {
    int left = sub_n[g];
    for (int p = cfg.spaces[g].site_begin;
         p < cfg.spaces[g].site_end && left > 0; ++p) {
      const int put = std::min(max_per_site, left);
      occ_e[p] = put;
      left -= put;
    }
  }

  std::vector<std::size_t> hf(cfg.total_sites, 1);
  if (cfg.is_relativistic) {
    for (int p = 0; p < cfg.total_sites; ++p) {
      hf[p] = (occ_e[p] > 0) ? 2 : 1;
    }
    return hf;
  }

  int unpaired = std::abs(spin2);
  // Balance unpaired electrons by splitting doubly occupied sites if needed.
  int current_single = 0;
  for (int p = 0; p < cfg.total_sites; ++p) {
    if (occ_e[p] == 1) ++current_single;
  }
  if (current_single < unpaired) {
    for (int p = 0; p < cfg.total_sites && current_single < unpaired; ++p) {
      if (occ_e[p] == 2) {
        for (int q = cfg.spaces[cfg.gas_of_site(p)].site_begin;
             q < cfg.spaces[cfg.gas_of_site(p)].site_end &&
             current_single < unpaired;
             ++q) {
          if (occ_e[q] == 0) {
            occ_e[p] = 1;
            occ_e[q] = 1;
            current_single += 2;
            break;
          }
        }
      }
    }
  }
  int up_needed = (cfg.total_electrons + spin2) / 2;
  int down_needed = (cfg.total_electrons - spin2) / 2;
  for (int p = 0; p < cfg.total_sites; ++p) {
    if (occ_e[p] == 2) {
      hf[p] = 4;
      --up_needed;
      --down_needed;
    }
  }
  for (int p = 0; p < cfg.total_sites; ++p) {
    if (occ_e[p] == 1) {
      if (up_needed > 0) {
        hf[p] = 3;
        --up_needed;
      } else {
        hf[p] = 2;
        --down_needed;
      }
    }
  }
  return hf;
}

inline void ensure_gas_hf_occupations(
    const BaseParameters& parms, int total_sites, int n_elec_gas, int spin2,
    std::vector<std::size_t>& hf_init
) {
  if (!parms.is_set("n_gas") || parms["n_gas"].template as<int>() <= 1) {
    return;
  }
  const auto gas_cfg = parse_gas_config(parms, total_sites, n_elec_gas);
  std::vector<int> site_e(total_sites, 0);
  for (int p = 0; p < total_sites; ++p) {
    const std::size_t code = hf_init[p];
    site_e[p] = (code == 4) ? 2 : ((code == 2 || code == 3) ? 1 : 0);
  }
  if (!is_valid_gas_occupations(site_e, gas_cfg)) {
    hf_init = build_gas_hf_occupations(gas_cfg, spin2);
  }
}

/**
 * @brief Non-redundant orbital rotation pairs for DMRG-SA-GASSCF macro-iterations.
 *
 * Includes inactive-active, inactive-virtual, active-virtual, and inter-GAS
 * active-active rotations (GAS_I <-> GAS_J for I != J) when inter_gas_rotations
 * is enabled. Intra-GAS active-active rotations (GAS_I <-> GAS_I) are redundant
 * when GAS_I is a full-CI subspace and are omitted.
 */
struct GasOrbitalRotationMask {
  int n_inact = 0;
  int n_act = 0;
  int n_mo = 0;
  GasConfig gas;
  std::vector<std::pair<int, int>> pairs;

  static GasOrbitalRotationMask build(
      int n_inact_, int n_mo_, const GasConfig& gas_cfg
  ) {
    GasOrbitalRotationMask mask;
    mask.n_inact = n_inact_;
    mask.n_act = gas_cfg.total_sites;
    mask.n_mo = n_mo_;
    mask.gas = gas_cfg;

    const int act_begin = n_inact_;
    const int act_end = n_inact_ + mask.n_act;
    for (int p = 0; p < n_mo_; ++p) {
      for (int q = p + 1; q < n_mo_; ++q) {
        const bool p_in = (p < act_begin);
        const bool q_in = (q < act_begin);
        const bool p_act = (p >= act_begin && p < act_end);
        const bool q_act = (q >= act_begin && q < act_end);
        const bool p_vir = (p >= act_end);
        const bool q_vir = (q >= act_end);

        if ((p_in && q_in) || (p_vir && q_vir)) {
          continue;
        }
        if (p_act && q_act) {
          if (!gas_cfg.inter_gas_rotations) continue;
          const int gp = gas_cfg.gas_of_site(p - act_begin);
          const int gq = gas_cfg.gas_of_site(q - act_begin);
          if (gp == gq) continue;
        }
        mask.pairs.emplace_back(p, q);
      }
    }
    return mask;
  }

  std::size_t count_inter_gas_pairs() const {
    std::size_t cnt = 0;
    const int act_begin = n_inact;
    const int act_end = n_inact + n_act;
    for (const auto& pq : pairs) {
      if (pq.first >= act_begin && pq.first < act_end &&
          pq.second >= act_begin && pq.second < act_end) {
        ++cnt;
      }
    }
    return cnt;
  }
};

// =============================================================================
// Pre-Born-Oppenheimer Multi-Component x SA-GASSCF (PreBO-DMRG-SA-GASSCF)
// =============================================================================

enum class PreBOSpeciesKind {
  Electron,
  Proton,
  Deuteron,
  Triton,
  Positron,
  Muon,
  Antimuon,
  Generic
};

struct PreBOSpeciesMetadata {
  int species_index = 0;
  std::string symbol = "e-";
  PreBOSpeciesKind kind = PreBOSpeciesKind::Electron;
  bool is_fermion = true;
  int n_particles = 0;
  int n_orbitals = 0;
  double mass_me = 1.0;
  double charge = -1.0;
  double spin = 0.5;
  int charge_slot_begin = 0;
  int n_charge_slots = 2;
};

inline std::vector<std::string> split_delimited_tokens(
    const std::string& raw, char delim
) {
  std::vector<std::string> out;
  std::stringstream ss(raw);
  std::string item;
  while (std::getline(ss, item, delim)) {
    const auto first = item.find_first_not_of(" \t\r\n");
    if (first == std::string::npos) {
      out.emplace_back();
    } else {
      const auto last = item.find_last_not_of(" \t\r\n");
      out.push_back(item.substr(first, last - first + 1));
    }
  }
  return out;
}

inline std::vector<double> parse_double_list(const std::string& raw) {
  std::vector<double> out;
  if (raw.empty()) return out;
  std::string norm = raw;
  std::replace(norm.begin(), norm.end(), ',', ' ');
  std::replace(norm.begin(), norm.end(), ';', ' ');
  std::istringstream iss(norm);
  double val = 0.0;
  while (iss >> val) out.push_back(val);
  return out;
}

inline PreBOSpeciesMetadata resolve_prebo_species_metadata(
    int species_idx, const std::string& sym_in, bool is_fermion,
    int n_particles, int n_orbitals
) {
  PreBOSpeciesMetadata meta;
  meta.species_index = species_idx;
  meta.is_fermion = is_fermion;
  meta.n_particles = n_particles;
  meta.n_orbitals = n_orbitals;
  meta.n_charge_slots = is_fermion ? 2 : 1;

  std::string key = sym_in;
  std::transform(key.begin(), key.end(), key.begin(), [](unsigned char c) {
    return static_cast<char>(std::tolower(c));
  });
  if (key.empty()) {
    key = (species_idx == 0 && is_fermion) ? "e-" : (is_fermion ? "h+" : "d+");
  }

  if (key == "e-" || key == "e" || key == "electron") {
    meta.symbol = "e-";
    meta.kind = PreBOSpeciesKind::Electron;
    meta.mass_me = 1.0;
    meta.charge = -1.0;
    meta.spin = 0.5;
  } else if (key == "h+" || key == "p+" || key == "proton" || key == "h1+") {
    meta.symbol = "H+";
    meta.kind = PreBOSpeciesKind::Proton;
    meta.mass_me = 1836.15267343;
    meta.charge = 1.0;
    meta.spin = 0.5;
  } else if (key == "d+" || key == "deuteron" || key == "h2+") {
    meta.symbol = "D+";
    meta.kind = PreBOSpeciesKind::Deuteron;
    meta.mass_me = 3670.48296788;
    meta.charge = 1.0;
    meta.spin = 1.0;
  } else if (key == "t+" || key == "triton" || key == "h3+") {
    meta.symbol = "T+";
    meta.kind = PreBOSpeciesKind::Triton;
    meta.mass_me = 5496.92153573;
    meta.charge = 1.0;
    meta.spin = 0.5;
  } else if (key == "e+" || key == "positron") {
    meta.symbol = "e+";
    meta.kind = PreBOSpeciesKind::Positron;
    meta.mass_me = 1.0;
    meta.charge = 1.0;
    meta.spin = 0.5;
  } else if (key == "mu-" || key == "mu" || key == "muon") {
    meta.symbol = "mu-";
    meta.kind = PreBOSpeciesKind::Muon;
    meta.mass_me = 206.7682830;
    meta.charge = -1.0;
    meta.spin = 0.5;
  } else if (key == "mu+" || key == "antimuon") {
    meta.symbol = "mu+";
    meta.kind = PreBOSpeciesKind::Antimuon;
    meta.mass_me = 206.7682830;
    meta.charge = 1.0;
    meta.spin = 0.5;
  } else {
    meta.symbol = sym_in.empty() ? ("sp_" + std::to_string(species_idx)) : sym_in;
    meta.kind = PreBOSpeciesKind::Generic;
    meta.mass_me = is_fermion ? 1836.15267343 : 3670.48296788;
    meta.charge = 1.0;
    meta.spin = is_fermion ? 0.5 : 1.0;
  }
  return meta;
}

struct PreBOGasConfig {
  int n_species = 0;
  int total_sites = 0;
  bool cumulative = false;
  bool inter_gas_rotations = true;
  std::vector<PreBOSpeciesMetadata> species_meta;
  std::vector<GasConfig> species_gas;
  // Site-indexed mappings in lattice order [0 .. total_sites)
  std::vector<int> site_species;
  std::vector<int> site_rel_orb;
  std::vector<int> site_gas_id;

  bool any_gas_active() const {
    for (const auto& sg : species_gas) {
      if (sg.n_gas > 1) return true;
    }
    return false;
  }

  /**
   * @brief Exact particle count bounds [n_lo, n_hi] for species s over lattice
   *        prefix [0, bond), invariant to arbitrary orbital_order permutations.
   */
  std::pair<int, int> prefix_species_bounds(int species_idx, int bond) const {
    if (species_idx < 0 || species_idx >= n_species) return {0, 0};
    const auto& meta = species_meta[species_idx];
    const auto& sg = species_gas[species_idx];
    const int n_tot = meta.n_particles;
    if (bond <= 0) return {0, 0};
    if (bond >= total_sites) return {n_tot, n_tot};

    const int max_occ =
        meta.is_fermion ? 2 : std::max(1, meta.n_particles);
    std::vector<int> pre_sites(sg.n_gas, 0);
    std::vector<int> post_sites(sg.n_gas, 0);
    for (int s = 0; s < total_sites; ++s) {
      if (site_species[s] != species_idx) continue;
      const int g = site_gas_id[s];
      if (s < bond) {
        ++pre_sites[g];
      } else {
        ++post_sites[g];
      }
    }

    if (!sg.cumulative) {
      int n_lo = 0;
      int n_hi = 0;
      for (int g = 0; g < sg.n_gas; ++g) {
        const auto& sp = sg.spaces[g];
        n_lo += std::max(0, sp.n_min - max_occ * post_sites[g]);
        n_hi += std::min(sp.n_max, max_occ * pre_sites[g]);
      }
      n_lo = std::max(0, std::min(n_lo, n_tot));
      n_hi = std::max(n_lo, std::min(n_hi, n_tot));
      return {n_lo, n_hi};
    }

    // Cumulative mode: bounds apply to union of GAS subspaces [0 .. g]
    int n_lo = 0;
    int n_hi = 0;
    int cum_pre = 0;
    int cum_post = 0;
    for (int g = 0; g < sg.n_gas; ++g) {
      cum_pre += pre_sites[g];
      cum_post += post_sites[g];
      const auto& sp = sg.spaces[g];
      n_lo = std::max(n_lo, sp.n_min - max_occ * cum_post);
      n_hi = std::min(cum_pre * max_occ, sp.n_max);
    }
    int tot_pre = 0;
    for (int c : pre_sites) tot_pre += c;
    int tot_post = 0;
    for (int c : post_sites) tot_post += c;
    n_lo = std::max(n_lo, n_tot - max_occ * tot_post);
    n_hi = std::min({n_hi, max_occ * tot_pre, n_tot});
    n_lo = std::max(0, std::min(n_lo, n_tot));
    n_hi = std::max(n_lo, n_hi);
    return {n_lo, n_hi};
  }

  /**
   * @brief Build non-redundant orbital rotation masks per quantum species,
   *        retaining inter-GAS active-active pairs (GAS_I <-> GAS_J, I != J).
   */
  std::vector<GasOrbitalRotationMask> build_per_species_rotation_masks(
      const std::vector<int>& n_inact_per_species,
      const std::vector<int>& n_mo_per_species
  ) const {
    if (static_cast<int>(n_inact_per_species.size()) != n_species ||
        static_cast<int>(n_mo_per_species.size()) != n_species) {
      throw std::runtime_error(
          "PreBOGasConfig::build_per_species_rotation_masks size mismatch"
      );
    }
    std::vector<GasOrbitalRotationMask> masks;
    masks.reserve(n_species);
    for (int s = 0; s < n_species; ++s) {
      masks.push_back(GasOrbitalRotationMask::build(
          n_inact_per_species[s], n_mo_per_species[s], species_gas[s]
      ));
    }
    return masks;
  }
};

inline PreBOGasConfig parse_prebo_gas_config(const BaseParameters& parms) {
  if (!parms.is_set("PreBO_ParticleTypeVector") ||
      !parms.is_set("PreBO_FermionOrBosonVector") ||
      !parms.is_set("PreBO_OrbitalVector")) {
    throw std::runtime_error(
        "PreBO-DMRG-SA-GASSCF requires PreBO_ParticleTypeVector, "
        "PreBO_FermionOrBosonVector, and PreBO_OrbitalVector"
    );
  }
  const auto vec_particles =
      parse_int_list(parms["PreBO_ParticleTypeVector"].str());
  const auto vec_fermion =
      parse_int_list(parms["PreBO_FermionOrBosonVector"].str());
  const auto vec_orbitals = parse_int_list(parms["PreBO_OrbitalVector"].str());
  const int n_sp = static_cast<int>(vec_particles.size());
  if (n_sp < 1 || static_cast<int>(vec_fermion.size()) != n_sp ||
      static_cast<int>(vec_orbitals.size()) != n_sp) {
    throw std::runtime_error(
        "PreBO vector lengths must match number of species"
    );
  }

  std::vector<std::string> syms;
  if (parms.is_set("PreBO_SpeciesSymbols")) {
    syms = split_delimited_tokens(parms["PreBO_SpeciesSymbols"].str(), ',');
  }
  std::vector<double> masses;
  if (parms.is_set("PreBO_SpeciesMasses")) {
    masses = parse_double_list(parms["PreBO_SpeciesMasses"].str());
  }
  std::vector<double> charges;
  if (parms.is_set("PreBO_SpeciesCharges")) {
    charges = parse_double_list(parms["PreBO_SpeciesCharges"].str());
  }
  std::vector<double> spins;
  if (parms.is_set("PreBO_SpeciesSpins")) {
    spins = parse_double_list(parms["PreBO_SpeciesSpins"].str());
  }

  PreBOGasConfig cfg;
  cfg.n_species = n_sp;
  cfg.total_sites =
      std::accumulate(vec_orbitals.begin(), vec_orbitals.end(), 0);
  if (parms.is_set("PreBO_GAS_mode")) {
    const std::string mode = parms["PreBO_GAS_mode"].str();
    if (mode == "cumulative") {
      cfg.cumulative = true;
    } else if (mode == "subspace" || mode.empty()) {
      cfg.cumulative = false;
    } else {
      throw std::runtime_error("Unknown PreBO_GAS_mode: " + mode);
    }
  }
  if (parms.is_set("PreBO_GAS_inter_rotations")) {
    cfg.inter_gas_rotations =
        parms["PreBO_GAS_inter_rotations"].template as<bool>();
  }

  std::vector<int> ngas_vec(n_sp, 1);
  if (parms.is_set("PreBO_GAS_n_gas")) {
    ngas_vec = parse_int_list(parms["PreBO_GAS_n_gas"].str());
    if (static_cast<int>(ngas_vec.size()) != n_sp) {
      throw std::runtime_error(
          "PreBO_GAS_n_gas length must equal number of species"
      );
    }
  }
  const auto sp_spaces_tok = parms.is_set("PreBO_GAS_spaces")
                                 ? split_delimited_tokens(
                                       parms["PreBO_GAS_spaces"].str(), ';'
                                   )
                                 : std::vector<std::string>{};
  const auto sp_min_tok = parms.is_set("PreBO_GAS_min")
                              ? split_delimited_tokens(
                                    parms["PreBO_GAS_min"].str(), ';'
                                )
                              : std::vector<std::string>{};
  const auto sp_max_tok = parms.is_set("PreBO_GAS_max")
                              ? split_delimited_tokens(
                                    parms["PreBO_GAS_max"].str(), ';'
                                )
                              : std::vector<std::string>{};

  int slot_cursor = 0;
  cfg.species_meta.reserve(n_sp);
  cfg.species_gas.reserve(n_sp);
  std::vector<int> abs_species;
  std::vector<int> abs_rel_orb;
  std::vector<int> abs_gas_id;
  abs_species.reserve(cfg.total_sites);
  abs_rel_orb.reserve(cfg.total_sites);
  abs_gas_id.reserve(cfg.total_sites);

  for (int s = 0; s < n_sp; ++s) {
    const std::string sym =
        (s < static_cast<int>(syms.size())) ? syms[s] : std::string();
    auto meta = resolve_prebo_species_metadata(
        s, sym, vec_fermion[s] != 0, vec_particles[s], vec_orbitals[s]
    );
    if (s < static_cast<int>(masses.size())) meta.mass_me = masses[s];
    if (s < static_cast<int>(charges.size())) meta.charge = charges[s];
    if (s < static_cast<int>(spins.size())) meta.spin = spins[s];
    meta.charge_slot_begin = slot_cursor;
    slot_cursor += meta.n_charge_slots;

    const int n_gas = ngas_vec[s];
    if (n_gas < 1 || n_gas > kMaxGasSubspaces) {
      throw std::runtime_error(
          "PreBO-DMRG-SA-GASSCF requires 1 <= N_GAS <= 8 per species"
      );
    }

    std::vector<int> g_spaces;
    if (s < static_cast<int>(sp_spaces_tok.size()) &&
        !sp_spaces_tok[s].empty()) {
      g_spaces = parse_int_list(sp_spaces_tok[s]);
    } else if (n_gas == 1) {
      g_spaces = {meta.n_orbitals};
    } else {
      throw std::runtime_error(
          "PreBO_GAS_spaces entry missing for species " + std::to_string(s)
      );
    }
    if (static_cast<int>(g_spaces.size()) != n_gas) {
      throw std::runtime_error(
          "PreBO_GAS_spaces length mismatch for species " + std::to_string(s)
      );
    }

    std::vector<int> g_min =
        (s < static_cast<int>(sp_min_tok.size()) && !sp_min_tok[s].empty())
            ? parse_int_list(sp_min_tok[s])
            : std::vector<int>{meta.n_particles};
    std::vector<int> g_max =
        (s < static_cast<int>(sp_max_tok.size()) && !sp_max_tok[s].empty())
            ? parse_int_list(sp_max_tok[s])
            : std::vector<int>{meta.n_particles};
    if (static_cast<int>(g_min.size()) != n_gas ||
        static_cast<int>(g_max.size()) != n_gas) {
      throw std::runtime_error(
          "PreBO_GAS_min/max length mismatch for species " + std::to_string(s)
      );
    }

    GasConfig sg;
    sg.n_gas = n_gas;
    sg.total_sites = meta.n_orbitals;
    sg.total_electrons = meta.n_particles;
    sg.cumulative = cfg.cumulative;
    sg.inter_gas_rotations = cfg.inter_gas_rotations;
    sg.is_relativistic = false;

    const int max_occ_site =
        meta.is_fermion ? 2 : std::max(1, meta.n_particles);
    int orb_off = 0;
    int sum_min = 0;
    int sum_max = 0;
    sg.site_to_gas.assign(meta.n_orbitals, 0);
    for (int g = 0; g < n_gas; ++g) {
      if (g_spaces[g] <= 0) {
        throw std::runtime_error(
            "Every PreBO GAS subspace must have >= 1 orbital"
        );
      }
      GasSubspaceSpec sub;
      sub.id = g;
      sub.n_sites = g_spaces[g];
      sub.n_min = g_min[g];
      sub.n_max = g_max[g];
      sub.site_begin = orb_off;
      sub.site_end = orb_off + sub.n_sites;
      if (sub.n_min < 0 || sub.n_max < sub.n_min) {
        throw std::runtime_error("Invalid PreBO GAS bounds for species " +
                                 meta.symbol);
      }
      if (!cfg.cumulative && sub.n_max > max_occ_site * sub.n_sites) {
        throw std::runtime_error(
            "PreBO GAS max exceeds capacity for species " + meta.symbol
        );
      }
      if (cfg.cumulative) {
        if (g > 0 && (sub.n_min < sg.spaces[g - 1].n_min ||
                      sub.n_max < sg.spaces[g - 1].n_max)) {
          throw std::runtime_error(
              "Cumulative PreBO GAS bounds must be non-decreasing"
          );
        }
        if (sub.n_max > max_occ_site * sub.site_end) {
          throw std::runtime_error(
              "Cumulative PreBO GAS max exceeds capacity for species " +
              meta.symbol
          );
        }
      } else {
        sum_min += sub.n_min;
        sum_max += sub.n_max;
      }
      for (int p = sub.site_begin; p < sub.site_end; ++p) {
        sg.site_to_gas[p] = g;
      }
      sg.spaces.push_back(sub);
      orb_off = sub.site_end;
    }
    if (orb_off != meta.n_orbitals) {
      throw std::runtime_error(
          "PreBO GAS orbital sum must equal PreBO_OrbitalVector for species " +
          meta.symbol
      );
    }
    if (cfg.cumulative) {
      if (meta.n_particles < sg.spaces.back().n_min ||
          meta.n_particles > sg.spaces.back().n_max) {
        throw std::runtime_error(
            "Particle count incompatible with cumulative PreBO GAS bounds for " +
            meta.symbol
        );
      }
    } else if (meta.n_particles < sum_min || meta.n_particles > sum_max) {
      throw std::runtime_error(
          "Particle count outside [sum(min), sum(max)] for species " +
          meta.symbol
      );
    }

    for (int rel = 0; rel < meta.n_orbitals; ++rel) {
      abs_species.push_back(s);
      abs_rel_orb.push_back(rel);
      abs_gas_id.push_back(sg.site_to_gas[rel]);
    }
    cfg.species_meta.push_back(meta);
    cfg.species_gas.push_back(std::move(sg));
  }

  cfg.site_species = abs_species;
  cfg.site_rel_orb = abs_rel_orb;
  cfg.site_gas_id = abs_gas_id;
  if (parms.is_set("orbital_order")) {
    const auto m_order =
        parms["orbital_order"].template as<std::vector<int>>();
    if (static_cast<int>(m_order.size()) == cfg.total_sites) {
      for (int site = 0; site < cfg.total_sites; ++site) {
        const int orig = m_order[site];
        cfg.site_species[site] = abs_species[orig];
        cfg.site_rel_orb[site] = abs_rel_orb[orig];
        cfg.site_gas_id[site] = abs_gas_id[orig];
      }
    }
  }
  return cfg;
}

template <class SymmGroup>
struct is_nu1_symm_group : std::false_type {};

template <int N>
struct is_nu1_symm_group<NU1_template<N>> : std::true_type {};

template <class SymmGroup>
inline void filter_prebo_gas_bond_sectors(
    std::vector<Index<SymmGroup>>& allowed, BaseParameters const& parms
) {
  if constexpr (is_nu1_symm_group<SymmGroup>::value) {
    if (!parms.is_set("PreBO_ParticleTypeVector") ||
        (!parms.is_set("PreBO_GAS_spaces") &&
         !parms.is_set("PreBO_GAS_n_gas"))) {
      return;
    }
    const auto cfg = parse_prebo_gas_config(parms);
    if (!cfg.any_gas_active() ||
        static_cast<int>(allowed.size()) != cfg.total_sites + 1) {
      return;
    }
    for (int bond = 1; bond < cfg.total_sites; ++bond) {
      std::vector<std::pair<int, int>> sp_bounds(cfg.n_species);
      for (int s = 0; s < cfg.n_species; ++s) {
        sp_bounds[s] = cfg.prefix_species_bounds(s, bond);
      }
      for (auto it = allowed[bond].begin(); it != allowed[bond].end();) {
        bool keep = true;
        for (int s = 0; s < cfg.n_species; ++s) {
          const auto& meta = cfg.species_meta[s];
          int count = 0;
          for (int slot = 0; slot < meta.n_charge_slots; ++slot) {
            count += static_cast<int>(it->first[meta.charge_slot_begin + slot]);
          }
          if (count < sp_bounds[s].first || count > sp_bounds[s].second) {
            keep = false;
            break;
          }
        }
        if (!keep) {
          it = allowed[bond].erase(it);
        } else {
          ++it;
        }
      }
    }
  } else {
    (void)allowed;
    (void)parms;
  }
}

}  // namespace gas
}  // namespace maquis

#endif
