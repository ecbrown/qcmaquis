/**
 * @file
 * @copyright This code is licensed under the 3-clause BSD license.
 *            Copyright ETH Zurich, Department of Chemistry and Applied
 * Biosciences, Reiher Group. See LICENSE.txt for details.
 */

#ifndef MAQUIS_DMRG_ORBITAL_LATTICE
#define MAQUIS_DMRG_ORBITAL_LATTICE

#include "dmrg/models/lattice/lattice.h"
#include <sstream>
#include <vector>
#include <set>
#include <filesystem>
#include <boost/lexical_cast.hpp>
#include <numeric>
#include "dmrg/utils/BaseParameters.h"
#include "dmrg/models/MolecularHamiltonians/gas_constraints.hpp"
#include "LatticeHelperClass.hpp"

class Orbitals : public lattice_impl {
 public:
  using subcharge = int;
  using pos_t = lattice_impl::pos_t;

  /** @brief Class contructor */
  Orbitals(BaseParameters& parms) : L(parms["L"]), irreps(L, 0), order(L) {
    // Extracts the order
    order = LatticeHelperClass::getOrbitalOrder(parms, "orbital_order", true);
    if (parms.is_set("integral_file")) {
      std::string integral_file = parms["integral_file"];
      std::cout << "Reading orbital irreps from " << integral_file << "\n";
      if (!std::filesystem::exists(integral_file)) {
        throw std::runtime_error(
            "integral_file " + integral_file + " does not exist\n"
        );
      }
      std::ifstream orb_file;
      orb_file.open(parms["integral_file"].c_str());
      bool has_header = (orb_file >> std::ws).peek() == '&';
      if (has_header) {
        std::string token;
        while (std::getline(orb_file, token, '=')) {
          if (token.find("ORBSYM") != std::string::npos) {
            std::getline(orb_file, token, ' ');
            parms.set("site_types", token);
            // record the site_types in parameters
            irreps = parse_irreps(token);
          }
        }
      } else {
        std::cout
            << "FCIDUMP header not found setting. All orbital types set to 0\n";
        for (subcharge p = 0; p < L; ++p) {
          irreps[p] = order[0];
        }
      }
    } else if (parms.is_set("site_types")) {
      std::vector<subcharge> symm_vec = parms["site_types"];
      assert(L == symm_vec.size());
      for (subcharge p = 0; p < L; ++p) {
        irreps[p] = symm_vec[order[p]];
      }
    } else {
      throw std::runtime_error(
          "\"integral_file\" in parms input file or site_types is not set\n"
      );
    }
    numTypes = *std::max_element(irreps.begin(), irreps.end()) + 1;
    init_gas_subspaces(parms);
  }

  std::vector<pos_t> forward(pos_t i) const override {
    std::vector<pos_t> ret;
    if (i < L - 1) {
      ret.push_back(i + 1);
    }
    return ret;
  }

  std::vector<pos_t> all(pos_t i) const override {
    std::vector<pos_t> ret;
    if (i < L - 1) {
      ret.push_back(i + 1);
    }
    if (i > 0) {
      ret.push_back(i - 1);
    }
    return ret;
  }

  std::any get_prop_(std::string const& property, std::vector<pos_t> const& pos)
      const override {
    if (property == "label" &&
        pos.size() == 1) {  // return "( label )" as string
      return std::any(site_label(order[pos[0]]));
    }
    if (property == "label_int" &&
        pos.size() == 1) {  // just return label as integer
      return std::any(order[pos[0]]);
    } else if (property == "label" && pos.size() == 2) {
      return std::any(bond_label(order[pos[0]], order[pos[1]]));
    } else if (property == "type" && pos.size() == 1) {
      return std::any(irreps[pos[0]]);
    } else if (property == "type" && pos.size() == 2) {
      return std::any(0);
    } else if (property == "NumTypes") {
      return std::any(1);
    } else if (property == "ParticleType" && pos.size() == 1) {
      return std::any(0);
    } else if (property == "n_gas") {
      return std::any(n_gas_);
    } else if (property == "gas_id" && pos.size() == 1) {
      const int idx = static_cast<int>(pos[0]);
      if (idx < 0 || idx >= static_cast<int>(site_gas_ids_.size())) {
        return std::any(0);
      }
      return std::any(site_gas_ids_[idx]);
    } else if (property == "gas_spaces") {
      return std::any(gas_spaces_);
    } else {
      std::ostringstream ss;
      ss << "No property '" << property << "' with " << pos.size()
         << " points implemented.";
      throw std::runtime_error(ss.str());
      return std::any();
    }
  }

  /** @brief Getter for the lattice size */
  pos_t size() const override { return L; }

  /** @brief Getter for the number of types of sites */
  int getMaxType() const override { return numTypes; }

 private:
  std::vector<subcharge> parse_irreps(std::string input) {
    std::vector<subcharge> symm_vec;
    std::vector<subcharge> ret(L, 0);

    std::replace(input.begin(), input.end(), ',', ' ');
    std::istringstream iss(input);
    subcharge number;
    while (iss >> number) {
      symm_vec.push_back(number - 1);
    }

    assert(L == symm_vec.size());
    for (subcharge p = 0; p < L; ++p) {
      ret[p] = symm_vec[order[p]];
    }

    return ret;
  }

  std::string site_label(int i) const {
    return "( " + boost::lexical_cast<std::string>(i) + " )";
  }

  std::string bond_label(int i, int j) const {
    return (
        "( " + boost::lexical_cast<std::string>(i) + " )" + " -- " + "( " +
        boost::lexical_cast<std::string>(j) + " )"
    );
  }

 private:
  void init_gas_subspaces(BaseParameters& parms) {
    n_gas_ = parms.is_set("n_gas") ? parms["n_gas"].template as<int>() : 1;
    if (n_gas_ < 1 || n_gas_ > maquis::gas::kMaxGasSubspaces) {
      throw std::runtime_error("Orbitals: n_gas must be in [1, 8]");
    }
    site_gas_ids_.assign(L, 0);
    if (n_gas_ == 1 && (!parms.is_set("gas_spaces") || parms["gas_spaces"].str().empty())) {
      gas_spaces_.assign(1, static_cast<int>(L));
      return;
    }
    gas_spaces_ = maquis::gas::parse_int_list(parms["gas_spaces"].str());
    if (gas_spaces_.empty()) {
      gas_spaces_.assign(1, static_cast<int>(L));
    }
    if (static_cast<int>(gas_spaces_.size()) != n_gas_) {
      throw std::runtime_error("Orbitals: gas_spaces length must equal n_gas");
    }
    int offset = 0;
    for (int g = 0; g < n_gas_; ++g) {
      if (gas_spaces_[g] <= 0) {
        throw std::runtime_error("Orbitals: GAS subspace size must be > 0");
      }
      for (int k = 0; k < gas_spaces_[g]; ++k) {
        const int orig_site = offset + k;
        if (orig_site >= L) {
          throw std::runtime_error("Orbitals: sum(gas_spaces) exceeds L");
        }
        // Map original orbital index to lattice position under orbital_order
        for (pos_t p = 0; p < L; ++p) {
          if (order[p] == orig_site) {
            site_gas_ids_[p] = g;
          }
        }
      }
      offset += gas_spaces_[g];
    }
    if (offset != L) {
      throw std::runtime_error("Orbitals: sum(gas_spaces) must equal L");
    }
  }

  pos_t L;
  int numTypes;
  int n_gas_ = 1;
  std::vector<subcharge> irreps;
  std::vector<int> order;
  std::vector<int> gas_spaces_;
  std::vector<int> site_gas_ids_;
};

#endif
